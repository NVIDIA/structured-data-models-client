// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure policy over host-held Tabular session metadata.
//! There is no session registry, native callback or transport here.

use sdm_contract::direct::{BoundDirectCall, TabularColumns};
use sdm_contract::names::INSTANCE_TABLE;
use sdm_contract::ops::Dtype;
use sdm_contract::session::{
    NumericTextKeys, SessionHoldoutSelection, SessionKey, SessionKeyPart, SessionQuestion,
    SessionQuestionDifference, SessionQuestionField, TABULAR_SESSION_VERSION, TabularSessionState,
};
use sdm_contract::{CoreError, Sentence};
use sdm_wire::json::Value;
use std::collections::{BTreeMap, BTreeSet};

fn malformed(message: &str) -> CoreError {
    CoreError::protocol(Sentence::InvalidMessage, message)
}

fn canonical_integer(value: &str) -> bool {
    let digits = value.strip_prefix('-').unwrap_or(value);
    !digits.is_empty()
        && digits.bytes().all(|byte| byte.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'))
        && value != "-0"
}

/// Reject incoherent imported state before it can select a model operation.
/// Key attachment contents are validated by the operation consuming them.
pub fn validate_state(state: &TabularSessionState) -> Result<(), CoreError> {
    if state.version != TABULAR_SESSION_VERSION || state.session_id.is_empty() {
        return Err(malformed(
            "session state has an unsupported version or empty id",
        ));
    }
    if state.pinned_model.is_empty() || state.pinned_kind.is_empty() {
        return Err(malformed("session pinned model or task kind is empty"));
    }
    validate_definition(&state.bound, &state.columns, &state.primary_key)?;
    if state
        .question
        .as_ref()
        .and_then(|question| question.context.as_deref())
        .is_some_and(|value| !canonical_integer(value))
    {
        return Err(malformed(
            "session context fingerprint is not a canonical integer",
        ));
    }
    Ok(())
}

/// Check the pinned schema/model meaning before or after a session is created.
pub fn validate_definition(
    bound: &BoundDirectCall,
    schema: &TabularColumns,
    primary_key: &[String],
) -> Result<(), CoreError> {
    crate::direct::bound(bound)
        .map_err(|_| malformed("session state has an invalid bound model call"))?;
    if bound.model != crate::predict::TABULAR {
        return Err(malformed("a Tabular session names another model"));
    }
    let mut dtypes = BTreeMap::new();
    for (name, dtype) in &schema.dtypes {
        if dtypes.insert(name.as_str(), *dtype).is_some() {
            return Err(malformed("session schema repeats a column dtype"));
        }
    }
    let mut columns = BTreeSet::new();
    for column in &schema.columns {
        if !columns.insert(column.name.as_str())
            || dtypes.get(column.name.as_str()) != Some(&column.dtype)
        {
            return Err(malformed(
                "session schema has repeated or inconsistent columns",
            ));
        }
    }
    if !columns.contains(schema.target.as_str()) {
        return Err(malformed("session target is absent from its pinned schema"));
    }
    let mut keys = BTreeSet::new();
    for key in primary_key {
        if !keys.insert(key.as_str()) || !columns.contains(key.as_str()) {
            return Err(malformed(
                "session primary key is repeated or absent from its schema",
            ));
        }
    }
    Ok(())
}

/// Choose the native ID owner before its reached string conversion.
pub fn select_session_id(
    observed: &sdm_contract::session::SessionIdObservation,
) -> sdm_contract::session::SessionIdSelection {
    use sdm_contract::session::SessionIdSelection as Selected;
    if observed.session_id_available {
        Selected::SessionId
    } else if observed.id_available {
        Selected::Id
    } else {
        Selected::Missing
    }
}

/// Model/task/schema metadata shared by creation and scoring attribution.
pub fn pinned_metadata(
    bound: &BoundDirectCall,
    columns: &TabularColumns,
    primary_key: &[String],
) -> Result<Value, CoreError> {
    validate_definition(bound, columns, primary_key)?;
    let dtype = columns
        .dtypes
        .iter()
        .find(|(name, _)| name == &columns.target)
        .ok_or_else(|| malformed("session target dtype is absent"))?
        .1;
    Ok(super::object([
        ("model", super::text(&bound.model)),
        (
            "task",
            super::object([
                ("kind", super::text(&bound.kind)),
                (
                    "target",
                    super::object([
                        ("column_name", super::text(&columns.target)),
                        ("dtype", super::text(dtype.wire_name())),
                    ]),
                ),
            ]),
        ),
        (
            "schema",
            super::object([(INSTANCE_TABLE, super::instance_schema(columns, primary_key))]),
        ),
    ]))
}

/// Rebuild layout metadata from the actual pinned meaning, retaining the
/// original preflight decision separately for outputs and the public model.
pub fn state_metadata(state: &TabularSessionState) -> Result<Value, CoreError> {
    validate_state(state)?;
    let mut value = pinned_metadata(&state.bound, &state.columns, &state.primary_key)?;
    value.set("model", super::text(&state.pinned_model));
    let mut task = value
        .get("task")
        .cloned()
        .ok_or_else(|| malformed("session task metadata is absent"))?;
    task.set("kind", super::text(&state.pinned_kind));
    value.set("task", task);
    Ok(value)
}

fn member<'a>(value: &'a Value, name: &str) -> Result<&'a Value, CoreError> {
    value
        .get(name)
        .ok_or_else(|| malformed("post-send session metadata is incomplete"))
}

fn text_member<'a>(value: &'a Value, name: &str) -> Result<&'a str, CoreError> {
    match member(value, name)? {
        Value::Text(text) => Ok(text),
        _ => Err(malformed("post-send session metadata field is not text")),
    }
}

/// Interpret actual post-send fields, including transport mutations, in Rust.
/// No old encoded context or pre-send key list overrides these observations.
pub fn observe_pinned(
    state: &mut TabularSessionState,
    observed: &Value,
) -> Result<sdm_contract::session::SessionKeys, CoreError> {
    use sdm_contract::direct::TabularColumn;
    use sdm_contract::ops::{Dtype, Stype};
    let model = text_member(observed, "model")?.to_owned();
    let task = member(observed, "task")?;
    let kind = text_member(task, "kind")?.to_owned();
    let target = member(task, "target")?;
    let target_name = text_member(target, "column_name")?.to_owned();
    let target_dtype = text_member(target, "dtype")?;
    let schema = member(member(observed, "schema")?, INSTANCE_TABLE)?;
    let Value::Object(observed_columns) = member(schema, "columns")? else {
        return Err(malformed("post-send session columns are not an object"));
    };
    let candidates = [
        Dtype::Bool,
        Dtype::Int32,
        Dtype::Int64,
        Dtype::Float32,
        Dtype::Float64,
        Dtype::String,
        Dtype::Binary,
        Dtype::Time,
        Dtype::Timedelta,
        Dtype::Floatlist,
        Dtype::Intlist,
        Dtype::Stringlist,
    ];
    let meanings = [
        Stype::Numerical,
        Stype::Categorical,
        Stype::Multicategorical,
        Stype::Id,
        Stype::Text,
        Stype::Timestamp,
        Stype::Sequence,
        Stype::Image,
    ];
    let mut dtypes = Vec::with_capacity(observed_columns.len());
    let mut columns = Vec::with_capacity(observed_columns.len());
    for (name, column) in observed_columns {
        let dtype = text_member(column, "dtype")?;
        let prior = state
            .columns
            .dtypes
            .iter()
            .find(|(prior, _)| prior == name)
            .map(|(_, dtype)| *dtype)
            .filter(|prior| prior.wire_name() == dtype);
        let dtype = prior
            .or_else(|| {
                candidates
                    .iter()
                    .copied()
                    .find(|candidate| candidate.wire_name() == dtype)
            })
            .ok_or_else(|| malformed("post-send session dtype is unsupported"))?;
        let meaning = text_member(column, "stype")?;
        let stype = meanings
            .iter()
            .copied()
            .find(|stype| crate::direct::stype_name(*stype) == meaning)
            .ok_or_else(|| malformed("post-send session semantic type is unsupported"))?;
        dtypes.push((name.clone(), dtype));
        columns.push(TabularColumn {
            name: name.clone(),
            dtype,
            stype,
        });
    }
    if !dtypes
        .iter()
        .any(|(name, dtype)| name == &target_name && dtype.wire_name() == target_dtype)
    {
        return Err(malformed(
            "post-send session task dtype differs from its schema",
        ));
    }
    let primary_key = match schema.get("primary_key") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Text(name)) => vec![name.clone()],
        Some(Value::Array(names)) => names
            .iter()
            .map(|name| match name {
                Value::Text(name) => Ok(name.clone()),
                _ => Err(malformed("post-send session primary key is not text")),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err(malformed("post-send session primary key has invalid shape")),
    };
    let context = member(member(observed, "context")?, INSTANCE_TABLE)?;
    let keys = encoded_keys(context, &primary_key)?;
    for key in &keys.rows {
        canonical_key(key)?;
    }
    state.pinned_model = model;
    state.pinned_kind = kind;
    state.columns = TabularColumns {
        dtypes,
        columns,
        target: target_name,
    };
    state.primary_key = primary_key;
    validate_state(state)?;
    Ok(keys)
}

fn table_rows(table: &Value) -> Result<(&[Value], &[Value]), CoreError> {
    let Some(Value::Array(columns)) = table.get("columns") else {
        return Err(malformed("session table has no columns"));
    };
    let Some(Value::Array(rows)) = table.get("rows") else {
        return Err(malformed("session table has no rows"));
    };
    let mut names = BTreeSet::new();
    for column in columns {
        let Value::Text(name) = column else {
            return Err(malformed("session table column is not text"));
        };
        if !names.insert(name) {
            return Err(malformed("session table has duplicate columns"));
        }
    }
    if rows
        .iter()
        .any(|row| !matches!(row, Value::Array(values) if values.len() == columns.len()))
    {
        return Err(malformed("session table rows disagree with columns"));
    }
    Ok((columns, rows))
}

/// Observe keys from the encoded table rather than rereading native frames.
pub fn encoded_keys(
    table: &Value,
    primary_key: &[String],
) -> Result<sdm_contract::session::SessionKeys, CoreError> {
    let (columns, rows) = table_rows(table)?;
    let positions: Option<Vec<usize>> = primary_key
        .iter()
        .map(|key| {
            columns
                .iter()
                .position(|column| matches!(column, Value::Text(name) if name == key))
        })
        .collect();
    let Some(positions) = positions.filter(|positions| !positions.is_empty()) else {
        return Ok(sdm_contract::session::SessionKeys {
            rows: rows.iter().map(|_| vec![SessionKeyPart::Missing]).collect(),
        });
    };
    let mut keys = Vec::with_capacity(rows.len());
    for row in rows {
        let Value::Array(values) = row else {
            return Err(malformed("session table row is not an array"));
        };
        let mut key = Vec::with_capacity(positions.len());
        for &position in &positions {
            key.push(match &values[position] {
                Value::Null => SessionKeyPart::Missing,
                Value::Bool(value) => SessionKeyPart::Boolean { value: *value },
                Value::Number(value) if matches!(value.as_str(), "NaN" | "nan") => {
                    SessionKeyPart::Missing
                }
                Value::Number(value) => SessionKeyPart::Numeric {
                    decimal: value.clone(),
                },
                Value::Text(value) => SessionKeyPart::Spelling {
                    value: value.clone(),
                },
                _ => return Err(malformed("session entity key is not an encoded scalar")),
            });
        }
        keys.push(key);
    }
    Ok(sdm_contract::session::SessionKeys { rows: keys })
}

/// Retain only selected encoded rows without another native conversion.
pub fn select_encoded_rows(mut table: Value, retained: &[usize]) -> Result<Value, CoreError> {
    let (_, rows) = table_rows(&table)?;
    if retained.windows(2).any(|pair| pair[0] >= pair[1])
        || retained.last().is_some_and(|&last| last >= rows.len())
    {
        return Err(malformed(
            "session row selection is not ordered source positions",
        ));
    }
    if let Value::Object(fields) = &mut table {
        let (_, row_value) = fields
            .iter_mut()
            .find(|(name, _)| name == "rows")
            .ok_or_else(|| malformed("session table rows are absent"))?;
        let Value::Array(rows) = std::mem::replace(row_value, Value::Null) else {
            return Err(malformed("session table rows are not an array"));
        };
        let mut wanted = retained.iter().copied().peekable();
        *row_value = Value::Array(
            rows.into_iter()
                .enumerate()
                .filter_map(|(index, row)| {
                    if wanted.peek() == Some(&index) {
                        wanted.next();
                        Some(row)
                    } else {
                        None
                    }
                })
                .collect(),
        );
    }
    Ok(table)
}

/// Select the same first mismatch as the public fitted-question diagnostic.
/// If either request has no question, the legacy guard does not compare them.
pub fn check_question(
    pinned: Option<&SessionQuestion>,
    asked: Option<&SessionQuestion>,
) -> Option<SessionQuestionDifference> {
    let (Some(pinned), Some(asked)) = (pinned, asked) else {
        return None;
    };
    use SessionQuestionField as Field;
    let fields = [
        (
            Field::Query,
            pinned.query.as_deref(),
            asked.query.as_deref(),
        ),
        (
            Field::Kind,
            Some(pinned.kind.as_str()),
            Some(asked.kind.as_str()),
        ),
        (
            Field::Target,
            Some(pinned.target.as_str()),
            Some(asked.target.as_str()),
        ),
        (
            Field::Dtype,
            Some(pinned.dtype.as_str()),
            Some(asked.dtype.as_str()),
        ),
        (
            Field::EntityTable,
            pinned.entity_table.as_deref(),
            asked.entity_table.as_deref(),
        ),
        (
            Field::Context,
            pinned.context.as_deref(),
            asked.context.as_deref(),
        ),
    ];
    fields.into_iter().find_map(|(field, pinned, asked)| {
        (pinned != asked).then(|| SessionQuestionDifference {
            field,
            pinned: pinned.map(str::to_owned),
            asked: asked.map(str::to_owned),
        })
    })
}

/// The refusal of a scoring call that asks another question than the pinned
/// one, naming the field that differs, as the Python Tabular session does.
pub fn question_refusal(difference: &SessionQuestionDifference) -> String {
    use SessionQuestionField as Field;
    let shown = |value: &Option<String>| {
        value
            .as_ref()
            .map_or("None".to_owned(), |v| format!("'{v}'"))
    };
    let detail = match difference.field {
        Field::Context => "the context pinned is not the one this request carries, and the \
                           context is what the answer is learnt from"
            .to_owned(),
        field => format!(
            "{} pinned is {} and this asks {}",
            match field {
                Field::Query => "the query",
                Field::Kind => "the task kind",
                Field::Target => "the target column",
                Field::Dtype => "the target column's dtype",
                _ => "the entity table",
            },
            shown(&difference.pinned),
            shown(&difference.asked),
        ),
    };
    format!(
        "this session pinned a different question: {detail}. Only the rows travel on a \
         scoring call, so the pinned question is the one that would be answered. Fit again \
         to ask something else"
    )
}

/// Commit closure only after the host confirms successful remote deletion.
/// A failed deletion leaves the returned value retryable; already closed
/// values remain closed. The caller skips sending when `closed` is already set.
pub fn close_after_success(
    state: &TabularSessionState,
    succeeded: bool,
) -> Result<TabularSessionState, CoreError> {
    validate_state(state)?;
    let mut next = state.clone();
    if succeeded {
        next.closed = true;
        next.column_analysis = None;
    }
    Ok(next)
}

/// Exact finite decimal identity, kept compact even for very large exponents.
/// Normalization does not perform arithmetic in the host's Decimal context.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DecimalKey {
    negative: bool,
    digits: String,
    exponent: i128,
}

impl DecimalKey {
    fn parse(value: &str) -> Option<Self> {
        let (negative, unsigned) = match value.as_bytes().first()? {
            b'-' => (true, &value[1..]),
            b'+' => (false, &value[1..]),
            _ => (false, value),
        };
        let (coefficient, exponent) = match unsigned.find(['e', 'E']) {
            Some(at) => (&unsigned[..at], unsigned[at + 1..].parse::<i128>().ok()?),
            None => (unsigned, 0),
        };
        let mut digits = String::with_capacity(coefficient.len());
        let mut point = false;
        let mut fractional = 0_i128;
        for byte in coefficient.bytes() {
            if byte == b'.' && !point {
                point = true;
            } else if byte.is_ascii_digit() {
                digits.push(char::from(byte));
                if point {
                    fractional += 1;
                }
            } else {
                return None;
            }
        }
        if digits.is_empty() {
            return None;
        }
        let significant = digits.trim_start_matches('0');
        if significant.is_empty() {
            return Some(Self {
                negative: false,
                digits: "0".into(),
                exponent: 0,
            });
        }
        let trimmed = significant.trim_end_matches('0');
        let exponent = exponent
            .checked_sub(fractional)?
            .checked_add((significant.len() - trimmed.len()) as i128)?;
        Some(Self {
            negative,
            digits: trimmed.into(),
            exponent,
        })
    }

    /// A host can spell the same binary double differently from the wire.
    /// Only floating observations round-trip through f64, never exact IDs.
    fn observed(part: &SessionKeyPart, decimal: &str, exact_whole: bool) -> Option<Self> {
        if matches!(part, SessionKeyPart::Floating { .. })
            && let Ok(value) = decimal.parse::<f64>()
            && value.is_finite()
        {
            if exact_whole && value.fract() == 0.0 {
                return Self::parse(&exact_float(value));
            }
            return Self::parse(&sdm_engine::keys::float_text(value, false));
        }
        Self::parse(decimal)
    }

    /// Does text already have the legacy canonical spelling for this number?
    /// Check the required length first, so an exponent cannot cause an
    /// allocation proportional to its magnitude merely to compare a short key.
    fn spells(&self, text: &str) -> bool {
        let sign = i128::from(self.negative);
        let digits = self.digits.len() as i128;
        let Some(point) = digits.checked_add(self.exponent) else {
            return false;
        };
        let Some(adjusted) = point.checked_sub(1) else {
            return false;
        };
        let scientific = self.exponent < 0 && adjusted < -6;
        let required = if self.exponent >= 0 {
            point.checked_add(sign)
        } else if scientific {
            let extra = i128::from(self.digits.len() > 1);
            (digits + extra + 1 + adjusted.to_string().len() as i128).checked_add(sign)
        } else if point > 0 {
            (digits + 1).checked_add(sign)
        } else {
            digits
                .checked_sub(point)
                .and_then(|n| n.checked_add(2 + sign))
        };
        if required != Some(text.len() as i128) {
            return false;
        }
        let mut expected = String::with_capacity(text.len());
        if self.negative {
            expected.push('-');
        }
        if self.exponent >= 0 {
            expected.push_str(&self.digits);
            expected.extend(std::iter::repeat_n('0', self.exponent as usize));
        } else if scientific {
            expected.push(char::from(self.digits.as_bytes()[0]));
            if self.digits.len() > 1 {
                expected.push('.');
                expected.push_str(&self.digits[1..]);
            }
            expected.push('E');
            expected.push_str(&adjusted.to_string());
        } else if point > 0 {
            let at = point as usize;
            expected.push_str(&self.digits[..at]);
            expected.push('.');
            expected.push_str(&self.digits[at..]);
        } else {
            expected.push_str("0.");
            expected.extend(std::iter::repeat_n('0', (-point) as usize));
            expected.push_str(&self.digits);
        }
        expected == text
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum KeyPart {
    Instant(i128),
    Decimal(DecimalKey),
    Spelling(String),
}

/// Comparable key produced by Rust policy; missing keys have no value.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct CanonicalSessionKey(Vec<KeyPart>);

impl CanonicalSessionKey {
    /// Arrow row selection precedes the microsecond encoding of a session.
    pub fn timestamp(nanos: i128) -> Self {
        Self(vec![KeyPart::Instant(nanos)])
    }
}

/// A double's shortest spelling can point to a different decimal ID.
/// Only expand binary fractions when comparing to an exact decimal column.
fn exact_float(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{value:.0}")
    } else {
        // The smallest binary64 subnormal needs 1074 places.
        format!("{value:.1074}")
    }
}

/// Preserve native decimal IDs during row selection, with the same precision
/// checks as the request encoder. A decimal can arrive on either side.
pub fn decimal_key(
    values: &arrow_array::ArrayRef,
    row: usize,
    column: &str,
    key_dtype: Option<Dtype>,
) -> Result<Option<CanonicalSessionKey>, CoreError> {
    use sdm_contract::Scalar;
    let (digits, scale) = match super::raw(values, row)? {
        Scalar::Null => return Ok(None),
        Scalar::Decimal128 { value, scale, .. } => (value.to_string(), scale),
        Scalar::Decimal256 { value, scale, .. } => (value.to_string(), scale),
        _ => return Err(malformed("expected a decimal Arrow key")),
    };
    if scale > 0 {
        super::decimal::encode(&digits, scale, Dtype::Float64, column)?;
    }
    index_key(
        SessionKeyPart::Numeric {
            decimal: format!("{digits}e{}", -i16::from(scale)),
        },
        key_dtype,
    )
}

// A whole float's shortest round-trip spelling can name a different
// integer. Keep that value exact. A fraction must still match by value
// when its shortest spelling uses an exponent and the column has a scale.
fn fixed_point_float(part: &mut SessionKeyPart) {
    if let SessionKeyPart::Floating { decimal, single } = part
        && let Ok(value) = decimal.parse::<f64>()
        && value.is_finite()
    {
        *part = SessionKeyPart::Numeric {
            decimal: if value.fract() == 0.0 {
                exact_float(value)
            } else {
                sdm_engine::keys::float_text(value, *single)
            },
        };
    }
}

/// Selection uses source precision. A fitted session only knows the encoded
/// column, so its holdout must exclude all aliases at that precision.
fn tabular_number(part: &mut SessionKeyPart, dtype: Dtype, encoded: bool) {
    let floating = matches!(dtype, Dtype::Float | Dtype::Float32 | Dtype::Float64);
    let integer = matches!(
        dtype,
        Dtype::Int | Dtype::Byte | Dtype::Int16 | Dtype::Int32 | Dtype::Int64
    );
    if integer {
        fixed_point_float(part);
    }
    if let SessionKeyPart::Boolean { value } = part
        && (floating || integer)
    {
        *part = SessionKeyPart::Numeric {
            decimal: u8::from(*value).to_string(),
        };
        return;
    }
    if !floating {
        return;
    }
    if let SessionKeyPart::Numeric { decimal } = part
        && let Ok(value) = decimal.parse::<f64>()
        && value.is_finite()
        && let Some(input) = DecimalKey::parse(decimal)
    {
        // Beyond 2^53, even a whole double's shortest spelling can name
        // another integer. An unrepresentable integer cannot identify a row.
        if input.exponent >= 0 {
            if value.abs() >= 2f64.powi(53) {
                *part = if input.spells(&format!("{value:.0}")) {
                    SessionKeyPart::Numeric {
                        decimal: sdm_engine::keys::float_text(value, false),
                    }
                } else {
                    SessionKeyPart::Missing
                };
            }
            return;
        }
        // A decimal column with fractions is encoded as binary64. Mirror
        // that rounding only for holdout, never to select an adjacent ID.
        if encoded && dtype == Dtype::Float64 && value.abs() < 2f64.powi(53) {
            *decimal = sdm_engine::keys::float_text(value, false);
            return;
        }
        // An exact fractional decimal can also name a binary float. The
        // longest exact binary64 fraction has 1074 decimal places.
        if DecimalKey::parse(&exact_float(value)).as_ref() == Some(&input) {
            *decimal = sdm_engine::keys::float_text(value, false);
            return;
        }
    }
    if dtype == Dtype::Float32 {
        widen_single(part);
    }
}

/// Match one requested Tabular ID at source precision. Native decimals
/// have no corresponding exact schema dtype.
pub fn index_key(
    mut part: SessionKeyPart,
    dtype: Option<Dtype>,
) -> Result<Option<CanonicalSessionKey>, CoreError> {
    match (dtype, &part) {
        (Some(Dtype::Time | Dtype::Date), SessionKeyPart::Spelling { value }) => {
            return Ok(instant(value).map(CanonicalSessionKey::timestamp));
        }
        (Some(Dtype::String), _) => text_key(&mut part),
        (Some(dtype), _) => tabular_number(&mut part, dtype, false),
        (None, SessionKeyPart::Floating { decimal, .. }) => {
            if let Ok(value) = decimal.parse::<f64>()
                && value.is_finite()
            {
                part = SessionKeyPart::Numeric {
                    decimal: exact_float(value),
                };
            }
        }
        (None, _) => {}
    }
    canonical_key(&vec![part])
}

fn spelling(value: &str, numeric: bool) -> KeyPart {
    // Native decimals may include a scale even when they are whole. A
    // literal such as "002" is not a native fixed-point spelling of 2.
    let fixed = numeric
        && (value == "-0"
            || value.split_once('.').is_some_and(|(integer, fraction)| {
                (canonical_integer(integer) || integer == "-0")
                    && !fraction.is_empty()
                    && fraction.bytes().all(|c| c.is_ascii_digit())
            }));
    match DecimalKey::parse(value) {
        Some(decimal) if fixed || decimal.spells(value) => KeyPart::Decimal(decimal),
        _ => KeyPart::Spelling(value.into()),
    }
}

/// Normalize numeric identities exactly; preserve nonnumeric spellings.
/// A missing component makes the entire key unidentifiable and unmatchable.
pub fn canonical_key(key: &SessionKey) -> Result<Option<CanonicalSessionKey>, CoreError> {
    canonical_with_types(key, &NumericTextKeys::new())
}

fn canonical_with_types(
    key: &SessionKey,
    numeric_text: &NumericTextKeys,
) -> Result<Option<CanonicalSessionKey>, CoreError> {
    if key
        .iter()
        .any(|part| matches!(part, SessionKeyPart::Missing))
    {
        return Ok(None);
    }
    let mut parts = Vec::with_capacity(key.len());
    for (at, part) in key.iter().enumerate() {
        let native = numeric_text.get(&at);
        parts.push(match part {
            SessionKeyPart::Missing => return Ok(None),
            SessionKeyPart::Boolean { value } => {
                KeyPart::Spelling(if *value { "True" } else { "False" }.into())
            }
            SessionKeyPart::Spelling { value } => match native {
                Some(Some(_)) => KeyPart::Spelling(value.clone()),
                _ => spelling(value, native.is_some()),
            },
            SessionKeyPart::Numeric { decimal } | SessionKeyPart::Floating { decimal, .. } => {
                if let Some(number) =
                    DecimalKey::observed(part, decimal, matches!(native, Some(Some(_))))
                {
                    KeyPart::Decimal(number)
                } else if matches!(
                    decimal.as_str(),
                    "Infinity" | "+Infinity" | "-Infinity" | "inf" | "+inf" | "-inf"
                ) {
                    KeyPart::Spelling(decimal.clone())
                } else {
                    return Err(malformed(
                        "session numeric key is not a finite decimal or infinity",
                    ));
                }
            }
        });
    }
    Ok(Some(CanonicalSessionKey(parts)))
}

fn key_set(
    keys: &[SessionKey],
    numeric_text: &NumericTextKeys,
) -> Result<(BTreeSet<CanonicalSessionKey>, usize), CoreError> {
    let mut named = BTreeSet::new();
    let mut unidentified = 0;
    for key in keys {
        if let Some(key) = canonical_with_types(key, numeric_text)? {
            named.insert(key);
        } else {
            unidentified += 1;
        }
    }
    Ok((named, unidentified))
}

/// Hosts spell temporal IDs as ISO dates or timestamps. Four-digit years
/// never use the reader's two-digit year pivot.
pub(crate) fn instant(value: &str) -> Option<i128> {
    if value.as_bytes().get(4) != Some(&b'-') || value.as_bytes().get(7) != Some(&b'-') {
        return None;
    }
    let times = sdm_engine::time::text::Reader::new(1970)
        .each(&[Some(value)])
        .ok()?;
    Some(times.first()?.as_ref()?.nanos())
}

/// Use the same spelling as the engine's cast to a text key. An actual
/// string ID must never pass through floating point.
pub(crate) fn text_key(part: &mut SessionKeyPart) {
    if let SessionKeyPart::Floating { decimal, single } = part
        && let Ok(value) = decimal.parse::<f64>()
    {
        *part = SessionKeyPart::Spelling {
            value: sdm_engine::keys::float_text(value, *single),
        };
    }
}

/// A short decimal naming a float32 key must match its widened model
/// value. Do not round an arbitrary high-precision decimal to it.
pub(crate) fn widen_single(part: &mut SessionKeyPart) {
    if let SessionKeyPart::Numeric { decimal }
    | SessionKeyPart::Floating { decimal, .. }
    | SessionKeyPart::Spelling { value: decimal } = &*part
        && let Ok(f) = decimal.parse::<f32>()
        && f.is_finite()
        && DecimalKey::observed(part, decimal, false)
            == DecimalKey::parse(&sdm_engine::keys::float_text(f64::from(f), true))
    {
        *part = SessionKeyPart::Numeric {
            decimal: sdm_engine::keys::float_text(f64::from(f), false),
        };
    }
}

/// Match only the primary key components, at the precision sent to a
/// tabular session. Keep date-like strings and exact decimal IDs intact.
pub fn tabular_holdout(
    context: &[SessionKey],
    mut held: Vec<SessionKey>,
    primary: &[String],
    columns: &TabularColumns,
    numeric_text: &NumericTextKeys,
) -> Result<SessionHoldoutSelection, CoreError> {
    for (at, key) in primary.iter().enumerate() {
        let dtype = columns
            .dtypes
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, t)| t);
        for part in held.iter_mut().filter_map(|row| row.get_mut(at)) {
            match (dtype, part) {
                (Some(Dtype::Time | Dtype::Date), SessionKeyPart::Spelling { value }) => {
                    if let Some(ns) = instant(value) {
                        *value = crate::payload::iso_microsecond_count(ns.div_euclid(1_000));
                    }
                }
                (Some(Dtype::String), part) => match numeric_text.get(&at) {
                    Some(Some(_)) => {} // Resolve both sides from native cells below.
                    Some(None) => fixed_point_float(part),
                    None => text_key(part),
                },
                (Some(dtype), part) => tabular_number(part, *dtype, true),
                (None, _) => {}
            }
        }
    }
    if numeric_text.values().any(Option::is_some) {
        return mixed_holdout(context, &mut held, numeric_text);
    }
    filter_typed(context, &held, numeric_text)
}

/// A numeric request for a mixed text key can name an exact wire ID
/// (1 vs "1.0"), or a native number written at another scale. Prefer
/// the complete wire key. Only unmatched numbers need a native lookup.
fn mixed_holdout(
    context: &[SessionKey],
    held: &mut [SessionKey],
    types: &NumericTextKeys,
) -> Result<SessionHoldoutSelection, CoreError> {
    let mut unresolved = BTreeMap::new();
    for (row, key) in held.iter_mut().enumerate() {
        let Some(native) = canonical_with_types(key, types)? else {
            continue;
        };
        let mut columns = Vec::new();
        for (&at, cells) in types {
            if let Some(value) = cells.as_ref().and_then(|c| c.held.get(&row))
                && let Some(part) = key.get_mut(at)
            {
                *part = SessionKeyPart::Spelling {
                    value: value.clone(),
                };
                columns.push(at);
            }
        }
        if !columns.is_empty()
            && let Some(wire) = canonical_with_types(key, types)?
        {
            unresolved
                .entry(wire)
                .or_insert_with(Vec::new)
                .push((columns, native));
        }
    }
    let (mut wanted, unidentified) = key_set(held, types)?;
    let named_keys = wanted.len() + unidentified;
    for key in context {
        if unresolved.is_empty() {
            break;
        }
        if let Some(wire) = canonical_with_types(key, types)? {
            unresolved.remove(&wire);
        }
    }
    // Group by numeric components so a literal in another component is
    // always compared as text. Never infer a cell's type from another row.
    let mut groups = BTreeMap::new();
    for (columns, key) in unresolved.into_values().flatten() {
        groups
            .entry(columns)
            .or_insert_with(BTreeSet::new)
            .insert(key);
    }
    for (columns, keys) in groups {
        // Only rows with native numbers in every requested slot qualify.
        let candidates = columns
            .iter()
            .filter_map(|at| types[at].as_ref())
            .min_by_key(|cells| cells.context.len());
        let Some(candidates) = candidates else {
            continue;
        };
        'rows: for &row in candidates.context.keys() {
            let Some(key) = context.get(row) else {
                continue;
            };
            let mut observed = key.clone();
            for &at in &columns {
                let Some(part) = types[&at].as_ref().and_then(|c| c.context.get(&row)) else {
                    continue 'rows;
                };
                let Some(cell) = observed.get_mut(at) else {
                    continue 'rows;
                };
                *cell = part.clone();
            }
            if canonical_with_types(&observed, types)?.is_some_and(|id| keys.contains(&id))
                && let Some(wire) = canonical_with_types(key, types)?
            {
                wanted.insert(wire);
            }
        }
    }
    select_rows(context, types, &wanted, named_keys)
}

/// Select surviving context row positions; source order and duplicates remain.
/// The caller applies these positions to the encoded context and pinned keys.
pub fn filter_holdout(
    context: &[SessionKey],
    holdout: &[SessionKey],
) -> Result<SessionHoldoutSelection, CoreError> {
    filter_typed(context, holdout, &NumericTextKeys::new())
}

fn filter_typed(
    context: &[SessionKey],
    holdout: &[SessionKey],
    numeric_text: &NumericTextKeys,
) -> Result<SessionHoldoutSelection, CoreError> {
    let (wanted, unidentified) = key_set(holdout, numeric_text)?;
    let named_keys = wanted.len() + unidentified;
    select_rows(context, numeric_text, &wanted, named_keys)
}

fn select_rows(
    context: &[SessionKey],
    numeric_text: &NumericTextKeys,
    wanted: &BTreeSet<CanonicalSessionKey>,
    named_keys: usize,
) -> Result<SessionHoldoutSelection, CoreError> {
    let mut retained_rows = Vec::with_capacity(context.len());
    for (row, key) in context.iter().enumerate() {
        if canonical_with_types(key, numeric_text)?.is_none_or(|key| !wanted.contains(&key)) {
            retained_rows.push(row);
        }
    }
    Ok(SessionHoldoutSelection {
        removed_rows: context.len() - retained_rows.len(),
        retained_rows,
        named_keys,
    })
}

/// Count scoring rows whose identities were pinned, including repeated rows.
pub fn overlap_count(pinned: &[SessionKey], scoring: &[SessionKey]) -> Result<usize, CoreError> {
    let (pinned, _) = key_set(pinned, &NumericTextKeys::new())?;
    let mut count = 0;
    for key in scoring {
        if canonical_key(key)?.is_some_and(|key| pinned.contains(&key)) {
            count += 1;
        }
    }
    Ok(count)
}
