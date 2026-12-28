// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tabular rows from a single table left in its source: the rows to score
//! by lookup, and a context the source filters and reduces.
use super::*;
use sdm_contract::tabular_source::{TabularSource, TabularSourceCall, TabularSourceRows};
use sdm_engine::keys::Key;

/// Draws a provider sizing its sample by row count may be asked again for.
const REDRAWS: usize = 3;

fn refused(message: &str) -> CoreError {
    CoreError::new(Sentence::ArrowTabularInput, message).with_field("reason", Detail::text(message))
}

pub(crate) fn source(
    root: &crate::compose::CompositionRoot,
    request: TabularSource,
    mut attachments: crate::run::Attachments,
    facts: HostFacts,
    zones: Arc<dyn sdm_engine::time::Zones>,
) -> Result<crate::run::Run, CoreError> {
    let held: sdm_contract::ops::HeldSchema =
        crate::attached::take_json(&mut attachments, request.schema)?;
    let call: TabularSourceCall = crate::attached::take_json(&mut attachments, request.input)?;
    let scored = match request.scored {
        Some(id) => match attachments.remove(&id) {
            Some(Attachment::Arrow(data)) => Some(data),
            _ => return Err(internal("the scored keys are not the Arrow data named")),
        },
        None => None,
    };
    let access = root.data_access(&request.provider)?;
    Ok(crate::run::Run::with_data(
        access,
        move |asker| async move {
            gather(&asker, held, call, scored, facts, zones)
                .await
                .map(OperationResult::TabularSource)
        },
    ))
}

/// The table and the entity and target columns the query names.
async fn asked_table(
    asker: &Asker,
    held: sdm_contract::ops::HeldSchema,
    query: &str,
    facts: &HostFacts,
    zones: &dyn sdm_engine::time::Zones,
) -> Result<(Table, String, String), CoreError> {
    let source_tables = asker
        .data()
        .is_some_and(crate::compose::DataAccess::reads_a_source);
    let lacking = !sdm_schema::held::lacking_facts(&held).is_empty();
    let read = sdm_schema::held::read(held.clone(), &BTreeMap::new(), lacking)?;
    meanings_carried(&read.description, Some(&read.types))?;
    let mut description = read.by_the_source();
    for table in &description.tables {
        asker.guard_held(
            &table.source,
            table.columns.iter().map(|c| c.name.clone()).collect(),
        );
    }
    consistent(&mut description, &read.types)?;
    let pending = (source_tables || lacking).then_some(held);
    if let Some(located) = crate::describe::initialize(asker, pending.as_ref(), facts).await? {
        description = located;
        sdm_schema::assemble::mark_keys(&mut description);
    }
    kept_checks(&description)?;
    if description.tables.len() != 1 || !description.links.is_empty() {
        return Err(refused(
            "Tabular PQL requires one table without relationships",
        ));
    }
    let validation = crate::pql::resolve(
        query,
        &query_schema(&description),
        &Profile::named(ProfileName::Tabular),
        facts,
        zones,
    )?;
    for warning in &validation.warnings {
        asker.warn(warning.clone());
    }
    let resolved = validation
        .query
        .as_ref()
        .ok_or_else(|| unresolved(query, &validation.diagnostics))?;
    let (NodeKind::Column { column: entity }, NodeKind::Column { column: target }) =
        (&resolved.entity.kind, &resolved.target.kind)
    else {
        return Err(refused(
            "Tabular PQL needs an entity column and a target column",
        ));
    };
    let mut table = Graph::new(&description)?
        .table(&entity.table)
        .cloned()
        .ok_or_else(|| internal("the entity table is absent"))?;
    table.primary_key = Some(entity.column.clone());
    Ok((table, entity.column.clone(), target.column.clone()))
}

/// `ids` with no value where one is a float NaN, which a host's values may
/// write for a missing id ([`keys::missing`]): it names no row, whatever
/// text a cast would write for it.
fn without_nan(ids: &ArrayRef) -> Result<ArrayRef, CoreError> {
    let nan = nan_rows(ids);
    if nan.is_empty() {
        return Ok(Arc::clone(ids));
    }
    let held: arrow_array::BooleanArray =
        (0..ids.len()).map(|row| Some(nan.contains(&row))).collect();
    arrow_select::nullif::nullif(ids, &held).map_err(|_| internal("a NaN id is not left out"))
}

/// The one column of `data`, cast to the key's type, a missing id one of
/// no value. Against a key of numbers handed over as their exact text, a
/// number asked for is written in full, so it names the row holding that
/// number and no nearby one.
fn asked_keys(
    data: &ArrowData,
    table: &Table,
    key: &str,
    key_type: &DataType,
) -> Result<ArrayRef, CoreError> {
    let batch = one_batch(data)?;
    if batch.num_columns() != 1 {
        return Err(internal("the scored keys are not one column"));
    }
    let ids = &without_nan(batch.column(0))?;
    let cast = keys::cast(ids, key_type)?;
    if !crate::subgraph::exact_text(table, key) {
        return Ok(cast);
    }
    let text = cast.as_string::<i32>();
    let written = (0..ids.len()).map(|row| match Worth::supplied(&ids.slice(row, 1)) {
        Some(Worth::Number(number)) => Some(in_full(&number)),
        _ => text.is_valid(row).then(|| text.value(row).to_owned()),
    });
    Ok(Arc::new(arrow_array::StringArray::from_iter(written)))
}

/// The number `exact` is (`exact_number_text`'s one text of it) written in
/// full: its digits and a point, with no exponent.
fn in_full(exact: &str) -> String {
    let Some(written) = sdm_contract::data::written_number(exact) else {
        return exact.to_owned();
    };
    let sign = if written.negative { "-" } else { "" };
    let digits = if written.digits.is_empty() {
        "0"
    } else {
        &written.digits
    };
    let places = usize::try_from(written.scale).unwrap_or(0);
    let zeros = usize::try_from(-written.scale).unwrap_or(0);
    if places == 0 {
        format!("{sign}{digits}{}", "0".repeat(zeros))
    } else if places >= digits.len() {
        format!("{sign}0.{}{digits}", "0".repeat(places - digits.len()))
    } else {
        let (whole, fraction) = digits.split_at(digits.len() - places);
        format!("{sign}{whole}.{fraction}")
    }
}

/// A column of numbers handed over as their exact text, as bytes that
/// order as the numbers do: a negative one before zero before a positive
/// one, each by its magnitude, and text that writes no number last.
fn numbers_in_order(texts: &ArrayRef) -> ArrayRef {
    let texts = texts.as_string::<i32>();
    let bytes = (0..texts.len()).map(|row| {
        texts.is_valid(row).then(|| {
            let text = texts.value(row);
            let Some(written) = sdm_contract::data::written_number(text) else {
                return [&[3u8][..], text.as_bytes()].concat();
            };
            if written.digits.is_empty() {
                return vec![1];
            }
            let magnitude = (written.digits.len() as i64 - written.scale) ^ i64::MIN;
            let mut held = magnitude.to_be_bytes().to_vec();
            held.extend(written.digits.bytes());
            if written.negative {
                held.iter_mut().for_each(|byte| *byte = !*byte);
                held.insert(0, 0);
                held.push(u8::MAX);
            } else {
                held.insert(0, 2);
            }
            held
        })
    });
    Arc::new(arrow_array::BinaryArray::from_iter(bytes))
}

/// What an id or a key is worth when two are compared: text, or the number
/// it holds as the one text every type holding that number gives it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Worth {
    Text(String),
    Number(String),
}

impl Worth {
    /// The worth of `key`, whose text writes a number where `written`.
    /// A NaN is worth nothing, being equal to no value.
    fn of(key: Key, written: bool) -> Option<Worth> {
        use sdm_contract::data::exact_number_text as number;
        Some(match key {
            Key::Text(text) if written => Worth::Number(number(&text)),
            Key::Text(text) => Worth::Text(text),
            Key::Int(value) => Worth::Number(number(&value.to_string())),
            Key::Decimal { value, scale } => Worth::Number(number(&format!("{value}e-{scale}"))),
            Key::Float(bits) => {
                let float = f64::from_bits(bits);
                if float.is_nan() {
                    return None;
                }
                Worth::Number(if float.is_finite() {
                    number(&format!("{float:.1074}"))
                } else {
                    float.to_string()
                })
            }
        })
    }

    /// The worth of the one id `id` holds, in the type it was supplied in.
    fn supplied(id: &ArrayRef) -> Option<Worth> {
        match id.data_type() {
            DataType::Decimal256(..) => {
                let text = arrow_cast::cast(id, &DataType::Utf8).ok()?;
                Worth::of(Key::Text(text.as_string::<i32>().value(0).to_owned()), true)
            }
            _ => Worth::of(keys::read(id).ok()?.pop()??, false),
        }
    }
}

/// The supplied ids that are a key's value, each in the key's type, and
/// the position each was supplied at.
type Supplied = Option<(ArrayRef, Vec<usize>)>;

/// The ids of supplied rows that are a key's value, each in the key's type,
/// and the position each was supplied at. A supplied id only leaves the row
/// holding it out of the context, as the rows in memory compare it, by
/// value: an id is cast to the key's type, or written in full for a key of
/// numbers handed over as text, and kept only where the key that gives
/// is worth what the id was, so a number is the same number in any type
/// that holds it exactly, a number the key's type rounds is no key, and
/// text is no number. A number the cast written for an index refuses or
/// rounds, a whole number past where a float counts every one, is read
/// from its text in full instead. Each column holds the ids of one type, a dictionary's
/// as the values it encodes. None where no
/// id is a key's value. With them, what every id is worth, the ids that
/// are no value of the key's type included: a source that types a fetch by
/// its values may still draw a row whose key is one.
fn supplied_keys(
    data: &ArrowData,
    table: &Table,
    key: &str,
    key_type: &DataType,
) -> Result<(Supplied, BTreeSet<Worth>), CoreError> {
    let batch = one_batch(data)?;
    let written = crate::subgraph::exact_text(table, key);
    let (mut cast, mut positions) = (Vec::new(), Vec::new());
    let mut every = BTreeSet::new();
    for ids in batch.columns() {
        let ids = match ids.data_type() {
            DataType::Dictionary(_, values) => arrow_cast::cast(ids, values)
                .map_err(|_| internal("the supplied ids do not decode"))?,
            _ => Arc::clone(ids),
        };
        let ids = match ids.data_type() {
            DataType::LargeUtf8 | DataType::Utf8View => arrow_cast::cast(&ids, &DataType::Utf8)
                .map_err(|_| internal("the supplied ids are not text"))?,
            _ => ids,
        };
        for row in (0..ids.len()).filter(|&row| ids.is_valid(row)) {
            let id = ids.slice(row, 1);
            let Some(supplied) = Worth::supplied(&id) else {
                continue;
            };
            let full = |number: &str| -> ArrayRef {
                Arc::new(arrow_array::StringArray::from(vec![in_full(number)]))
            };
            let tried: Vec<ArrayRef> = match &supplied {
                Worth::Number(number) if written => vec![full(number)],
                Worth::Number(number) => keys::cast(&id, key_type)
                    .ok()
                    .into_iter()
                    .chain(arrow_cast::cast(&full(number), key_type).ok())
                    .filter(|held| held.is_valid(0))
                    .collect(),
                Worth::Text(_) => keys::cast(&id, key_type).ok().into_iter().collect(),
            };
            for held in tried {
                let worth = crate::subgraph::key_values(table, key, &held)?
                    .pop()
                    .flatten()
                    .and_then(|key| Worth::of(key, written));
                if worth.as_ref() == Some(&supplied) {
                    cast.push(held);
                    positions.push(row);
                    break;
                }
            }
            every.insert(supplied);
        }
    }
    if cast.is_empty() {
        return Ok((None, every));
    }
    let cast: Vec<&dyn Array> = cast.iter().map(|one| one.as_ref()).collect();
    arrow_select::concat::concat(&cast)
        .map(|keys| (Some((keys, positions)), every))
        .map_err(|_| internal("the supplied keys do not make one column"))
}

/// What the lookup of the scored keys found.
struct Looked {
    /// Each row's position among the keys asked for.
    positions: Vec<usize>,
    /// Positions whose key more than one row holds.
    repeated: Vec<u64>,
    rows: RecordBatch,
}

/// The rows holding the keys `asked`. A key the source says it keeps
/// unique is joined with no count of the rows holding it, and a partial
/// unique index leaves the rows outside it free to repeat one, so a key
/// more than one row came back for is repeated as one counted so is.
async fn looked_up(
    asker: &Asker,
    table: &Table,
    key: &str,
    columns: Vec<String>,
    asked: &ArrayRef,
) -> Result<Looked, CoreError> {
    let seeds = key_set(asker, sample::seeds(Arc::clone(asked), vec![])?)?;
    let rows = one_batch(&ask(asker, sample::by_pkey(table, columns, seeds, true)?).await?)?;
    let (rows, _) = big_integers(table, rows)?;
    let positions = batches(&rows, asked.len())?;
    let unique = table.column(key).is_some_and(|c| c.unique);
    let mut repeated: Vec<u64> = match rows.column_by_name(MATCHES_COLUMN) {
        None if unique => {
            let mut held = BTreeSet::new();
            positions
                .iter()
                .filter(|&&at| !held.insert(at))
                .map(|&at| at as u64)
                .collect()
        }
        _ => {
            let matches = named(&rows, MATCHES_COLUMN)?
                .as_primitive_opt::<Int64Type>()
                .ok_or_else(|| {
                    crate::run::schema_mismatch("expected", Some(MATCHES_COLUMN), "not int64")
                })?;
            positions
                .iter()
                .enumerate()
                .filter(|&(row, _)| matches.value(row) > 1)
                .map(|(_, &at)| at as u64)
                .collect()
        }
    };
    repeated.sort_unstable();
    repeated.dedup();
    Ok(Looked {
        positions,
        repeated,
        rows,
    })
}

/// `names` of `batch`, in order, with nothing else.
fn projected(batch: &RecordBatch, names: &[String]) -> Result<RecordBatch, CoreError> {
    let columns = names
        .iter()
        .map(|name| named(batch, name).map(Arc::clone))
        .collect::<Result<Vec<_>, _>>()?;
    let fields = names
        .iter()
        .zip(&columns)
        .map(|(name, column)| arrow_schema::Field::new(name, column.data_type().clone(), true))
        .collect::<Vec<_>>();
    RecordBatch::try_new_with_options(
        Arc::new(arrow_schema::Schema::new(fields)),
        columns,
        &arrow_array::RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )
    .map_err(|_| internal("the rows do not make one batch"))
}

/// For each row of a target column, whether it holds a label: a value,
/// and for a float a finite one, since the rows in memory read a NaN as no
/// value and no request carries an infinity. A column of Arrow's null type
/// holds no value, though it marks no row as missing one.
fn labels(target: &ArrayRef) -> Vec<bool> {
    let finite = target
        .data_type()
        .is_floating()
        .then(|| arrow_cast::cast(target, &DataType::Float64).ok())
        .flatten();
    let finite = finite
        .as_ref()
        .map(|floats| floats.as_primitive::<arrow_array::types::Float64Type>());
    let missing = target.logical_nulls();
    (0..target.len())
        .map(|row| {
            missing.as_ref().is_none_or(|missing| missing.is_valid(row))
                && finite.is_none_or(|floats| floats.value(row).is_finite())
        })
        .collect()
}

/// The filters a row holding a label meets: its target is held and, for a
/// float or a decimal, is within the finite doubles, which leaves a NaN out
/// in every dialect, where it orders past every number or with none.
/// Postgres holds a NaN in a decimal, which is handed over as no value. A
/// provider that declares no comparison is sent none, since a value filter
/// reaches a source only where it declares the kind, and the draw is
/// checked here. Nor is a source that types a fetch by its values
/// (`by_value`): its column of numbers can hold text, which it orders past
/// every number, so a bound would leave that label out.
fn labelled_filters(
    asker: &Asker,
    table: &Table,
    target: &str,
    by_value: bool,
) -> Result<Vec<Filter>, CoreError> {
    let mut filters = vec![Filter::NotNull {
        column: target.to_owned(),
    }];
    let holds_nan = table.column(target).is_some_and(|column| {
        let received = column.received.to_arrow();
        received.is_floating() || received.is_decimal()
    });
    let compared = asker
        .capabilities()?
        .filters
        .contains(&sdm_contract::data::FilterKind::Compare);
    if holds_nan && compared && !by_value {
        for (op, value) in [
            (sdm_contract::data::CompareOp::Ge, f64::MIN),
            (sdm_contract::data::CompareOp::Le, f64::MAX),
        ] {
            filters.push(Filter::Compare {
                column: target.to_owned(),
                op,
                value: Scalar::Float64(value),
            });
        }
    }
    Ok(filters)
}

/// Each row of `batch` as the row format orders it by `key`, then by each
/// other of `names`' columns the format orders: a number by its value
/// whatever type holds it, numbers handed over as their exact text
/// included, a missing value first. Rows sharing a key, or
/// lacking one, are so in one order however the source returned them.
fn ordered(
    batch: &RecordBatch,
    table: &Table,
    key: &str,
    names: &[String],
) -> Result<arrow_row::Rows, CoreError> {
    let unordered = |_| refused("the rows of the context do not order by their key");
    let held = |name: &str| -> Result<ArrayRef, CoreError> {
        let column = named(batch, name)?;
        Ok(if crate::subgraph::exact_text(table, name) {
            numbers_in_order(column)
        } else {
            Arc::clone(column)
        })
    };
    let mut columns = vec![held(key)?];
    for name in names.iter().filter(|name| name.as_str() != key) {
        let column = &held(name)?;
        let field = arrow_row::SortField::new(column.data_type().clone());
        if arrow_row::RowConverter::supports_fields(&[field]) {
            columns.push(Arc::clone(column));
        }
    }
    let fields = columns
        .iter()
        .map(|column| arrow_row::SortField::new(column.data_type().clone()))
        .collect();
    arrow_row::RowConverter::new(fields)
        .and_then(|converter| converter.convert_columns(&columns))
        .map_err(unordered)
}

/// The rows of a draw the context keeps: those holding a label that no
/// scored key names, in `order`, cut to `wanted` by the seeded draw the
/// in-memory route uses, so no key is likelier to be cut than another.
fn kept_rows<O: Ord>(
    keys: &[Option<Key>],
    order: &[O],
    labelled: &[bool],
    scored: &BTreeSet<Key>,
    wanted: usize,
) -> Result<Vec<usize>, CoreError> {
    let mut rows: Vec<usize> = (0..keys.len())
        .filter(|&row| labelled[row] && keys[row].as_ref().is_none_or(|key| !scored.contains(key)))
        .collect();
    rows.sort_by(|&a, &b| order[a].cmp(&order[b]));
    if rows.len() <= wanted {
        return Ok(rows);
    }
    let mut offsets = sdm_engine::tabular::sample_offsets(rows.len(), wanted)
        .map_err(|_| internal("the context cut exceeds its rows"))?;
    offsets.sort_unstable();
    Ok(offsets.into_iter().map(|at| rows[at]).collect())
}

/// The keys of a draw that a supplied id names, by what each is worth.
/// The lookup compares as the source does, which is not by value where a
/// column holds more than one type, so a row it did not find can be drawn.
/// A source that types a fetch by its values (`by_value`) holds a number in
/// one row and text in another of one column, and hands a number over as
/// either, so there an id and a key are each worth the text that writes
/// them in full.
fn named_by(
    keys: &[Option<Key>],
    ids: &BTreeSet<Worth>,
    written: bool,
    by_value: bool,
) -> Vec<Key> {
    let held = |worth: Worth| match worth {
        Worth::Number(number) if by_value => Worth::Text(in_full(&number)),
        worth => worth,
    };
    let ids: BTreeSet<Worth> = ids.iter().cloned().map(held).collect();
    keys.iter()
        .flatten()
        .filter(|&key| {
            Worth::of(key.clone(), written).is_some_and(|worth| ids.contains(&held(worth)))
        })
        .cloned()
        .collect()
}

fn attached(asker: &Asker, batch: RecordBatch) -> Result<AttachmentId, CoreError> {
    asker.attach(Attachment::Arrow(ArrowData::new(
        batch.schema(),
        vec![batch],
    )))
}

/// `n` rows of `table` meeting `filters`, by the seeded draw, each column
/// in the type it was described in. The seed is the default one, or the
/// largest the provider takes where that is smaller. A provider sizing its
/// sample by the `known` row count is asked again while the draw comes
/// back short.
async fn draw(
    asker: &Asker,
    table: &Table,
    key: &str,
    columns: &[String],
    filters: &[Filter],
    n: u64,
    known: u64,
) -> Result<RecordBatch, CoreError> {
    let capabilities = asker.capabilities()?;
    let seed = Seed::from(DEFAULT_SEED.min(u128::from(capabilities.max_seed)));
    let mut rows = capabilities.sample_rows.then_some(known.max(1));
    let mut redraws = 0;
    let drawn = loop {
        let answer = one_batch(
            &ask(
                asker,
                DataRequest::SampleEntities {
                    table: table.source.clone(),
                    key: vec![key.to_owned()],
                    n,
                    seed: seed_scalar(&seed)?,
                    columns: columns.to_vec(),
                    filters: filters.to_vec(),
                    key_dtype: asker
                        .samples_by_key_dtype()
                        .then(|| table.column(key).map(|c| c.dtype))
                        .flatten(),
                    rows,
                },
            )
            .await?,
        )?;
        let short = (answer.num_rows() as u64) < n.min(known);
        match rows {
            Some(sizing) if short && redraws < REDRAWS => {
                rows = Some((sizing / 4).max(1));
                redraws += 1;
            }
            _ => break answer,
        }
    };
    Ok(big_integers(table, drawn)?.0)
}

fn unmade(name: &str) -> CoreError {
    refused(&format!(
        "column {name} is held in two types that do not make one"
    ))
}

/// A double as C's `%e` writes it, which is how a driver that types a fetch
/// by its values writes a real into a column it reads as text.
fn exponent_form(real: f64) -> String {
    let written = format!("{real:.6e}");
    match written.split_once('e') {
        Some((digits, power)) => {
            let (sign, power) = power
                .strip_prefix('-')
                .map_or(('+', power), |rest| ('-', rest));
            format!("{digits}e{sign}{power:0>2}")
        }
        None => written.to_lowercase(),
    }
}

/// Whether a text key is a number as [`exponent_form`] writes one. A driver
/// that types a fetch by its values writes a real beside text that way only
/// in the rows it types the fetch by, and a whole number that way by what it
/// read before it, so one row can be two keys in two fetches. `nan` is
/// text, SQLite storing no real that is not a number. A column declared
/// text holds no number, so its keys are not asked.
fn written_as_a_real<'a>(mut keys: impl Iterator<Item = &'a str>) -> bool {
    keys.any(|text| {
        text.parse::<f64>()
            .is_ok_and(|real| !real.is_nan() && exponent_form(real) == text)
    })
}

/// The one type that holds what two types of a column hold, as a source
/// that types a fetch by its values reads the two together: text beside a
/// number is text, a float beside a number a double, two integers 64 bits,
/// and a decimal beside an integer or another decimal one of 38 digits at
/// the larger scale. `None` for any other two.
fn joined(one: &DataType, other: &DataType) -> Option<DataType> {
    let text = |kind: &DataType| *kind == DataType::Utf8;
    let scale = |kind: &DataType| match kind {
        DataType::Decimal32(_, scale)
        | DataType::Decimal64(_, scale)
        | DataType::Decimal128(_, scale)
        | DataType::Decimal256(_, scale) => *scale,
        _ => 0,
    };
    if ![one, other]
        .iter()
        .all(|kind| text(kind) || kind.is_numeric())
    {
        return None;
    }
    Some(if text(one) || text(other) {
        DataType::Utf8
    } else if one.is_floating() || other.is_floating() {
        DataType::Float64
    } else if one.is_integer() && other.is_integer() {
        DataType::Int64
    } else {
        DataType::Decimal128(38, scale(one).max(scale(other)))
    })
}

/// The type one fetch of the rows of `fetched` holds a column in, `None`
/// where they came in two types that make no one ([`joined`]). A fetch
/// that holds no value of the column, as one of Arrow's null type holds
/// none, takes the other's type. A driver that types a fetch by its
/// values, as SQLite's does, holds a column of no value as integers: one
/// no fetch holds a value of is what `described` says where that is text,
/// a time or a float, each of which such a driver holds as text or a
/// double. Numbers such a driver read (`by_value`) from a column `described`
/// as text are text, as they are in a fetch that holds a row of its text.
fn one_type(described: Dtype, by_value: bool, fetched: &[&ArrayRef]) -> Option<DataType> {
    let mut held = fetched
        .iter()
        .filter(|column| column.logical_null_count() < column.len())
        .map(|column| column.data_type());
    let came = match (held.next(), held.next()) {
        (Some(one), Some(other)) if one != other => joined(one, other)?,
        (Some(one), _) => one.clone(),
        (None, _) => {
            return Some(match (fetched[0].data_type(), described) {
                (DataType::Int64, Dtype::String | Dtype::Date | Dtype::Time) => DataType::Utf8,
                (DataType::Int64, Dtype::Float | Dtype::Float32 | Dtype::Float64) => {
                    DataType::Float64
                }
                (came, _) => came.clone(),
            });
        }
    };
    let text = by_value && matches!(described, Dtype::String) && came.is_numeric();
    Some(if text { DataType::Utf8 } else { came })
}

/// `batch` with column `name` in the type `wanted`: no value of it where
/// the column holds none, a real written into text as [`exponent_form`]
/// writes it, and its values cast otherwise, refused by name where one
/// does not fit.
fn retyped(batch: RecordBatch, name: &str, wanted: &DataType) -> Result<RecordBatch, CoreError> {
    let schema = batch.schema();
    let Ok(at) = schema.index_of(name) else {
        return Ok(batch);
    };
    let column = batch.column(at);
    if column.data_type() == wanted {
        return Ok(batch);
    }
    let cast = if column.logical_null_count() == column.len() {
        arrow_array::new_null_array(wanted, column.len())
    } else if *wanted == DataType::Utf8 && column.data_type().is_floating() {
        let reals = arrow_cast::cast(column, &DataType::Float64).map_err(|_| unmade(name))?;
        let written: arrow_array::StringArray = reals
            .as_primitive::<Float64Type>()
            .iter()
            .map(|real| real.map(exponent_form))
            .collect();
        Arc::new(written)
    } else {
        let exact = arrow_cast::CastOptions {
            safe: false,
            ..Default::default()
        };
        arrow_cast::cast_with_options(column, wanted, &exact).map_err(|_| unmade(name))?
    };
    let mut fields = schema.fields().to_vec();
    fields[at] = Arc::new(fields[at].as_ref().clone().with_data_type(wanted.clone()));
    let mut columns = batch.columns().to_vec();
    columns[at] = cast;
    let schema = arrow_schema::Schema::new_with_metadata(fields, schema.metadata().clone());
    RecordBatch::try_new(Arc::new(schema), columns)
        .map_err(|_| internal("a fetch's column does not read back into its rows"))
}

/// The rows drawn and those looked up with each column of `table` in one
/// type ([`one_type`]), so a key is the same key in both and the two make
/// one table. A key that type is Arrow's null type for, no fetch holding a
/// value of it, is of the type it was described in, which a key is read by.
fn alike(
    table: &Table,
    by_value: bool,
    mut drawn: RecordBatch,
    mut looked: Option<RecordBatch>,
) -> Result<(RecordBatch, Option<RecordBatch>), CoreError> {
    for described in &table.columns {
        let name = &described.name;
        let fetched: Vec<&ArrayRef> = std::iter::once(&drawn)
            .chain(&looked)
            .filter_map(|fetch| fetch.column_by_name(name))
            .collect();
        if fetched.is_empty() {
            continue;
        }
        let wanted = match one_type(described.dtype, by_value, &fetched) {
            Some(DataType::Null) if table.primary_key.as_ref() == Some(name) => {
                described.received.to_arrow()
            }
            wanted => wanted.ok_or_else(|| unmade(name))?,
        };
        drawn = retyped(drawn, name, &wanted)?;
        looked = looked
            .map(|rows| retyped(rows, name, &wanted))
            .transpose()?;
    }
    Ok((drawn, looked))
}

async fn gather(
    asker: &Asker,
    held: sdm_contract::ops::HeldSchema,
    call: TabularSourceCall,
    scored: Option<ArrowData>,
    facts: HostFacts,
    zones: Arc<dyn sdm_engine::time::Zones>,
) -> Result<TabularSourceRows, CoreError> {
    let (table, key, target) = asked_table(asker, held, &call.query, &facts, &*zones).await?;
    let requested = call
        .num_context_samples
        .map(usize::try_from)
        .transpose()
        .map_err(|_| refused("context sample count is invalid"))?;
    let key_type = table
        .column(&key)
        .ok_or_else(|| internal("the entity column is absent"))?
        .received
        .to_arrow();
    let columns: Vec<String> = table.columns.iter().map(|c| c.name.clone()).collect();
    let (supplied, ids) = match &scored {
        Some(data) if call.supplied => supplied_keys(data, &table, &key, &key_type)?,
        _ => (None, BTreeSet::new()),
    };
    let asked = match (&supplied, &scored) {
        (Some((keys, _)), _) => Some(Arc::clone(keys)),
        (None, Some(data)) if !call.supplied => Some(asked_keys(data, &table, &key, &key_type)?),
        _ => None,
    }
    .filter(|keys| !keys.is_empty());
    let looked = match &asked {
        Some(asked) => {
            let read = if call.supplied {
                table.ordered(&BTreeSet::from([key.clone(), target.clone()]))
            } else {
                columns.clone()
            };
            Some(looked_up(asker, &table, &key, read, asked).await?)
        }
        None => None,
    };
    let mut labelled = 0u64;
    let mut looked_rows = None;
    if let (Some(asked), Some(looked)) = (&asked, looked) {
        if !call.supplied {
            let found: BTreeSet<usize> = looked.positions.iter().copied().collect();
            let missing: Vec<u64> = (0..asked.len())
                .filter(|&at| asked.is_null(at) || !found.contains(&at))
                .map(|at| at as u64)
                .collect();
            if !missing.is_empty() {
                return Ok(TabularSourceRows::Missing { positions: missing });
            }
        }
        if !looked.repeated.is_empty() {
            let positions = match &supplied {
                Some((_, at)) => looked
                    .repeated
                    .iter()
                    .map(|&row| at[row as usize] as u64)
                    .collect(),
                None => looked.repeated,
            };
            return Ok(TabularSourceRows::Repeated { positions });
        }
        let found = match looked.rows.num_rows() {
            0 => Vec::new(),
            _ => crate::subgraph::key_values(&table, &key, named(&looked.rows, &key)?)?,
        };
        let known = labels(named(&looked.rows, &target)?);
        let mut seen = BTreeSet::new();
        for (row, found) in found.into_iter().enumerate() {
            let Some(found) = found else { continue };
            if seen.insert(found) && known[row] {
                labelled += 1;
            }
        }
        let mut order: Vec<usize> = (0..looked.positions.len()).collect();
        order.sort_by_key(|&row| looked.positions[row]);
        looked_rows = Some(take_batch(&looked.rows, &order)?);
    }
    let by_value = asker.data().is_some_and(|data| !data.holds_column_types());
    let filters = labelled_filters(asker, &table, &target, by_value)?;
    let known = row_count(
        &ask(
            asker,
            DataRequest::CountRows {
                table: table.source.clone(),
                filters: filters.clone(),
            },
        )
        .await?,
    )?;
    let decided = |population: usize| {
        sdm_engine::tabular::context_decision(
            population,
            requested,
            sdm_request::predict::CONTEXT_ROWS_DEFAULT,
        )
        .map_err(|_| refused("context sample count is invalid"))
    };
    let mut population = usize::try_from(known.saturating_sub(labelled))
        .map_err(|_| refused("the table holds more rows than this platform counts"))?;
    let mut decision = decided(population)?;
    let n = (decision.wanted.min(population) as u64)
        .saturating_add(labelled)
        .max(1);
    let mut drawn = draw(asker, &table, &key, &columns, &filters, n, known).await?;
    let mut held = labels(named(&drawn, &target)?);
    let unfiltered = held.contains(&false);
    if unfiltered {
        // The draw holds rows without a label: the source applied no
        // comparison, or returned more rows than one holds for, as it may.
        // Every row holding a target is read, which every source filters
        // by, and those holding a label are counted here.
        let held_target = &filters[..1];
        let every = if filters.len() == 1 {
            known
        } else {
            row_count(
                &ask(
                    asker,
                    DataRequest::CountRows {
                        table: table.source.clone(),
                        filters: held_target.to_vec(),
                    },
                )
                .await?,
            )?
        };
        if filters.len() > 1 || n < every {
            drawn = draw(asker, &table, &key, &columns, held_target, every, every).await?;
            held = labels(named(&drawn, &target)?);
        }
    }
    let (drawn, looked_rows) = alike(&table, by_value, drawn, looked_rows)?;
    let mut scored_keys: BTreeSet<Key> = match &looked_rows {
        Some(rows) => crate::subgraph::key_values(&table, &key, named(rows, &key)?)?
            .into_iter()
            .flatten()
            .collect(),
        None => BTreeSet::new(),
    };
    let keys = crate::subgraph::key_values(&table, &key, named(&drawn, &key)?)?;
    scored_keys.extend(named_by(
        &keys,
        &ids,
        crate::subgraph::exact_text(&table, &key),
        by_value,
    ));
    let declared_text = table
        .column(&key)
        .and_then(|column| column.catalog.as_ref())
        .is_some_and(|declared| declared.dtype == Some(Dtype::String));
    let texts = scored_keys
        .iter()
        .chain(keys.iter().flatten())
        .filter_map(|key| match key {
            Key::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .chain(ids.iter().filter_map(|id| match id {
            Worth::Text(text) => Some(text.as_str()),
            _ => None,
        }));
    if by_value
        && !declared_text
        && !(scored_keys.is_empty() && ids.is_empty())
        && written_as_a_real(texts)
    {
        return Err(refused(&format!(
            "key {key} holds reals beside text, and its source writes a number there in \
             more than one way, so a row scored cannot be told from the rows drawn. Key \
             the table on a column of one type"
        )));
    }
    if unfiltered {
        population = kept_rows(&keys, &keys, &held, &scored_keys, usize::MAX)?.len();
        decision = decided(population)?;
    }
    let wanted = decision.wanted.min(population);
    let order = ordered(&drawn, &table, &key, &columns)?;
    let order: Vec<_> = order.iter().collect();
    let context = take_batch(
        &drawn,
        &kept_rows(&keys, &order, &held, &scored_keys, wanted)?,
    )?;
    Ok(TabularSourceRows::Rows {
        context: attached(asker, projected(&context, &columns)?)?,
        scored: looked_rows
            .filter(|_| !call.supplied)
            .map(|rows| attached(asker, projected(&rows, &columns)?))
            .transpose()?,
        population: population as u64,
        wanted: wanted as u64,
        reduced: decision.reduced,
        default_reduction: decision.advise_default_reduction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(values: std::ops::Range<i64>) -> Vec<Option<Key>> {
        let array: ArrayRef = Arc::new(arrow_array::Int64Array::from_iter_values(values));
        keys::read(&array).unwrap()
    }

    #[test]
    fn the_cut_back_to_the_context_size_is_no_prefix_of_the_keys() {
        let drawn = keys(0..10);
        let kept = kept_rows(&drawn, &drawn, &[true; 10], &BTreeSet::new(), 3).unwrap();
        assert_eq!(kept, vec![1, 5, 8]);
        assert_ne!(kept, vec![0, 1, 2]);
        assert_eq!(
            kept,
            kept_rows(&drawn, &drawn, &[true; 10], &BTreeSet::new(), 3).unwrap()
        );
    }

    #[test]
    fn scored_keys_and_rows_without_a_label_are_dropped_before_the_cut_in_key_order() {
        let mut drawn = keys(0..6);
        drawn.reverse();
        drawn.push(None);
        let scored: BTreeSet<Key> = keys(4..6).into_iter().flatten().collect();
        let mut labelled = vec![true; 7];
        labelled[3] = false;
        let kept = kept_rows(&drawn, &drawn, &labelled, &scored, 10).unwrap();
        assert_eq!(kept, vec![6, 5, 4, 2]);
    }

    #[test]
    fn two_types_of_a_column_make_the_one_that_holds_both() {
        use DataType::{Binary, Decimal128, Float64, Int8, Int16, Int64, Utf8};
        for (one, other, both) in [
            (Int64, Utf8, Some(Utf8)),
            (Float64, Utf8, Some(Utf8)),
            (Int64, Float64, Some(Float64)),
            (Int8, Int16, Some(Int64)),
            (Int64, Decimal128(38, 0), Some(Decimal128(38, 0))),
            (Decimal128(4, 1), Decimal128(3, 2), Some(Decimal128(38, 2))),
            (Decimal128(4, 1), Float64, Some(Float64)),
            (Int64, Binary, None),
        ] {
            assert_eq!(joined(&one, &other), both);
            assert_eq!(joined(&other, &one), both);
        }
    }

    #[test]
    fn a_fetch_retyped_holds_each_value_as_one_fetch_would() {
        use arrow_array::{Decimal128Array, Float64Array, Int64Array, NullArray};
        let batch = |column: ArrayRef| RecordBatch::try_from_iter([("x", column)]).unwrap();
        let reals = Float64Array::from(vec![1.5, -0.0, 1e-5, 2.5e300, f64::INFINITY]);
        let written = retyped(batch(Arc::new(reals)), "x", &DataType::Utf8).unwrap();
        let written: Vec<&str> = written
            .column(0)
            .as_string::<i32>()
            .iter()
            .flatten()
            .collect();
        assert_eq!(
            written,
            [
                "1.500000e+00",
                "-0.000000e+00",
                "1.000000e-05",
                "2.500000e+300",
                "inf"
            ]
        );
        let narrow = Decimal128Array::from(vec![255]).with_precision_and_scale(3, 2);
        let wide = DataType::Decimal128(38, 2);
        let widened = retyped(batch(Arc::new(narrow.unwrap())), "x", &wide).unwrap();
        assert_eq!(
            widened.column(0).as_primitive::<Decimal128Type>().value(0),
            255
        );
        let nothing: ArrayRef = Arc::new(NullArray::new(2));
        let whole: ArrayRef = Arc::new(Int64Array::from(vec![7]));
        assert_eq!(
            one_type(Dtype::Int64, false, &[&nothing, &whole]),
            Some(DataType::Int64)
        );
        for (by_value, held) in [(true, DataType::Utf8), (false, DataType::Int64)] {
            assert_eq!(one_type(Dtype::String, by_value, &[&whole]), Some(held));
        }
    }

    #[test]
    fn an_id_is_worth_its_number_whatever_type_holds_it() {
        use arrow_array::{
            Decimal128Array, Decimal256Array, Float32Array, Float64Array, StringArray, UInt64Array,
        };
        use arrow_buffer::i256;
        let worth = |id: ArrayRef| Worth::supplied(&id);
        let double = |value: f64| worth(Arc::new(Float64Array::from(vec![value])));
        let decimal = |value: i128, scale: i8| {
            let held = Decimal128Array::from(vec![value]).with_precision_and_scale(38, scale);
            worth(Arc::new(held.unwrap()))
        };
        let wide = |value: i256| {
            let held = Decimal256Array::from(vec![value]).with_precision_and_scale(76, 0);
            worth(Arc::new(held.unwrap()))
        };
        let single = worth(Arc::new(Float32Array::from(vec![0.1f32])));
        let past = worth(Arc::new(UInt64Array::from(vec![(1u64 << 63) + 1])));
        let ten_to_forty = i256::from_i128(10i128.pow(20)) * i256::from_i128(10i128.pow(20));
        assert!(double(2.5) == decimal(250, 2));
        assert!(double(1.0) == decimal(100, 2));
        assert!(double(0.1) != decimal(1, 1));
        assert!(double(0.1) != single);
        assert!(double(f64::from(0.1f32)) == single);
        assert!(double(1.000_000_000_1) != double(1.0));
        assert!(past == wide(i256::from_i128((1i128 << 63) + 1)));
        assert!(double(1e40) != wide(ten_to_forty));
        assert!(
            double(2f64.powi(130)) == wide(i256::from_i128(1 << 65) * i256::from_i128(1 << 65))
        );
        assert!(double(1.0) != worth(Arc::new(StringArray::from(vec!["1"]))));
        assert!(double(f64::NAN).is_none());
    }

    #[test]
    fn numbers_handed_over_as_text_order_and_are_written_as_numbers() {
        let texts = [
            "-1", "-10", "1", "10", "3.5", "0.0", "-0.5", "1e2", "0.035", "NaN", "3.50", "-10.5",
        ];
        let held: ArrayRef = Arc::new(arrow_array::StringArray::from(texts.to_vec()));
        let bytes = numbers_in_order(&held);
        let bytes = bytes.as_binary::<i32>();
        let mut rows: Vec<usize> = (0..texts.len()).collect();
        rows.sort_by_key(|&row| (bytes.value(row), row));
        let ordered: Vec<&str> = rows.into_iter().map(|row| texts[row]).collect();
        assert_eq!(
            ordered,
            [
                "-10.5", "-10", "-1", "-0.5", "0.0", "0.035", "1", "3.5", "3.50", "10", "1e2",
                "NaN"
            ]
        );
        let exact = sdm_contract::data::exact_number_text;
        for (text, full) in [
            ("1e2", "100"),
            ("-12.50", "-12.5"),
            ("35e-3", "0.035"),
            ("0.0", "0"),
            ("NaN", "NaN"),
        ] {
            assert_eq!(in_full(&exact(text)), full);
        }
        let tenth = Worth::supplied(&(Arc::new(arrow_array::Float64Array::from(vec![0.1])) as _));
        let Some(Worth::Number(tenth)) = tenth else {
            panic!("a float is a number")
        };
        assert_eq!(
            in_full(&tenth),
            "0.1000000000000000055511151231257827021181583404541015625"
        );
    }
}
