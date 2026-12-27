// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure materialized-frame session policy; no transport or native owners.
use crate::tabular::session as keys;
use sdm_contract::names::{ANCHOR_TIME, INSTANCE_ID, INSTANCE_TABLE, is_entity_reference};
use sdm_contract::{
    ColumnType, CoreError, Detail, Sentence, names,
    session::{SessionKeyPart as Key, SessionKeys},
};
use sdm_engine::{
    fold,
    keys::{Key as EngineKey, float_text},
};
use sdm_wire::json::Value;

pub fn invalid(reason: &str) -> CoreError {
    CoreError::new(Sentence::FrameSessionInput, reason).with_field("reason", Detail::text(reason))
}
pub fn subset(value: &Value, names: &[&str]) -> Value {
    Value::Object(
        names
            .iter()
            .filter_map(|name| value.get(name).map(|v| ((*name).into(), v.clone())))
            .collect(),
    )
}
fn table<'a>(payload: &'a Value, half: &str) -> Result<&'a Value, CoreError> {
    payload
        .get(half)
        .and_then(|v| v.get(INSTANCE_TABLE))
        .ok_or_else(|| invalid("session request has no instance table"))
}
fn columns(value: &Value) -> Result<Vec<String>, CoreError> {
    let Some(Value::Array(columns)) = value.get("columns") else {
        return Err(invalid("session table has no columns"));
    };
    columns
        .iter()
        .map(|c| {
            c.as_text()
                .map(str::to_owned)
                .ok_or_else(|| invalid("session column is not a name"))
        })
        .collect()
}
pub fn row_keys(payload: &Value, half: &str, windowed: bool) -> Result<SessionKeys, CoreError> {
    let table = table(payload, half)?;
    let columns = columns(table)?;
    let mut primary = columns
        .iter()
        .find(|c| is_entity_reference(c))
        .cloned()
        .into_iter()
        .collect::<Vec<_>>();
    if primary.is_empty() {
        match payload
            .get("schema")
            .and_then(|s| s.get(INSTANCE_TABLE))
            .and_then(|t| t.get("primary_key"))
        {
            Some(Value::Text(name)) => primary.push(name.clone()),
            Some(Value::Array(names)) => {
                primary.extend(names.iter().filter_map(Value::as_text).map(str::to_owned))
            }
            _ => {}
        }
    }
    if windowed {
        let anchor = payload
            .get("task")
            .and_then(|t| t.get("anchor_time_column"))
            .and_then(Value::as_text)
            .unwrap_or(ANCHOR_TIME);
        if columns.iter().any(|c| c == anchor) {
            primary.push(anchor.into());
        }
    }
    keys::encoded_keys(table, &primary)
}
fn normalize_time(key: &mut Key) {
    if let Key::Spelling { value } = key
        && let Some(ns) = keys::instant(value)
    {
        *value = format!("t{ns}");
    }
}

fn numeric_text(field: &sdm_contract::Field) -> bool {
    use sdm_contract::data::{EXACT_NUMBER_MARKED, EXACT_NUMBER_MARKER};
    field.column_type == ColumnType::Utf8
        && field.metadata.get(EXACT_NUMBER_MARKER).map(String::as_str) == Some(EXACT_NUMBER_MARKED)
}

fn public_part(part: fold::Part, field: &sdm_contract::Field) -> Key {
    use fold::Part;
    match part {
        Part::Text(value) if numeric_text(field) => {
            // Very wide exact numbers fold to canonical text.
            let mut part = Key::Spelling { value };
            scalar_key(&mut part, "decimal");
            part
        }
        Part::Text(value) => Key::Spelling { value },
        Part::Bool(value) => Key::Boolean { value },
        Part::Time(ns) => Key::Spelling {
            value: format!("t{ns}"),
        },
        Part::Int(n) => Key::Numeric {
            decimal: n.to_string(),
        },
        Part::Float(n) => Key::Numeric {
            decimal: float_text(n, false),
        },
        Part::Decimal(n, scale) => Key::Numeric {
            decimal: format!("{n}e{}", -i16::from(scale)),
        },
    }
}

fn holdout_part(part: &mut Key, field: &sdm_contract::Field) {
    let exact = numeric_text(field);
    match field.column_type {
        ColumnType::Date32 | ColumnType::Timestamp { .. } => return normalize_time(part),
        ColumnType::Utf8 | ColumnType::LargeUtf8 | ColumnType::DictionaryUtf8 { .. } if !exact => {
            return keys::text_key(part);
        }
        _ => {}
    }
    // Match the tuple codec. A whole float folds to its exact integer,
    // which can differ from its shortest round-trip decimal spelling.
    if let Key::Floating { decimal, .. } = part
        && let Ok(value) = decimal.parse::<f64>()
        && let EngineKey::Int(n) = EngineKey::float(value)
    {
        *part = Key::Numeric {
            decimal: n.to_string(),
        };
    } else if field.column_type == ColumnType::Float32 {
        keys::widen_single(part);
    } else if exact {
        scalar_key(part, "decimal");
    }
}

/// Work on the comparison keys only. The model still gets its single ID.
fn public_keys(
    payload: &Value,
    context: &mut SessionKeys,
    held: &mut SessionKeys,
) -> Result<(), CoreError> {
    if let Some(key) = payload.get("client_entity_key") {
        let key = crate::temporal_ids::key(key)?;
        let dtype = key.dtype;
        if let ColumnType::Struct { fields } = dtype {
            // Keep matching callers that already use the exact encoded ID.
            let raw = held
                .rows
                .iter()
                .filter_map(|row| match row.as_slice() {
                    [Key::Spelling { value }] => Some(value.as_str()),
                    _ => None,
                })
                .collect::<std::collections::BTreeSet<_>>();
            for row in &mut context.rows {
                if let [Key::Spelling { value }] = row.as_slice()
                    && !raw.contains(value.as_str())
                {
                    let parts = fold::parts(value)?;
                    if parts.len() != fields.len() {
                        return Err(invalid("session key has the wrong number of parts"));
                    }
                    *row = parts
                        .into_iter()
                        .zip(&fields)
                        .map(|(part, field)| public_part(part, field))
                        .collect();
                }
            }
            for row in &mut held.rows {
                for (field, part) in fields.iter().zip(row) {
                    holdout_part(part, field);
                }
            }
        } else if key.exact_number || matches!(dtype, ColumnType::Decimal128 { .. }) {
            for part in held.rows.iter_mut().chain(&mut context.rows).flatten() {
                scalar_key(part, "decimal");
            }
        } else {
            // A folded date or time is already stored as t followed by UTC nanoseconds.
            for part in held.rows.iter_mut().flatten() {
                normalize_time(part);
            }
        }
    } else if let Some(dtype) = scalar_type(payload) {
        if matches!(dtype, "timestamp[us]" | "decimal") {
            // The model receives exact times and decimals as strings.
            // Normalize those identifiers on both sides of the comparison.
            for part in context.rows.iter_mut().flatten() {
                scalar_key(part, dtype);
            }
        }
        for part in held.rows.iter_mut().flatten() {
            scalar_key(part, dtype);
        }
    }
    Ok(())
}

/// A group can carry its ID as exact text and its feature as a typed value.
/// Never infer the ID type from a cell's contents.
fn scalar_type(payload: &Value) -> Option<&str> {
    let (names, _) = crate::predict::instance_table(payload, "context")?;
    let reference = names.iter().find(|name| is_entity_reference(name))?;
    let (table, column) = crate::predict::key_column(payload, reference)?;
    let columns = payload
        .get("schema")?
        .get("related_tables")?
        .get(table)?
        .get("columns")?;
    let dtype = |name: &str| columns.get(name)?.get("dtype")?.as_text();
    match (dtype(column)?, dtype(&names::group_attribute(column))) {
        ("string", Some("timestamp[us]")) => Some("timestamp[us]"),
        ("string", Some("float64")) => Some("decimal"),
        (key, _) => Some(key),
    }
}

/// Scalar scoring casts to the target column. Tuples instead require
/// losslessly typed components, so this conversion only applies to scalars.
fn scalar_key(part: &mut Key, dtype: &str) {
    match dtype {
        "timestamp[us]" => return normalize_time(part),
        "bool" => {
            if let Key::Numeric { decimal } = part
                && matches!(decimal.as_str(), "0" | "1")
            {
                *part = Key::Boolean {
                    value: decimal == "1",
                };
            }
            return;
        }
        "string" => {
            let value = match part {
                Key::Boolean { value } => value.to_string(),
                Key::Numeric { decimal } => std::mem::take(decimal),
                _ => return keys::text_key(part),
            };
            *part = Key::Spelling { value };
            return;
        }
        "decimal" => keys::text_key(part),
        "int32" | "int64" | "float32" | "float64" => {}
        _ => return,
    }
    if let Key::Boolean { value } = part {
        *part = Key::Numeric {
            decimal: u8::from(*value).to_string(),
        };
        return;
    }
    // Match scalar scoring at the target width, rounding once. Exact
    // IDs and decimal values must never pass through a binary float.
    let value = match part {
        Key::Floating { decimal, .. } if dtype == "float32" => {
            decimal.parse::<f64>().map(|f| f64::from(f as f32))
        }
        Key::Spelling { value } | Key::Numeric { decimal: value } => match dtype {
            "float32" => value.parse::<f32>().map(f64::from),
            "float64" => value.parse::<f64>(),
            _ => {
                let numeric = if dtype == "decimal" {
                    sdm_contract::data::written_number(value).is_some()
                } else {
                    value.parse::<i128>().is_ok()
                };
                if numeric {
                    *part = Key::Numeric {
                        decimal: std::mem::take(value),
                    };
                }
                return;
            }
        },
        _ => return,
    };
    if let Ok(value) = value
        && value.is_finite()
    {
        *part = Key::Numeric {
            decimal: float_text(value, false),
        };
    }
}

/// Remove held-out instance rows and only their associated related rows.
/// The caller's original materialized request is never modified.
pub fn holdout(
    payload: &Value,
    mut holdout: SessionKeys,
    batch_holdout: Option<SessionKeys>,
) -> Result<(Value, usize, usize), CoreError> {
    let mut named = row_keys(payload, "context", false)?;
    let count = holdout.rows.len();
    if let Some(batch) = batch_holdout {
        if batch.rows.len() != count {
            return Err(invalid("holdout observations have different lengths"));
        }
        holdout.rows.extend(batch.rows);
    }
    if count != 0 {
        public_keys(payload, &mut named, &mut holdout)?;
    }
    // A session can score these IDs separately or together. Never choose
    // one interpretation, or drop an unrelated row, if those disagree.
    let (single, batch) = holdout.rows.split_at(count);
    for (left, right) in single.iter().zip(batch) {
        if keys::canonical_key(left)? != keys::canonical_key(right)? {
            return Err(invalid(
                "A holdout ID changes when scored in a batch. Supply IDs in the column's own type, using exact strings for text IDs.",
            ));
        }
    }
    let selection = keys::filter_holdout(&named.rows, single)?;
    let original = table(payload, "context")?;
    let names = columns(original)?;
    let mut context = payload
        .get("context")
        .cloned()
        .ok_or_else(|| invalid("context absent"))?;
    let kept = keys::select_encoded_rows(original.clone(), &selection.retained_rows)?;
    if let Some(at) = names.iter().position(|c| c == INSTANCE_ID) {
        let Some(Value::Array(rows)) = original.get("rows") else {
            return Err(invalid("context rows absent"));
        };
        let retained = selection
            .retained_rows
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        let removed = rows
            .iter()
            .enumerate()
            .filter(|(i, _)| !retained.contains(i))
            .filter_map(|(_, r)| match r {
                Value::Array(v) => v.get(at).map(Value::to_bytes),
                _ => None,
            })
            .collect::<std::collections::BTreeSet<_>>();
        if let Some(Value::Object(tables)) = context.get("related_tables") {
            let mut related = Vec::new();
            for (name, table) in tables {
                let names = columns(table)?;
                let Some(at) = names.iter().position(|c| c == INSTANCE_ID) else {
                    related.push((name.clone(), table.clone()));
                    continue;
                };
                let Some(Value::Array(rows)) = table.get("rows") else {
                    return Err(invalid("related rows absent"));
                };
                let keep = rows
                    .iter()
                    .enumerate()
                    .filter_map(|(i, r)| match r {
                        Value::Array(v)
                            if v.get(at).is_none_or(|v| !removed.contains(&v.to_bytes())) =>
                        {
                            Some(i)
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                related.push((
                    name.clone(),
                    keys::select_encoded_rows(table.clone(), &keep)?,
                ));
            }
            context.set("related_tables", Value::Object(related));
        }
    }
    context.set(INSTANCE_TABLE, kept);
    let mut payload = payload.clone();
    payload.set("context", context);
    Ok((payload, selection.removed_rows, selection.named_keys))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdm_contract::session::SessionKeyPart;

    fn payload() -> Value {
        sdm_wire::json::read(br#"{
          "task":{"anchor_time_column":"when"},
          "context":{"instance_table":{"format":"arrays",
            "columns":["instance_id","__kumo_entity_ref_user","when"],
            "rows":[[1,"9007199254740993","2024-01-01"],[2,"4","2024-01-02"]]},
            "related_tables":{"events":{"format":"arrays","columns":["instance_id","value"],"rows":[[1,7],[2,8]]}}},
          "predict":{"instance_table":{"format":"arrays",
            "columns":["instance_id","__kumo_entity_ref_user","when"],
            "rows":[[3,"9007199254740993","2024-01-02"]]}}
        }"#).unwrap()
    }
    #[test]
    fn exact_numeric_holdout_removes_only_its_related_instances() {
        let original = payload();
        let hold = SessionKeys {
            rows: vec![vec![SessionKeyPart::Numeric {
                decimal: "9007199254740993".into(),
            }]],
        };
        let (filtered, removed, named) = holdout(&original, hold, None).unwrap();
        assert_eq!((removed, named), (1, 1));
        assert_eq!(row_keys(&original, "context", false).unwrap().rows.len(), 2);
        assert_eq!(row_keys(&filtered, "context", false).unwrap().rows.len(), 1);
        let related = filtered
            .get("context")
            .unwrap()
            .get("related_tables")
            .unwrap()
            .get("events")
            .unwrap()
            .get("rows")
            .unwrap();
        assert_eq!(related.to_bytes(), b"[[2,8]]");
    }
    #[test]
    fn temporal_overlap_includes_the_actual_anchor_column() {
        let data = payload();
        assert_eq!(
            keys::overlap_count(
                &row_keys(&data, "context", false).unwrap().rows,
                &row_keys(&data, "predict", false).unwrap().rows
            )
            .unwrap(),
            1
        );
        assert_eq!(
            keys::overlap_count(
                &row_keys(&data, "context", true).unwrap().rows,
                &row_keys(&data, "predict", true).unwrap().rows
            )
            .unwrap(),
            0
        );
    }
}
