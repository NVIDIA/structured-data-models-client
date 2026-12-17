// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A table's time where it is no timestamp column of its own (step 8):
//!
//! - read through links up to a column of a parent table, written as the
//!   path of link columns and the column (`time_columns={'order_items':
//!   'order_id.ordered_at'}`), each step a link up, so each row has one
//!   time;
//! - a column of whole numbers written `YYYYMMDD` (`20240301`);
//! - the table's key, where its values are times (`dates` keyed by its
//!   `YYYYMMDD` date).
//!
//! The described schema keeps the time column as the caller wrote it (a
//! path resolved to its full spelling, [`resolve`]). The run's schema
//! ([`operational`]) gives each such table one hidden column holding the
//! time ([`names::derived_time`]), which the run computes from the rows,
//! so no source is asked to filter on a column it does not hold; a built-in
//! SQL source computes it itself, as one more column of the table's
//! relation (`sdm-core`'s `materialize::derived`).

use std::collections::BTreeSet;

use sdm_contract::names;
use sdm_contract::ops::{DescribedColumn, DescribedTable, Dtype, SourceDescription, Stype};
use sdm_contract::types::{ColumnType, Unit};

/// The most links a time is read through: the model's hop limit
/// (`sdm-plan`'s route search).
const MOST_STEPS: usize = 6;

/// One step up a path: the table's link column, the table it points at,
/// and the column there it refers to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    pub link: String,
    pub parent: String,
    pub parent_column: String,
}

/// A table whose time the run derives: its hidden column, the steps up to
/// the table whose column holds the time (none for a column of its own),
/// and that column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Derived {
    pub table: String,
    pub column: String,
    pub steps: Vec<Step>,
    pub read: String,
}

/// A path's spelling: its link columns, then the column, joined by dots.
fn spelled(steps: &[Step], column: &str) -> String {
    steps
        .iter()
        .map(|s| s.link.as_str())
        .chain(std::iter::once(column))
        .collect::<Vec<_>>()
        .join(".")
}

/// Every path up from `table` within [`MOST_STEPS`] links, through
/// single-column links to a parent's key, no table twice.
fn paths(description: &SourceDescription, table: &str) -> Vec<Vec<Step>> {
    let mut out = Vec::new();
    let mut stack: Vec<(String, Vec<Step>)> = vec![(table.to_owned(), Vec::new())];
    while let Some((at, steps)) = stack.pop() {
        if steps.len() == MOST_STEPS {
            continue;
        }
        for link in &description.links {
            let [child, parent] = link.as_slice() else {
                continue;
            };
            if child.table != at
                || parent.table == table
                || steps.iter().any(|s| s.parent == parent.table)
            {
                continue;
            }
            let keyed = description
                .tables
                .iter()
                .any(|t| t.name == parent.table && t.primary_key == [parent.column.clone()]);
            if !keyed {
                continue;
            }
            let mut next = steps.clone();
            next.push(Step {
                link: child.column.clone(),
                parent: parent.table.clone(),
                parent_column: parent.column.clone(),
            });
            out.push(next.clone());
            stack.push((parent.table.clone(), next));
        }
    }
    out
}

/// What `written`, a time column named for `table` that is no column of
/// its own, reads: `Ok(Some(full spelling))` where exactly one path up
/// reaches a column it names, `Ok(None)` where none does, `Err(the
/// candidates' spellings)` where several do. A spelling names a path by
/// its link columns and column (`date_id.date`), or by its column alone
/// (`date`) or the parent table's name and the column (`dates.date`);
/// a full spelling is taken over any other.
pub fn resolve(
    description: &SourceDescription,
    table: &str,
    written: &str,
) -> Result<Option<String>, Vec<String>> {
    let mut exact = Vec::new();
    let mut loose = Vec::new();
    for steps in paths(description, table) {
        let Some(last) = steps.last() else { continue };
        let Some(parent) = description.tables.iter().find(|t| t.name == last.parent) else {
            continue;
        };
        for column in &parent.columns {
            let full = spelled(&steps, &column.name);
            if full == written {
                exact.push(full);
            } else if column.name == written
                || format!("{}.{}", parent.name, column.name) == written
            {
                loose.push(full);
            }
        }
    }
    let mut found = if exact.is_empty() { loose } else { exact };
    found.sort();
    found.dedup();
    match found.len() {
        0 => Ok(None),
        1 => Ok(found.pop()),
        _ => Err(found),
    }
}

/// Whether a column of `dtype` holds whole numbers, which a time column
/// reads as `YYYYMMDD` dates.
pub fn whole_numbers(dtype: Dtype) -> bool {
    matches!(
        dtype,
        Dtype::Int | Dtype::Byte | Dtype::Int16 | Dtype::Int32 | Dtype::Int64
    )
}

/// The derivation of `table`'s time, where the run derives it: its time
/// column a path, a column of whole numbers, or its key.
pub fn derived(description: &SourceDescription, table: &DescribedTable) -> Option<Derived> {
    let time = table.time_column.as_ref()?;
    let derive = |steps: Vec<Step>, read: String| Derived {
        table: table.name.clone(),
        column: names::derived_time(time),
        steps,
        read,
    };
    match table.columns.iter().find(|c| c.name == *time) {
        Some(column) => (column.timestamp_format.is_some()
            || whole_numbers(column.dtype)
            || table.primary_key == [time.clone()])
        .then(|| derive(Vec::new(), time.clone())),
        None => {
            let steps = paths(description, &table.name).into_iter().find(|steps| {
                let Some(last) = steps.last() else {
                    return false;
                };
                time.strip_prefix(&spelled(steps, ""))
                    .is_some_and(|column| {
                        description.tables.iter().any(|t| {
                            t.name == last.parent && t.columns.iter().any(|c| c.name == column)
                        })
                    })
            })?;
            let read = time[spelled(&steps, "").len()..].to_owned();
            Some(derive(steps, read))
        }
    }
}

pub(crate) fn linked_columns<'a>(
    links: &'a [crate::fold::Link],
    inference: Option<&'a sdm_contract::ops::SchemaInference>,
) -> BTreeSet<(&'a str, &'a str)> {
    links
        .iter()
        .chain(crate::fold::composite_links(inference))
        .flatten()
        .chain(
            inference
                .into_iter()
                .flat_map(|state| &state.folded_key_parts),
        )
        .map(|column| (column.table.as_str(), column.column.as_str()))
        .collect()
}

/// A configured public column is read as a timestamp. Keys keep their
/// stored identity, including when a separate clock is derived from the key.
pub(crate) fn formatted_feature(
    name: &str,
    linked: bool,
    format: Option<&str>,
    key: &[String],
) -> bool {
    format.is_some() && !linked && !key.iter().any(|part| part == name)
}

/// The run's schema: each table whose time is derived ([`derived`]) given
/// its hidden time column, a timestamp, which its time column names; and
/// the derivations, which the run computes the columns by.
pub fn operational(description: &SourceDescription) -> (SourceDescription, Vec<Derived>) {
    let found: Vec<Derived> = description
        .tables
        .iter()
        .filter_map(|table| derived(description, table))
        .collect();
    let linked = linked_columns(&description.links, description.inference.as_ref());
    let mut out = description.clone();
    for table in &mut out.tables {
        for column in &mut table.columns {
            if formatted_feature(
                &column.name,
                linked.contains(&(table.name.as_str(), column.name.as_str())),
                column.timestamp_format.as_deref(),
                &table.primary_key,
            ) {
                column.stype = Stype::Timestamp;
            }
        }
    }
    for derived in &found {
        let source_table = derived
            .steps
            .last()
            .map_or(&derived.table, |step| &step.parent);
        let format = description
            .tables
            .iter()
            .find(|t| &t.name == source_table)
            .and_then(|t| t.columns.iter().find(|c| c.name == derived.read))
            .and_then(|c| c.timestamp_format.clone());
        let Some(table) = out.tables.iter_mut().find(|t| t.name == derived.table) else {
            continue;
        };
        table.columns.push(DescribedColumn {
            name: derived.column.clone(),
            received: ColumnType::Timestamp {
                unit: Unit::Ns,
                zone: None,
            },
            dtype: Dtype::Time,
            stype: Stype::Timestamp,
            timestamp_format: format,
            stype_before_key: None,
            nullable: true,
            unique: false,
            declared_type: None,
            catalog: None,
            exact_number: None,
        });
        table.time_column = Some(derived.column.clone());
    }
    (out, found)
}

#[cfg(test)]
mod tests {
    use sdm_contract::ops::{ColumnRef, DescribedTable, SourceDescription};

    use super::*;

    fn column(name: &str, dtype: Dtype) -> DescribedColumn {
        DescribedColumn {
            name: name.to_owned(),
            received: ColumnType::Int64,
            dtype,
            stype: Stype::Numerical,
            timestamp_format: None,
            stype_before_key: None,
            nullable: true,
            unique: false,
            declared_type: None,
            catalog: None,
            exact_number: None,
        }
    }

    fn table(name: &str, key: &str, columns: &[(&str, Dtype)]) -> DescribedTable {
        DescribedTable {
            calculated_columns: Vec::new(),
            name: name.to_owned(),
            source: sdm_contract::data::Relation::named(name.to_owned()),
            columns: columns.iter().map(|(n, d)| column(n, *d)).collect(),
            primary_key: if key.is_empty() {
                Vec::new()
            } else {
                vec![key.to_owned()]
            },
            time_column: None,
            later_time_columns: Vec::new(),
            end_time_column: None,
            time_column_inferred: None,
            duplicate_keys: None,
        }
    }

    fn link(child: &str, column: &str, parent: &str, key: &str) -> Vec<ColumnRef> {
        vec![
            ColumnRef {
                table: child.to_owned(),
                column: column.to_owned(),
            },
            ColumnRef {
                table: parent.to_owned(),
                column: key.to_owned(),
            },
        ]
    }

    /// Items up to orders, orders to dates by two role links.
    fn shop() -> SourceDescription {
        SourceDescription {
            inference: None,
            tables: vec![
                table("items", "", &[("order_id", Dtype::Int)]),
                table(
                    "orders",
                    "order_id",
                    &[
                        ("order_id", Dtype::Int),
                        ("placed_id", Dtype::Int),
                        ("shipped_id", Dtype::Int),
                    ],
                ),
                table(
                    "dates",
                    "date_id",
                    &[("date_id", Dtype::Int), ("date", Dtype::Time)],
                ),
            ],
            links: vec![
                link("items", "order_id", "orders", "order_id"),
                link("orders", "placed_id", "dates", "date_id"),
                link("orders", "shipped_id", "dates", "date_id"),
            ],
        }
    }

    #[test]
    fn a_path_is_resolved_whole_or_from_its_column() {
        let shop = shop();
        assert_eq!(
            resolve(&shop, "items", "order_id.placed_id.date"),
            Ok(Some("order_id.placed_id.date".to_owned()))
        );
        assert_eq!(
            resolve(&shop, "orders", "shipped_id.date"),
            Ok(Some("shipped_id.date".to_owned()))
        );
        // The column alone names two role links' dates.
        assert_eq!(
            resolve(&shop, "orders", "date"),
            Err(vec![
                "placed_id.date".to_owned(),
                "shipped_id.date".to_owned()
            ])
        );
        assert_eq!(resolve(&shop, "orders", "nothing"), Ok(None));
    }

    #[test]
    fn the_run_s_schema_holds_the_time_in_a_hidden_column() {
        let mut shop = shop();
        shop.tables[0].time_column = Some("order_id.placed_id.date".to_owned());
        let (run, derived) = operational(&shop);
        let hidden = names::derived_time("order_id.placed_id.date");
        assert_eq!(run.tables[0].time_column.as_deref(), Some(hidden.as_str()));
        assert!(run.tables[0].columns.iter().any(|c| c.name == hidden));
        assert_eq!(derived.len(), 1);
        assert_eq!(derived[0].read, "date");
        assert_eq!(
            derived[0]
                .steps
                .iter()
                .map(|s| s.link.as_str())
                .collect::<Vec<_>>(),
            ["order_id", "placed_id"]
        );
        // The caller's own spelling, in every message.
        assert_eq!(
            names::shown(&format!("items.{hidden}")),
            "items.order_id.placed_id.date"
        );
    }
}
