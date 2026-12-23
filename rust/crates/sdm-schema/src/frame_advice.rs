// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The advice given as a schema of frames is assembled, read from the
//! schema assembled and from what the host counted of each frame
//! ([`FrameObservations`]): a text column holding dates where a table has
//! no time column, and, where the links are inferred, a key declined for
//! its repeats, a table nothing can link to, and a key name several tables
//! share. In that order: a table one warning speaks of is not spoken of
//! again by a later one that would contradict it.

use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::frames::{FrameKeyCount, FrameObservations};
use sdm_contract::ops::{DescribedTable, Dtype, SourceDescription, Stype};
use sdm_contract::{CoreWarning, Detail, Scalar, Sentence};

use crate::assemble::{can_identify, texts};
use crate::keys::{NEARLY_A_KEY, shown};

/// The endings that make a column's name read as a key's.
const KEY_SUFFIXES: [&str; 4] = ["_id", "_key", "id", "key"];

/// The advice of `description`, as assembled, from `observed`, each frame's
/// counts by table name; `links_given` whether the caller named the links,
/// when only the advice of dates applies.
pub fn advice(
    description: &SourceDescription,
    observed: &BTreeMap<String, FrameObservations>,
    links_given: bool,
) -> Vec<CoreWarning> {
    let tables = &description.tables;
    let mut warnings = Vec::new();
    for table in tables {
        if let Some(facts) = observed.get(&table.name) {
            warnings.extend(
                facts
                    .empty
                    .iter()
                    .map(|name| crate::infer::empty_column(&table.name, name)),
            );
        }
    }
    let dates = dates_as_text(tables, observed, &mut warnings);
    if links_given {
        return warnings;
    }
    let mut named: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for table in tables {
        for column in &table.columns {
            named
                .entry(column.name.as_str())
                .or_default()
                .insert(table.name.as_str());
        }
    }
    let keyed_by: BTreeSet<&str> = tables.iter().filter_map(single_key).collect();
    let spoken_for = declined(tables, observed, &named, &keyed_by, &mut warnings);
    unlinkable(
        tables,
        observed,
        &named,
        &keyed_by,
        &dates,
        &spoken_for,
        &mut warnings,
    );
    shared_key_names(tables, &mut warnings);
    warnings
}

fn single_key(table: &DescribedTable) -> Option<&str> {
    match table.primary_key.as_slice() {
        [one] => Some(one.as_str()),
        _ => None,
    }
}

fn number(n: u64) -> Detail {
    Detail::Scalar(Scalar::UInt64(n))
}

/// The first text column of each table with no time column whose values the
/// host read as dates, said once a table; each such column, by table.
fn dates_as_text<'a>(
    tables: &'a [DescribedTable],
    observed: &BTreeMap<String, FrameObservations>,
    warnings: &mut Vec<CoreWarning>,
) -> BTreeMap<&'a str, &'a str> {
    let mut dates = BTreeMap::new();
    for table in tables {
        let Some(seen) = observed.get(&table.name) else {
            continue;
        };
        if table.time_column.is_some() {
            continue;
        }
        let found = table.columns.iter().find(|c| {
            c.dtype == Dtype::String && c.stype != Stype::Id && seen.dates_as_text.contains(&c.name)
        });
        if let Some(column) = found {
            warnings.push(
                CoreWarning::new(
                    Sentence::DirectDatesAsText,
                    "a text column holds dates, so it is not the time column",
                )
                .with_field("table", Detail::text(&table.name))
                .with_field("column", Detail::text(&column.name)),
            );
            dates.insert(table.name.as_str(), column.name.as_str());
        }
    }
    dates
}

/// The count of `column` of `table`, where the host counted it.
fn counted<'a>(
    observed: &'a BTreeMap<String, FrameObservations>,
    table: &str,
    column: &str,
) -> Option<&'a FrameKeyCount> {
    observed.get(table)?.shared.get(column)
}

fn repeats(count: &FrameKeyCount) -> u64 {
    count
        .rows
        .saturating_sub(count.missing)
        .saturating_sub(count.distinct)
}

/// A keyless table's first column named like a key that another table also
/// holds and that repeats a few times, which cost the table its key; the
/// tables spoken of.
fn declined<'a>(
    tables: &'a [DescribedTable],
    observed: &BTreeMap<String, FrameObservations>,
    named: &BTreeMap<&str, BTreeSet<&str>>,
    keyed_by: &BTreeSet<&str>,
    warnings: &mut Vec<CoreWarning>,
) -> BTreeSet<&'a str> {
    let mut spoken_for = BTreeSet::new();
    for table in tables.iter().filter(|t| t.primary_key.is_empty()) {
        for column in &table.columns {
            let lower = column.name.to_lowercase();
            if !KEY_SUFFIXES.iter().any(|end| lower.ends_with(end))
                || !can_identify(column.dtype)
                || keyed_by.contains(column.name.as_str())
                || !named
                    .get(column.name.as_str())
                    .is_some_and(|holders| holders.iter().any(|t| *t != table.name))
            {
                continue;
            }
            let Some(count) = counted(observed, &table.name, &column.name) else {
                continue;
            };
            if (count.distinct as f64) < count.rows as f64 * NEARLY_A_KEY || repeats(count) == 0 {
                continue;
            }
            warnings.push(
                CoreWarning::new(
                    Sentence::KeyDeclinedFrame,
                    "a column named like a key repeats, so its table gets no key",
                )
                .with_fields([
                    ("table", Detail::text(&table.name)),
                    ("column", Detail::text(&column.name)),
                    ("repeats", number(repeats(count))),
                    ("rows", number(count.rows)),
                    ("example", shown(&count.example)),
                ]),
            );
            spoken_for.insert(table.name.as_str());
            break;
        }
    }
    spoken_for
}

/// Each keyless table with a column that identifies every row and that
/// another table also holds, which nothing can link to until it is named
/// the key.
fn unlinkable(
    tables: &[DescribedTable],
    observed: &BTreeMap<String, FrameObservations>,
    named: &BTreeMap<&str, BTreeSet<&str>>,
    keyed_by: &BTreeSet<&str>,
    dates: &BTreeMap<&str, &str>,
    spoken_for: &BTreeSet<&str>,
    warnings: &mut Vec<CoreWarning>,
) {
    for table in tables {
        if !table.primary_key.is_empty() || spoken_for.contains(table.name.as_str()) {
            continue;
        }
        let candidates: Vec<&str> = table
            .columns
            .iter()
            .filter(|c| {
                table.time_column.as_deref() != Some(c.name.as_str())
                    && (c.dtype == Dtype::String
                        || matches!(
                            c.dtype,
                            Dtype::Int | Dtype::Int16 | Dtype::Int32 | Dtype::Int64
                        ))
                    && counted(observed, &table.name, &c.name)
                        .is_some_and(|count| count.missing == 0 && repeats(count) == 0)
                    && named
                        .get(c.name.as_str())
                        .is_some_and(|holders| holders.len() > 1)
                    && !keyed_by.contains(c.name.as_str())
                    && dates.get(table.name.as_str()) != Some(&c.name.as_str())
            })
            .map(|c| c.name.as_str())
            .collect();
        let Some(first) = candidates.first() else {
            continue;
        };
        let elsewhere: BTreeSet<&str> = candidates
            .iter()
            .flat_map(|c| named.get(c).into_iter().flatten())
            .copied()
            .filter(|other| *other != table.name)
            .collect();
        let sentence = match (candidates.len() > 1, elsewhere.len() > 1) {
            (false, false) => Sentence::TableUnlinkable,
            (true, false) => Sentence::TableUnlinkableColumns,
            (false, true) => Sentence::TableUnlinkableShared,
            (true, true) => Sentence::TableUnlinkableColumnsShared,
        };
        warnings.push(
            CoreWarning::new(
                sentence,
                "a table has no key, so nothing can link to it, and a column could be its key",
            )
            .with_fields([
                ("table", Detail::text(&table.name)),
                ("column", Detail::text(*first)),
                ("columns", texts(&candidates)),
                ("tables_sharing", number(elsewhere.len() as u64)),
            ]),
        );
    }
}

/// Each key name more than one table is keyed by, in name order: no link
/// is inferred through it, so nothing points at those tables.
fn shared_key_names(tables: &[DescribedTable], warnings: &mut Vec<CoreWarning>) {
    let mut keyed_by: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for table in tables {
        if let Some(key) = single_key(table) {
            keyed_by.entry(key).or_default().push(table.name.as_str());
        }
    }
    for (key, mut names) in keyed_by {
        if names.len() < 2 {
            continue;
        }
        names.sort_unstable();
        warnings.push(
            CoreWarning::new(
                Sentence::KeyNameShared,
                "several tables are keyed by one name, so no link is inferred through it",
            )
            .with_fields([
                ("key", Detail::text(key)),
                ("tables", texts(&names)),
                ("table", Detail::text(names[0])),
            ]),
        );
    }
}
