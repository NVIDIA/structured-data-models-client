// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keys of several columns (`composite-keys.md`).
//!
//! A schema keeps a key of several columns whole, and a link between two
//! such keys apart from its links of one column (a composite link, the
//! foreign key's columns then the referenced key's, both in the referenced
//! key's order, [`ops::SchemaInference::composite_links`]). Only a run sees
//! either folded: each key of several columns, and each foreign key of
//! several columns, becomes one hidden column of its table
//! ([`names::folded_key`]), so the graph, the query and the labels see one column
//! at each end of every link ([`operational`], and [`crate::graph::folded`]). The
//! values are folded by `sdm-engine` alone; this module names the columns,
//! and decides which links are kept.

use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::graph::FoldedKey;
use sdm_contract::names::{self, columns_text};
use sdm_contract::ops::{
    self, ColumnRef, DescribedColumn, DescribedTable, Dtype, SourceDescription, Stype,
};
use sdm_contract::types::ColumnType;
use sdm_contract::{CoreWarning, Detail, Scalar, Sentence};

/// A link as the contract holds it: `[foreign key, referenced key]` for a
/// link of one column, or a composite link of `2n` columns.
pub type Link = Vec<ColumnRef>;

/// Whether `link` is a composite link: `2n` columns, `n` at least two.
pub fn is_composite(link: &[ColumnRef]) -> bool {
    link.len() >= 4 && link.len().is_multiple_of(2)
}

/// A composite link's two ends: the foreign key's columns and the
/// referenced key's, pair by pair.
pub fn ends(link: &[ColumnRef]) -> (&[ColumnRef], &[ColumnRef]) {
    link.split_at(link.len() / 2)
}

/// Whether two composite links pair the same columns, in any order.
pub fn same_pairs(a: &[ColumnRef], b: &[ColumnRef]) -> bool {
    fn pairs(link: &[ColumnRef]) -> BTreeSet<(&ColumnRef, &ColumnRef)> {
        let (foreign, referenced) = ends(link);
        foreign.iter().zip(referenced).collect()
    }
    a.len() == b.len() && pairs(a) == pairs(b)
}

/// `link` as a person reads it: `lines (a, b) -> offers (a, b)`, or
/// `lines.a -> offers.a` for a link of one column.
pub fn link_text(link: &[ColumnRef]) -> String {
    let (foreign, referenced) = ends(link);
    let side = |end: &[ColumnRef]| match end {
        [one] => format!("{}.{}", one.table, one.column),
        several => format!(
            "{} {}",
            several[0].table,
            columns_text(
                &several
                    .iter()
                    .map(|c| c.column.as_str())
                    .collect::<Vec<_>>()
            )
        ),
    };
    format!("{} -> {}", side(foreign), side(referenced))
}

fn table<'a>(tables: &'a [DescribedTable], name: &str) -> Option<&'a DescribedTable> {
    tables.iter().find(|t| t.name == name)
}

fn column<'a>(tables: &'a [DescribedTable], at: &ColumnRef) -> Option<&'a DescribedColumn> {
    table(tables, &at.table)?
        .columns
        .iter()
        .find(|c| c.name == at.column)
}

/// What a column's values fold as, two columns of one kind folding alike
/// (`composite-keys.md`, edge cases): every number as its value, whatever
/// its width or whether it is held as a decimal, a float or the exact text
/// of a number; a date as the instant of its midnight, so it meets a
/// timestamp; text; a boolean.
fn kind(column: &DescribedColumn) -> &'static str {
    if column.exact_number.is_some() {
        return "number";
    }
    // A type no host names, by the type it was received as.
    match column.received {
        ColumnType::Date32 | ColumnType::Timestamp { .. } => return "time",
        ColumnType::Decimal128 { .. } | ColumnType::Decimal256 { .. } => return "number",
        _ => {}
    }
    match column.dtype {
        Dtype::Int
        | Dtype::Byte
        | Dtype::Int16
        | Dtype::Int32
        | Dtype::Int64
        | Dtype::Float
        | Dtype::Float32
        | Dtype::Float64 => "number",
        Dtype::Date => "time",
        Dtype::String => "text",
        Dtype::Bool => "bool",
        // A type no data type names, which a host's schema may hold: its
        // values were checked as the link was first kept.
        Dtype::Unsupported => "unknown",
        _ => "other",
    }
}

/// Whether two columns of kinds `a` and `b` fold alike.
fn alike(a: &str, b: &str) -> bool {
    a == "unknown" || b == "unknown" || (a == b && a != "other")
}

fn column_names(columns: &[ColumnRef]) -> Vec<String> {
    columns.iter().map(|c| c.column.clone()).collect()
}

fn warning(sentence: Sentence, message: &str, fields: Vec<(&str, Detail)>) -> CoreWarning {
    let mut warning = CoreWarning::new(sentence, message);
    warning.fields = fields
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect();
    warning
}

fn texts<S: AsRef<str>>(values: &[S]) -> Detail {
    Detail::List(
        values
            .iter()
            .map(|v| Scalar::Utf8(v.as_ref().to_owned()))
            .collect(),
    )
}

/// Why a composite link does not join its target ([`joined`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unsettled {
    /// A table or column it names is not the schema's.
    Missing,
    /// Its target has no primary key.
    NoKey,
    /// It points at other columns than its target's primary key.
    NotTheKey,
    /// Pair `at` of `ordered`, the link in its target key's order, holds
    /// values that cannot match.
    Types { ordered: Link, at: usize },
}

/// `link`, a composite link, as the schema keeps it: its pairs in the
/// order of the referenced table's primary key; or why it does not join.
pub fn joined(tables: &[DescribedTable], link: &[ColumnRef]) -> Result<Link, Unsettled> {
    ordered(tables, link, true)
}

/// [`joined`], for a link the schema finds rather than one it is given:
/// the warning it is left out with, where it points at other columns than
/// its target's key or a pair's values cannot match; or none, where it
/// names a table or column the schema does not hold or its target has no
/// key, whose own warning says why (`composite-key-fixes.md`, rule 7).
pub fn settled(tables: &[DescribedTable], link: &[ColumnRef]) -> Result<Link, Option<CoreWarning>> {
    joined(tables, link).map_err(|why| match why {
        Unsettled::Missing | Unsettled::NoKey => None,
        Unsettled::NotTheKey => {
            let (_, referenced) = ends(link);
            let target = &referenced[0].table;
            let key = table(tables, target).map_or(&[][..], |t| t.primary_key.as_slice());
            Some(warning(
                Sentence::CompositeLinkNotTheKey,
                "a link of several columns refers to other columns than its table's primary key",
                vec![
                    ("link", Detail::text(link_text(link))),
                    ("target_table", Detail::text(target)),
                    ("columns", texts(&column_names(referenced))),
                    ("key", texts(key)),
                ],
            ))
        }
        Unsettled::Types { ordered, at } => {
            let (foreign, referenced) = ends(&ordered);
            let (source, target) = (&foreign[at], &referenced[at]);
            let dtype =
                |at: &ColumnRef| column(tables, at).map_or("unsupported", |c| c.dtype.wire_name());
            Some(warning(
                Sentence::CompositeLinkTypes,
                "a link of several columns pairs two columns whose values cannot match",
                vec![
                    ("link", Detail::text(link_text(&ordered))),
                    ("source_table", Detail::text(&source.table)),
                    ("source_column", Detail::text(&source.column)),
                    ("target_table", Detail::text(&target.table)),
                    ("target_column", Detail::text(&target.column)),
                    ("source_dtype", Detail::text(dtype(source))),
                    ("target_dtype", Detail::text(dtype(target))),
                ],
            ))
        }
    })
}

/// [`joined`], its pairs' types checked or, for a link the schema kept
/// already, whose types were checked as it was kept, not again: a schema
/// handed back may name a type no data type has.
fn ordered(
    tables: &[DescribedTable],
    link: &[ColumnRef],
    check_types: bool,
) -> Result<Link, Unsettled> {
    let (foreign, referenced) = ends(link);
    if link.iter().any(|end| column(tables, end).is_none()) {
        return Err(Unsettled::Missing);
    }
    let target = table(tables, &referenced[0].table).ok_or(Unsettled::Missing)?;
    let key = &target.primary_key;
    if key.is_empty() {
        return Err(Unsettled::NoKey);
    }
    let wanted: BTreeSet<&str> = referenced.iter().map(|c| c.column.as_str()).collect();
    if key.len() != referenced.len()
        || wanted != key.iter().map(String::as_str).collect::<BTreeSet<_>>()
    {
        return Err(Unsettled::NotTheKey);
    }
    let mut ordered_foreign = Vec::with_capacity(key.len());
    let mut ordered_referenced = Vec::with_capacity(key.len());
    for part in key {
        let at = referenced
            .iter()
            .position(|c| &c.column == part)
            .ok_or(Unsettled::NotTheKey)?;
        ordered_foreign.push(foreign[at].clone());
        ordered_referenced.push(referenced[at].clone());
    }
    let ordered: Link = ordered_foreign
        .into_iter()
        .chain(ordered_referenced)
        .collect();
    if !check_types {
        return Ok(ordered);
    }
    let (foreign, referenced) = ends(&ordered);
    for (at, (source, target)) in foreign.iter().zip(referenced).enumerate() {
        let (Some(a), Some(b)) = (column(tables, source), column(tables, target)) else {
            return Err(Unsettled::Missing);
        };
        if !alike(kind(a), kind(b)) {
            return Err(Unsettled::Types {
                ordered: ordered.clone(),
                at,
            });
        }
    }
    Ok(ordered)
}

/// The composite links `tables` make by name (`composite-keys.md`, point
/// 6): each table holding every column of another table's primary key of
/// several columns, by name, refers to it. A key of several columns that
/// more than one table is keyed by, as a set, links nothing, as a name
/// several tables are keyed by links nothing among links of one column;
/// and two tables keyed by the same columns do not refer to each other.
pub fn links_by_name(tables: &[DescribedTable]) -> Vec<Link> {
    let set = |key: &[String]| key.iter().cloned().collect::<BTreeSet<_>>();
    let mut keyed: BTreeMap<BTreeSet<String>, Vec<&DescribedTable>> = BTreeMap::new();
    for target in tables.iter().filter(|t| t.primary_key.len() > 1) {
        keyed
            .entry(set(&target.primary_key))
            .or_default()
            .push(target);
    }
    let mut links = Vec::new();
    for (columns, targets) in keyed {
        let [target] = targets.as_slice() else {
            continue;
        };
        for source in tables {
            if source.name == target.name
                || set(&source.primary_key) == columns
                || !target
                    .primary_key
                    .iter()
                    .all(|c| source.columns.iter().any(|held| &held.name == c))
            {
                continue;
            }
            links.push(
                target
                    .primary_key
                    .iter()
                    .map(|c| ColumnRef {
                        table: source.name.clone(),
                        column: c.clone(),
                    })
                    .chain(target.primary_key.iter().map(|c| ColumnRef {
                        table: target.name.clone(),
                        column: c.clone(),
                    }))
                    .collect(),
            );
        }
    }
    links
}

/// `link`, a link of one column given to one column of a primary key of
/// several, read as the link of the whole key where its table holds every
/// other column of that key by name (`composite-keys.md`, point 7), with
/// the warning saying so; none otherwise.
pub fn whole_key(tables: &[DescribedTable], link: &[ColumnRef]) -> Option<(Link, CoreWarning)> {
    let [foreign, referenced] = link else {
        return None;
    };
    let target = table(tables, &referenced.table)?;
    let source = table(tables, &foreign.table)?;
    if target.primary_key.len() < 2 || !target.primary_key.contains(&referenced.column) {
        return None;
    }
    let mut foreign_columns = Vec::with_capacity(target.primary_key.len());
    for part in &target.primary_key {
        let named = if part == &referenced.column {
            &foreign.column
        } else {
            part
        };
        if !source.columns.iter().any(|c| &c.name == named) {
            return None;
        }
        foreign_columns.push(ColumnRef {
            table: source.name.clone(),
            column: named.clone(),
        });
    }
    let whole: Link = foreign_columns
        .into_iter()
        .chain(target.primary_key.iter().map(|c| ColumnRef {
            table: target.name.clone(),
            column: c.clone(),
        }))
        .collect();
    let said = warning(
        Sentence::CompositeLinkWhole,
        "a link to one column of a key of several columns is read as the whole key",
        vec![
            ("source_table", Detail::text(&foreign.table)),
            ("source_column", Detail::text(&foreign.column)),
            ("target_table", Detail::text(&referenced.table)),
            ("target_column", Detail::text(&referenced.column)),
            ("key", texts(&target.primary_key)),
            ("link", Detail::text(link_text(&whole))),
        ],
    );
    Some((whole, said))
}

/// The warning naming the composite links a schema was built with, by
/// their columns; none for no link.
pub fn read(links: &[Link]) -> Option<CoreWarning> {
    if links.is_empty() {
        return None;
    }
    let written: Vec<String> = links.iter().map(|l| link_text(l)).collect();
    Some(warning(
        Sentence::CompositeLinksRead,
        "links between keys of several columns are followed whole",
        vec![("links", texts(&written))],
    ))
}

/// `links` less every one that no longer joins `tables` as it stands: a
/// table or column gone, or a referenced key changed.
pub fn retained(tables: &[DescribedTable], links: &[Link]) -> Vec<Link> {
    links
        .iter()
        .filter(|link| is_composite(link))
        .filter_map(|link| ordered(tables, link, false).ok())
        .collect()
}

/// A schema as a run reads it, and the columns it folded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Folded {
    pub description: SourceDescription,
    pub folds: Vec<FoldedKey>,
}

/// The hidden column a key of several columns is folded into, as a
/// described column: text, an identifier, holding no value where a part
/// holds none.
fn hidden(name: &str) -> DescribedColumn {
    DescribedColumn {
        name: name.to_owned(),
        received: ColumnType::Utf8,
        dtype: Dtype::String,
        stype: Stype::Id,
        timestamp_format: None,
        stype_before_key: None,
        nullable: true,
        unique: false,
        declared_type: None,
        catalog: None,
        exact_number: None,
    }
}

/// `description` as a run reads it (`composite-keys.md`, point 3): each
/// table keyed by several columns keyed by the column its key is folded
/// into, and each composite link a link of one column between the folded
/// columns at its two ends, the hidden columns added to their tables. A
/// composite link that no longer joins is left out. A schema with no key
/// of several columns is as it is.
pub fn operational(description: &SourceDescription) -> Folded {
    let links = description
        .inference
        .as_ref()
        .map(|state| retained(&description.tables, &state.composite_links))
        .unwrap_or_default();
    let alone = |table: &str, key: &[String]| keyed_alone(&description.tables, table, key);
    // Each link of one column to a key folded alone folds at both ends
    // (`date-keys.md`).
    let to_alone: Vec<&Link> = description
        .links
        .iter()
        .filter(|link| match link.as_slice() {
            [_, referenced] => alone(&referenced.table, std::slice::from_ref(&referenced.column)),
            _ => false,
        })
        .collect();
    let folds = hidden_columns(
        description.tables.iter().map(|t| {
            (
                t.name.clone(),
                t.primary_key.clone(),
                alone(&t.name, &t.primary_key),
            )
        }),
        links.iter().chain(to_alone.iter().copied()).map(|link| {
            let (foreign, referenced) = ends(link);
            (
                foreign[0].table.clone(),
                column_names(foreign),
                referenced[0].table.clone(),
                column_names(referenced),
                alone(&referenced[0].table, &column_names(referenced)),
            )
        }),
    );
    let mut out = description.clone();
    for fold in &folds {
        if let Some(table) = out.tables.iter_mut().find(|t| t.name == fold.table)
            && !table.columns.iter().any(|c| c.name == fold.column)
        {
            table.columns.push(hidden(&fold.column));
            let state = out.inference.get_or_insert_with(Default::default);
            state
                .folded_key_parts
                .extend(fold.parts.iter().map(|column| ColumnRef {
                    table: fold.table.clone(),
                    column: column.clone(),
                }));
        }
    }
    for table in &mut out.tables {
        if table.primary_key.len() > 1 || alone(&table.name, &table.primary_key) {
            table.primary_key = vec![names::folded_key(&table.primary_key)];
        }
    }
    out.links.retain(|link| !to_alone.contains(&link));
    for link in links.iter().chain(to_alone.iter().copied()) {
        let (foreign, referenced) = ends(link);
        let folded = vec![
            ColumnRef {
                table: foreign[0].table.clone(),
                column: names::folded_key(&column_names(foreign)),
            },
            ColumnRef {
                table: referenced[0].table.clone(),
                column: names::folded_key(&column_names(referenced)),
            },
        ];
        if !out.links.contains(&folded) {
            out.links.push(folded);
        }
    }
    Folded {
        description: out,
        folds,
    }
}

/// The hidden columns of a schema whose tables are keyed by `keys`, each
/// `(table, key)`, and whose links are `links`, each `(child, its columns,
/// parent, its columns)`: each key of several columns, in the tables'
/// order, then the two ends of each link of several columns, in the
/// links' order, each folded into the column [`names::folded_key`]
/// names; each once. The one place a schema's hidden columns are chosen,
/// for a run's description ([`operational`]) and for the graph
/// ([`crate::graph`]) alike.
pub fn hidden_columns(
    keys: impl IntoIterator<Item = (String, Vec<String>, bool)>,
    links: impl IntoIterator<Item = (String, Vec<String>, String, Vec<String>, bool)>,
) -> Vec<FoldedKey> {
    let mut folds: Vec<FoldedKey> = Vec::new();
    let mut add = |table: String, parts: Vec<String>| {
        let fold = FoldedKey {
            table,
            column: names::folded_key(&parts),
            parts,
        };
        if !folds.contains(&fold) {
            folds.push(fold);
        }
    };
    for (table, key, alone) in keys {
        if key.len() > 1 || alone {
            add(table, key);
        }
    }
    for (child, child_columns, parent, parent_columns, alone) in links {
        if child_columns.len() > 1 || alone {
            add(child, child_columns);
            add(parent, parent_columns);
        }
    }
    folds
}

/// Whether a key of one column must still be folded: a date or a
/// timestamp identifies a row exactly, but the model's identifiers are
/// numbers and text, so such a key travels as its folded text
/// (`date-keys.md`).
pub fn folds_alone(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Date | Dtype::Time)
}

/// Whether `table`'s key `key` is one column that [`folds_alone`].
fn keyed_alone(tables: &[DescribedTable], table: &str, key: &[String]) -> bool {
    let [one] = key else {
        return false;
    };
    tables
        .iter()
        .find(|t| t.name == table && t.primary_key.as_slice() == key)
        .and_then(|t| t.columns.iter().find(|c| &c.name == one))
        .is_some_and(|c| folds_alone(c.dtype))
}

/// The composite links `inference` holds, where it holds any.
pub fn composite_links(inference: Option<&ops::SchemaInference>) -> &[Link] {
    inference.map_or(&[], |state| state.composite_links.as_slice())
}
