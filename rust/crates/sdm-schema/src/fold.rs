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
use sdm_contract::{CoreError, CoreWarning, Detail, Scalar, Sentence};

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

/// `link`, a composite link, as the schema keeps it: its pairs in the
/// order of the referenced table's primary key; or the warning it is left
/// out with, where it refers to other columns than that key or a pair's
/// values cannot match; or neither, where it names a table or column the
/// schema does not hold.
pub fn settled(tables: &[DescribedTable], link: &[ColumnRef]) -> Result<Link, Option<CoreWarning>> {
    ordered(tables, link, true)
}

/// [`settled`], its pairs' types checked or, for a link the schema kept
/// already, whose types were checked as it was kept, not again: a schema
/// handed back may name a type no data type has.
fn ordered(
    tables: &[DescribedTable],
    link: &[ColumnRef],
    check_types: bool,
) -> Result<Link, Option<CoreWarning>> {
    let (foreign, referenced) = ends(link);
    if link.iter().any(|end| column(tables, end).is_none()) {
        return Err(None);
    }
    let target = table(tables, &referenced[0].table).ok_or(None)?;
    let key = &target.primary_key;
    let wanted: BTreeSet<&str> = referenced.iter().map(|c| c.column.as_str()).collect();
    if key.len() != referenced.len()
        || wanted != key.iter().map(String::as_str).collect::<BTreeSet<_>>()
    {
        return Err(Some(warning(
            Sentence::CompositeLinkNotTheKey,
            "a link of several columns refers to other columns than its table's primary key",
            vec![
                ("link", Detail::text(link_text(link))),
                ("target_table", Detail::text(&target.name)),
                ("columns", texts(&column_names(referenced))),
                ("key", texts(key)),
            ],
        )));
    }
    let mut ordered_foreign = Vec::with_capacity(key.len());
    let mut ordered_referenced = Vec::with_capacity(key.len());
    for part in key {
        let at = referenced
            .iter()
            .position(|c| &c.column == part)
            .ok_or(None)?;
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
    for (source, target) in foreign.iter().zip(referenced) {
        let (Some(a), Some(b)) = (column(tables, source), column(tables, target)) else {
            return Err(None);
        };
        if !alike(kind(a), kind(b)) {
            return Err(Some(warning(
                Sentence::CompositeLinkTypes,
                "a link of several columns pairs two columns whose values cannot match",
                vec![
                    ("link", Detail::text(link_text(&ordered))),
                    ("source_table", Detail::text(&source.table)),
                    ("source_column", Detail::text(&source.column)),
                    ("target_table", Detail::text(&target.table)),
                    ("target_column", Detail::text(&target.column)),
                    ("source_dtype", Detail::text(a.dtype.wire_name())),
                    ("target_dtype", Detail::text(b.dtype.wire_name())),
                ],
            )));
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
pub fn operational(description: &SourceDescription) -> Result<Folded, CoreError> {
    refuse_reserved(description)?;
    let links = description
        .inference
        .as_ref()
        .map(|state| retained(&description.tables, &state.composite_links))
        .unwrap_or_default();
    let folds = hidden_columns(
        description
            .tables
            .iter()
            .map(|t| (t.name.clone(), t.primary_key.clone())),
        links.iter().map(|link| {
            let (foreign, referenced) = ends(link);
            (
                foreign[0].table.clone(),
                column_names(foreign),
                referenced[0].table.clone(),
                column_names(referenced),
            )
        }),
    );
    let mut out = description.clone();
    for fold in &folds {
        if let Some(table) = out.tables.iter_mut().find(|t| t.name == fold.table)
            && !table.columns.iter().any(|c| c.name == fold.column)
        {
            table.columns.push(hidden(&fold.column));
        }
    }
    for table in &mut out.tables {
        if table.primary_key.len() > 1 {
            table.primary_key = vec![names::folded_key(&table.primary_key)];
        }
    }
    for link in links {
        let (foreign, referenced) = ends(&link);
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
    Ok(Folded {
        description: out,
        folds,
    })
}

/// Refuses `description`, before it is folded, where a table or a column
/// of it takes a name the core reserves ([`names::is_reserved`]), but a
/// column named as the wire names one of its own
/// ([`names::WIRE_RESERVED`]), which a request refuses with a new name to
/// take instead: naming
/// each as `table` or `table.column`, sorted, with the prefix and the
/// reason, `reserved_name` or `reserved_names` by their count, for the
/// host's words. The one check of a source's names against the core's
/// own, on every route a run reads a schema by.
pub fn refuse_reserved(description: &SourceDescription) -> Result<(), CoreError> {
    let mut reserved: Vec<String> = Vec::new();
    for table in &description.tables {
        if names::is_reserved(&table.name) {
            reserved.push(table.name.clone());
        }
        for column in &table.columns {
            if names::is_reserved(&column.name)
                && !names::WIRE_RESERVED.contains(&column.name.as_str())
            {
                reserved.push(format!("{}.{}", table.name, column.name));
            }
        }
    }
    if reserved.is_empty() {
        return Ok(());
    }
    reserved.sort_unstable();
    reserved.dedup();
    let (reason, sentence) = if reserved.len() > 1 {
        ("reserved_names", Sentence::ReservedNames)
    } else {
        ("reserved_name", Sentence::ReservedName)
    };
    Err(CoreError::new(
        sentence,
        "a table's or column's name starts with the prefix the core reserves",
    )
    .with_field("field", Detail::text("schema"))
    .with_field("reason", Detail::text(reason))
    .with_field("prefix", Detail::text(names::RESERVED_PREFIX))
    .with_field(
        "reserved",
        Detail::List(reserved.into_iter().map(Scalar::Utf8).collect()),
    ))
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
    keys: impl IntoIterator<Item = (String, Vec<String>)>,
    links: impl IntoIterator<Item = (String, Vec<String>, String, Vec<String>)>,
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
    for (table, key) in keys {
        if key.len() > 1 {
            add(table, key);
        }
    }
    for (child, child_columns, parent, parent_columns) in links {
        if child_columns.len() > 1 {
            add(child, child_columns);
            add(parent, parent_columns);
        }
    }
    folds
}

/// The composite links `inference` holds, where it holds any.
pub fn composite_links(inference: Option<&ops::SchemaInference>) -> &[Link] {
    inference.map_or(&[], |state| state.composite_links.as_slice())
}
