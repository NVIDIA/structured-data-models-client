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
//! ([`folded_name`]), so the graph, the query and the labels see one column
//! at each end of every link ([`operational`], [`query_schema`]). The
//! values are folded by `sdm-engine` alone; this module names the columns,
//! and decides which links are kept.

use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::ops::{
    self, ColumnRef, DescribedColumn, DescribedTable, Dtype, QueryColumn, QuerySchema,
    SourceDescription, Stype,
};
use sdm_contract::types::ColumnType;
use sdm_contract::{CoreWarning, Detail, Scalar, Sentence};

/// A link as the contract holds it: `[foreign key, referenced key]` for a
/// link of one column, or a composite link of `2n` columns.
pub type Link = Vec<ColumnRef>;

/// The prefix a key of several columns is folded under.
pub const FOLDED_PREFIX: &str = "__kumo_key_";

/// The longest name a folded column is given by its columns' names; a
/// longer one is named by a fixed digest of that name instead.
pub const FOLDED_NAME_MOST: usize = 200;

/// The column a key of several columns is folded into: the prefix, then
/// each column's name as the hexadecimal of its UTF-8, joined by `_`; past
/// [`FOLDED_NAME_MOST`] characters, the prefix, `digest_` and that name's
/// 128-bit FNV-1a digest, so the length never refuses a key.
pub fn folded_name(key: &[String]) -> String {
    let name = format!(
        "{FOLDED_PREFIX}{}",
        key.iter().map(|c| hex(c)).collect::<Vec<_>>().join("_")
    );
    if name.len() <= FOLDED_NAME_MOST {
        return name;
    }
    format!("{FOLDED_PREFIX}digest_{:032x}", fnv1a(name.as_bytes()))
}

/// The 128-bit FNV-1a digest of `bytes`: fixed, and the same on every
/// platform and in every release.
fn fnv1a(bytes: &[u8]) -> u128 {
    const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
    bytes.iter().fold(OFFSET, |hash, b| {
        (hash ^ u128::from(*b)).wrapping_mul(PRIME)
    })
}

fn hex(text: &str) -> String {
    text.bytes().map(|b| format!("{b:02x}")).collect()
}

/// The columns a folded name was made of, where it was made of their
/// names ([`folded_name`]); none for a digest or any other name.
pub fn columns_of(name: &str) -> Option<Vec<String>> {
    let rest = name.strip_prefix(FOLDED_PREFIX)?;
    let parts: Option<Vec<String>> = rest
        .split('_')
        .map(|part| {
            if part.is_empty() || part.len() % 2 != 0 {
                return None;
            }
            let bytes: Option<Vec<u8>> = (0..part.len())
                .step_by(2)
                .map(|at| u8::from_str_radix(part.get(at..at + 2)?, 16).ok())
                .collect();
            String::from_utf8(bytes?).ok()
        })
        .collect();
    parts.filter(|p| p.len() > 1)
}

/// `columns` as a person reads a key of several columns: `(a, b)`.
pub fn columns_text<S: AsRef<str>>(columns: &[S]) -> String {
    format!(
        "({})",
        columns
            .iter()
            .map(AsRef::as_ref)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// `text` with each folded column's name it holds written as its columns,
/// `(a, b)`, so no message shows a hidden name (`composite-keys.md`, point
/// 10): `lines.__kumo_key_…` reads `lines.(offer_id, product_id)`.
pub fn shown(text: &str) -> String {
    if !text.contains(FOLDED_PREFIX) {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(FOLDED_PREFIX) {
        out.push_str(&rest[..at]);
        let after = &rest[at..];
        let end = after[FOLDED_PREFIX.len()..]
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(after.len(), |e| e + FOLDED_PREFIX.len());
        let name = after[..end].trim_end_matches('_');
        match columns_of(name) {
            Some(columns) => {
                out.push_str(&columns_text(&columns));
                rest = &after[name.len()..];
            }
            None => {
                out.push_str(FOLDED_PREFIX);
                rest = &after[FOLDED_PREFIX.len()..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn shown_fields(fields: &mut BTreeMap<String, Detail>) {
    for value in fields.values_mut() {
        match value {
            Detail::Scalar(Scalar::Utf8(text)) => *text = shown(text),
            Detail::List(items) => {
                for item in items {
                    if let Scalar::Utf8(text) = item {
                        *text = shown(text);
                    }
                }
            }
            Detail::Scalar(_) => {}
        }
    }
}

/// `warning` with every hidden name it holds shown by its columns
/// ([`shown`]).
pub fn shown_warning(mut warning: CoreWarning) -> CoreWarning {
    warning.message = shown(&warning.message);
    shown_fields(&mut warning.fields);
    warning
}

/// `error`, and the errors it was raised from, with every hidden name
/// shown by its columns ([`shown`]).
pub fn shown_error(mut error: sdm_contract::CoreError) -> sdm_contract::CoreError {
    error.message = shown(&error.message);
    shown_fields(&mut error.fields);
    if let Some(cause) = error.cause.take() {
        error.cause = Some(Box::new(shown_error(*cause)));
    }
    error
}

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

fn names(columns: &[ColumnRef]) -> Vec<String> {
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
                ("columns", texts(&names(referenced))),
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

/// One folded column: `column` of `table`, folded from `parts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fold {
    pub table: String,
    pub column: String,
    pub parts: Vec<String>,
}

/// A schema as a run reads it, and the columns it folded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Folded {
    pub description: SourceDescription,
    pub folds: Vec<Fold>,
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
pub fn operational(description: &SourceDescription) -> Folded {
    let mut out = description.clone();
    let mut folds: Vec<Fold> = Vec::new();
    let mut add = |tables: &mut Vec<DescribedTable>, name: &str, parts: &[String]| -> String {
        let column = folded_name(parts);
        if let Some(table) = tables.iter_mut().find(|t| t.name == name)
            && !table.columns.iter().any(|c| c.name == column)
        {
            table.columns.push(hidden(&column));
        }
        let fold = Fold {
            table: name.to_owned(),
            column: column.clone(),
            parts: parts.to_vec(),
        };
        if !folds.contains(&fold) {
            folds.push(fold);
        }
        column
    };
    let links = description
        .inference
        .as_ref()
        .map(|state| retained(&description.tables, &state.composite_links))
        .unwrap_or_default();
    for at in 0..out.tables.len() {
        let key = out.tables[at].primary_key.clone();
        if key.len() > 1 {
            let name = out.tables[at].name.clone();
            let column = add(&mut out.tables, &name, &key);
            out.tables[at].primary_key = vec![column];
        }
    }
    for link in links {
        let (foreign, referenced) = ends(&link);
        let source = add(&mut out.tables, &foreign[0].table, &names(foreign));
        let target = folded_name(&names(referenced));
        let folded = vec![
            ColumnRef {
                table: foreign[0].table.clone(),
                column: source,
            },
            ColumnRef {
                table: referenced[0].table.clone(),
                column: target,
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

/// `schema` as a query is resolved against it: each key of several
/// columns, and each composite link, folded as [`operational`] folds them.
pub fn query_schema(schema: &QuerySchema) -> QuerySchema {
    if schema.composite_keys.is_empty() && schema.composite_links.is_empty() {
        return schema.clone();
    }
    let mut out = schema.clone();
    out.composite_keys.clear();
    out.composite_links.clear();
    let add = |out: &mut QuerySchema, name: &str, parts: &[String]| -> String {
        let column = folded_name(parts);
        if let Some(table) = out.tables.iter_mut().find(|t| t.name == name)
            && !table.columns.iter().any(|c| c.name == column)
        {
            table.columns.push(QueryColumn {
                name: column.clone(),
                dtype: Dtype::String,
                stype: Stype::Id,
            });
        }
        column
    };
    for key in &schema.composite_keys {
        let Some(first) = key.first() else {
            continue;
        };
        let column = add(&mut out, &first.table, &names(key));
        if let Some(table) = out.tables.iter_mut().find(|t| t.name == first.table) {
            table.primary_key = Some(column);
        }
    }
    for link in schema.composite_links.iter().filter(|l| is_composite(l)) {
        let (foreign, referenced) = ends(link);
        let source = add(&mut out, &foreign[0].table, &names(foreign));
        let target = add(&mut out, &referenced[0].table, &names(referenced));
        if let Some(table) = out
            .tables
            .iter_mut()
            .find(|t| t.name == referenced[0].table)
        {
            table.primary_key.get_or_insert_with(|| target.clone());
        }
        out.links.push(vec![
            ColumnRef {
                table: foreign[0].table.clone(),
                column: source,
            },
            ColumnRef {
                table: referenced[0].table.clone(),
                column: target,
            },
        ]);
    }
    out
}

/// The composite links `inference` holds, where it holds any.
pub fn composite_links(inference: Option<&ops::SchemaInference>) -> &[Link] {
    inference.map_or(&[], |state| state.composite_links.as_slice())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folded_name_reads_back_as_its_columns() {
        let key = vec!["offer_id".to_owned(), "product_id".to_owned()];
        let name = folded_name(&key);
        assert_eq!(
            name,
            "__kumo_key_6f666665725f6964_70726f647563745f6964".to_owned()
        );
        assert_eq!(columns_of(&name), Some(key));
        assert_eq!(
            shown(&format!("route lines.{name} -> offers.{name}.")),
            "route lines.(offer_id, product_id) -> offers.(offer_id, product_id)."
        );
    }

    #[test]
    fn a_long_name_is_a_digest_and_shown_as_it_is() {
        let key = vec!["a".repeat(60), "b".repeat(60)];
        let name = folded_name(&key);
        assert!(name.len() <= FOLDED_NAME_MOST);
        assert!(name.starts_with("__kumo_key_digest_"));
        assert_eq!(folded_name(&key), name);
        assert_eq!(shown(&name), name);
    }
}
