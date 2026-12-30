// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Every name the core makes for a column or table of its own, and how
//! each reads back as the caller's.
//!
//! A schema's hidden columns are made as it is described (a key of several
//! columns folded into one, [`folded_key`]); a query's while it is planned
//! (a column read along a reference's path, [`reference_column`]; a
//! lagged target,
//! [`lag`]); a request's as it is written (its instance table's columns);
//! and a read's by the provider protocol ([`BATCH_COLUMN`],
//! [`MATCHES_COLUMN`]). [`decode`] reads each made name back as what it
//! was made from, and [`shown`] writes every one a message holds as the
//! caller's.

use crate::{CoreError, CoreWarning, Detail, Scalar};

/// The prefix the core's own columns and tables carry, which no table or
/// column of a source may start with ([`is_reserved`]).
pub const RESERVED_PREFIX: &str = "__kumo_";

/// Whether a source's table or column named `name` would take a name the
/// core makes for its own: every name starting with [`RESERVED_PREFIX`],
/// as the reference's samplers refuse every such column
/// (`_reject_reserved_columns`), so no name of the caller's is ever read
/// as a hidden one.
pub fn is_reserved(name: &str) -> bool {
    name.starts_with(RESERVED_PREFIX)
}

// --- Schema: made as the schema is described ---------------------------------

/// The prefix a key of several columns is folded under.
pub const FOLDED_PREFIX: &str = "__kumo_key_";

/// The longest name a folded column is given by its columns' names; a
/// longer one is named by a fixed digest of that name instead.
pub const FOLDED_NAME_MOST: usize = 200;

/// The column a key of several columns is folded into: the prefix, then
/// each column's name as the hexadecimal of its UTF-8, joined by `_`; past
/// [`FOLDED_NAME_MOST`] characters, the prefix, `digest_` and that name's
/// 128-bit FNV-1a digest, so the length never refuses a key.
pub fn folded_key(columns: &[String]) -> String {
    let name = format!(
        "{FOLDED_PREFIX}{}",
        columns.iter().map(|c| hex(c)).collect::<Vec<_>>().join("_")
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

/// The text whose UTF-8 `hex` is, two digits a byte; none for any other.
fn unhex(hex: &str) -> Option<String> {
    let bytes: Option<Vec<u8>> = (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(hex.get(at..at + 2)?, 16).ok())
        .collect();
    String::from_utf8(bytes?).ok()
}

/// The columns a folded name was made of, where it was made of their
/// names ([`folded_key`]); none for a digest or any other name.
fn folded_parts(name: &str) -> Option<Vec<String>> {
    let rest = name.strip_prefix(FOLDED_PREFIX)?;
    rest.split('_')
        .map(|part| {
            if part.is_empty() || part.len() % 2 != 0 {
                return None;
            }
            unhex(part)
        })
        .collect()
}

/// [`folded_parts`] of a key of several columns.
fn folded_columns(name: &str) -> Option<Vec<String>> {
    folded_parts(name).filter(|p| p.len() > 1)
}

/// The prefix of a table of values' name.
const VALUE_TABLE_PREFIX: &str = "__kumo_values_";

/// The name of the table of `table.column`'s values: the prefix, then the
/// hexadecimal of each name's UTF-8, joined by `_`, as a folded key's name
/// is written.
pub fn value_table(table: &str, column: &str) -> String {
    format!("{VALUE_TABLE_PREFIX}{}_{}", hex(table), hex(column))
}

/// Whether `name` names a table of values ([`value_table`]): read back
/// whole, as [`decode`] reads it, never by its prefix alone.
pub fn is_value_table(name: &str) -> bool {
    value_table_parts(name).is_some()
}

/// The table and column whose values the table of values `name` holds,
/// read back from its name ([`value_table`]); none for any other table.
pub fn value_table_parts(name: &str) -> Option<(String, String)> {
    let hex = name.strip_prefix(VALUE_TABLE_PREFIX)?;
    let (table, column) = hex.split_once('_')?;
    Some((unhex(table)?, unhex(column)?))
}

/// The prefix of the table of a group across tables: one row for each
/// combination of its parts' values some row of the summed table reaches.
const GROUP_TABLE_PREFIX: &str = "__kumo_groups_";
/// The prefix of a group's membership table: one row for each row of the
/// summed table and group it counts for.
const MEMBER_TABLE_PREFIX: &str = "__kumo_members_";

/// The membership table's key: each row's number.
pub const MEMBER_KEY: &str = "__kumo_member";
/// The membership table's column holding the summed row's key.
pub const MEMBER_ROW: &str = "__kumo_member_row";
/// The membership table's column holding the group's key.
pub const MEMBER_GROUP: &str = "__kumo_member_group";

/// `parts`, each `(table, column)`, written as a group table's name ends.
fn group_name(prefix: &str, parts: &[(String, String)]) -> String {
    let written: Vec<String> = parts
        .iter()
        .map(|(table, column)| format!("{}_{}", hex(table), hex(column)))
        .collect();
    format!("{prefix}{}", written.join("_"))
}

/// The table of the group whose parts are `parts`, each `(table, column)`,
/// in the order the query writes them: the prefix, then the hexadecimal of
/// each name's UTF-8, joined by `_`.
pub fn group_table(parts: &[(String, String)]) -> String {
    group_name(GROUP_TABLE_PREFIX, parts)
}

/// The membership table of the group whose parts are `parts`.
pub fn member_table(parts: &[(String, String)]) -> String {
    group_name(MEMBER_TABLE_PREFIX, parts)
}

/// The parts a name made by [`group_name`] with `prefix` was made of.
fn group_name_parts(name: &str, prefix: &str) -> Option<Vec<(String, String)>> {
    let hex: Vec<&str> = name.strip_prefix(prefix)?.split('_').collect();
    if hex.is_empty() || !hex.len().is_multiple_of(2) {
        return None;
    }
    hex.chunks(2)
        .map(|pair| Some((unhex(pair[0])?, unhex(pair[1])?)))
        .collect()
}

/// The parts of the group whose table is `name` ([`group_table`]).
pub fn group_table_parts(name: &str) -> Option<Vec<(String, String)>> {
    group_name_parts(name, GROUP_TABLE_PREFIX)
}

/// Whether `name` names a table the core makes for a query: a table of
/// values, a group's table or its membership table.
pub fn is_core_table(name: &str) -> bool {
    is_value_table(name)
        || group_table_parts(name).is_some()
        || group_name_parts(name, MEMBER_TABLE_PREFIX).is_some()
}

/// The names a group's table gives its parts' columns: each column's
/// name, followed by `_` and its place in the group, from 1, where two
/// parts share it.
pub fn group_key_parts(parts: &[(String, String)]) -> Vec<String> {
    parts
        .iter()
        .enumerate()
        .map(|(at, (_, column))| {
            if parts.iter().filter(|(_, c)| c == column).count() > 1 {
                format!("{column}_{}", at + 1)
            } else {
                column.clone()
            }
        })
        .collect()
}

/// The key of a group's table: its one part's column, or its parts'
/// columns folded as a key of several columns is.
pub fn group_key(parts: &[(String, String)]) -> String {
    match group_key_parts(parts).as_slice() {
        [one] => one.clone(),
        several => folded_key(several),
    }
}

/// A group as a message names it: `t.c` for one part, `(t.c, u.d)` for
/// several, in the order the query writes them.
pub fn group_shown(parts: &[(String, String)]) -> String {
    let written: Vec<String> = parts
        .iter()
        .map(|(table, column)| format!("{table}.{column}"))
        .collect();
    match written.as_slice() {
        [one] => one.clone(),
        several => columns_text(several),
    }
}

/// The prefix of a table's hidden time column.
const DERIVED_TIME_PREFIX: &str = "__kumo_time_";

/// The hidden column holding a table's time where its time column is no
/// timestamp of its own (`sdm-schema`'s `derive`): the prefix, then the
/// hexadecimal of the UTF-8 of the time column as the caller wrote it
/// (`date_id.date`, or a column's name).
pub fn derived_time(written: &str) -> String {
    format!("{DERIVED_TIME_PREFIX}{}", hex(written))
}

/// The time column a [`derived_time`] column was made from.
fn derived_time_parts(name: &str) -> Option<String> {
    unhex(name.strip_prefix(DERIVED_TIME_PREFIX)?)
}

/// The time column as the caller wrote it (`order_id.order_date`) where
/// `name` is a [`derived_time`] column; none for any other name.
pub fn derived_time_written(name: &str) -> Option<String> {
    derived_time_parts(name)
}

/// A table's size feature where it is a table of values: how many member
/// rows hold the value.
pub const VALUE_ROWS: &str = "__kumo_rows";
/// A table of values' time column: the earliest time of a member row
/// holding the value.
pub const VALUE_FIRST: &str = "__kumo_first";

// --- Query: made as a query is planned ----------------------------------------

/// What separates the parts of a reference's column
/// ([`reference_column`]): no column name holds it.
const REFERENCE: char = '\u{1f}';

/// The column the rows of a reference's home table carry for `column` of
/// the table it reaches, read along the path of the plan's reference
/// `index` (`plan::Plan::references`).
pub fn reference_column(index: usize, column: &str) -> String {
    format!("{REFERENCE}r{index}{REFERENCE}{column}")
}

/// What a [`reference_column`] was made from; none for a column of the
/// table's own.
fn reference_parts(name: &str) -> Option<Hidden> {
    let rest = name.strip_prefix(REFERENCE)?;
    let (index, column) = rest.strip_prefix('r')?.split_once(REFERENCE)?;
    Some(Hidden::Reference {
        index: index.parse().ok()?,
        column: column.to_owned(),
    })
}

const LAG_PREFIX: &str = "__kumo_arl";
const LAG_SUFFIX: &str = "__";

/// The column of a lagged target `k` windows before the one just before
/// the anchor: `__kumo_arl0__` that window itself.
pub fn lag(k: u64) -> String {
    format!("{LAG_PREFIX}{k}{LAG_SUFFIX}")
}

// --- Request: made as a request is written ------------------------------------

/// The column of every table that names the example a row belongs to.
pub const INSTANCE_ID: &str = "instance_id";
/// The name the request's table of examples goes by, as a refusal of one
/// of its cells names it (the reference's `_serialize_frame`).
pub const INSTANCE_TABLE: &str = "instance_table";
/// The instance table's label column, whatever the question was.
pub const TARGET: &str = "TARGET";
/// The key a related table without one of its own is given.
pub const NODE_ID: &str = "__node_id";
/// The instance table's column holding each example's anchor time.
pub const ANCHOR_TIME: &str = "__kumo_anchor_time";
/// The prefix of the instance table's columns naming each example's
/// entity ([`entity_reference`]).
const ENTITY_REFERENCE: &str = "__kumo_entity_ref";
/// The prefix of the copy of a table's key a request writes where that key
/// is also the table's link to another (a one-to-one extension table).
const LINK_COPY: &str = "__kumo_link_";
/// The prefix of the column a request writes on a table of values holding
/// a grouping column's values as a feature ([`group_attribute`]).
const GROUP_ATTRIBUTE: &str = "__kumo_group_";
/// The names the wire gives its own columns, which a column of the data
/// may not take (the client's `_RESERVED`).
pub const WIRE_RESERVED: [&str; 2] = [INSTANCE_ID, ANCHOR_TIME];

/// The instance table's `n`th column naming each example's entity.
pub fn entity_reference(n: usize) -> String {
    format!("{ENTITY_REFERENCE}_{n}")
}

/// Whether `name` is a column naming each example's entity, numbered or
/// made unique ([`entity_reference`]).
pub fn is_entity_reference(name: &str) -> bool {
    name.starts_with(ENTITY_REFERENCE)
}

/// The copy of the key `column` a request writes where that key is also
/// its table's link to another.
pub fn link_copy(column: &str) -> String {
    format!("{LINK_COPY}{column}")
}

/// The column a request writes on a table of values for its grouping
/// column `column`: the same values as the table's key, which is sent as an
/// identifier only, as a feature of the column's own semantic type.
pub fn group_attribute(column: &str) -> String {
    format!("{GROUP_ATTRIBUTE}{column}")
}

// --- Read: the provider protocol -------------------------------------------

/// The column of a `neighbors` or `lookup` result naming the seed each row
/// answers, by its batch position: the reference's own name.
pub const BATCH_COLUMN: &str = "__kumo_batch__";
/// The column of a `lookup` result counting the rows that hold the seed's
/// key: the reference's own name. A dialect may leave it out of an answer
/// whose seeds say the count is not read
/// ([`crate::data::SEED_COUNT_UNREAD`]) or that the source enforces the
/// key unique ([`crate::data::SEED_KEY_UNIQUE`]), each key then held by
/// one row.
pub const MATCHES_COLUMN: &str = "__kumo_matches__";

// --- Back to the caller's names --------------------------------------------

/// What a name the core made was made from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hidden {
    /// A key of several columns, by its columns ([`folded_key`]).
    FoldedKey(Vec<String>),
    /// A table of the values of `table.column` ([`value_table`]).
    ValueTable { table: String, column: String },
    /// The table of a group across tables, by its parts ([`group_table`]).
    GroupTable(Vec<(String, String)>),
    /// A group's membership table, by the group's parts ([`member_table`]).
    MemberTable(Vec<(String, String)>),
    /// A column read along a reference's path ([`reference_column`]).
    Reference { index: usize, column: String },
    /// A lagged target ([`lag`]).
    Lag(u64),
    /// A column naming each example's entity ([`entity_reference`]).
    EntityReference(usize),
    /// The copy of a key that is also a link ([`link_copy`]).
    LinkCopy(String),
    /// A table's time, by the time column as written ([`derived_time`]).
    DerivedTime(String),
}

/// What `name` was made from, where the core made it and it still reads
/// back; none for any other name, and for a folded key named by its digest.
pub fn decode(name: &str) -> Option<Hidden> {
    if let Some(columns) = folded_columns(name) {
        return Some(Hidden::FoldedKey(columns));
    }
    if let Some((table, column)) = value_table_parts(name) {
        return Some(Hidden::ValueTable { table, column });
    }
    if let Some(parts) = group_table_parts(name) {
        return Some(Hidden::GroupTable(parts));
    }
    if let Some(parts) = group_name_parts(name, MEMBER_TABLE_PREFIX) {
        return Some(Hidden::MemberTable(parts));
    }
    if let Some(written) = derived_time_parts(name) {
        return Some(Hidden::DerivedTime(written));
    }
    if let Some(hidden) = reference_parts(name) {
        return Some(hidden);
    }
    if let Some(k) = name
        .strip_prefix(LAG_PREFIX)
        .and_then(|rest| rest.strip_suffix(LAG_SUFFIX))
        .and_then(|k| k.parse().ok())
    {
        return Some(Hidden::Lag(k));
    }
    if let Some(n) = name
        .strip_prefix(ENTITY_REFERENCE)
        .and_then(|rest| rest.strip_prefix('_'))
        .and_then(|n| n.parse().ok())
    {
        return Some(Hidden::EntityReference(n));
    }
    name.strip_prefix(LINK_COPY)
        .map(|column| Hidden::LinkCopy(column.to_owned()))
}

/// A table as a message names it: a table of values as the values of the
/// column it holds, never by its internal name; any other as itself.
pub fn shown_table(name: &str) -> String {
    match decode(name) {
        Some(Hidden::ValueTable { table, column }) => format!("values of {table}.{column}"),
        Some(Hidden::GroupTable(parts)) => format!("groups of {}", group_shown(&parts)),
        Some(Hidden::MemberTable(parts)) => {
            format!("members of the groups of {}", group_shown(&parts))
        }
        _ => name.to_owned(),
    }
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

/// `text` with every hidden name it holds written as the caller's, so no
/// message shows one: each table of values, and each group's two tables,
/// as [`shown_table`] writes it, and its key column (`<table of
/// values>.<column>`) as the column it holds the values of, a group's as
/// the group; then each folded key as its columns, `(a, b)`
/// (`composite-keys.md`, point 10), so a table of values over a folded
/// key reads `t.(a, b)`, and a key of one column as that column
/// (`date-keys.md`). A folded key named by its digest is shown as it is.
pub fn shown(text: &str) -> String {
    folded_keys_shown(&value_tables_shown(&group_tables_shown(
        &derived_times_shown(text),
    )))
}

/// `text` with each group's table and membership table written as
/// [`shown_table`] writes them, and a group's key (`<table>.<key>`) as
/// the group ([`group_shown`]).
fn group_tables_shown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((at, prefix)) = [GROUP_TABLE_PREFIX, MEMBER_TABLE_PREFIX]
        .iter()
        .filter_map(|prefix| rest.find(prefix).map(|at| (at, prefix.len())))
        .min()
    {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        let end = prefix
            + tail[prefix..]
                .find(|c: char| !(c.is_ascii_hexdigit() || c == '_'))
                .unwrap_or(tail.len() - prefix);
        let name = &tail[..end];
        rest = &tail[end..];
        match decode(name) {
            Some(Hidden::GroupTable(parts)) => {
                match rest.strip_prefix(&format!(".{}", group_key(&parts))) {
                    Some(after) => {
                        out.push_str(&group_shown(&parts));
                        rest = after;
                    }
                    None => out.push_str(&shown_table(name)),
                }
            }
            Some(Hidden::MemberTable(_)) => out.push_str(&shown_table(name)),
            _ => out.push_str(name),
        }
    }
    out.push_str(rest);
    out
}

/// `text` with each hidden time column ([`derived_time`]) written as the
/// time column it was made from.
fn derived_times_shown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(DERIVED_TIME_PREFIX) {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        let end = DERIVED_TIME_PREFIX.len()
            + tail[DERIVED_TIME_PREFIX.len()..]
                .find(|c: char| !c.is_ascii_hexdigit())
                .unwrap_or(tail.len() - DERIVED_TIME_PREFIX.len());
        match derived_time_parts(&tail[..end]) {
            Some(written) => out.push_str(&written),
            None => out.push_str(&tail[..end]),
        }
        rest = &tail[end..];
    }
    out.push_str(rest);
    out
}

fn value_tables_shown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(VALUE_TABLE_PREFIX) {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        let end = VALUE_TABLE_PREFIX.len()
            + tail[VALUE_TABLE_PREFIX.len()..]
                .find(|c: char| !(c.is_ascii_hexdigit() || c == '_'))
                .unwrap_or(tail.len() - VALUE_TABLE_PREFIX.len());
        let name = &tail[..end];
        rest = &tail[end..];
        match value_table_parts(name) {
            Some((table, column)) => {
                let key = format!(".{column}");
                if let Some(after) = rest.strip_prefix(&key) {
                    out.push_str(&format!("{table}.{column}"));
                    rest = after;
                } else {
                    out.push_str(&format!("values of {table}.{column}"));
                }
            }
            None => out.push_str(name),
        }
    }
    out.push_str(rest);
    out
}

fn folded_keys_shown(text: &str) -> String {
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
        match folded_parts(name) {
            Some(columns) => {
                // A key folded alone reads as its column (`date-keys.md`).
                match columns.as_slice() {
                    [column] => out.push_str(column),
                    _ => out.push_str(&columns_text(&columns)),
                }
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

fn shown_fields(fields: &mut std::collections::BTreeMap<String, Detail>) {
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

/// `warning` with every hidden name it holds shown as the caller's
/// ([`shown`]).
pub fn shown_warning(mut warning: CoreWarning) -> CoreWarning {
    warning.message = shown(&warning.message);
    shown_fields(&mut warning.fields);
    warning
}

/// `error`, and the errors it was raised from, with every hidden name it
/// holds shown as the caller's ([`shown`]); but a refusal of the caller's
/// own names for taking the core's prefix, which names only the caller's
/// and is shown as they wrote them, so `__kumo_key_61_62` is never read as
/// a key `(a, b)`.
pub fn shown_error(mut error: CoreError) -> CoreError {
    if matches!(
        error.sentence,
        crate::Sentence::ReservedName | crate::Sentence::ReservedNames
    ) {
        return error;
    }
    error.message = shown(&error.message);
    shown_fields(&mut error.fields);
    if let Some(cause) = error.cause.take() {
        error.cause = Some(Box::new(shown_error(*cause)));
    }
    error
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    #[test]
    fn a_folded_key_reads_back_as_its_columns() {
        let key = texts(&["offer_id", "product_id"]);
        let name = folded_key(&key);
        assert_eq!(name, "__kumo_key_6f666665725f6964_70726f647563745f6964");
        assert_eq!(decode(&name), Some(Hidden::FoldedKey(key)));
    }

    #[test]
    fn a_long_folded_key_is_a_digest_and_reads_back_as_nothing() {
        let key = vec!["a".repeat(60), "b".repeat(60)];
        let name = folded_key(&key);
        assert!(name.len() <= FOLDED_NAME_MOST);
        assert!(name.starts_with("__kumo_key_digest_"));
        assert_eq!(folded_key(&key), name);
        assert_eq!(decode(&name), None);
    }

    #[test]
    fn a_message_names_a_table_of_values_by_the_callers_column() {
        let name = value_table("customers", "city");
        assert_eq!(name, "__kumo_values_637573746f6d657273_63697479");
        assert_eq!(shown_table(&name), "values of customers.city");
        assert_eq!(shown_table("customers"), "customers");
        assert_eq!(
            shown(&format!(
                "Entity '{name}.city' cannot reach '{name}' from 'orders'."
            )),
            "Entity 'customers.city' cannot reach 'values of customers.city' from 'orders'."
        );
        assert_eq!(shown("nothing hidden here"), "nothing hidden here");
    }

    #[test]
    fn a_message_shows_a_folded_key_by_its_columns_and_a_digest_as_it_is() {
        let name = folded_key(&["offer_id".into(), "product_id".into()]);
        assert_eq!(
            shown(&format!("route lines.{name} -> offers.{name}.")),
            "route lines.(offer_id, product_id) -> offers.(offer_id, product_id)."
        );
        let digest = folded_key(&["a".repeat(60), "b".repeat(60)]);
        assert_eq!(shown(&digest), digest);
    }

    /// A message shows a key of one column, folded alone as a date key is,
    /// as that column.
    ///
    /// Assumptions:
    /// - The folded name is made of the column's own name, not a digest.
    #[test]
    fn a_message_shows_a_folded_key_of_one_column_as_that_column() {
        let name = folded_key(&["snapshot".into()]);
        assert_eq!(
            shown(&format!(
                "No link of the schema joins balances.{name} and events.event_id."
            )),
            "No link of the schema joins balances.snapshot and events.event_id."
        );
    }

    #[test]
    fn a_refusal_of_the_callers_reserved_name_shows_it_as_written() {
        let name = folded_key(&["a".into(), "b".into()]);
        let error = CoreError::new(crate::Sentence::ReservedName, "reserved").with_field(
            "reserved",
            Detail::List(vec![Scalar::Utf8(format!("t.{name}"))]),
        );
        assert_eq!(shown_error(error.clone()), error);
    }

    #[test]
    fn a_table_of_values_over_a_folded_key_shows_the_keys_columns() {
        let key = folded_key(&["a".into(), "b".into()]);
        let table = value_table("lines", &key);
        assert_eq!(shown(&format!("'{table}'")), "'values of lines.(a, b)'");
        assert_eq!(shown(&format!("'{table}.{key}'")), "'lines.(a, b)'");
    }

    /// The two tables of a group across tables read back as the group's
    /// parts; a message shows the group's table and its key as the group,
    /// its membership table by the group.
    ///
    /// Assumptions:
    /// - Two parts, the customer's gender and the promotion's ID, whose
    ///   key is their columns folded.
    #[test]
    fn a_group_s_tables_read_back_as_its_parts() {
        let parts = vec![
            ("customers".to_owned(), "gender".to_owned()),
            ("promotions".to_owned(), "promotion_id".to_owned()),
        ];
        let (table, members) = (group_table(&parts), member_table(&parts));
        assert_eq!(decode(&table), Some(Hidden::GroupTable(parts.clone())));
        assert_eq!(decode(&members), Some(Hidden::MemberTable(parts.clone())));
        assert!(is_core_table(&table) && is_core_table(&members));
        assert!(!is_core_table("customers"));
        let key = group_key(&parts);
        assert_eq!(key, folded_key(&texts(&["gender", "promotion_id"])));
        assert_eq!(
            shown(&format!(
                "You are predicting for each value of {table}.{key}."
            )),
            "You are predicting for each value of (customers.gender, promotions.promotion_id)."
        );
        assert_eq!(
            shown(&format!("'{table}' and '{members}'")),
            "'groups of (customers.gender, promotions.promotion_id)' and 'members of the \
             groups of (customers.gender, promotions.promotion_id)'"
        );
    }

    /// A group's parts are held under their columns' names, each followed
    /// by its place where two parts share a name; a group of one part is
    /// keyed by its column and shown as it.
    ///
    /// Assumptions:
    /// - Customers and stores each have a `name`.
    #[test]
    fn a_group_s_parts_sharing_a_name_take_their_places() {
        let parts = vec![
            ("customers".to_owned(), "name".to_owned()),
            ("stores".to_owned(), "name".to_owned()),
            ("stores".to_owned(), "city".to_owned()),
        ];
        assert_eq!(group_key_parts(&parts), ["name_1", "name_2", "city"]);
        let one = vec![("customers".to_owned(), "gender".to_owned())];
        assert_eq!(group_key(&one), "gender");
        assert_eq!(
            shown(&format!("{}.gender", group_table(&one))),
            "customers.gender"
        );
    }

    #[test]
    fn every_made_name_reads_back_as_what_it_was_made_from() {
        assert_eq!(
            decode(&value_table("customers", "city")),
            Some(Hidden::ValueTable {
                table: "customers".into(),
                column: "city".into(),
            })
        );
        assert!(is_value_table(&value_table("t", "c")));
        assert_eq!(
            decode(&reference_column(2, "city")),
            Some(Hidden::Reference {
                index: 2,
                column: "city".into(),
            })
        );
        assert_eq!(lag(0), "__kumo_arl0__");
        assert_eq!(decode(&lag(12)), Some(Hidden::Lag(12)));
        assert_eq!(entity_reference(1), "__kumo_entity_ref_1");
        assert_eq!(
            decode(&entity_reference(1)),
            Some(Hidden::EntityReference(1))
        );
        assert!(is_entity_reference(&entity_reference(0)));
        assert_eq!(link_copy("id"), "__kumo_link_id");
        assert_eq!(
            decode(&link_copy("id")),
            Some(Hidden::LinkCopy("id".into()))
        );
        assert_eq!(decode("city"), None);
        assert_eq!(decode(BATCH_COLUMN), None);
    }
}
