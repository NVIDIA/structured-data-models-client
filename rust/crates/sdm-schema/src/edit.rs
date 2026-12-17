// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The schema's edit semantics: an edit to a schema
//! the core described, checked and made as the reference client's setters
//! check and make it on a table that stays in its source
//! (`Column.__setattr__`, `_TableShape.__setattr__`,
//! `SourceTable.__delitem__`, `Schema.__setattr__` and the relationships'
//! list), with the helpers they call (`_mark_as_key`, `_release_as_key`,
//! `_adopt_as_time_column`, `_stay_a_key_if_the_schema_joins_on_this`,
//! `_check_key`, `_adopt_key`, `_check_time_column`, `_settle`,
//! `_check_relationships`, `_require_joinable`, `_mark_key_columns`).
//!
//! A refusal is the reference's at the assignment: `INVALID_REQUEST`
//! naming the field, before anything of the schema changes. The host
//! passes every edit it is given, a value no contract type holds as
//! [`Given::Unreadable`], which is refused as the reference refuses a
//! value it cannot read.
//!
//! The schema edited is the one the host holds, as plain data
//! ([`crate::held`]): a column the source was never asked of is
//! edited by its data type, as the reference's setters edit any column.

use sdm_contract::ops::{
    ColumnRef, DescribedTable, Dtype, Given, SchemaEdit, SourceDescription, Stype, TimeColumns,
};
use sdm_contract::{CoreError, CoreWarning, Detail, Scalar, Sentence};

use crate::assemble::{
    HostTypes, Link, can_identify_part, checked, checked_pairs, empty_key, invalid,
    key_cannot_identify, key_not_names, mark_keys, meaning_not_carried, name_each_other, no_column,
    no_table, once, read_exact_numbers, sorted_names, time_column_not_a_name, two_ways, with_given,
};

/// The meanings a caller may assign a column, by the text it gives
/// (`SEMANTIC_TYPES`): the language's, but `image` and `unsupported`.
const SEMANTIC_TYPES: [(&str, Stype); 7] = [
    ("ID", Stype::Id),
    ("categorical", Stype::Categorical),
    ("multicategorical", Stype::Multicategorical),
    ("numerical", Stype::Numerical),
    ("sequence", Stype::Sequence),
    ("text", Stype::Text),
    ("timestamp", Stype::Timestamp),
];

/// Whether a column of a data type can mean a semantic type, as the
/// language answers it (`Stype.supports_dtype`); the caller, which holds
/// the language, passes it.
pub type Supports<'a> = &'a dyn Fn(Stype, Dtype) -> bool;

/// An edit made: the schema with it, the column whose meaning it assigned
/// (`stype_declared`), and the warnings the reference gives as it makes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edited {
    pub description: SourceDescription,
    pub declared: Option<ColumnRef>,
    pub warnings: Vec<CoreWarning>,
}

/// `description` with `edit` made, as the reference's setters make it, or
/// the reference's refusal of it at the assignment (`INVALID_REQUEST`,
/// naming the field, and the table and column where it names them).
/// `description` with `edit` made, as the reference's setters make it, or
/// the reference's refusal of it at the assignment (`INVALID_REQUEST`,
/// naming the field, and the table and column where it names them); each
/// column's data type read by the name the host gave it (`types`),
/// as the setters read a column's `dtype`: a meaning or key checked against
/// it, a name no data type has let through, a link's two columns joined by
/// their names' families, and a refusal quoting the name.
pub fn edit(
    mut description: SourceDescription,
    edit: &SchemaEdit,
    supports: Supports<'_>,
    types: &HostTypes,
) -> Result<Edited, CoreError> {
    let mut declared = None;
    let old_links = description.links.clone();
    let mut state = crate::refine::state(&description);
    let mut warnings = Vec::new();
    match edit {
        SchemaEdit::Infer { candidate, links } => {
            let candidate = crate::held::read_frame(candidate.clone(), true)?.description;
            crate::refine::infer(&mut description, &mut state, &candidate, *links, types)?;
        }
        SchemaEdit::RemoveTable { table } => {
            let at = table_at(&description, table, "table")?;
            description.tables.remove(at);
            description
                .links
                .retain(|link| !link.iter().any(|column| &column.table == table));
            state.key_declared.remove(table);
            state.time_declared.remove(table);
            state.unknown_tables.remove(table);
            state.times.remove(table);
        }
        SchemaEdit::AddLink { link } => {
            if crate::fold::is_composite(link) {
                let kept = checked_pairs(&description.tables, link, types)?;
                if !state.composite_links.contains(&kept) {
                    state.composite_links.push(kept);
                }
                return finish(description, state, old_links, edit, declared, warnings);
            }
            if let Some((whole, said)) = crate::fold::whole_key(&description.tables, link) {
                match crate::fold::settled(&description.tables, &whole) {
                    Ok(kept) => {
                        if !state.composite_links.contains(&kept) {
                            state.composite_links.push(kept);
                            warnings.push(said);
                        }
                    }
                    Err(Some(left_out)) => warnings.push(left_out),
                    Err(None) => {}
                }
                return finish(description, state, old_links, edit, declared, warnings);
            }
            checked(&description.tables, link, types)?;
            if !description.links.contains(link) {
                if description
                    .links
                    .iter()
                    .any(|old| old.first() == link.first())
                {
                    return Err(CoreError::new(
                        Sentence::SchemaRefinement,
                        "a foreign-key column already has a different relationship",
                    )
                    .with_field(
                        "reason",
                        Detail::text("a foreign-key column already has a different relationship"),
                    ));
                }
                description.links.push(link.clone());
                state.links.push(sdm_contract::ops::LinkOrigin {
                    link: link.clone(),
                    origin: sdm_contract::ops::InferenceOrigin::Declared,
                });
            }
        }
        SchemaEdit::RemoveLink { link } => {
            let absent = || {
                CoreError::new(
                    Sentence::SchemaRefinement,
                    "the relationship is not present",
                )
                .with_field("reason", Detail::text("the relationship is not present"))
            };
            if crate::fold::is_composite(link) {
                let at = state
                    .composite_links
                    .iter()
                    .position(|old| crate::fold::same_pairs(old, link))
                    .ok_or_else(absent)?;
                state.composite_links.remove(at);
            } else {
                let at = description
                    .links
                    .iter()
                    .position(|old| old == link)
                    .ok_or_else(absent)?;
                description.links.remove(at);
            }
        }
        SchemaEdit::Check {} => {
            mark_keys(&mut description);
            for table in &description.tables {
                for column in &table.columns {
                    if types.is_unknown(&table.name, &column.name) {
                        continue;
                    }
                    check_compatibility(
                        &table.name,
                        &column.name,
                        types.name(&table.name, &column.name, column.dtype),
                        column.stype,
                        supports,
                        "stype",
                    )?;
                }
            }
            crate::assemble::check_links(&description, types)?;
        }
        SchemaEdit::PrimaryKey { table, key } => {
            primary_key(&mut description, table, key, types)?;
            state.key_declared.insert(table.clone());
            // A key of several columns is linked to by each table holding
            // every one of its columns by name (`composite-keys.md`, point
            // 6), as a schema built with that key is.
            let mut found = Vec::new();
            for link in crate::fold::links_by_name(&description.tables) {
                let (_, referenced) = crate::fold::ends(&link);
                if &referenced[0].table != table {
                    continue;
                }
                if let Ok(kept) = crate::fold::settled(&description.tables, &link)
                    && !state.composite_links.contains(&kept)
                {
                    state.composite_links.push(kept.clone());
                    found.push(kept);
                }
            }
            // A column of a link of several columns refers through it: a
            // link of its own that a name guessed is dropped, as a schema
            // built with the key never guesses one. A declared one stays.
            let covered: std::collections::BTreeSet<(&str, &str)> = found
                .iter()
                .flat_map(|link| crate::fold::ends(link).0)
                .map(|c| (c.table.as_str(), c.column.as_str()))
                .collect();
            let guessed = |link: &Vec<ColumnRef>| {
                covered.contains(&(link[0].table.as_str(), link[0].column.as_str()))
                    && state.links.iter().any(|origin| {
                        &origin.link == link
                            && origin.origin == sdm_contract::ops::InferenceOrigin::Inferred
                    })
            };
            let dropped: Vec<Vec<ColumnRef>> = description
                .links
                .iter()
                .filter(|l| guessed(l))
                .cloned()
                .collect();
            description.links.retain(|l| !dropped.contains(l));
            state.links.retain(|origin| !dropped.contains(&origin.link));
            warnings.extend(crate::fold::read(&found));
            // No link is left pointing at a column neither the key nor unique.
            crate::assemble::check_links(&description, types)?;
        }
        SchemaEdit::EndTimeColumn { table, column } => {
            declared = end_time_column(&mut description, table, column, supports, types)?;
        }
        SchemaEdit::UniqueColumns { table, columns } => {
            let at = table_at(&description, table, "unique_columns")?;
            let shape = &description.tables[at];
            let names = match columns {
                Given::Unreadable | Given::Spelled(_) => {
                    return Err(crate::assemble::columns_not_names(
                        table,
                        "unique_columns",
                        columns.spelled(),
                        &columns_of(shape),
                    ));
                }
                Given::Value(None) => &[][..],
                Given::Value(Some(names)) => names.as_slice(),
            };
            let unique = crate::assemble::unique_columns_of(shape, names, "unique_columns")?;
            description.tables[at].unique_columns = unique;
            crate::assemble::check_links(&description, types)?;
        }
        SchemaEdit::TimeColumn { table, column } => {
            declared = time_column(&mut description, table, column, supports, types)?;
            state.time_declared.insert(table.clone());
        }
        SchemaEdit::Stype {
            table,
            column,
            stype,
        } => {
            stype_of(&mut description, table, column, stype, supports, types)?;
            if description
                .tables
                .iter()
                .any(|t| &t.name == table && t.time_column.as_ref() == Some(column))
                || state
                    .times
                    .get(table)
                    .is_some_and(|choice| choice.column.as_ref() == Some(column))
            {
                state.time_declared.insert(table.clone());
            }
            declared = Some(ColumnRef {
                table: table.clone(),
                column: column.clone(),
            });
        }
        SchemaEdit::LeaveOut { table, column } => leave_out(&mut description, table, column)?,
        SchemaEdit::Relationships { links } => {
            let whole;
            (warnings, whole) = relationships(&mut description, links, types)?;
            for kept in whole {
                if !state.composite_links.contains(&kept) {
                    state.composite_links.push(kept);
                }
            }
            state.links = description
                .links
                .iter()
                .map(|link| sdm_contract::ops::LinkOrigin {
                    link: link.clone(),
                    origin: sdm_contract::ops::InferenceOrigin::Declared,
                })
                .collect();
        }
    }
    finish(description, state, old_links, edit, declared, warnings)
}

/// The edit's end: the end times held, the inference retained and the
/// time columns settled where the links changed.
fn finish(
    mut description: SourceDescription,
    mut state: sdm_contract::ops::SchemaInference,
    old_links: Vec<Link>,
    edit: &SchemaEdit,
    declared: Option<ColumnRef>,
    warnings: Vec<CoreWarning>,
) -> Result<Edited, CoreError> {
    validate_end_times(&description)?;
    crate::refine::retain(&description, &mut state);
    if old_links != description.links || matches!(edit, SchemaEdit::Infer { .. }) {
        crate::refine::settle(&mut description, &state);
        mark_keys(&mut description);
    }
    // Plain validation must not claim to reconstruct missing historical state.
    if description.inference.is_some() || !matches!(edit, SchemaEdit::Check {}) {
        description.inference = Some(state);
    }
    Ok(Edited {
        description,
        declared,
        warnings,
    })
}

/// The table the schema names `name`, or the reference's refusal of a
/// table it does not hold (`schema[name]`).
fn table_at(description: &SourceDescription, name: &str, field: &str) -> Result<usize, CoreError> {
    description
        .tables
        .iter()
        .position(|t| t.name == name)
        .ok_or_else(|| {
            no_table(
                name,
                field,
                description.tables.iter().map(|t| t.name.as_str()),
            )
        })
}

/// The names of `table`'s columns, in its order.
fn columns_of(table: &DescribedTable) -> Vec<&str> {
    table.columns.iter().map(|c| c.name.as_str()).collect()
}

/// The column of `table` named `name`, or the reference's refusal of a
/// column the table does not hold (`_check_column`).
fn column_at(table: &DescribedTable, name: &str, field: &str) -> Result<usize, CoreError> {
    table
        .columns
        .iter()
        .position(|c| c.name == name)
        .ok_or_else(|| no_column(&table.name, name, field, &columns_of(table)))
}

fn named(refused: CoreError, table: &str, column: &str) -> CoreError {
    refused
        .with_field("table", Detail::text(table))
        .with_field("column", Detail::text(column))
}

/// `schema[table].primary_key = key` (`_TableShape.__setattr__`): `None`
/// clears it, the table's repeated keys counted as none, and the schema
/// gives the columns it no longer joins on back what they meant; a key is
/// held to `_check_key` (not empty; each column the table's, able to
/// identify a row, and not its time column), its columns marked as
/// identifiers, its repeats uncounted (a table in its source is counted by
/// `Schema.from_source` only), and the schema's marks derived again.
fn primary_key(
    description: &mut SourceDescription,
    table: &str,
    key: &Given<Option<Vec<String>>>,
    types: &HostTypes,
) -> Result<(), CoreError> {
    let at = table_at(description, table, "primary_key")?;
    let names = match key {
        Given::Unreadable | Given::Spelled(_) => {
            return Err(key_not_names(table, "primary_key", key.spelled()));
        }
        Given::Value(None) => {
            let shape = &mut description.tables[at];
            shape.duplicate_keys = Some(Scalar::UInt64(0));
            shape.primary_key = Vec::new();
            mark_keys(description);
            return Ok(());
        }
        Given::Value(Some(names)) => names,
    };
    let shape = &description.tables[at];
    if names.is_empty() {
        return Err(empty_key(table, "primary_key"));
    }
    for name in names {
        let column = &shape.columns[column_at(shape, name, "primary_key")?];
        // A column named by no data type the old client knows, which its
        // checks let through (`supports_dtype`).
        if !types.is_unknown(table, name) && !can_identify_part(column, names.len()) {
            return Err(key_cannot_identify(
                table,
                name,
                types.name(table, name, column.dtype),
                "primary_key",
            ));
        }
    }
    let shape = &mut description.tables[at];
    shape.primary_key.clone_from(names);
    shape.duplicate_keys = None;
    mark_keys(description);
    Ok(())
}

/// `schema[table].time_column = column` (`_TableShape.__setattr__`):
/// `None` clears it and changes nothing else; a column is held to
/// `_check_time_column` (the table's, not part of its key) and assigned
/// `timestamp` as `schema[table][column].stype = 'timestamp'` assigns it
/// (its meaning one its values can carry, then the caller's choice,
/// adopted as the time column where the table has none, the schema's marks
/// derived again), then named. The column assigned its meaning, if any.
fn time_column(
    description: &mut SourceDescription,
    table: &str,
    column: &Given<Option<TimeColumns>>,
    supports: Supports<'_>,
    types: &HostTypes,
) -> Result<Option<ColumnRef>, CoreError> {
    let at = table_at(description, table, "time_column")?;
    let names = match column {
        Given::Unreadable | Given::Spelled(_) => {
            return Err(time_column_not_a_name(
                table,
                "time_column",
                column.spelled(),
                &columns_of(&description.tables[at]),
            ));
        }
        Given::Value(None) => &[][..],
        Given::Value(Some(columns)) => columns.names(),
    };
    let Some((name, later)) = names.split_first() else {
        description.tables[at].time_column = None;
        description.tables[at].later_time_columns.clear();
        return Ok(None);
    };
    // Each later one a column of the table read as a time; a name given
    // twice is taken once.
    let mut held: Vec<String> = Vec::new();
    for column in later {
        if column == name || held.contains(column) {
            continue;
        }
        assign(
            description,
            at,
            column,
            Stype::Timestamp,
            supports,
            "time_column",
            types,
        )?;
        held.push(column.clone());
    }
    description.tables[at].later_time_columns = held;
    column_at(&description.tables[at], name, "time_column")?;
    let shape = &description.tables[at];
    // The key may be the time column: the run reads a copy of it as the
    // time (`sdm_schema::derive`), and it stays the key.
    if shape.primary_key == [name.clone()] {
        description.tables[at].time_column = Some(name.clone());
        return Ok(None);
    }
    // Whole numbers written `YYYYMMDD` keep what they mean; the run reads
    // them as dates (`sdm_schema::derive`).
    if shape
        .columns
        .iter()
        .any(|c| c.name == *name && crate::derive::whole_numbers(c.dtype))
    {
        description.tables[at].time_column = Some(name.clone());
        return Ok(None);
    }
    assign(
        description,
        at,
        name,
        Stype::Timestamp,
        supports,
        "time_column",
        types,
    )?;
    description.tables[at].time_column = Some(name.clone());
    Ok(Some(ColumnRef {
        table: table.to_owned(),
        column: name.clone(),
    }))
}

/// End roles are declarations, never inferred start times.
fn end_time_column(
    description: &mut SourceDescription,
    table: &str,
    column: &Given<Option<String>>,
    supports: Supports<'_>,
    types: &HostTypes,
) -> Result<Option<ColumnRef>, CoreError> {
    let at = table_at(description, table, "end_time_column")?;
    let Given::Value(name) = column else {
        return Err(end_error("end_time_column must name a column or be null"));
    };
    if let Some(name) = name {
        column_at(&description.tables[at], name, "end_time_column")?;
        if description.tables[at].primary_key.contains(name)
            || description.tables[at].time_column.as_ref() == Some(name)
        {
            return Err(end_error(
                "end_time_column must differ from key and start time",
            ));
        }
    }
    description.tables[at].end_time_column = name.clone();
    if let Some(name) = name {
        assign(
            description,
            at,
            name,
            Stype::Timestamp,
            supports,
            "end_time_column",
            types,
        )?;
    }
    Ok(name.as_ref().map(|name| ColumnRef {
        table: table.into(),
        column: name.clone(),
    }))
}

fn end_error(reason: &str) -> CoreError {
    CoreError::new(Sentence::SchemaRefinement, reason).with_field("reason", Detail::text(reason))
}

pub(crate) fn validate_end_times(description: &SourceDescription) -> Result<(), CoreError> {
    for table in &description.tables {
        if let Some(name) = &table.end_time_column {
            let column = table
                .columns
                .iter()
                .find(|c| &c.name == name)
                .ok_or_else(|| end_error("end_time_column does not exist"))?;
            if table.primary_key.contains(name)
                || table.time_column.as_ref() == Some(name)
                || column.stype != Stype::Timestamp
            {
                return Err(end_error(
                    "end_time_column must be a timestamp distinct from key and start time",
                ));
            }
        }
    }
    Ok(())
}

/// `schema[table][column].stype = stype` (`Column.__setattr__`): the text
/// one of the meanings a caller may assign (`_check_stype`), then
/// [`assign`]ed.
fn stype_of(
    description: &mut SourceDescription,
    table: &str,
    column: &str,
    stype: &Given<String>,
    supports: Supports<'_>,
    types: &HostTypes,
) -> Result<(), CoreError> {
    let at = table_at(description, table, "stype")?;
    column_at(&description.tables[at], column, "stype")?;
    let meaning = declared_stype(table, column, stype)?;
    if meaning != Stype::Timestamp
        && description.tables[at]
            .later_time_columns
            .iter()
            .any(|c| c == column)
    {
        return Err(end_error("a later time column must stay a timestamp"));
    }
    assign(description, at, column, meaning, supports, "stype", types)
}

fn declared_stype(table: &str, column: &str, stype: &Given<String>) -> Result<Stype, CoreError> {
    let meaning = stype.value().and_then(|text| {
        SEMANTIC_TYPES
            .iter()
            .find(|(name, _)| name == text)
            .map(|(_, stype)| *stype)
    });
    let Some(meaning) = meaning else {
        // Not a semantic type (`_check_stype`): the text given, or the
        // host's text of another value, and the types a caller may name.
        let refused = |sentence| {
            named(
                invalid(
                    sentence,
                    "a column's meaning given is not a semantic type",
                    "stype",
                ),
                table,
                column,
            )
            .with_field(
                "stypes",
                sorted_names(SEMANTIC_TYPES.iter().map(|(n, _)| *n)),
            )
        };
        return Err(match stype {
            Given::Value(text) => refused(Sentence::NotASemanticType)
                .with_field("reason", Detail::text("not_a_semantic_type"))
                .with_field("given_text", Detail::text(text)),
            Given::Spelled(text) => {
                with_given(refused(Sentence::NotASemanticTypeGiven), Some(text))
                    .with_field("reason", Detail::text("not_a_semantic_type_spelled"))
            }
            Given::Unreadable => refused(Sentence::NotASemanticTypeUnread),
        });
    };
    Ok(meaning)
}

/// Check one standalone declaration without constructing a synthetic table.
pub fn check_column(
    input: &sdm_contract::ops::CheckColumn,
    supports: Supports<'_>,
) -> Result<(), CoreError> {
    let meaning = if input.validate_stype {
        Some(declared_stype("", &input.name, &input.stype)?)
    } else {
        input.stype.value().and_then(|text| {
            serde_json::from_value::<Stype>(serde_json::Value::String(text.clone())).ok()
        })
    };
    if let (Some(dtype), Some(meaning)) = (&input.dtype, meaning)
        && !(meaning == Stype::Timestamp && input.timestamp_format.is_some())
    {
        check_compatibility("", &input.name, dtype, meaning, supports, "stype")?;
    }
    Ok(())
}

/// A single native compatibility policy shared by assignment and inspection.
fn check_compatibility(
    table: &str,
    column: &str,
    dtype: &str,
    meaning: Stype,
    supports: Supports<'_>,
    field: &str,
) -> Result<(), CoreError> {
    if let Some(known) = crate::held::named_dtype(dtype)
        && !supports(meaning, known)
    {
        let said = SEMANTIC_TYPES
            .iter()
            .find(|(_, stype)| *stype == meaning)
            .map_or("unsupported", |(name, _)| *name);
        return Err(meaning_not_carried(table, column, dtype, said, field));
    }
    Ok(())
}

/// A meaning assigned to a column of the table at `at`
/// (`Column.__setattr__` after `_check_stype`): one its values can carry
/// (`_check_supports_dtype`), then held; a timestamp orders the table if
/// nothing does and the column is not part of its key
/// (`_adopt_as_time_column`); then `ID` forgets what the column meant
/// before it was a key, and any other meaning has the schema mark its
/// keys again (`_stay_a_key_if_the_schema_joins_on_this`).
fn assign(
    description: &mut SourceDescription,
    at: usize,
    column: &str,
    meaning: Stype,
    supports: Supports<'_>,
    field: &str,
    types: &HostTypes,
) -> Result<(), CoreError> {
    let shape = &mut description.tables[at];
    let index = column_at(shape, column, field)?;
    if !types.is_unknown(&shape.name, column)
        && !(meaning == Stype::Timestamp && shape.columns[index].timestamp_format.is_some())
    {
        check_compatibility(
            &shape.name,
            column,
            types.name(&shape.name, column, shape.columns[index].dtype),
            meaning,
            supports,
            field,
        )?;
    }
    shape.columns[index].stype = meaning;
    if meaning == Stype::Timestamp
        && shape.time_column.is_none()
        && shape.end_time_column.as_deref() != Some(column)
        && (!shape.primary_key.iter().any(|k| k == column)
            || crate::fold::folds_alone(shape.columns[index].dtype))
    {
        // A date or timestamp key can also be the time (`date-keys.md`).
        shape.time_column = Some(column.to_owned());
    }
    if meaning == Stype::Id {
        shape.columns[index].stype_before_key = None;
        return Ok(());
    }
    mark_keys(description);
    Ok(())
}

/// `del schema[table][column]` (`SourceTable.__delitem__`): the table's
/// column, and neither its key nor its time column; the links are left as
/// they are.
fn leave_out(
    description: &mut SourceDescription,
    table: &str,
    column: &Given<String>,
) -> Result<(), CoreError> {
    let at = table_at(description, table, "column")?;
    let Given::Value(name) = column else {
        let refused = |sentence| {
            invalid(sentence, "a column named is not its table's", "column")
                .with_field("table", Detail::text(table))
        };
        return Err(match column.spelled() {
            Some(_) => with_given(refused(Sentence::ColumnNotANameGiven), column.spelled())
                .with_field("reason", Detail::text("column_not_a_name"))
                .with_field("columns", sorted_names(columns_of(&description.tables[at]))),
            None => refused(Sentence::ColumnNotAName),
        });
    };
    let shape = &mut description.tables[at];
    let index = column_at(shape, name, "column")?;
    if shape.primary_key.contains(name) {
        return Err(named(
            invalid(
                Sentence::LeftOutKey,
                "a column left out is its table's primary key",
                "column",
            ),
            table,
            name,
        )
        .with_field("reason", Detail::text("left_out_key")));
    }
    if shape.time_column.as_deref() == Some(name.as_str())
        || shape.later_time_columns.contains(name)
    {
        return Err(named(
            invalid(
                Sentence::LeftOutTimeColumn,
                "a column left out is its table's time column",
                "column",
            ),
            table,
            name,
        )
        .with_field("reason", Detail::text("left_out_time_column")));
    }
    shape.columns.remove(index);
    Ok(())
}

/// `schema.relationships = links`, or the list edited
/// (`Schema.__setattr__`, `_Links`): each link one the schema can join
/// (`_check_relationships`), a column of exact numbers read as the links
/// read it ([`read_exact_numbers`]), the links each once in their order, the
/// warnings of two tables naming each other and of one table reaching
/// another through several columns, and the schema's marks derived again.
fn relationships(
    description: &mut SourceDescription,
    links: &[Given<Vec<ColumnRef>>],
    types: &HostTypes,
) -> Result<(Vec<CoreWarning>, Vec<Link>), CoreError> {
    // Each column of exact numbers read as the links given read it, before
    // they are checked; a refusal leaves the schema as it was.
    let readable: Vec<Link> = links
        .iter()
        .filter_map(|link| link.value().cloned())
        .collect();
    read_exact_numbers(&mut description.tables, &readable);
    let mut given = Vec::with_capacity(links.len());
    let mut composite = Vec::new();
    let mut said_whole = Vec::new();
    for link in links {
        let Given::Value(link) = link else {
            let refused = |sentence| {
                invalid(
                    sentence,
                    "a relationship given is not a relationship",
                    "relationships",
                )
            };
            return Err(match link.spelled() {
                Some(_) => with_given(refused(Sentence::NotARelationshipGiven), link.spelled())
                    .with_field("reason", Detail::text("not_a_relationship")),
                None => refused(Sentence::NotARelationship),
            });
        };
        if crate::fold::is_composite(link) {
            composite.push(checked_pairs(&description.tables, link, types)?);
            continue;
        }
        // A link to one column of a key of several, its table holding the
        // others, is the link of the whole key (`composite-keys.md`, point 7).
        if let Some((whole, said)) = crate::fold::whole_key(&description.tables, link) {
            match crate::fold::settled(&description.tables, &whole) {
                Ok(kept) => {
                    said_whole.push(said);
                    composite.push(kept);
                }
                Err(Some(left_out)) => said_whole.push(left_out),
                Err(None) => {}
            }
            continue;
        }
        checked(&description.tables, link, types)?;
        given.push(link.clone());
    }
    let settled = once(given);
    let mut warnings = said_whole;
    warnings.extend(name_each_other(&settled));
    warnings.extend(two_ways(&settled));
    description.links = settled;
    mark_keys(description);
    Ok((warnings, composite))
}
