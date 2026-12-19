// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The user's edits to the schema, as this host makes them
//! : each passed to the core's `edit_schema` with the schema as
//! this host holds it, the core
//! function the Python client's setters pass theirs to, so the core checks
//! and makes every edit and this host decides none (`crate::host` runs
//! them). The case names only the edits, never the schema `materialize`
//! samples. An edit the core refuses is the case's outcome,
//! at the from_source stage, as the Python runner records it.
//!
//! This host holds a schema as plain data ([`held`]): the
//! description the core answered, each column with its facts, what
//! inference recorded of it (the links of several columns among it), and
//! each edit's answer read back ([`described`]).

use sdm_contract::ops::{
    self, ColumnRef, DescribedColumn, DescribedTable, Given, HeldColumn, HeldSchema, HeldTable,
    SourceDescription, SourceFacts,
};
use serde::Deserialize;

use crate::case;

/// One edit, in the case format's spelling, and the refusal map's probes'.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum SchemaEdit {
    /// `schema[table].time_column = None`.
    ClearTimeColumn { table: String },
    /// `del schema[table][column]`.
    DeleteColumn { table: String, column: String },
    /// `schema[table].primary_key = column`, its columns in order.
    SetPrimaryKey { table: String, column: Vec<String> },
    /// `schema[table].time_column = column`.
    SetTimeColumn { table: String, column: String },
    /// `schema[table][column].stype = stype`.
    SetStype {
        table: String,
        column: String,
        stype: String,
    },
    /// `schema.relationships = [...]`.
    SetRelationships { relationships: Vec<Link> },
}

/// A relationship as the case format writes one: each source column and
/// the target column it refers to.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub source_table: String,
    pub target_table: String,
    pub columns: Vec<(String, String)>,
}

impl SchemaEdit {
    /// The case format's edit as this host makes it, every edit of the
    /// format (whose gate's checkpoint loader holds
    /// four: `set_primary_key`, `set_time_column`, `set_stype`,
    /// `set_relationships`). An `Option` for [`crate::host::run`]'s
    /// refusal of an edit a checkpoint's loader might not name.
    pub fn from_case(edit: &case::Edit) -> Option<SchemaEdit> {
        Some(match edit {
            case::Edit::ClearTimeColumn { table } => SchemaEdit::ClearTimeColumn {
                table: table.0.clone(),
            },
            case::Edit::DeleteColumn { table, column } => SchemaEdit::DeleteColumn {
                table: table.0.clone(),
                column: column.0.clone(),
            },
            case::Edit::SetPrimaryKey { table, column } => SchemaEdit::SetPrimaryKey {
                table: table.0.clone(),
                column: column.iter().map(|c| c.0.clone()).collect(),
            },
            case::Edit::SetTimeColumn { table, column } => SchemaEdit::SetTimeColumn {
                table: table.0.clone(),
                column: column.0.clone(),
            },
            case::Edit::SetStype {
                table,
                column,
                stype,
            } => SchemaEdit::SetStype {
                table: table.0.clone(),
                column: column.0.clone(),
                stype: stype.0.clone(),
            },
            case::Edit::SetRelationships { relationships } => SchemaEdit::SetRelationships {
                relationships: relationships
                    .iter()
                    .map(|link| Link {
                        source_table: link.source_table.0.clone(),
                        target_table: link.target_table.0.clone(),
                        columns: link
                            .columns
                            .iter()
                            .map(|(source, target)| (source.0.clone(), target.0.clone()))
                            .collect(),
                    })
                    .collect(),
            },
        })
    }

    /// The edit as the contract's `edit_schema` takes it: the same edit
    /// the Python client's setter passes for the same call.
    pub fn to_contract(&self) -> ops::SchemaEdit {
        match self {
            SchemaEdit::ClearTimeColumn { table } => ops::SchemaEdit::TimeColumn {
                table: table.clone(),
                column: Given::Value(None),
            },
            SchemaEdit::DeleteColumn { table, column } => ops::SchemaEdit::LeaveOut {
                table: table.clone(),
                column: Given::Value(column.clone()),
            },
            SchemaEdit::SetPrimaryKey { table, column } => ops::SchemaEdit::PrimaryKey {
                table: table.clone(),
                key: Given::Value(Some(column.clone())),
            },
            SchemaEdit::SetTimeColumn { table, column } => ops::SchemaEdit::TimeColumn {
                table: table.clone(),
                column: Given::Value(Some(ops::TimeColumns::One(column.clone()))),
            },
            SchemaEdit::SetStype {
                table,
                column,
                stype,
            } => ops::SchemaEdit::Stype {
                table: table.clone(),
                column: column.clone(),
                stype: Given::Value(stype.clone()),
            },
            SchemaEdit::SetRelationships { relationships } => ops::SchemaEdit::Relationships {
                links: relationships
                    .iter()
                    .map(|link| {
                        // The source columns, then the target columns, pair
                        // `i` aligned.
                        let end = |table: &str, column: &str| ColumnRef {
                            table: table.to_owned(),
                            column: column.to_owned(),
                        };
                        let sources = link.columns.iter().map(|(s, _)| end(&link.source_table, s));
                        let targets = link.columns.iter().map(|(_, t)| end(&link.target_table, t));
                        Given::Value(sources.chain(targets).collect())
                    })
                    .collect(),
            },
        }
    }
}

/// The schema as this host holds it, as plain data: the
/// description the core last answered, each column's data type by its wire
/// name and with what the source said of it.
pub fn held(described: &SourceDescription) -> HeldSchema {
    HeldSchema {
        inference: described.inference.clone(),
        tables: described
            .tables
            .iter()
            .map(|table| HeldTable {
                calculated_columns: vec![],
                name: table.name.clone(),
                source: table.source.clone(),
                columns: table
                    .columns
                    .iter()
                    .map(|column| HeldColumn {
                        name: column.name.clone(),
                        dtype: Some(column.dtype.wire_name().to_owned()),
                        stype: column.stype,
                        timestamp_format: column.timestamp_format.clone(),
                        stype_before_key: column.stype_before_key,
                        source: Some(SourceFacts {
                            relation: table.source.clone(),
                            dtype: column.dtype,
                            received: column.received.clone(),
                            nullable: column.nullable,
                            unique: column.unique,
                            declared_type: column.declared_type.clone(),
                            catalog: column.catalog.clone(),
                            exact_number: column.exact_number,
                        }),
                    })
                    .collect(),
                primary_key: table.primary_key.clone(),
                time_column: table.time_column.clone(),
                later_time_columns: table.later_time_columns.clone(),
                unique_columns: table.unique_columns.clone(),
                end_time_column: table.end_time_column.clone(),
                duplicate_keys: table.duplicate_keys.clone(),
                null_time_rows: table.null_time_rows.clone(),
            })
            .collect(),
        links: described.links.clone(),
    }
}

/// The schema `edit_schema` answered, as this host holds it from then on,
/// the description it reads its query schema from; `None` where a column
/// carries no facts, which no schema this host holds has.
pub fn described(held: &HeldSchema) -> Option<SourceDescription> {
    let mut tables = Vec::with_capacity(held.tables.len());
    for table in &held.tables {
        let mut columns = Vec::with_capacity(table.columns.len());
        for column in &table.columns {
            let facts = column.source.clone()?;
            columns.push(DescribedColumn {
                name: column.name.clone(),
                received: facts.received,
                dtype: facts.dtype,
                stype: column.stype,
                timestamp_format: column.timestamp_format.clone(),
                stype_before_key: column.stype_before_key,
                nullable: facts.nullable,
                unique: facts.unique,
                declared_type: facts.declared_type,
                catalog: facts.catalog,
                exact_number: facts.exact_number,
            });
        }
        tables.push(DescribedTable {
            calculated_columns: vec![],
            name: table.name.clone(),
            source: table.source.clone(),
            columns,
            primary_key: table.primary_key.clone(),
            time_column: table.time_column.clone(),
            later_time_columns: table.later_time_columns.clone(),
            unique_columns: table.unique_columns.clone(),
            end_time_column: table.end_time_column.clone(),
            time_column_inferred: None,
            duplicate_keys: table.duplicate_keys.clone(),
            null_time_rows: table.null_time_rows.clone(),
        });
    }
    Some(SourceDescription {
        inference: held.inference.clone(),
        tables,
        links: held.links.clone(),
    })
}
