// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The schema a query is resolved against (`predictive_query.schema`):
//! tables, their columns and keys, and the groups of columns that link them.

use crate::types::{Dtype, Stype};

/// A column of a table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Column {
    pub name: String,
    pub stype: Stype,
    pub dtype: Dtype,
}

/// The columns of a table, and which of them carry its identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableDefinition {
    pub cols: Vec<Column>,
    pub pkey: Option<String>,
    /// The table's columns declared unique, besides its key.
    pub unique_cols: Vec<String>,
    /// The table's first date: when a row becomes known.
    pub time_col: Option<String>,
    /// The table's other dates, in order.
    pub later_time_cols: Vec<String>,
    pub end_time_col: Option<String>,
    /// Where the table is a table of values, the column whose values it
    /// holds; none for a table of the schema's own.
    pub values_of: Option<ColumnKey>,
}

/// A column within a schema, and a column a query names: its table and its
/// column held apart, so either may hold a dot.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColumnKey {
    pub table_name: String,
    pub col_name: String,
}

impl ColumnKey {
    pub fn new(table_name: &str, col_name: &str) -> Self {
        ColumnKey {
            table_name: table_name.to_string(),
            col_name: col_name.to_string(),
        }
    }

    /// `table.*`, the rows of a table rather than a column of it.
    pub fn is_wildcard(&self) -> bool {
        self.col_name == "*"
    }
}

/// `table.column`, unquoted, as a message names a column; a query's text
/// quotes it with [`crate::names::fqn`].
impl std::fmt::Display for ColumnKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}", self.table_name, self.col_name)
    }
}

/// Columns linked together, such as a primary key and its foreign keys:
/// the validator's working view of [`SchemaDefinition::links`], read
/// through [`SchemaDefinition::col_groups`] and never stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ColumnKeyGroup {
    pub columns: Vec<ColumnKey>,
}

/// One foreign key followed from a child table up to its parent: `from`, a
/// column of the child, holds values of `to`, the parent's primary key or a
/// column of it declared unique.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Link {
    pub from: ColumnKey,
    pub to: ColumnKey,
}

/// An edge between two tables.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Relationship {
    pub src_table: String,
    pub fkey: String,
    pub dst_table: String,
}

/// A column the schema left out of its table, whose values have no single
/// value a row (a list, binary or a duration), by its data type's name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeftOut {
    pub table: String,
    pub column: String,
    pub dtype: String,
}

/// A schema: its tables, in the order given, the links between them, and
/// the columns it left out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaDefinition {
    pub tables: Vec<(String, TableDefinition)>,
    /// Each link from a column to the column it holds values of, in the
    /// schema's order: a foreign key to the key it refers to, or a column
    /// to the key of a table of its values.
    pub links: Vec<Link>,
    pub left_out: Vec<LeftOut>,
}

impl SchemaDefinition {
    /// Why `table` holds no column `column`, as a refusal says it: the
    /// schema left it out, and why, with what to do instead; or it is not
    /// there at all.
    pub fn absent_column(&self, table: &str, column: &str) -> String {
        let Some(left) = self
            .left_out
            .iter()
            .find(|l| l.table == table && l.column == column)
        else {
            return format!(
                "Column '{column}' does not exist in table '{table}'. Please be mindful of case \
                 sensitivity and ensure that the name is spelled correctly."
            );
        };
        if left.dtype.ends_with("list") {
            format!(
                "Column '{column}' of table '{table}' holds a list in each row, so the schema \
                 left it out: a query names columns of one value a row. To use its elements, \
                 put them in a table of their own, one row per element with a column linking \
                 to '{table}', and name that table's column."
            )
        } else {
            format!(
                "Column '{column}' of table '{table}' holds {} values, which have no form a \
                 query reads, so the schema left it out.",
                left.dtype
            )
        }
    }

    pub fn table(&self, name: &str) -> Option<&TableDefinition> {
        self.tables.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    pub fn has_table(&self, name: &str) -> bool {
        self.table(name).is_some()
    }

    /// Whether `name` is a table of values the schema holds.
    pub fn is_value_table(&self, name: &str) -> bool {
        self.table(name).is_some_and(|t| t.values_of.is_some())
    }

    /// The table, which the caller has already found in the schema.
    pub fn table_or_empty(&self, name: &str) -> TableDefinition {
        self.table(name).cloned().unwrap_or(TableDefinition {
            cols: Vec::new(),
            pkey: None,
            unique_cols: Vec::new(),
            time_col: None,
            later_time_cols: Vec::new(),
            end_time_col: None,
            values_of: None,
        })
    }

    /// Every column at either end of a link.
    pub fn all_keys(&self) -> Vec<&ColumnKey> {
        self.links.iter().flat_map(|l| [&l.from, &l.to]).collect()
    }

    /// The links as groups of linked columns, in order: each link its two
    /// ends, but the links into one table of values' key, which make one
    /// group of every column holding its values, the key last.
    pub(crate) fn col_groups(&self) -> Vec<ColumnKeyGroup> {
        let mut groups: Vec<ColumnKeyGroup> = Vec::new();
        for link in &self.links {
            if self.is_value_table(&link.to.table_name)
                && let Some(group) = groups
                    .iter_mut()
                    .find(|g| g.columns.last() == Some(&link.to))
            {
                let at = group.columns.len() - 1;
                group.columns.insert(at, link.from.clone());
                continue;
            }
            groups.push(ColumnKeyGroup {
                columns: vec![link.from.clone(), link.to.clone()],
            });
        }
        groups
    }
}
