// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The schema's tables, keys and links in one form, as every step of the
//! core reads them: [`SchemaGraph`].
//!
//! The core builds it (`sdm_schema::graph`) from the schema a host holds or
//! from a run's description; no host builds or receives it, so it never
//! crosses the wire and carries no serialized form.

use crate::ops::{ColumnRef, Dtype, LeftOutColumn, Stype};

/// A schema's tables, in the schema's order, and the links between them.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SchemaGraph {
    pub tables: Vec<GraphTable>,
    /// The links of one column, in the order the schema holds them, then
    /// the links between keys of several columns, in the order inference
    /// recorded them.
    pub links: Vec<GraphLink>,
    /// The columns the schema left out, so a query naming one is told why.
    pub left_out: Vec<LeftOutColumn>,
    /// The hidden column each key of several columns, and each end of a
    /// link between such keys, is folded into, as the graph is described:
    /// each table's key first, in the tables' order, then each such link's
    /// two ends, in the links' order; each once.
    pub folds: Vec<FoldedKey>,
    /// The tables of values the schema defines, as the graph is described:
    /// one for each column, other than its table's key, that a link from
    /// another column that is not its table's key refers to, in the
    /// links' order, over the graph folded.
    pub value_tables: Vec<SchemaValueTable>,
}

/// One hidden column: `column` of `table`, folded from `parts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldedKey {
    pub table: String,
    pub column: String,
    pub parts: Vec<String>,
}

/// A table of a column's values the schema defines, named by
/// [`crate::names::value_table`] after the column it holds the values of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaValueTable {
    pub name: String,
    /// The table's key: the values, under the name of the column holding
    /// them.
    pub key: String,
    /// The columns linked to the table, each of whose distinct values is a
    /// row of it: the links' ends, the referenced column last.
    pub columns: Vec<ColumnRef>,
}

/// One table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphTable {
    pub name: String,
    /// The columns a query can name, in the table's order.
    pub columns: Vec<GraphColumn>,
    /// The key's columns, in the key's order: none, one, or several.
    pub key: Vec<String>,
    pub time_column: Option<String>,
    /// The table's other declared time columns, in order.
    pub later_time_columns: Vec<String>,
    pub end_time_column: Option<String>,
}

/// One column a query can name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphColumn {
    pub name: String,
    pub dtype: Dtype,
    pub stype: Stype,
}

/// A link: the child's columns hold values of the parent's columns,
/// aligned by position.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphLink {
    pub child: String,
    pub child_columns: Vec<String>,
    pub parent: String,
    pub parent_columns: Vec<String>,
}

impl SchemaGraph {
    /// The table `name`, if the schema has it.
    pub fn table(&self, name: &str) -> Option<&GraphTable> {
        self.tables.iter().find(|t| t.name == name)
    }

    /// Whether some link has `table.column` at either end.
    pub fn is_linked(&self, table: &str, column: &str) -> bool {
        self.links.iter().any(|l| {
            (l.child == table && l.child_columns.iter().any(|c| c == column))
                || (l.parent == table && l.parent_columns.iter().any(|c| c == column))
        })
    }
}

impl GraphTable {
    /// The column `name`, if the table has it.
    pub fn column(&self, name: &str) -> Option<&GraphColumn> {
        self.columns.iter().find(|c| c.name == name)
    }

    /// The key's one column, when the key is one non-empty column.
    pub fn single_key(&self) -> Option<&str> {
        match self.key.as_slice() {
            [one] if !one.is_empty() => Some(one),
            _ => None,
        }
    }
}

impl GraphLink {
    /// The link of one column: `child.column` holds values of
    /// `parent.parent_column`.
    pub fn one(
        child: impl Into<String>,
        column: impl Into<String>,
        parent: impl Into<String>,
        parent_column: impl Into<String>,
    ) -> GraphLink {
        GraphLink {
            child: child.into(),
            child_columns: vec![column.into()],
            parent: parent.into(),
            parent_columns: vec![parent_column.into()],
        }
    }

    /// The child's column of a link of one column: what a run's graph,
    /// folded, joins on. A link of several columns has none, and asking for
    /// it is the core's own fault.
    pub fn column(&self) -> Result<&str, crate::CoreError> {
        self.single().map(|(child, _)| child).ok_or_else(|| {
            crate::CoreError::new(
                crate::Sentence::Internal,
                "a link of several columns was read as a link of one",
            )
        })
    }

    /// A link of one column: its child column and its parent column.
    pub fn single(&self) -> Option<(&str, &str)> {
        match (
            self.child_columns.as_slice(),
            self.parent_columns.as_slice(),
        ) {
            ([child], [parent]) => Some((child, parent)),
            _ => None,
        }
    }
}
