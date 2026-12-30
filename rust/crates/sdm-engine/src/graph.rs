// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The graph a request samples: the described source's tables, each with
//! its key and time column, and its links as edges from a foreign key to
//! the table it refers to, as the reference's materializer builds the
//! engine's graph from the client's schema (`_build_graph`) and its
//! sampler reads it.

use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::graph::{GraphLink, SchemaGraph};
use sdm_contract::names::folded_key;
use sdm_contract::ops::{DescribedColumn, SourceDescription, Stype};
use sdm_contract::{CoreError, Detail, Sentence};

/// One table of the graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    /// The name the schema gives the table, which the query and the
    /// payload use.
    pub name: String,
    /// The relation of the source the table reads, which every data request
    /// names, as the reference's engine reads a table
    /// named otherwise by its source name.
    pub source: sdm_contract::data::Relation,
    pub columns: Vec<DescribedColumn>,
    pub primary_key: Option<String>,
    pub time_column: Option<String>,
    /// The table's other declared time columns, each blanked on a sampled
    /// row while after its example's anchor.
    pub later_time_columns: Vec<String>,
    /// The columns declared unique, which a link may point at.
    pub unique_columns: Vec<String>,
    pub end_time_column: Option<String>,
}

impl Table {
    /// The column `name`, if the table has it.
    pub fn column(&self, name: &str) -> Option<&DescribedColumn> {
        self.columns.iter().find(|c| c.name == name)
    }

    /// `names` in the order the table holds them, a name it does not hold
    /// last, by name, as the reference's SQL sampler orders a projection
    /// (`_ordered_columns`).
    pub fn ordered(&self, names: &BTreeSet<String>) -> Vec<String> {
        let mut known: Vec<String> = self
            .columns
            .iter()
            .filter(|c| names.contains(&c.name))
            .map(|c| c.name.clone())
            .collect();
        known.extend(names.iter().filter(|n| self.column(n).is_none()).cloned());
        known
    }
}

/// The tables and edges, in the order the description gives them: each
/// edge a link of the schema's graph ([`SchemaGraph`]) whose child column
/// refers to the primary key of its parent or a column of it declared
/// unique.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Graph {
    pub tables: Vec<Table>,
    pub edges: Vec<GraphLink>,
}

fn invalid(message: &str, field: &str) -> CoreError {
    CoreError::new(Sentence::SchemaLinkUnread, message).with_field("field", Detail::text(field))
}

impl Graph {
    /// The graph of `description`. A link names a foreign key and the
    /// column it refers to, `[foreign, referenced]`; one repeated is kept
    /// once, and one whose referenced column is neither its table's key nor
    /// declared unique is no edge. A name the
    /// core reserves was refused before the description was folded
    /// (`sdm_schema::fold::operational`). A table keyed by several columns is keyed by the column
    /// its key is folded into ([`folded_key`]), as a run's description
    /// holds it (`sdm_schema::fold::operational`).
    pub fn new(description: &SourceDescription) -> Result<Graph, CoreError> {
        let mut tables = Vec::with_capacity(description.tables.len());
        for table in &description.tables {
            let primary_key = match table.primary_key.as_slice() {
                [] => None,
                [one] => Some(one.clone()),
                several => Some(folded_key(several)),
            };
            tables.push(Table {
                name: table.name.clone(),
                source: table.source.clone(),
                columns: table.columns.clone(),
                primary_key,
                time_column: table.time_column.clone(),
                later_time_columns: table.later_time_columns.clone(),
                unique_columns: table.unique_columns.clone(),
                end_time_column: table.end_time_column.clone(),
            });
        }
        let mut graph = Graph {
            tables,
            edges: Vec::new(),
        };
        graph.add_links(&sdm_schema::graph::from_description(description)?)?;
        Ok(graph)
    }

    fn add_links(&mut self, schema: &SchemaGraph) -> Result<(), CoreError> {
        for link in &schema.links {
            let Some((foreign, referenced)) = link.single() else {
                return Err(invalid("a link is not a foreign key and its key", "schema"));
            };
            let (Some(src), Some(dst)) = (self.table(&link.child), self.table(&link.parent)) else {
                return Err(invalid("a link names a table the schema lacks", "schema"));
            };
            if src.column(foreign).is_none() {
                return Err(invalid("a link names a column its table lacks", "schema"));
            }
            // An edge points at its parent's key or at a column of it
            // declared unique; every read joins on the edge's own columns.
            if dst.primary_key.as_deref() != Some(referenced)
                && !dst.unique_columns.iter().any(|c| c == referenced)
            {
                if dst.column(referenced).is_none() {
                    return Err(invalid("a link names a column its table lacks", "schema"));
                }
                continue;
            }
            if !self.edges.contains(link) {
                self.edges.push(link.clone());
            }
        }
        Ok(())
    }

    /// The table `name`, if the graph has it.
    pub fn table(&self, name: &str) -> Option<&Table> {
        self.tables.iter().find(|t| t.name == name)
    }

    /// `table`'s foreign keys, each with the table it refers to. Every edge
    /// is a link of one column: [`Graph::new`] refuses any other.
    pub fn foreign_keys(&self, table: &str) -> Vec<(&str, &str)> {
        self.edges
            .iter()
            .filter(|e| e.child == table)
            .filter_map(|e| Some((e.single()?.0, e.parent.as_str())))
            .collect()
    }

    /// The foreign keys that refer to `table`, each with its table.
    pub fn referring(&self, table: &str) -> Vec<(&str, &str)> {
        self.edges
            .iter()
            .filter(|e| e.parent == table)
            .filter_map(|e| Some((e.child.as_str(), e.single()?.0)))
            .collect()
    }

    /// `table`'s feature columns, in its order, with their semantic types:
    /// every column but its key and its foreign keys (the reference's
    /// `table_stype_dict`); a column a link points at is an ID.
    pub fn features(&self, table: &Table) -> Vec<(String, Stype)> {
        let foreign: BTreeSet<&str> = self
            .foreign_keys(&table.name)
            .into_iter()
            .map(|(fkey, _)| fkey)
            .collect();
        let pointed: BTreeSet<&str> = self
            .edges
            .iter()
            .filter(|e| e.parent == table.name)
            .filter_map(|e| e.single().map(|(_, to)| to))
            .collect();
        table
            .columns
            .iter()
            .filter(|c| table.primary_key.as_deref() != Some(c.name.as_str()))
            .filter(|c| !foreign.contains(c.name.as_str()))
            .map(|c| {
                let stype = if pointed.contains(c.name.as_str()) {
                    Stype::Id
                } else {
                    c.stype
                };
                (c.name.clone(), stype)
            })
            .collect()
    }
}

/// Native source semantics alongside the scalar operational traversal graph.
/// Full ordered identities are never discarded to make a table keyless.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeGraph {
    pub topology: Graph,
    pub primary_keys: BTreeMap<String, Vec<String>>,
}

impl NativeGraph {
    pub fn new(description: &SourceDescription) -> Result<Self, CoreError> {
        let mut tables = Vec::with_capacity(description.tables.len());
        let mut primary_keys = BTreeMap::new();
        for table in &description.tables {
            if primary_keys
                .insert(table.name.clone(), table.primary_key.clone())
                .is_some()
            {
                return Err(invalid("native graph repeats a table identity", "schema"));
            }
            for name in &table.primary_key {
                if !table.columns.iter().any(|column| &column.name == name) {
                    return Err(invalid(
                        "native row identity names an absent source column",
                        "schema",
                    ));
                }
            }
            let primary_key = match table.primary_key.as_slice() {
                [] => None,
                [one] => Some(one.clone()),
                many => Some(folded_key(many)),
            };
            tables.push(Table {
                name: table.name.clone(),
                source: table.source.clone(),
                columns: table.columns.clone(),
                primary_key,
                time_column: table.time_column.clone(),
                later_time_columns: table.later_time_columns.clone(),
                unique_columns: table.unique_columns.clone(),
                end_time_column: table.end_time_column.clone(),
            });
        }
        let mut topology = Graph {
            tables,
            edges: Vec::new(),
        };
        topology.add_links(&sdm_schema::graph::from_description(description)?)?;
        let native = Self {
            topology,
            primary_keys,
        };
        native.validate()?;
        Ok(native)
    }
    /// Validate a typed native product before reading any row or adjacency.
    pub fn validate(&self) -> Result<(), CoreError> {
        let invalid_product = || {
            CoreError::protocol(
                Sentence::InvalidMessage,
                "native graph topology contradicts its complete ordered identities",
            )
        };
        if self.primary_keys.len() != self.topology.tables.len() {
            return Err(invalid_product());
        }
        let mut names = BTreeSet::new();
        for table in &self.topology.tables {
            if !names.insert(&table.name) {
                return Err(invalid_product());
            }
            let key = self
                .primary_keys
                .get(&table.name)
                .ok_or_else(invalid_product)?;
            if key.iter().collect::<BTreeSet<_>>().len() != key.len()
                || key.iter().any(|name| table.column(name).is_none())
            {
                return Err(invalid_product());
            }
            let operational = match key.as_slice() {
                [] => None,
                [one] => Some(one.clone()),
                many => Some(folded_key(many)),
            };
            if table.primary_key != operational {
                return Err(invalid_product());
            }
        }
        let mut edges = BTreeSet::new();
        for edge in &self.topology.edges {
            let source = self
                .topology
                .table(&edge.child)
                .ok_or_else(invalid_product)?;
            let target = self
                .topology
                .table(&edge.parent)
                .ok_or_else(invalid_product)?;
            let pointed = edge.single().is_some_and(|(_, to)| {
                target.primary_key.as_deref() == Some(to)
                    || target.unique_columns.iter().any(|c| c == to)
            });
            if !edges.insert(edge) || source.column(edge.column()?).is_none() || !pointed {
                return Err(invalid_product());
            }
        }
        Ok(())
    }
}

impl std::ops::Deref for NativeGraph {
    type Target = Graph;
    fn deref(&self) -> &Graph {
        &self.topology
    }
}
