// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What `FOR EACH T.c` names, resolved once before any route is searched,
//! in the order of `ambiguous-links.md`, Decision 1: the key first, then a
//! link of one column, which names the rows it refers to, then a table of
//! the column's values (`per-value-entities.md`), which also covers a link
//! to a column that is not a key.
//!
//! The tables of values the schema defines ([`SchemaGraph::value_tables`]),
//! and the entity's where it is one, join the graph a query is resolved
//! against and searched over: each a table keyed by the value, linked to
//! every column holding its values, in place of the link between those
//! columns.

use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::names;
use sdm_contract::ops::{ColumnRef, Dtype, Stype};
use sdm_contract::plan::{EntityPlan, QueryTable};

/// The type of a table of values' key over a column of `dtype`: its own,
/// or its elements' for a list, each of whose elements is a value; `None`
/// for a type no value of which keys a table.
fn element_dtype(dtype: Dtype) -> Option<Dtype> {
    match dtype {
        Dtype::Floatlist => Some(Dtype::Float),
        Dtype::Intlist => Some(Dtype::Int),
        Dtype::Stringlist => Some(Dtype::String),
        Dtype::Binary | Dtype::Unsupported | Dtype::Timedelta => None,
        other => Some(other),
    }
}

/// The links of `graph` as their two ends; the graph is folded, so each
/// is of one column ([`crate::Planner::new`]).
fn ends(graph: &SchemaGraph) -> Vec<(ColumnRef, ColumnRef)> {
    graph
        .links
        .iter()
        .filter_map(|link| {
            let (child, parent) = link.single()?;
            Some((
                ColumnRef {
                    table: link.child.clone(),
                    column: child.to_owned(),
                },
                ColumnRef {
                    table: link.parent.clone(),
                    column: parent.to_owned(),
                },
            ))
        })
        .collect()
}

/// Whether `column` is its table's key in `graph`.
fn is_key(graph: &SchemaGraph, column: &ColumnRef) -> bool {
    graph.table(&column.table).and_then(GraphTable::single_key) == Some(column.column.as_str())
}

/// The link `column` names, where it is a link of one column: from the
/// column to the key of the table it refers to, the first link holding it
/// in the schema's order.
fn named(graph: &SchemaGraph, column: &ColumnRef) -> Option<GraphLink> {
    ends(graph)
        .into_iter()
        .filter(|(from, to)| from == column || to == column)
        .find_map(|(from, to)| {
            [from, to]
                .into_iter()
                .find(|other| other != column && is_key(graph, other))
                .map(|key| GraphLink::one(&column.table, &column.column, key.table, key.column))
        })
}

/// How the entity `column` resolves against `graph`, and the name of the
/// table of its values where it is one.
fn resolve(graph: &SchemaGraph, column: &ColumnRef) -> Resolved {
    let Some(table) = graph.table(&column.table) else {
        return Resolved::Unresolved;
    };
    let Some(held) = table.column(&column.column) else {
        return Resolved::Unresolved;
    };
    if table.single_key() == Some(column.column.as_str()) {
        return Resolved::Key;
    }
    if element_dtype(held.dtype).is_none() {
        return Resolved::Unresolved;
    }
    match named(graph, column) {
        Some(link) => Resolved::Link(link),
        None => Resolved::Values,
    }
}

enum Resolved {
    Key,
    Link(GraphLink),
    Values,
    Unresolved,
}

/// What the entity of a query names, and the graph the query is resolved
/// against and searched over.
pub(crate) struct Entity {
    pub entity: EntityPlan,
    /// `graph` with its tables of values joined in; `graph` itself where it
    /// has none.
    pub graph: SchemaGraph,
    /// The tables of values the query is answered with: the schema's, in
    /// its order, the entity's merged into one holding its column, or
    /// last.
    pub tables: Vec<QueryTable>,
    /// The names of the tables of values `graph` holds.
    pub values: Vec<String>,
}

/// The entity `column` resolved against `graph`, folded.
pub(crate) fn entity(graph: &SchemaGraph, column: &ColumnRef) -> Entity {
    let resolved = resolve(graph, column);
    let mut tables: Vec<QueryTable> = graph
        .value_tables
        .iter()
        .map(|t| QueryTable {
            name: t.name.clone(),
            key: t.key.clone(),
            columns: t.columns.clone(),
            entity: None,
        })
        .collect();
    // A link the schema made a table of values for joins through it.
    let mut links: Vec<GraphLink> = Vec::new();
    for (link, (from, to)) in graph.links.iter().zip(ends(graph)) {
        let described = tables
            .iter()
            .any(|t| t.columns.last() == Some(&to) && t.columns.contains(&from));
        if !described {
            links.push(link.clone());
        }
    }
    let entity = match resolved {
        Resolved::Key => EntityPlan::Key,
        Resolved::Link(link) => EntityPlan::Link(link),
        Resolved::Unresolved => EntityPlan::Unresolved,
        Resolved::Values => {
            let name = match tables.iter_mut().find(|t| t.columns.contains(column)) {
                Some(table) => {
                    table.entity = Some(column.clone());
                    table.name.clone()
                }
                None => {
                    let name = names::value_table(&column.table, &column.column);
                    tables.push(QueryTable {
                        name: name.clone(),
                        key: column.column.clone(),
                        columns: vec![column.clone()],
                        entity: Some(column.clone()),
                    });
                    name
                }
            };
            EntityPlan::Values(name)
        }
    };
    if tables.is_empty() {
        return Entity {
            entity,
            graph: graph.clone(),
            tables,
            values: Vec::new(),
        };
    }
    let mut joined = SchemaGraph {
        links,
        ..graph.clone()
    };
    let mut values = Vec::new();
    for table in &tables {
        let holding = table.columns.last().and_then(|c| {
            let definition = graph.table(&c.table)?;
            let column = definition.column(&c.column)?;
            Some((definition, column))
        });
        let Some((definition, column)) = holding else {
            continue;
        };
        let timed = table.columns.len() == 1
            && definition
                .time_column
                .as_deref()
                .is_some_and(|t| !t.is_empty());
        let mut columns = vec![
            GraphColumn {
                name: table.key.clone(),
                stype: Stype::Id,
                dtype: element_dtype(column.dtype).unwrap_or(column.dtype),
            },
            GraphColumn {
                name: names::VALUE_ROWS.to_owned(),
                stype: Stype::Numerical,
                dtype: Dtype::Int,
            },
        ];
        if timed {
            columns.push(GraphColumn {
                name: names::VALUE_FIRST.to_owned(),
                stype: Stype::Timestamp,
                dtype: Dtype::Date,
            });
        }
        joined.tables.push(GraphTable {
            name: table.name.clone(),
            columns,
            key: vec![table.key.clone()],
            time_column: timed.then(|| names::VALUE_FIRST.to_owned()),
            end_time_column: None,
        });
        values.push(table.name.clone());
        for from in &table.columns {
            joined.links.push(GraphLink::one(
                &from.table,
                &from.column,
                &table.name,
                &table.key,
            ));
        }
    }
    Entity {
        entity,
        graph: joined,
        tables,
        values,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(name: &str) -> GraphColumn {
        GraphColumn {
            name: name.to_owned(),
            dtype: Dtype::Int,
            stype: Stype::Id,
        }
    }

    fn table(name: &str, columns: Vec<GraphColumn>, key: &str, time: Option<&str>) -> GraphTable {
        GraphTable {
            name: name.to_owned(),
            columns,
            key: vec![key.to_owned()],
            time_column: time.map(str::to_owned),
            end_time_column: None,
        }
    }

    fn at(table: &str, column: &str) -> ColumnRef {
        ColumnRef {
            table: table.to_owned(),
            column: column.to_owned(),
        }
    }

    /// Customers, their orders, and the customers' cities.
    fn shop() -> SchemaGraph {
        let city = GraphColumn {
            name: "city".to_owned(),
            dtype: Dtype::String,
            stype: Stype::Categorical,
        };
        let joined = GraphColumn {
            name: "joined".to_owned(),
            dtype: Dtype::Date,
            stype: Stype::Timestamp,
        };
        SchemaGraph {
            tables: vec![
                table(
                    "customers",
                    vec![id("cid"), city, joined],
                    "cid",
                    Some("joined"),
                ),
                table("orders", vec![id("oid"), id("cid")], "oid", None),
            ],
            links: vec![GraphLink::one("orders", "cid", "customers", "cid")],
            ..SchemaGraph::default()
        }
    }

    #[test]
    fn a_column_resolves_as_a_key_a_link_or_values() {
        let graph = shop();
        let resolved = |t: &str, c: &str| entity(&graph, &at(t, c)).entity;
        assert_eq!(resolved("customers", "cid"), EntityPlan::Key);
        assert_eq!(
            resolved("orders", "cid"),
            EntityPlan::Link(GraphLink::one("orders", "cid", "customers", "cid"))
        );
        assert_eq!(
            resolved("customers", "city"),
            EntityPlan::Values(names::value_table("customers", "city"))
        );
        assert_eq!(resolved("customers", "nowhere"), EntityPlan::Unresolved);
    }

    #[test]
    fn a_table_of_values_is_keyed_by_the_column_and_linked_to_it() {
        let graph = shop();
        let city = at("customers", "city");
        let resolved = entity(&graph, &city);
        let [table] = resolved.tables.as_slice() else {
            panic!("{:?}", resolved.tables)
        };
        assert_eq!(table.name, names::value_table("customers", "city"));
        assert_eq!(table.entity.as_ref(), Some(&city));
        let joined = resolved.graph.table(&table.name).unwrap();
        assert_eq!(joined.single_key(), Some("city"));
        assert_eq!(joined.time_column.as_deref(), Some(names::VALUE_FIRST));
        assert_eq!(resolved.values, std::slice::from_ref(&table.name));
        assert!(resolved.graph.links.contains(&GraphLink::one(
            "customers",
            "city",
            &table.name,
            "city"
        )));
    }

    #[test]
    fn a_link_column_names_the_key_it_refers_to() {
        let graph = SchemaGraph {
            tables: vec![
                table("addresses", vec![id("aid")], "aid", None),
                table(
                    "orders",
                    vec![id("oid"), id("ship"), id("bill")],
                    "oid",
                    None,
                ),
                table("employees", vec![id("eid"), id("manager")], "eid", None),
            ],
            links: vec![
                GraphLink::one("orders", "ship", "addresses", "aid"),
                GraphLink::one("orders", "bill", "addresses", "aid"),
                GraphLink::one("employees", "manager", "employees", "eid"),
            ],
            ..SchemaGraph::default()
        };
        assert_eq!(
            named(&graph, &at("orders", "ship")),
            Some(GraphLink::one("orders", "ship", "addresses", "aid"))
        );
        assert_eq!(
            named(&graph, &at("employees", "manager")),
            Some(GraphLink::one("employees", "manager", "employees", "eid"))
        );
        assert_eq!(named(&graph, &at("orders", "oid")), None);
    }
}
