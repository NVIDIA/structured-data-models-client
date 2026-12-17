// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What `FOR EACH T.c` or `FOR EACH T.(a, b)` names, resolved once before
//! any route is searched: `T`'s key; else, for one column, a table of the
//! column's values (`per-value-entities.md`), a foreign key's included.
//!
//! The entity's table of values, where it is one, joins the graph a query
//! is resolved against and searched over: a table keyed by the value,
//! linked to the column holding its values.

use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::names;
use sdm_contract::ops::{ColumnRef, Dtype, Stype};
use sdm_contract::plan::{EntityPlan, QueryTable};
use sdm_contract::pql::HopKey;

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

/// How the entity `key` resolves against `graph`: its table's key, in any
/// order; one other column, whose values a table holds; or nothing.
fn resolve(graph: &SchemaGraph, key: &HopKey) -> Resolved {
    let Some(table) = graph.table(&key.table) else {
        return Resolved::Unresolved;
    };
    if key.columns.iter().any(|c| table.column(c).is_none()) {
        return Resolved::Unresolved;
    }
    if crate::same_columns(&table.key, &key.columns) {
        return Resolved::Key;
    }
    match key.columns.as_slice() {
        [column]
            if table
                .column(column)
                .and_then(|c| element_dtype(c.dtype))
                .is_some() =>
        {
            Resolved::Values
        }
        _ => Resolved::Unresolved,
    }
}

enum Resolved {
    Key,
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

/// The entity `key` resolved against `graph`.
pub(crate) fn entity(graph: &SchemaGraph, key: &HopKey) -> Entity {
    let resolved = resolve(graph, key);
    let mut tables: Vec<QueryTable> = Vec::new();
    let links: Vec<GraphLink> = graph.links.clone();
    let entity = match resolved {
        Resolved::Key => EntityPlan::Key,
        Resolved::Unresolved => EntityPlan::Unresolved,
        Resolved::Values => {
            let column = ColumnRef {
                table: key.table.clone(),
                column: key.columns[0].clone(),
            };
            let name = names::value_table(&column.table, &column.column);
            tables.push(QueryTable {
                name: name.clone(),
                key: column.column.clone(),
                columns: vec![column.clone()],
                entity: Some(column.clone()),
            });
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
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),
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
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),
            end_time_column: None,
        }
    }

    fn at(table: &str, column: &str) -> ColumnRef {
        ColumnRef {
            table: table.to_owned(),
            column: column.to_owned(),
        }
    }

    /// `table.column` as `FOR EACH` names it.
    fn key(table: &str, column: &str) -> HopKey {
        HopKey {
            table: table.to_owned(),
            columns: vec![column.to_owned()],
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

    /// A column resolves as its table's key, as the table of its values,
    /// a foreign key's included, or as unresolved where the table holds no
    /// such column.
    ///
    /// Assumptions:
    /// - `orders.cid` is a foreign key to `customers.cid`.
    #[test]
    fn a_column_resolves_as_a_key_a_link_or_values() {
        let graph = shop();
        let resolved = |t: &str, c: &str| entity(&graph, &key(t, c)).entity;
        assert_eq!(resolved("customers", "cid"), EntityPlan::Key);
        assert_eq!(
            resolved("orders", "cid"),
            EntityPlan::Values(names::value_table("orders", "cid"))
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
        let resolved = entity(&graph, &key("customers", "city"));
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

    /// FOR EACH a column's values gets its table of values, while a link to
    /// a column declared unique stays a link of the graph and makes none.
    ///
    /// Assumptions:
    /// - `orders.city` links to `customers.city`, which customers declare
    ///   unique; `orders` holds no city of its own otherwise.
    #[test]
    fn a_link_to_a_unique_column_makes_no_table_of_values() {
        let mut graph = shop();
        graph.tables[0].unique_columns = vec!["city".to_owned()];
        graph.tables[1].columns.push(GraphColumn {
            name: "city".to_owned(),
            dtype: Dtype::String,
            stype: Stype::Categorical,
        });
        let to_city = GraphLink::one("orders", "city", "customers", "city");
        graph.links.push(to_city.clone());
        let resolved = entity(&graph, &key("orders", "oid"));
        assert!(resolved.tables.is_empty());
        assert!(resolved.graph.links.contains(&to_city));
        let city = at("customers", "city");
        let resolved = entity(&graph, &key("customers", "city"));
        let [table] = resolved.tables.as_slice() else {
            panic!("{:?}", resolved.tables)
        };
        assert_eq!(table.entity.as_ref(), Some(&city));
        assert_eq!(table.columns, [city]);
        assert!(resolved.graph.links.contains(&to_city));
    }
}
