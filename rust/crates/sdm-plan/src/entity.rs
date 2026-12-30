// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What `FOR EACH T.c` or `FOR EACH T.(a, b)` names, resolved once before
//! any route is searched: `T`'s key; else a table of the column's values,
//! or of the columns' combinations (`per-value-entities.md`), a foreign
//! key's included.
//!
//! The entity's table of values, where it is one, joins the graph a query
//! is resolved against and searched over: a table holding only the value
//! or combination, its key, in the order the query writes the columns,
//! linked to the columns holding them, by a link of pairs for several.

use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::names;
use sdm_contract::ops::{ColumnRef, Dtype, Stype};
use sdm_contract::plan::{EntityPlan, QueryTable};
use sdm_contract::pql::HopKey;

/// Whether a value of a column of `dtype` keys a table of values.
fn keys_values(dtype: Dtype) -> bool {
    !matches!(dtype, Dtype::Binary | Dtype::Unsupported | Dtype::Timedelta)
}

/// How the entity `key` resolves against `graph`: its table's key, in any
/// order; other columns, whose values or combinations a table holds; or
/// nothing.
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
    if key
        .columns
        .iter()
        .all(|c| table.column(c).is_some_and(|c| keys_values(c.dtype)))
    {
        Resolved::Values
    } else {
        Resolved::Unresolved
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
            // Several columns are named as the column they fold into.
            let name = match key.columns.as_slice() {
                [column] => names::value_table(&key.table, column),
                several => names::value_table(&key.table, &names::folded_key(several)),
            };
            tables.push(QueryTable {
                name: name.clone(),
                key: key.columns.clone(),
                columns: key
                    .columns
                    .iter()
                    .map(|column| ColumnRef {
                        table: key.table.clone(),
                        column: column.clone(),
                    })
                    .collect(),
                entity: Some(key.clone()),
                group: None,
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
        let Some(columns) = table
            .columns
            .iter()
            .map(|c| graph.table(&c.table)?.column(&c.column))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        joined.tables.push(GraphTable {
            name: table.name.clone(),
            columns: table
                .key
                .iter()
                .zip(columns)
                .map(|(name, column)| GraphColumn {
                    name: name.clone(),
                    stype: Stype::Id,
                    dtype: column.dtype,
                })
                .collect(),
            key: table.key.clone(),
            time_column: None,
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),
            end_time_column: None,
        });
        values.push(table.name.clone());
        let Some(first) = table.columns.first() else {
            continue;
        };
        joined.links.push(GraphLink {
            child: first.table.clone(),
            child_columns: table.columns.iter().map(|c| c.column.clone()).collect(),
            parent: table.name.clone(),
            parent_columns: table.key.clone(),
        });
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

    /// A table of values holds only the value, its key, and has no time
    /// column, though the customers holding the values are dated.
    ///
    /// Assumptions:
    /// - `customers.joined` is the customers' time column.
    #[test]
    fn a_table_of_values_is_keyed_by_the_column_and_linked_to_it() {
        let graph = shop();
        let resolved = entity(&graph, &key("customers", "city"));
        let [table] = resolved.tables.as_slice() else {
            panic!("{:?}", resolved.tables)
        };
        assert_eq!(table.name, names::value_table("customers", "city"));
        assert_eq!(table.entity.as_ref(), Some(&key("customers", "city")));
        let joined = resolved.graph.table(&table.name).unwrap();
        assert_eq!(joined.single_key(), Some("city"));
        assert_eq!(
            joined.columns,
            [GraphColumn {
                name: "city".to_owned(),
                dtype: Dtype::String,
                stype: Stype::Id,
            }]
        );
        assert_eq!(joined.time_column, None);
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
        let resolved = entity(&graph, &key("customers", "city"));
        let [table] = resolved.tables.as_slice() else {
            panic!("{:?}", resolved.tables)
        };
        assert_eq!(table.entity.as_ref(), Some(&key("customers", "city")));
        assert_eq!(table.columns, [at("customers", "city")]);
        assert!(resolved.graph.links.contains(&to_city));
    }

    /// Two columns of a table are a table of their combinations, keyed by
    /// both in the order written, and linked to them by a link of pairs;
    /// the other order is another table.
    ///
    /// Assumptions:
    /// - `customers.city` and `customers.joined` are neither key nor unique.
    #[test]
    fn two_columns_are_a_table_of_combinations_linked_by_pairs() {
        let graph = shop();
        let group = |columns: &[&str]| HopKey {
            table: "customers".to_owned(),
            columns: columns.iter().map(|c| (*c).to_owned()).collect(),
        };
        let resolved = entity(&graph, &group(&["joined", "city"]));
        let [table] = resolved.tables.as_slice() else {
            panic!("{:?}", resolved.tables)
        };
        let parts = vec!["joined".to_owned(), "city".to_owned()];
        let name = names::value_table("customers", &names::folded_key(&parts));
        assert_eq!(resolved.entity, EntityPlan::Values(name.clone()));
        assert_eq!(table.name, name);
        assert_eq!(table.key, parts);
        assert_eq!(table.entity.as_ref(), Some(&group(&["joined", "city"])));
        assert_eq!(
            table.columns,
            [at("customers", "joined"), at("customers", "city")]
        );
        let joined = resolved.graph.table(&name).unwrap();
        assert_eq!(joined.key, parts);
        assert_eq!(
            joined.columns,
            [
                GraphColumn {
                    name: "joined".to_owned(),
                    dtype: Dtype::Date,
                    stype: Stype::Id,
                },
                GraphColumn {
                    name: "city".to_owned(),
                    dtype: Dtype::String,
                    stype: Stype::Id,
                },
            ]
        );
        assert_eq!(joined.time_column, None);
        assert!(resolved.graph.links.contains(&GraphLink {
            child: "customers".to_owned(),
            child_columns: parts.clone(),
            parent: name.clone(),
            parent_columns: parts.clone(),
        }));
        let other = entity(&graph, &group(&["city", "joined"]));
        assert_ne!(other.tables[0].name, name);
    }
}
