// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one place a [`SchemaGraph`] is built: from the schema a host holds
//! ([`from_held`]), or from a run's description ([`from_description`]); and
//! [`folded`], the graph as a query is resolved against it, each key of
//! several columns and each link between such keys folded into one column
//! (`composite-keys.md`).

use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph, SchemaValueTable};
use sdm_contract::names::{self, folded_key};
use sdm_contract::ops::{ColumnRef, Dtype, HeldSchema, SourceDescription, Stype};
use sdm_contract::{CoreError, Detail, Sentence};

use crate::fold::{ends, hidden_columns, is_composite};
use crate::held::named_dtype;

/// The query sees the value the time reader produces. Keys keep their
/// original values for identity even when a derived copy supplies the clock.
fn query_column(
    name: &str,
    dtype: Dtype,
    stype: Stype,
    format: Option<&str>,
    key: &[String],
    linked: bool,
) -> GraphColumn {
    let normalized = crate::derive::formatted_feature(name, linked, format, key);
    GraphColumn {
        name: name.to_owned(),
        dtype: if normalized { Dtype::Time } else { dtype },
        stype: if normalized { Stype::Timestamp } else { stype },
    }
}

/// The graph of the schema a host holds: each column whose data type a
/// query can name ([`named_dtype`]; another is left out, as the query
/// language leaves it out), each table's key as it holds it, and each link
/// `[foreign key, referenced key]` in its order, then each link between
/// keys of several columns that inference recorded.
pub fn from_held(held: &HeldSchema) -> Result<SchemaGraph, CoreError> {
    crate::held::refuse_reserved(held)?;
    let linked = crate::derive::linked_columns(&held.links, held.inference.as_ref());
    let tables = held
        .tables
        .iter()
        .map(|table| GraphTable {
            name: table.name.clone(),
            columns: table
                .columns
                .iter()
                .filter_map(|column| {
                    let dtype = named_dtype(column.dtype.as_deref()?)?;
                    Some(query_column(
                        &column.name,
                        dtype,
                        column.stype,
                        column.timestamp_format.as_deref(),
                        &table.primary_key,
                        linked.contains(&(table.name.as_str(), column.name.as_str())),
                    ))
                })
                .collect(),
            key: table.primary_key.clone(),
            time_column: table.time_column.clone(),
            later_time_columns: table.later_time_columns.clone(),
            end_time_column: table.end_time_column.clone(),
        })
        .collect();
    let mut links = held
        .links
        .iter()
        .map(|link| single(link))
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(inference) = &held.inference {
        links.extend(
            inference
                .composite_links
                .iter()
                .filter(|link| is_composite(link))
                .map(|link| composite(link)),
        );
    }
    Ok(with_hidden(SchemaGraph {
        tables,
        links,
        left_out: held
            .inference
            .as_ref()
            .map(|state| state.left_out.clone())
            .unwrap_or_default(),
        ..SchemaGraph::default()
    }))
}

/// The graph of a run's description, which is folded already
/// ([`crate::fold::operational`]): every column with the data type the
/// description gives it, each table's key, and each link in its order.
pub fn from_description(description: &SourceDescription) -> Result<SchemaGraph, CoreError> {
    let linked = crate::derive::linked_columns(&description.links, description.inference.as_ref());
    Ok(with_hidden(SchemaGraph {
        tables: description
            .tables
            .iter()
            .map(|table| GraphTable {
                name: table.name.clone(),
                columns: table
                    .columns
                    .iter()
                    .map(|column| {
                        query_column(
                            &column.name,
                            column.dtype,
                            column.stype,
                            column.timestamp_format.as_deref(),
                            &table.primary_key,
                            linked.contains(&(table.name.as_str(), column.name.as_str())),
                        )
                    })
                    .collect(),
                key: table.primary_key.clone(),
                time_column: table.time_column.clone(),
                later_time_columns: table.later_time_columns.clone(),
                end_time_column: table.end_time_column.clone(),
            })
            .collect(),
        links: description
            .links
            .iter()
            .map(|link| single(link))
            .collect::<Result<_, _>>()?,
        left_out: description
            .inference
            .as_ref()
            .map(|state| state.left_out.clone())
            .unwrap_or_default(),
        ..SchemaGraph::default()
    }))
}

/// `graph` with its hidden columns and its tables of values made, as a
/// graph is described: the folded column of each key and link of several
/// columns ([`hidden_columns`]), and the tables of values its links to a
/// column that is not its table's key make, over the graph folded
/// ([`value_tables`]). Every graph is built through it.
pub fn with_hidden(mut graph: SchemaGraph) -> SchemaGraph {
    let alone = |table: &str, key: &[String]| {
        let [one] = key else { return false };
        graph
            .tables
            .iter()
            .find(|t| t.name == table && t.key.as_slice() == key)
            .and_then(|t| t.column(one))
            .is_some_and(|c| crate::fold::folds_alone(c.dtype))
    };
    graph.folds = hidden_columns(
        graph
            .tables
            .iter()
            .map(|t| (t.name.clone(), t.key.clone(), alone(&t.name, &t.key))),
        graph.links.iter().map(|l| {
            (
                l.child.clone(),
                l.child_columns.clone(),
                l.parent.clone(),
                l.parent_columns.clone(),
                alone(&l.parent, &l.parent_columns),
            )
        }),
    );
    graph.value_tables = value_tables(&folded(&graph));
    graph
}

/// The tables of values `graph`, folded, defines: for each link both of
/// whose ends hold values rather than the key of their table (each a
/// column of its table that is not its key), one table of the referenced
/// column's values, linked to both ends; a later link to the same column
/// adds its other end before the referenced column (`per-value-entities.md`,
/// issue 5).
fn value_tables(graph: &SchemaGraph) -> Vec<SchemaValueTable> {
    let holds_values = |end: &ColumnRef| {
        graph.table(&end.table).is_some_and(|t| {
            t.single_key() != Some(end.column.as_str()) && t.column(&end.column).is_some()
        })
    };
    let mut tables: Vec<SchemaValueTable> = Vec::new();
    for link in &graph.links {
        let Some((child, parent)) = link.single() else {
            continue;
        };
        let ends = [
            ColumnRef {
                table: link.child.clone(),
                column: child.to_owned(),
            },
            ColumnRef {
                table: link.parent.clone(),
                column: parent.to_owned(),
            },
        ];
        if !ends.iter().all(holds_values) {
            continue;
        }
        let name = names::value_table(&link.parent, parent);
        match tables.iter_mut().find(|t| t.name == name) {
            Some(table) => {
                for end in ends {
                    if !table.columns.contains(&end) {
                        let at = table.columns.len() - 1;
                        table.columns.insert(at, end);
                    }
                }
            }
            None => tables.push(SchemaValueTable {
                name,
                key: parent.to_owned(),
                columns: ends.to_vec(),
            }),
        }
    }
    tables
}

/// `graph` as a query is resolved against it: each key of several columns
/// keyed by the one column it is folded into ([`folded_key`]), and each
/// link between such keys a link between the folded columns at its two
/// ends, where it stands; each of the graph's hidden columns
/// ([`SchemaGraph::folds`]) added last to its table. A graph with neither
/// is as it is.
pub fn folded(graph: &SchemaGraph) -> SchemaGraph {
    // A key, or a link's end, is folded where the graph holds its fold:
    // every key of several columns, and a key of one date or timestamp
    // column (`date-keys.md`).
    let folded_at = |table: &str, columns: &[String]| {
        graph
            .folds
            .iter()
            .any(|f| f.table == table && f.parts.as_slice() == columns)
    };
    if graph.folds.is_empty() {
        return graph.clone();
    }
    let mut out = graph.clone();
    for fold in &graph.folds {
        if let Some(table) = out.tables.iter_mut().find(|t| t.name == fold.table)
            && table.column(&fold.column).is_none()
        {
            table.columns.push(GraphColumn {
                name: fold.column.clone(),
                dtype: Dtype::String,
                stype: Stype::Id,
            });
        }
    }
    for table in &mut out.tables {
        if !table.key.is_empty() && folded_at(&table.name, &table.key) {
            table.key = vec![folded_key(&table.key)];
        }
    }
    for at in 0..graph.links.len() {
        let link = &graph.links[at];
        if !(folded_at(&link.child, &link.child_columns)
            && folded_at(&link.parent, &link.parent_columns))
        {
            continue;
        }
        let source = folded_key(&link.child_columns);
        let target = folded_key(&link.parent_columns);
        if let Some(table) = out.tables.iter_mut().find(|t| t.name == link.parent)
            && table.key.is_empty()
        {
            table.key = vec![target.clone()];
        }
        out.links[at] = GraphLink {
            child: link.child.clone(),
            child_columns: vec![source],
            parent: link.parent.clone(),
            parent_columns: vec![target],
        };
    }
    out
}

/// A link of one column, `[foreign key, referenced key]`.
fn single(link: &[ColumnRef]) -> Result<GraphLink, CoreError> {
    let [child, parent] = link else {
        return Err(CoreError::new(
            Sentence::SchemaLinkUnread,
            "a link is not a foreign key and its key",
        )
        .with_field("field", Detail::text("schema")));
    };
    Ok(GraphLink {
        child: child.table.clone(),
        child_columns: vec![child.column.clone()],
        parent: parent.table.clone(),
        parent_columns: vec![parent.column.clone()],
    })
}

/// A link between keys of several columns: the foreign key's columns, then
/// the referenced key's ([`ends`]).
fn composite(link: &[ColumnRef]) -> GraphLink {
    let (foreign, referenced) = ends(link);
    GraphLink {
        child: foreign[0].table.clone(),
        child_columns: foreign.iter().map(|c| c.column.clone()).collect(),
        parent: referenced[0].table.clone(),
        parent_columns: referenced.iter().map(|c| c.column.clone()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(value: serde_json::Value) -> HeldSchema {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn a_held_column_of_a_type_no_query_names_is_left_out() {
        let graph = from_held(&held(serde_json::json!({
            "tables": [{"name": "t", "source": {"source": ["t"]}, "columns": [
                {"name": "id", "dtype": "int64", "stype": "ID", "stype_before_key": null},
                {"name": "odd", "dtype": "int8", "stype": "numerical", "stype_before_key": null},
                {"name": "none", "dtype": null, "stype": "numerical", "stype_before_key": null}],
             "primary_key": ["id"], "time_column": null}],
            "links": [],
        })))
        .unwrap();
        let table = graph.table("t").unwrap();
        assert_eq!(table.columns.len(), 1);
        assert_eq!(table.columns[0].dtype, Dtype::Int);
        assert_eq!(table.single_key(), Some("id"));
    }

    #[test]
    fn a_link_keeps_its_direction_and_a_composite_link_folds_in_place() {
        let graph = from_held(&held(serde_json::json!({
            "tables": [
                {"name": "offers", "source": {"source": ["offers"]}, "columns": [
                    {"name": "a", "dtype": "int64", "stype": "ID", "stype_before_key": null},
                    {"name": "b", "dtype": "int64", "stype": "ID", "stype_before_key": null}],
                 "primary_key": ["a", "b"], "time_column": null},
                {"name": "lines", "source": {"source": ["lines"]}, "columns": [
                    {"name": "id", "dtype": "int64", "stype": "ID", "stype_before_key": null},
                    {"name": "a", "dtype": "int64", "stype": "ID", "stype_before_key": null},
                    {"name": "b", "dtype": "int64", "stype": "ID", "stype_before_key": null}],
                 "primary_key": ["id"], "time_column": null}],
            "links": [[{"table": "lines", "column": "id"}, {"table": "lines", "column": "id"}]],
            "inference": {"unknown_tables": [], "key_declared": [], "time_declared": [],
                "times": {}, "links": [], "composite_links": [[
                    {"table": "lines", "column": "a"}, {"table": "lines", "column": "b"},
                    {"table": "offers", "column": "a"}, {"table": "offers", "column": "b"}]]},
        })))
        .unwrap();
        assert_eq!(graph.links.len(), 2);
        assert_eq!(graph.links[1].child, "lines");
        assert_eq!(graph.links[1].parent_columns, graph.tables[0].key);
        let folded = folded(&graph);
        let name = folded_key(&["a".into(), "b".into()]);
        assert_eq!(folded.tables[0].key, std::slice::from_ref(&name));
        assert!(folded.tables[1].column(&name).is_some());
        assert_eq!(
            folded.links[1].single(),
            Some((name.as_str(), name.as_str()))
        );
        assert_eq!(folded.links[0], graph.links[0]);
    }

    #[test]
    fn a_link_to_a_column_that_is_not_a_key_makes_one_table_of_its_values() {
        let graph = from_held(&held(serde_json::json!({
            "tables": [
                {"name": "cities", "source": {"source": ["cities"]}, "columns": [
                    {"name": "id", "dtype": "int64", "stype": "ID", "stype_before_key": null},
                    {"name": "name", "dtype": "string", "stype": "categorical", "stype_before_key": null}],
                 "primary_key": ["id"], "time_column": null},
                {"name": "people", "source": {"source": ["people"]}, "columns": [
                    {"name": "id", "dtype": "int64", "stype": "ID", "stype_before_key": null},
                    {"name": "home", "dtype": "string", "stype": "categorical", "stype_before_key": null},
                    {"name": "work", "dtype": "string", "stype": "categorical", "stype_before_key": null},
                    {"name": "city", "dtype": "int64", "stype": "ID", "stype_before_key": null}],
                 "primary_key": ["id"], "time_column": null}],
            "links": [
                [{"table": "people", "column": "home"}, {"table": "cities", "column": "name"}],
                [{"table": "people", "column": "city"}, {"table": "cities", "column": "id"}],
                [{"table": "people", "column": "work"}, {"table": "cities", "column": "name"}]],
        })))
        .unwrap();
        let at = |table: &str, column: &str| ColumnRef {
            table: table.into(),
            column: column.into(),
        };
        // The link to the key makes none; the two links to `name` make one,
        // the later child before the referenced column.
        assert_eq!(
            graph.value_tables,
            [SchemaValueTable {
                name: names::value_table("cities", "name"),
                key: "name".into(),
                columns: vec![
                    at("people", "home"),
                    at("people", "work"),
                    at("cities", "name")
                ],
            }]
        );
        assert!(graph.folds.is_empty());
    }

    #[test]
    fn a_key_of_several_columns_is_one_hidden_column_listed_once() {
        let graph = from_held(&held(serde_json::json!({
            "tables": [
                {"name": "offers", "source": {"source": ["offers"]}, "columns": [
                    {"name": "a", "dtype": "int64", "stype": "ID", "stype_before_key": null},
                    {"name": "b", "dtype": "int64", "stype": "ID", "stype_before_key": null}],
                 "primary_key": ["a", "b"], "time_column": null},
                {"name": "lines", "source": {"source": ["lines"]}, "columns": [
                    {"name": "id", "dtype": "int64", "stype": "ID", "stype_before_key": null},
                    {"name": "a", "dtype": "int64", "stype": "ID", "stype_before_key": null},
                    {"name": "b", "dtype": "int64", "stype": "ID", "stype_before_key": null}],
                 "primary_key": ["id"], "time_column": null}],
            "links": [],
            "inference": {"unknown_tables": [], "key_declared": [], "time_declared": [],
                "times": {}, "links": [], "composite_links": [[
                    {"table": "lines", "column": "a"}, {"table": "lines", "column": "b"},
                    {"table": "offers", "column": "a"}, {"table": "offers", "column": "b"}]]},
        })))
        .unwrap();
        let name = folded_key(&["a".into(), "b".into()]);
        let fold = |table: &str| sdm_contract::graph::FoldedKey {
            table: table.into(),
            column: name.clone(),
            parts: vec!["a".into(), "b".into()],
        };
        assert_eq!(graph.folds, [fold("offers"), fold("lines")]);
    }
}
