// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Routes through a foreign key: written as a path from the key it refers
//! to, as `FOR EACH T.c` on the key names the table of its values.
#[allow(
    dead_code,
    reason = "shared helpers include schemas used by other test binaries"
)]
mod pql_support;
use pql_support::{NoZones, facts, profile};
use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::ops::{ColumnRef, Dtype, Stype};
use sdm_contract::plan::Plan;
use sdm_contract::pql::{NodeKind, PqlNode};
use sdm_contract::question::Question;
use sdm_core::pql::{Validation, resolve};

fn column(name: &str, dtype: Dtype, stype: Stype) -> GraphColumn {
    GraphColumn {
        name: name.into(),
        dtype,
        stype,
    }
}

fn id(name: &str) -> GraphColumn {
    column(name, Dtype::Int, Stype::Id)
}

fn at(table: &str, column: &str) -> ColumnRef {
    ColumnRef {
        table: table.into(),
        column: column.into(),
    }
}

/// A link: `child.column` holds values of `parent`'s key column.
fn link(child: (&str, &str), parent: (&str, &str)) -> GraphLink {
    GraphLink {
        child: child.0.into(),
        child_columns: vec![child.1.into()],
        parent: parent.0.into(),
        parent_columns: vec![parent.1.into()],
    }
}

fn table(name: &str, key: &str, time: Option<&str>, columns: Vec<GraphColumn>) -> GraphTable {
    let mut all = vec![id(key)];
    all.extend(columns);
    if let Some(time) = time {
        all.push(column(time, Dtype::Time, Stype::Timestamp));
    }
    GraphTable {
        name: name.into(),
        key: vec![key.into()],
        time_column: time.map(Into::into),
        later_time_columns: Vec::new(),
        end_time_column: None,
        columns: all,
    }
}

/// Orders billed to and shipped to addresses; order details, each with
/// two links to its order; regions holding addresses; and employees,
/// each linked to its manager, with their events.
fn schema() -> SchemaGraph {
    sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![
            table(
                "addresses",
                "address_id",
                None,
                vec![
                    id("region_id"),
                    column("city", Dtype::String, Stype::Categorical),
                ],
            ),
            table(
                "orders",
                "order_id",
                Some("placed"),
                vec![
                    id("bill_to"),
                    id("ship_to"),
                    column("status", Dtype::String, Stype::Categorical),
                ],
            ),
            table(
                "details",
                "detail_id",
                Some("at"),
                vec![
                    id("a_order_id"),
                    id("b_order_id"),
                    column("amount", Dtype::Float, Stype::Numerical),
                ],
            ),
            table(
                "regions",
                "region_id",
                Some("opened"),
                vec![column("name", Dtype::String, Stype::Categorical)],
            ),
            table("stock", "stock_id", Some("at"), vec![id("region_id")]),
            table("employees", "employee_id", None, vec![id("manager_id")]),
            table("events", "event_id", Some("at"), vec![id("employee_id")]),
        ],
        links: vec![
            link(("orders", "bill_to"), ("addresses", "address_id")),
            link(("orders", "ship_to"), ("addresses", "address_id")),
            link(("details", "a_order_id"), ("orders", "order_id")),
            link(("details", "b_order_id"), ("orders", "order_id")),
            link(("addresses", "region_id"), ("regions", "region_id")),
            link(("stock", "region_id"), ("regions", "region_id")),
            link(("employees", "manager_id"), ("employees", "employee_id")),
            link(("events", "employee_id"), ("employees", "employee_id")),
        ],
        left_out: vec![],
        ..SchemaGraph::default()
    })
}

fn read(query: &str) -> Validation {
    read_for(query, "RELATIONAL")
}

fn read_for(query: &str, model: &str) -> Validation {
    let schema = schema();
    let asked = own_clock(query, &schema);
    resolve(asked, &schema, &profile(model), &facts(), &NoZones).unwrap()
}

/// `query` with `window_on` naming its target table where it has a time of
/// its own: what these routes mean by a window (`window-clock.md`).
fn own_clock(query: &str, schema: &SchemaGraph) -> Question {
    // The aggregated column is the last item of a written path.
    let target = query
        .split_once('(')
        .and_then(|(_, rest)| rest.split(',').next())
        .and_then(|aggregation| aggregation.rsplit(" -> ").next())
        .and_then(|item| item.split_once('.'))
        .map(|(table, _)| table.to_owned());
    Question {
        window_on: target.filter(|t| {
            schema
                .table(t)
                .is_some_and(|table| table.time_column.is_some())
        }),
        ..Question::text(query)
    }
}

fn accepted(query: &str) -> Validation {
    let validation = read(query);
    assert!(
        validation.query.is_some(),
        "{query}: {:?}",
        validation.diagnostics
    );
    validation
}

/// The entity column of an accepted query, through its filter.
fn entity(validation: &Validation) -> ColumnRef {
    let query = validation.query.as_ref().unwrap();
    let node = match &query.entity.kind {
        NodeKind::Filter { target, .. } => target.as_ref(),
        _ => &query.entity,
    };
    match &node.kind {
        NodeKind::Column { column } => column.clone(),
        other => panic!("{other:?}"),
    }
}

/// The links, `table.column`, of the target's aggregation's route.
fn followed(validation: &Validation) -> Vec<String> {
    /// The aggregated table and the table it is joined to.
    fn find(node: &PqlNode) -> Option<(String, String)> {
        match &node.kind {
            NodeKind::Join {
                target, lhs_key, ..
            } => match &target.kind {
                NodeKind::Aggregation { target, .. } => {
                    let column = match &target.kind {
                        NodeKind::Filter { target, .. } => target,
                        _ => target,
                    };
                    match &column.kind {
                        NodeKind::Column { column } => {
                            Some((column.table.clone(), lhs_key.table.clone()))
                        }
                        _ => None,
                    }
                }
                _ => find(target),
            },
            _ => None,
        }
    }
    let (start, goal) =
        find(&validation.query.as_ref().unwrap().target).expect("the target aggregates");
    plan(validation)
        .path(&start, &goal)
        .expect("a path to the joined table")
        .links()
        .map(|l| format!("{}.{}", l.child, l.child_columns.join(", ")))
        .collect()
}

fn plan(validation: &Validation) -> &Plan {
    validation.plan.as_ref().expect("planned")
}

#[test]
fn a_key_that_is_also_a_link_keeps_its_meaning() {
    let mut schema = schema();
    // Each address's profile is keyed by the address it describes.
    schema.tables.push(table(
        "profiles",
        "address_id",
        None,
        vec![column("note", Dtype::String, Stype::Categorical)],
    ));
    schema.links.insert(
        2,
        link(("profiles", "address_id"), ("addresses", "address_id")),
    );
    let validation = resolve(
        "PREDICT COUNT(orders.ship_to -> orders.*, 0, 30, days) FOR EACH addresses.address_id",
        &schema,
        &profile("RELATIONAL"),
        &facts(),
        &NoZones,
    )
    .unwrap();
    assert_eq!(entity(&validation), at("addresses", "address_id"));
    let validation = resolve(
        "PREDICT profiles.note FOR EACH profiles.address_id",
        &schema,
        &profile("RELATIONAL"),
        &facts(),
        &NoZones,
    )
    .unwrap();
    assert!(validation.query.is_some(), "{:?}", validation.diagnostics);
    assert_eq!(entity(&validation), at("profiles", "address_id"));
}

#[test]
fn parallel_links_are_refused_and_each_written_path_follows_its_link() {
    let query = "PREDICT SUM(details.amount, 0, 30, days) FOR EACH orders.ship_to";
    let refused = read(query);
    assert!(refused.query.is_none());
    assert!(
        refused
            .diagnostics
            .iter()
            .any(|d| d.code == "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY")
    );
    for link in ["details.a_order_id", "details.b_order_id"] {
        let validation = read(&format!(
            "PREDICT SUM(orders.ship_to -> orders.order_id -> {link} -> details.amount, \
             0, 30, days) FOR EACH addresses.address_id"
        ));
        assert!(validation.query.is_some(), "{:?}", validation.diagnostics);
        assert_eq!(entity(&validation), at("addresses", "address_id"));
        assert_eq!(followed(&validation), [link, "orders.ship_to"]);
    }
}

#[test]
fn a_self_link_follows_the_link_once() {
    let validation = accepted(
        "PREDICT COUNT(employees.manager_id -> employees.employee_id -> events.employee_id -> \
         events.*, 0, 30, days) FOR EACH employees.employee_id",
    );
    assert_eq!(entity(&validation), at("employees", "employee_id"));
    assert_eq!(
        followed(&validation),
        ["events.employee_id", "employees.manager_id"]
    );
    // Left open, the employee's own events.
    let own = accepted("PREDICT COUNT(events.*, 0, 30, days) FOR EACH employees.employee_id");
    assert_eq!(followed(&own), ["events.employee_id"]);
}

/// Predicting for each value of a foreign key, a table no foreign key of
/// which points at the key's table is refused: every route to it leaves
/// that table by a column other than its key, so none can be written.
///
/// Assumptions:
/// - Stock reaches orders only up to regions and down through addresses.
#[test]
fn a_table_with_no_writable_route_from_a_foreign_key_s_values_is_refused() {
    let validation = read("PREDICT COUNT(stock.*, 0, 30, days) FOR EACH orders.ship_to");
    assert!(validation.query.is_none());
    assert!(
        validation
            .diagnostics
            .iter()
            .any(|d| d.code == "PQL_JOIN_MISSING_FOREIGN_KEY"),
        "{:?}",
        validation.diagnostics
    );
}

#[test]
fn no_route_to_the_counted_table_is_refused_naming_both_tables() {
    let validation = read("PREDICT COUNT(events.*, 0, 30, days) FOR EACH orders.ship_to");
    assert!(validation.query.is_none());
    let [diagnostic] = validation.diagnostics.as_slice() else {
        panic!("{:?}", validation.diagnostics);
    };
    assert_eq!(diagnostic.code, "PQL_JOIN_MISSING_FOREIGN_KEY");
    for named in ["events", "orders"] {
        assert!(diagnostic.message.contains(named), "{}", diagnostic.message);
    }
}
