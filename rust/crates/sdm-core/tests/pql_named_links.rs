// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A link named as the entity (`ambiguous-links.md`): `FOR EACH T.c`,
//! where `c` is a single-column foreign key, predicts for the rows `c`
//! refers to, and each aggregation follows a route up to `T`, then `c`.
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
use sdm_contract::{Detail, Sentence};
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
    let target = query
        .split_once('(')
        .and_then(|(_, rest)| rest.split_once('.'))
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
fn a_named_link_predicts_for_the_rows_it_refers_to_and_is_followed_alone() {
    for link in ["ship_to", "bill_to"] {
        let validation = accepted(&format!(
            "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.{link}"
        ));
        assert_eq!(entity(&validation), at("addresses", "address_id"));
        let query = validation.query.as_ref().unwrap();
        let carried = query.link.as_ref().expect("the link is carried");
        assert_eq!(carried.from, at("orders", link));
        assert_eq!(carried.to, at("addresses", "address_id"));
        assert_eq!(followed(&validation), [format!("orders.{link}")]);
        assert!(
            plan(&validation).choices.is_empty(),
            "{:?}",
            plan(&validation).choices
        );
        assert!(plan(&validation).link_warnings.is_empty());
        // Written back as the caller wrote it.
        assert_eq!(
            validation.text.as_deref(),
            Some(format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.{link}").as_str())
        );
    }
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
        Question {
            via: vec!["orders.ship_to".into()],
            ..Question::text("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH addresses.address_id")
        },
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
    assert!(validation.query.unwrap().link.is_none());
}

#[test]
fn a_named_entity_link_controls_reverse_filter_reads() {
    let mut schema = schema();
    schema
        .links
        .retain(|link| link.child_columns != ["b_order_id"]);
    let query = "PREDICT SUM(details.amount, 0, 30, days) \
                 FOR EACH orders.ship_to WHERE details.amount > 10";
    let validation = resolve(
        own_clock(query, &schema),
        &schema,
        &profile("RELATIONAL"),
        &facts(),
        &NoZones,
    )
    .unwrap();
    assert!(validation.query.is_some(), "{:?}", validation.diagnostics);
    let (_, reference) = plan(&validation).reference("addresses", "details").unwrap();
    assert_eq!(
        reference
            .path
            .links()
            .map(|link| link.child_columns[0].as_str())
            .collect::<Vec<_>>(),
        ["ship_to", "a_order_id"]
    );
}

#[test]
fn a_named_self_link_is_read_down_in_an_entity_filter() {
    let validation = accepted(
        "PREDICT COUNT(events.*, 0, 30, days) FOR EACH employees.manager_id \
         WHERE events.employee_id > 1",
    );
    let (_, reference) = plan(&validation).reference("employees", "events").unwrap();
    assert_eq!(reference.path.up(), [false, false]);
    assert_eq!(
        reference
            .path
            .links()
            .map(|link| link.child_columns[0].as_str())
            .collect::<Vec<_>>(),
        ["manager_id", "employee_id"]
    );
}

#[test]
fn routes_up_to_the_link_s_table_are_chosen_among_then_the_link_taken() {
    let query = "PREDICT SUM(details.amount, 0, 30, days) FOR EACH orders.ship_to";
    let refused = read(query);
    assert!(refused.query.is_none());
    assert!(
        refused
            .diagnostics
            .iter()
            .any(|d| d.code == "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY")
    );
    let schema = schema();
    for link in ["details.a_order_id", "details.b_order_id"] {
        let mut question = own_clock(query, &schema);
        question.via = vec![link.into()];
        let validation = resolve(
            question,
            &schema,
            &profile("RELATIONAL"),
            &facts(),
            &NoZones,
        )
        .unwrap();
        assert!(validation.query.is_some(), "{:?}", validation.diagnostics);
        assert_eq!(entity(&validation), at("addresses", "address_id"));
        assert_eq!(followed(&validation), [link, "orders.ship_to"]);
        assert!(plan(&validation).choices.is_empty());
    }
}

#[test]
fn a_self_link_follows_the_link_once() {
    let validation = accepted("PREDICT COUNT(events.*, 0, 30, days) FOR EACH employees.manager_id");
    assert_eq!(entity(&validation), at("employees", "employee_id"));
    assert_eq!(
        followed(&validation),
        ["events.employee_id", "employees.manager_id"]
    );
    assert!(
        plan(&validation).choices.is_empty(),
        "{:?}",
        plan(&validation).choices
    );
    // Left open, the employee's own events.
    let own = accepted("PREDICT COUNT(events.*, 0, 30, days) FOR EACH employees.employee_id");
    assert_eq!(followed(&own), ["events.employee_id"]);
    assert!(own.query.unwrap().link.is_none());
}

#[test]
fn the_link_s_target_table_ignores_the_link_and_warns() {
    let validation = accepted("PREDICT addresses.city FOR EACH orders.ship_to");
    assert_eq!(entity(&validation), at("addresses", "address_id"));
    let [warning] = plan(&validation).link_warnings.as_slice() else {
        panic!("{:?}", plan(&validation).link_warnings);
    };
    assert_eq!(warning.sentence, Sentence::RouteLinkNotUsed);
    assert_eq!(warning.fields["link"], Detail::text("orders.ship_to"));
    assert_eq!(warning.fields["entity"], Detail::text("addresses"));
    assert_eq!(warning.fields["key"], Detail::text("address_id"));
}

#[test]
fn a_table_that_does_not_reach_the_link_s_table_takes_another_route_and_warns() {
    let validation = accepted("PREDICT COUNT(stock.*, 0, 30, days) FOR EACH orders.ship_to");
    // Up to regions, then down to addresses: one route, both its links.
    assert_eq!(
        followed(&validation),
        ["stock.region_id", "addresses.region_id"]
    );
    let [warning] = plan(&validation).link_warnings.as_slice() else {
        panic!("{:?}", plan(&validation).link_warnings);
    };
    // Stock reaches addresses by no route at all, but regions; neither
    // through orders.
    assert_eq!(warning.sentence, Sentence::RouteLinkNotFollowed);
    assert_eq!(warning.fields["link"], Detail::text("orders.ship_to"));
    assert_eq!(warning.fields["linking"], Detail::text("orders"));
    assert_eq!(warning.fields["aggregated"], Detail::text("stock"));
}

#[test]
fn no_route_to_either_table_is_refused_naming_the_link_and_both_tables() {
    let validation = read("PREDICT COUNT(events.*, 0, 30, days) FOR EACH orders.ship_to");
    assert!(validation.query.is_none());
    let [diagnostic] = validation.diagnostics.as_slice() else {
        panic!("{:?}", validation.diagnostics);
    };
    assert_eq!(diagnostic.code, "PQL_JOIN_MISSING_FOREIGN_KEY");
    for named in ["events", "orders", "addresses", "orders.ship_to"] {
        assert!(diagnostic.message.contains(named), "{}", diagnostic.message);
    }
}

#[test]
fn the_entity_s_checks_read_the_table_the_link_refers_to() {
    // A static target on a table with a time column, for an entity table
    // without one, may leak: addresses has none, orders has one.
    let linked = read_for(
        "PREDICT regions.name FOR EACH orders.ship_to",
        "FINE_TUNING",
    );
    let keyed = read_for(
        "PREDICT regions.name FOR EACH addresses.address_id",
        "FINE_TUNING",
    );
    assert!(linked.query.is_some(), "{:?}", linked.diagnostics);
    let codes = |v: &Validation| {
        v.diagnostics
            .iter()
            .map(|d| d.code.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(codes(&linked), ["PQL_TIME_POTENTIAL_LEAKAGE"]);
    assert_eq!(codes(&linked), codes(&keyed));
    assert!(
        linked.diagnostics[0]
            .message
            .contains("Entity table addresses")
    );
}

#[test]
fn a_condition_on_the_link_s_table_chooses_the_rows_that_follow_it() {
    let validation = accepted(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.ship_to \
         WHERE orders.status = 'open' AND addresses.city = 'x'",
    );
    let query = validation.query.as_ref().unwrap();
    let named = query.link.as_ref().unwrap();
    let Some(member) = &named.member else {
        panic!("{named:?}")
    };
    let NodeKind::Condition { target, .. } = &member.kind else {
        panic!("{member:?}")
    };
    assert!(
        matches!(&target.kind, NodeKind::Column { column } if *column == at("orders", "status"))
    );
    // The condition on the entity's own table chooses entities.
    let NodeKind::Filter { condition, .. } = &query.entity.kind else {
        panic!("{:?}", query.entity)
    };
    let NodeKind::Condition { target, .. } = &condition.kind else {
        panic!("{condition:?}")
    };
    assert!(
        matches!(&target.kind, NodeKind::Column { column } if *column == at("addresses", "city"))
    );
    assert!(named.lifted.is_empty());
}
