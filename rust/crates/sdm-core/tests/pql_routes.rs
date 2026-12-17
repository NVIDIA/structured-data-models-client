// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parallel relationships require a choice, offered by link column name
//! regardless of schema order; each written path follows that route.
#[allow(
    dead_code,
    reason = "shared helpers include schemas used by other test binaries"
)]
mod pql_support;
use pql_support::{NoZones, facts, profile, schema as named_schema};
use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::ops::{Dtype, Stype};
use sdm_contract::pql::NodeKind;
use sdm_contract::question::Question;
use sdm_core::pql::{Validation, resolve};

fn column(name: &str, dtype: Dtype, stype: Stype) -> GraphColumn {
    GraphColumn {
        name: name.into(),
        dtype,
        stype,
    }
}

/// `events` holding `keys` foreign keys into `users`, named `k00`, `k01`,
/// and so on, and `user_id` where `plain`, each its own link: as many
/// routes of one link.
fn schema(keys: usize, plain: bool) -> SchemaGraph {
    let mut names: Vec<String> = (0..keys).map(|k| format!("k{k:02}")).collect();
    if plain {
        names.push("user_id".into());
    }
    let mut events = vec![
        column("event_id", Dtype::Int, Stype::Id),
        column("at", Dtype::Time, Stype::Timestamp),
        column("amount", Dtype::Float, Stype::Numerical),
    ];
    events.extend(names.iter().map(|n| column(n, Dtype::Int, Stype::Id)));
    sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![
            GraphTable {
                name: "users".into(),
                key: vec!["user_id".into()],
                time_column: None,
                end_time_column: None,
                columns: vec![column("user_id", Dtype::Int, Stype::Id)],
            },
            GraphTable {
                name: "events".into(),
                key: vec!["event_id".into()],
                time_column: Some("at".into()),
                end_time_column: None,
                columns: events,
            },
        ],
        links: names
            .iter()
            // Declared last first: the order offered is not the schema's.
            .rev()
            .map(|n| GraphLink {
                child: "events".into(),
                child_columns: vec![n.clone()],
                parent: "users".into(),
                parent_columns: vec!["user_id".into()],
            })
            .collect(),
        left_out: vec![],
        ..SchemaGraph::default()
    })
}

fn read(keys: usize, plain: bool) -> Validation {
    resolve(
        "PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.user_id",
        &schema(keys, plain),
        &profile("RELATIONAL"),
        &facts(),
        &NoZones,
    )
    .unwrap()
}

/// The links the checked query's aggregation follows: the plan's path from
/// the aggregated table to the table it is joined to.
fn followed(validation: &Validation) -> Vec<String> {
    let query = validation.query.as_ref().expect("the query is accepted");
    let NodeKind::Join {
        target, lhs_key, ..
    } = &query.target.kind
    else {
        panic!("the target is not joined: {:?}", query.target.kind);
    };
    let NodeKind::Aggregation { target, .. } = &target.kind else {
        panic!("the join holds no aggregation");
    };
    let NodeKind::Column { column } = &target.kind else {
        panic!("the aggregation is not of a column");
    };
    let plan = validation.plan.as_ref().expect("planned");
    let path = plan
        .path(&column.table, &lhs_key.table)
        .expect("a path to the joined table");
    path.links().map(|l| l.child_columns.join(", ")).collect()
}

fn require_choice(
    query: &str,
    schema: &SchemaGraph,
    profile_name: &str,
    links: &[impl AsRef<str>],
) {
    let read = |text: &str| {
        resolve(
            Question::text(text),
            schema,
            &profile(profile_name),
            &facts(),
            &NoZones,
        )
        .unwrap()
    };
    let refused = read(query);
    assert!(refused.query.is_none());
    let diagnostic = refused
        .diagnostics
        .iter()
        .find(|d| d.code == "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY")
        .expect("parallel relationships require an explicit choice");
    // Each path offered, `'<link> -> <aggregated>'`, ready to paste.
    let (_, listed) = diagnostic
        .message
        .split_once("in place of '")
        .and_then(|(_, rest)| rest.split_once("': "))
        .expect("the refusal offers paths to write");
    let paths: Vec<&str> = listed
        .trim_end_matches('.')
        .split(", ")
        .map(|path| path.trim_matches('\''))
        .collect();
    let offered: Vec<&str> = paths
        .iter()
        .map(|path| path.split(" -> ").next().unwrap())
        .collect();
    assert_eq!(offered, links.iter().map(AsRef::as_ref).collect::<Vec<_>>());
    for (path, link) in paths.iter().zip(&offered) {
        let aggregated = path.rsplit(" -> ").next().unwrap();
        let written = query.replacen(&format!("({aggregated}"), &format!("({path}"), 1);
        let validation = read(&written);
        assert_eq!(followed(&validation), [link.split_once('.').unwrap().1]);
    }
}

#[test]
fn one_route_offers_no_choice() {
    let validation = read(1, false);
    assert_eq!(followed(&validation), ["k00"]);
}

#[test]
fn a_static_filter_clock_keeps_its_predicates_parent_reference() {
    let mut graph = named_schema("schema-1");
    graph.tables.retain(|table| table.name != "reviews");
    graph.links.retain(|link| link.child != "reviews");
    let products = graph
        .tables
        .iter_mut()
        .find(|table| table.name == "products")
        .unwrap();
    products.time_column = Some("created_at".into());
    products.columns.extend([
        column("created_at", Dtype::Time, Stype::Timestamp),
        column("brand_id", Dtype::Int, Stype::Id),
    ]);
    graph.tables.push(GraphTable {
        name: "brands".into(),
        key: vec!["brand_id".into()],
        time_column: None,
        end_time_column: None,
        columns: vec![
            column("brand_id", Dtype::Int, Stype::Id),
            column("country", Dtype::String, Stype::Categorical),
        ],
    });
    graph
        .links
        .push(GraphLink::one("products", "brand_id", "brands", "brand_id"));
    let validation = resolve(
        Question { window_on: Some("orders".into()), ..Question::text(
            "PREDICT users.age FOR EACH users.user_id WHERE COUNT(orders.user_id -> orders.product_id -> products.product_id -> products.* WHERE brands.country = 'US', -INF, 0, days) > 0"
        ) },
        &graph, &profile("RELATIONAL"), &facts(), &NoZones,
    ).unwrap();
    assert!(validation.query.is_some(), "{:?}", validation.diagnostics);
    assert!(
        validation
            .plan
            .unwrap()
            .reference("orders", "brands")
            .is_some(),
        "the predicate must be readable from the rows its clock counts"
    );
}

#[test]
fn a_static_target_keeps_a_clock_used_by_its_windowed_entity_filter() {
    let graph = named_schema("schema-1");
    for (clock, accepted) in [("orders", true), ("reviews", false), ("missing", false)] {
        let validation = resolve(
            Question {
                window_on: Some(clock.into()),
                ..Question::text("PREDICT users.age FOR EACH users.user_id WHERE COUNT(orders.*, -INF, 0, days) > 0")
            },
            &graph,
            &profile("RELATIONAL"),
            &facts(),
            &NoZones,
        ).unwrap();
        assert_eq!(
            validation.query.is_some(),
            accepted,
            "{clock}: {:?}",
            validation.diagnostics
        );
        if !accepted {
            assert!(
                validation
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE")
            );
        }
    }
    let mut graph = schema(2, false);
    graph.tables[0]
        .columns
        .push(column("age", Dtype::Int, Stype::Numerical));
    let validation = resolve(
        Question {
            window_on: Some("events".into()),
            ..Question::text(
                "PREDICT users.age FOR EACH users.user_id WHERE COUNT(events.*, -INF, 0, days) > 0",
            )
        },
        &graph,
        &profile("RELATIONAL"),
        &facts(),
        &NoZones,
    )
    .unwrap();
    assert!(validation.query.is_none());
    assert!(
        validation
            .diagnostics
            .iter()
            .any(|d| d.code == "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY")
    );
}

#[test]
fn a_static_target_refuses_an_inapplicable_window_clock() {
    let graph = named_schema("schema-3");
    for clock in ["people", "misspelled"] {
        let validation = resolve(
            Question {
                window_on: Some(clock.into()),
                ..Question::text("PREDICT people.churn FOR EACH people.person_id")
            },
            &graph,
            &profile("RELATIONAL"),
            &facts(),
            &NoZones,
        )
        .unwrap();
        assert!(
            validation.query.is_none(),
            "{clock}: clock was silently ignored"
        );
        assert!(
            validation
                .diagnostics
                .iter()
                .any(|d| d.code == "PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE")
        );
    }
}

#[test]
fn an_unsupported_clock_shape_is_distinct_from_a_missing_clock() {
    let graph = named_schema("schema-1");
    for aggregation in ["SUM", "AVG", "COUNT"] {
        let validation = resolve(
            Question {
                window_on: Some("orders".into()),
                ..Question::text(format!(
                    "PREDICT {aggregation}(orders.user_id -> orders.product_id -> \
                     products.product_id -> products.price, 0, 30, days) FOR EACH users.user_id"
                ))
            },
            &graph,
            &profile("RELATIONAL"),
            &facts(),
            &NoZones,
        )
        .unwrap();
        assert!(validation.query.is_none());
        let diagnostic = validation
            .diagnostics
            .iter()
            .find(|d| d.code == "PQL_TIME_AGGREGATION_UNSUPPORTED")
            .unwrap_or_else(|| panic!("{:?}", validation.diagnostics));
        assert!(
            diagnostic.message.contains("COUNT(products.*)"),
            "{}",
            diagnostic.message
        );
    }
}

#[test]
fn role_links_require_a_choice_offered_by_column_regardless_of_schema_order() {
    require_choice(
        "PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.user_id",
        &schema(3, false),
        "RELATIONAL",
        &["events.k00", "events.k01", "events.k02"],
    );
}

#[test]
fn a_plain_link_requires_a_choice_alongside_role_links() {
    require_choice(
        "PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.user_id",
        &schema(2, true),
        "RELATIONAL",
        &["events.k00", "events.k01", "events.user_id"],
    );
}

#[test]
fn every_route_is_offered_however_many() {
    require_choice(
        "PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.user_id",
        &schema(13, false),
        "RELATIONAL",
        &(0..13)
            .map(|k| format!("events.k{k:02}"))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn two_keys_into_one_table_require_a_choice() {
    require_choice(
        "PREDICT COUNT(trips.*, 0, 7, days) FOR EACH people.person_id",
        &named_schema("schema-4"),
        "FINE_TUNING",
        &["trips.driver_id", "trips.rider_id"],
    );
}

#[test]
fn candidate_questions_inherit_the_selected_event_and_its_clock() {
    let graph = named_schema("schema-1");
    let query =
        "PREDICT LIST_DISTINCT(products.category, 0, 30, days) RANK TOP 2 FOR EACH users.user_id";
    let read = |text: &str| {
        resolve(
            Question::text(text),
            &graph,
            &profile("RELATIONAL"),
            &facts(),
            &NoZones,
        )
        .unwrap()
    };
    let refused = read(query);
    assert!(
        refused
            .diagnostics
            .iter()
            .any(|d| d.code == "PQL_JOIN_MISSING_FOREIGN_KEY")
    );
    for (event, value) in [("orders", "quantity"), ("reviews", "rating")] {
        let query = query.replace(
            "(products.category,",
            &format!(
                "({event}.user_id -> {event}.product_id -> products.product_id -> \
                 products.category WHERE {event}.{value} > 1,"
            ),
        );
        let ranking = read(&query).ranking.unwrap().ranked.unwrap();
        let question = ranking.question("\"books\"", str::to_owned).unwrap();
        let plan = read(&question).plan.unwrap();
        let [clock] = plan.clocks.as_slice() else {
            panic!("expected one clock")
        };
        assert_eq!(clock.table, "products");
        assert_eq!(clock.counted, event);
        assert_eq!(clock.timed, event);
        assert_eq!(
            plan.path(event, "users").unwrap().tables(),
            [event, "users"]
        );
        let (_, category) = plan.reference(event, "products").unwrap();
        assert_eq!(category.path.tables(), [event, "products"]);
        assert_eq!(category.uses, sdm_contract::plan::Use::Read);
    }
}
