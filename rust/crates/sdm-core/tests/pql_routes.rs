// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parallel relationships require a choice, offered by link column name
//! regardless of schema order; each written path follows that route. A
//! path through a key folded into a hidden column is written with the
//! key's own columns.
#[allow(
    dead_code,
    reason = "shared helpers include schemas used by other test binaries"
)]
mod pql_support;
use pql_support::{NoZones, facts, link, profile, schema as named_schema, table};
use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::names;
use sdm_contract::ops::{ColumnRef, Dtype, Stype};
use sdm_contract::pql::{HopKey, JoinHop, NodeKind};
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
                later_time_columns: Vec::new(),
                end_time_column: None,
                columns: vec![column("user_id", Dtype::Int, Stype::Id)],
            },
            GraphTable {
                name: "events".into(),
                key: vec!["event_id".into()],
                time_column: Some("at".into()),
                later_time_columns: Vec::new(),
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

/// Schema 1 without reviews, its products dated and linked to their
/// brands.
fn branded() -> SchemaGraph {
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
        later_time_columns: Vec::new(),
        end_time_column: None,
        columns: vec![
            column("brand_id", Dtype::Int, Stype::Id),
            column("country", Dtype::String, Stype::Categorical),
        ],
    });
    graph
        .links
        .push(GraphLink::one("products", "brand_id", "brands", "brand_id"));
    graph
}

/// A static target whose entity filter counts products bought, by the
/// orders' time, of a brand of one country.
const BRANDED: &str = "PREDICT users.age FOR EACH users.user_id WHERE COUNT(orders.user_id -> \
                       orders.product_id -> products.product_id -> products.* WHERE \
                       brands.country = 'US', -INF, 0, days) > 0";

#[test]
fn a_static_filter_clock_keeps_its_predicates_parent_reference() {
    let graph = branded();
    let validation = resolve(
        Question {
            window_on: Some("orders".into()),
            ..Question::text(BRANDED)
        },
        &graph,
        &profile("RELATIONAL"),
        &facts(),
        &NoZones,
    )
    .unwrap();
    assert!(validation.query.is_some(), "{:?}", validation.diagnostics);
    assert!(
        validation
            .plan
            .unwrap()
            .reference(
                "orders",
                "brands",
                &[hop(("products", "brand_id"), ("brands", "brand_id"))]
            )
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
        let (_, category) = plan
            .reference(
                event,
                "products",
                &[hop((event, "product_id"), ("products", "product_id"))],
            )
            .unwrap();
        assert_eq!(category.path.tables(), [event, "products"]);
    }
}

/// Accounts; balances, one each day, keyed by their snapshot, which is
/// also their time, each of one account; and events, each pointing at a
/// snapshot, dated by `at` where `timed`. A snapshot of `dtype` time is
/// folded into a hidden key column at the key and at the link to it; one
/// of text, as SQLite holds dates, is not.
fn snapshots(dtype: Dtype, timed: bool) -> SchemaGraph {
    sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![
            table(
                "accounts",
                "account_id",
                None,
                &[("account_id", Dtype::Int, Stype::Id)],
            ),
            table(
                "balances",
                "snapshot",
                Some("snapshot"),
                &[
                    ("snapshot", dtype, Stype::Timestamp),
                    ("account_id", Dtype::Int, Stype::Id),
                    ("balance", Dtype::Int, Stype::Numerical),
                ],
            ),
            table(
                "events",
                "event_id",
                timed.then_some("at"),
                &[
                    ("event_id", Dtype::Int, Stype::Id),
                    ("snapshot", dtype, Stype::Timestamp),
                    ("kind", Dtype::String, Stype::Categorical),
                    ("at", Dtype::Time, Stype::Timestamp),
                ],
            ),
        ],
        links: vec![
            link(("balances", "account_id"), ("accounts", "account_id")),
            link(("events", "snapshot"), ("balances", "snapshot")),
        ],
        ..SchemaGraph::default()
    })
}

/// Each account's events, through its balances' snapshots.
const THROUGH_SNAPSHOTS: &str = "PREDICT COUNT(balances.account_id -> balances.snapshot -> \
                                 events.snapshot -> events.*, 0, 30, days) FOR EACH \
                                 accounts.account_id";

fn resolved(query: &str, schema: &SchemaGraph) -> Validation {
    resolve(query, schema, &profile("RELATIONAL"), &facts(), &NoZones).unwrap()
}

fn at(table: &str, column: &str) -> ColumnRef {
    ColumnRef {
        table: table.into(),
        column: column.into(),
    }
}

fn hop(start: (&str, &str), end: (&str, &str)) -> JoinHop {
    let side = |(table, column): (&str, &str)| HopKey {
        table: table.into(),
        columns: vec![column.into()],
    };
    JoinHop {
        start: side(start),
        end: side(end),
    }
}

/// The checked query's join: its two keys and its hops.
fn join(validation: &Validation) -> (ColumnRef, ColumnRef, Vec<JoinHop>) {
    let query = validation.query.as_ref().expect("the query is accepted");
    let NodeKind::Join {
        lhs_key,
        rhs_key,
        hops,
        ..
    } = &query.target.kind
    else {
        panic!("the target is not joined: {:?}", query.target.kind);
    };
    (lhs_key.clone(), rhs_key.clone(), hops.clone())
}

/// The hidden column a snapshot is folded into.
fn hidden() -> String {
    names::folded_key(&["snapshot".to_owned()])
}

/// A path written through a link to a timestamp key joins on the key's
/// hidden column at both ends, as the engine reads it; the query's text
/// keeps the path as written.
///
/// Assumptions:
/// - Balances are keyed by a timestamp, so the key and the events' link to
///   it are folded into a hidden column.
#[test]
fn a_written_path_through_a_timestamp_key_joins_on_its_hidden_column() {
    let validation = resolved(THROUGH_SNAPSHOTS, &snapshots(Dtype::Time, false));
    let hidden = hidden();
    assert_eq!(
        join(&validation),
        (
            at("accounts", "account_id"),
            at("events", &hidden),
            vec![
                hop(("accounts", "account_id"), ("balances", "account_id")),
                hop(("balances", &hidden), ("events", &hidden)),
            ]
        )
    );
    assert_eq!(validation.text.as_deref(), Some(THROUGH_SNAPSHOTS));
}

/// The same path over a key of text joins on the columns as written.
///
/// Assumptions:
/// - The snapshot is text, as SQLite holds a date, so nothing is folded.
#[test]
fn a_written_path_through_a_text_date_key_joins_on_its_own_columns() {
    let validation = resolved(THROUGH_SNAPSHOTS, &snapshots(Dtype::String, false));
    assert_eq!(
        join(&validation),
        (
            at("accounts", "account_id"),
            at("events", "snapshot"),
            vec![
                hop(("accounts", "account_id"), ("balances", "account_id")),
                hop(("balances", "snapshot"), ("events", "snapshot")),
            ]
        )
    );
}

/// With no path written, the refusal offers the path through the
/// timestamp key as a query writes it, not by its hidden column.
///
/// Assumptions:
/// - No foreign key of events points at accounts; the one route runs
///   through balances and the folded link to their key.
#[test]
fn an_unwritten_path_through_a_timestamp_key_is_offered_as_written() {
    let validation = resolved(
        "PREDICT COUNT(events.*, 0, 30, days) FOR EACH accounts.account_id",
        &snapshots(Dtype::Time, false),
    );
    assert!(validation.query.is_none());
    let [diagnostic] = validation.diagnostics.as_slice() else {
        panic!("{:?}", validation.diagnostics);
    };
    assert_eq!(diagnostic.code, "PQL_JOIN_MISSING_FOREIGN_KEY");
    assert!(
        diagnostic.message.contains(
            "Write one of these in place of 'events.*': 'balances.account_id -> \
             balances.snapshot -> events.snapshot -> events.*'."
        ),
        "{}",
        diagnostic.message
    );
}

/// A path written from a timestamp key's own entity joins its first hop on
/// the hidden columns, as the same query with no path does.
///
/// Assumptions:
/// - The entity is the timestamp key, read on its hidden column.
/// - Events are dated by `at`, the window's clock.
#[test]
fn a_written_first_hop_from_a_timestamp_key_entity_joins_on_its_hidden_column() {
    let schema = snapshots(Dtype::Time, true);
    let written = resolved(
        "PREDICT COUNT(events.snapshot -> events.*, 0, 30, days) FOR EACH balances.snapshot",
        &schema,
    );
    let hidden = hidden();
    assert_eq!(
        join(&written),
        (
            at("balances", &hidden),
            at("events", &hidden),
            vec![hop(("balances", &hidden), ("events", &hidden))]
        )
    );
    let unwritten = resolved(
        "PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot",
        &schema,
    );
    assert_eq!(join(&written), join(&unwritten));
}

/// A forecast's steps and a ranking's candidate questions write a path
/// through a timestamp key as the query wrote it.
///
/// Assumptions:
/// - Each step and each candidate is a new query text, validated again.
#[test]
fn steps_and_candidates_write_a_path_through_a_timestamp_key_as_written() {
    let schema = snapshots(Dtype::Time, false);
    let forecast = resolved(
        &THROUGH_SNAPSHOTS.replace(") FOR EACH", ") FORECAST 2 TIMEFRAMES FOR EACH"),
        &schema,
    );
    assert_eq!(
        forecast.steps.expect("a forecast").step(1),
        THROUGH_SNAPSHOTS
    );
    let ranking = resolved(
        "PREDICT LIST_DISTINCT(balances.account_id -> balances.snapshot -> events.snapshot -> \
         events.kind, 0, 30, days) RANK TOP 2 FOR EACH accounts.account_id",
        &schema,
    );
    let ranked = ranking.ranking.and_then(|r| r.ranked).expect("a ranking");
    assert_eq!(
        ranked.question("'x'", str::to_owned).as_deref(),
        Some(
            "PREDICT COUNT(balances.account_id -> balances.snapshot -> events.snapshot -> \
             events.* WHERE events.kind='x', 0, 30, days) > 0 FOR EACH accounts.account_id"
        )
    );
}

/// A refusal of a hop that is no link names the columns as the query wrote
/// them, never the hidden column a timestamp key is read on.
///
/// Assumptions:
/// - `balances.snapshot` is read on its hidden column before the hops are
///   checked; no link joins it and `events.event_id`.
#[test]
fn a_refusal_after_a_timestamp_key_names_its_column_as_written() {
    let validation = resolved(
        "PREDICT COUNT(balances.account_id -> balances.snapshot -> events.event_id -> \
         events.*, 0, 30, days) FOR EACH accounts.account_id",
        &snapshots(Dtype::Time, false),
    );
    let [diagnostic] = validation.diagnostics.as_slice() else {
        panic!("{:?}", validation.diagnostics);
    };
    assert_eq!(diagnostic.code, "PQL_JOIN_PATH_NOT_A_LINK");
    assert!(
        diagnostic
            .message
            .contains("No link of the schema joins balances.snapshot and events.event_id."),
        "{}",
        diagnostic.message
    );
}

/// Every text written back for a timestamp key's own entity names it as
/// the query wrote it: the query's text, a forecast's steps and a
/// ranking's candidate questions.
///
/// Assumptions:
/// - The entity is read on the key's hidden column ([`join`] shows it).
/// - Events are dated by `at`, the window's clock.
#[test]
fn texts_written_back_for_a_timestamp_key_entity_name_its_column() {
    let schema = snapshots(Dtype::Time, true);
    let query = "PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot";
    assert_eq!(resolved(query, &schema).text.as_deref(), Some(query));
    let forecast = resolved(
        &query.replace(") FOR EACH", ") FORECAST 2 TIMEFRAMES FOR EACH"),
        &schema,
    );
    assert_eq!(forecast.steps.expect("a forecast").step(1), query);
    let ranking = resolved(
        "PREDICT LIST_DISTINCT(events.kind, 0, 30, days) RANK TOP 2 FOR EACH balances.snapshot",
        &schema,
    );
    let ranked = ranking.ranking.and_then(|r| r.ranked).expect("a ranking");
    assert_eq!(
        ranked.question("'x'", str::to_owned).as_deref(),
        Some(
            "PREDICT COUNT(events.* WHERE events.kind='x', 0, 30, days) > 0 FOR EACH \
             balances.snapshot"
        )
    );
}

/// The facts a host is given name a timestamp key's entity column as the
/// query wrote it, since the host reads its own rows by it.
///
/// Assumptions:
/// - The target is a column of the entity's own table, so the facts name
///   both columns.
#[test]
fn query_facts_name_a_timestamp_key_entity_as_written() {
    let schema = snapshots(Dtype::Time, false);
    let validation = resolved(
        "PREDICT balances.balance FOR EACH balances.snapshot",
        &schema,
    );
    let facts = validation
        .to_result(&schema)
        .query
        .expect("the query is accepted");
    let columns = facts.columns.expect("both columns are named");
    assert_eq!(columns.entity, at("balances", "snapshot"));
    assert_eq!(columns.target, at("balances", "balance"));
}

/// A column of another table in an aggregation's filter is read along its
/// join's hops from the aggregated rows: the plan's reference to it is the
/// path those hops make, nothing searched.
///
/// Assumptions:
/// - Orders reach products by one link, `orders.product_id`.
#[test]
fn a_filter_column_is_read_along_its_join_s_hops() {
    let schema = named_schema("schema-1");
    let validation = resolved(
        "PREDICT SUM(orders.amount WHERE products.category = 'a', 0, 30, days) \
         FOR EACH users.user_id",
        &schema,
    );
    let plan = validation.plan.as_ref().expect("planned");
    let hops = [hop(("orders", "product_id"), ("products", "product_id"))];
    let (_, reference) = plan
        .reference("orders", "products", &hops)
        .expect("a reference by the join's hops");
    let planner = sdm_plan::Planner::new(&schema, &at("users", "user_id")).unwrap();
    assert_eq!(reference.path, planner.read_path(&hops).unwrap());
    assert_eq!(reference.path.tables(), ["orders", "products"]);
}

/// A window counting another table's rows reads its filter's column of a
/// third table from those rows: up the aggregation's own path to the
/// aggregated table, then along the column's join's hops.
///
/// Assumptions:
/// - `window_on` names orders, so the window over products counts orders.
/// - Products reach brands by one link, `products.brand_id`.
#[test]
fn a_counted_window_reads_its_filter_column_from_the_counted_rows() {
    let validation = resolve(
        Question {
            window_on: Some("orders".into()),
            ..Question::text(BRANDED)
        },
        &branded(),
        &profile("RELATIONAL"),
        &facts(),
        &NoZones,
    )
    .unwrap();
    let plan = validation.plan.expect("planned");
    let (_, brand) = plan
        .reference(
            "orders",
            "brands",
            &[hop(("products", "brand_id"), ("brands", "brand_id"))],
        )
        .expect("a reference from the counted rows");
    assert_eq!(brand.path.tables(), ["orders", "products", "brands"]);
    assert_eq!(brand.path.up(), [true, true]);
}
