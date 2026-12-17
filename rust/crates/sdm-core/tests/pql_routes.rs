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
use sdm_contract::pql::{Dated, HopKey, JoinHop, NodeKind};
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
                unique_columns: Vec::new(),
                end_time_column: None,
                columns: vec![column("user_id", Dtype::Int, Stype::Id)],
            },
            GraphTable {
                name: "events".into(),
                key: vec!["event_id".into()],
                time_column: Some("at".into()),
                later_time_columns: Vec::new(),
                unique_columns: Vec::new(),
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
        unique_columns: Vec::new(),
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

/// A window over a table with a date of its own counts by its own dates:
/// `ON` naming another table's date, as `window_on` once could, is refused.
///
/// Assumptions:
/// - Products have their own time, `created_at`; orders have `ordered_at`.
#[test]
fn another_table_s_date_for_a_dated_table_is_refused() {
    let validation = resolve(
        BRANDED.replace("-INF, 0, days)", "-INF, 0, days ON orders.ordered_at)"),
        &branded(),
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
            .any(|d| d.code == "PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE"),
        "{:?}",
        validation.diagnostics
    );
}

#[test]
fn a_static_target_keeps_a_clock_used_by_its_windowed_entity_filter() {
    let graph = named_schema("schema-1");
    for (clock, accepted) in [("orders.ordered_at", true), ("reviews.created_at", false)] {
        let validation = resolve(
            format!(
                "PREDICT users.age FOR EACH users.user_id WHERE COUNT(orders.*, -INF, 0, days \
                 ON {clock}) > 0"
            ),
            &graph,
            &profile("RELATIONAL"),
            &facts(),
            &NoZones,
        )
        .unwrap();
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
        "PREDICT users.age FOR EACH users.user_id WHERE COUNT(events.*, -INF, 0, days) > 0",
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
fn an_unsupported_clock_shape_is_distinct_from_a_missing_clock() {
    let graph = named_schema("schema-1");
    for aggregation in ["SUM", "AVG", "COUNT"] {
        let validation = resolve(
            format!(
                "PREDICT {aggregation}(orders.user_id -> orders.product_id -> \
                 products.product_id -> products.price, 0, 30, days ON orders.ordered_at) FOR \
                 EACH users.user_id"
            ),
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
            diagnostic
                .message
                .contains("products.*, 0, 30, days ON orders.ordered_at)"),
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
    let query = "PREDICT LIST_DISTINCT(products.category, 0, 30, days ON orders.ordered_at) RANK \
                 TOP 2 FOR EACH users.user_id";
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
    for (event, value, date) in [
        ("orders", "quantity", "ordered_at"),
        ("reviews", "rating", "created_at"),
    ] {
        let query = format!(
            "PREDICT LIST_DISTINCT({event}.user_id -> {event}.product_id -> \
             products.product_id -> products.category WHERE {event}.{value} > 1, 0, 30, days \
             ON {event}.{date}) RANK TOP 2 FOR EACH users.user_id"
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
                                 events.snapshot -> events.*, 0, 30, days ON \
                                 balances.snapshot) FOR EACH accounts.account_id";

fn resolved(query: &str, schema: &SchemaGraph) -> Validation {
    resolve(query, schema, &profile("RELATIONAL"), &facts(), &NoZones).unwrap()
}

fn at(table: &str, column: &str) -> ColumnRef {
    ColumnRef {
        table: table.into(),
        column: column.into(),
    }
}

/// `table.column` as one side of a hop or join.
fn key(table: &str, column: &str) -> HopKey {
    HopKey {
        table: table.into(),
        columns: vec![column.into()],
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
fn join(validation: &Validation) -> (HopKey, HopKey, Vec<JoinHop>) {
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
///   it are folded into a hidden column, which the engine reads
///   ([`Validation::for_engine`]).
#[test]
fn a_written_path_through_a_timestamp_key_joins_on_its_hidden_column() {
    let schema = snapshots(Dtype::Time, false);
    let validation = resolved(THROUGH_SNAPSHOTS, &schema).for_engine(&schema);
    let hidden = hidden();
    assert_eq!(
        join(&validation),
        (
            key("accounts", "account_id"),
            key("events", &hidden),
            vec![
                hop(("accounts", "account_id"), ("balances", "account_id")),
                hop(("balances", &hidden), ("events", &hidden)),
            ]
        )
    );
    assert_eq!(validation.text.as_deref(), Some(THROUGH_SNAPSHOTS));
}

/// The validated query carries a path through a timestamp key on its real
/// columns, as written; only the engine's reading folds them.
///
/// Assumptions:
/// - Balances are keyed by a timestamp, which the run folds into a hidden
///   column.
#[test]
fn a_written_path_through_a_timestamp_key_carries_its_real_columns() {
    let validation = resolved(THROUGH_SNAPSHOTS, &snapshots(Dtype::Time, false));
    assert_eq!(
        join(&validation),
        (
            key("accounts", "account_id"),
            key("events", "snapshot"),
            vec![
                hop(("accounts", "account_id"), ("balances", "account_id")),
                hop(("balances", "snapshot"), ("events", "snapshot")),
            ]
        )
    );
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
            key("accounts", "account_id"),
            key("events", "snapshot"),
            vec![
                hop(("accounts", "account_id"), ("balances", "account_id")),
                hop(("balances", "snapshot"), ("events", "snapshot")),
            ]
        )
    );
}

/// With no path written, the query follows the one route through the
/// timestamp key. The validated query carries the same hops as the written
/// path, on their real columns.
///
/// Assumptions:
/// - No foreign key of events points at accounts; the one route runs
///   through balances and the folded link to their key.
#[test]
fn an_unwritten_path_through_a_timestamp_key_is_followed_as_written() {
    let schema = snapshots(Dtype::Time, false);
    let followed = resolved(
        "PREDICT COUNT(events.*, 0, 30, days ON balances.snapshot) FOR EACH accounts.account_id",
        &schema,
    );
    let written = resolved(THROUGH_SNAPSHOTS, &schema);
    assert_eq!(join(&followed), join(&written));
    assert_eq!(
        join(&followed),
        (
            key("accounts", "account_id"),
            key("events", "snapshot"),
            vec![
                hop(("accounts", "account_id"), ("balances", "account_id")),
                hop(("balances", "snapshot"), ("events", "snapshot")),
            ]
        )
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
    )
    .for_engine(&schema);
    let hidden = hidden();
    assert_eq!(
        join(&written),
        (
            key("balances", &hidden),
            key("events", &hidden),
            vec![hop(("balances", &hidden), ("events", &hidden))]
        )
    );
    let unwritten = resolved(
        "PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot",
        &schema,
    )
    .for_engine(&schema);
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
         events.kind, 0, 30, days ON balances.snapshot) RANK TOP 2 FOR EACH accounts.account_id",
        &schema,
    );
    let ranked = ranking.ranking.and_then(|r| r.ranked).expect("a ranking");
    assert_eq!(
        ranked.question("'x'", str::to_owned).as_deref(),
        Some(
            "PREDICT COUNT(balances.account_id -> balances.snapshot -> events.snapshot -> \
             events.* WHERE events.kind='x', 0, 30, days ON balances.snapshot) > 0 FOR EACH \
             accounts.account_id"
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
         events.*, 0, 30, days ON balances.snapshot) FOR EACH accounts.account_id",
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
    let planner = sdm_plan::Planner::new(&schema, &key("users", "user_id"));
    assert_eq!(reference.path, planner.read_path(&hops).unwrap());
    assert_eq!(reference.path.tables(), ["orders", "products"]);
}

/// A window counting another table's rows reads its filter's column of a
/// third table from those rows: up the aggregation's own path to the
/// aggregated table, then along the column's join's hops.
///
/// Assumptions:
/// - Products have no date of their own here, and `ON` names the orders'
///   date, so the window over products counts orders.
/// - The filter is read on the orders counted, so its path to brands is
///   written from them: up to products, then by `products.brand_id`.
#[test]
fn a_counted_window_reads_its_filter_column_from_the_counted_rows() {
    let mut graph = branded();
    for table in &mut graph.tables {
        if table.name == "products" {
            table.time_column = None;
        }
    }
    let query = BRANDED
        .replace(
            "WHERE brands.country",
            "WHERE orders.product_id -> products.product_id -> products.brand_id -> \
             brands.brand_id -> brands.country",
        )
        .replace("-INF, 0, days)", "-INF, 0, days ON orders.ordered_at)");
    let validation = resolve(query, &graph, &profile("RELATIONAL"), &facts(), &NoZones).unwrap();
    let plan = validation.plan.expect("planned");
    let (_, brand) = plan
        .reference(
            "orders",
            "brands",
            &[
                hop(("orders", "product_id"), ("products", "product_id")),
                hop(("products", "brand_id"), ("brands", "brand_id")),
            ],
        )
        .expect("a reference from the counted rows");
    assert_eq!(brand.path.tables(), ["orders", "products", "brands"]);
    assert_eq!(brand.path.up(), [true, true]);
}

/// A query whose route follows a link to a column declared unique is
/// planned along that link, walked up from the aggregated table to the
/// column it points at.
///
/// Assumptions:
/// - Sales link to `products.code`, which products declare unique; their
///   key is `product_id`.
#[test]
fn a_route_through_a_link_to_a_unique_column_is_planned_along_it() {
    let mut products = table(
        "products",
        "product_id",
        None,
        &[
            ("product_id", Dtype::Int, Stype::Id),
            ("code", Dtype::String, Stype::Categorical),
        ],
    );
    products.unique_columns = vec!["code".into()];
    let sales = table(
        "sales",
        "sale_id",
        Some("at"),
        &[
            ("sale_id", Dtype::Int, Stype::Id),
            ("code", Dtype::String, Stype::Categorical),
            ("at", Dtype::Time, Stype::Timestamp),
        ],
    );
    let schema = sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![products, sales],
        links: vec![link(("sales", "code"), ("products", "code"))],
        ..SchemaGraph::default()
    });
    let validation = resolved(
        "PREDICT COUNT(sales.*, 0, 30, days) FOR EACH products.product_id",
        &schema,
    );
    let plan = validation.plan.as_ref().expect("planned");
    let path = &plan.paths[0];
    assert_eq!(path.tables(), ["sales", "products"]);
    assert_eq!(path.up(), [true]);
    assert_eq!(
        path.steps[0].link,
        link(("sales", "code"), ("products", "code"))
    );
}

/// `ON` names a table's date as written where the run reads that date on a
/// parsed copy, as it reads a date stored as text on SQLite: accepted, the
/// window counts by the copy, and the text keeps the name written.
///
/// Assumptions:
/// - Reviews' time is the hidden copy of `review_date`, as a run that
///   compares stored times gives it; `review_date` stays their column.
#[test]
fn on_names_a_date_the_run_reads_on_a_parsed_copy() {
    let copy = names::derived_time("review_date");
    let schema = sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![
            table(
                "customers",
                "customer_id",
                None,
                &[("customer_id", Dtype::Int, Stype::Id)],
            ),
            table(
                "orders",
                "order_id",
                None,
                &[
                    ("order_id", Dtype::Int, Stype::Id),
                    ("customer_id", Dtype::Int, Stype::Id),
                ],
            ),
            table(
                "reviews",
                "review_id",
                Some(&copy),
                &[
                    ("review_id", Dtype::Int, Stype::Id),
                    ("order_id", Dtype::Int, Stype::Id),
                    ("review_date", Dtype::String, Stype::Timestamp),
                    (&copy, Dtype::Time, Stype::Timestamp),
                ],
            ),
        ],
        links: vec![
            link(("orders", "customer_id"), ("customers", "customer_id")),
            link(("reviews", "order_id"), ("orders", "order_id")),
        ],
        ..SchemaGraph::default()
    });
    let query = "PREDICT COUNT(orders.customer_id -> orders.order_id -> reviews.order_id -> \
                 reviews.*, 0, 30, days ON reviews.review_date) FOR EACH customers.customer_id";
    let validation = resolved(query, &schema);
    let checked = validation.query.as_ref().expect("accepted");
    let NodeKind::Join { target, .. } = &checked.target.kind else {
        panic!("{:?}", checked.target)
    };
    let NodeKind::Aggregation { time_column, .. } = &target.kind else {
        panic!("{target:?}")
    };
    assert_eq!(time_column.as_ref(), Some(&at("reviews", &copy)));
    assert_eq!(validation.text.as_deref(), Some(query));
}

/// `ON` names a parent row's date as written where the run reads that date
/// on a parsed copy: accepted, each item dated by its order's copy, and the
/// text keeps the name written.
///
/// Assumptions:
/// - Orders' time is the hidden copy of `placed`; `placed` stays their column.
/// - Items have no date; each reaches its one order by `order_id`.
#[test]
fn on_names_a_parent_row_s_date_the_run_reads_on_a_parsed_copy() {
    let copy = names::derived_time("placed");
    let schema = sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![
            table(
                "products",
                "product_id",
                None,
                &[("product_id", Dtype::Int, Stype::Id)],
            ),
            table(
                "orders",
                "order_id",
                Some(&copy),
                &[
                    ("order_id", Dtype::Int, Stype::Id),
                    ("placed", Dtype::String, Stype::Timestamp),
                    (&copy, Dtype::Time, Stype::Timestamp),
                ],
            ),
            table(
                "items",
                "item_id",
                None,
                &[
                    ("item_id", Dtype::Int, Stype::Id),
                    ("order_id", Dtype::Int, Stype::Id),
                    ("product_id", Dtype::Int, Stype::Id),
                ],
            ),
        ],
        links: vec![
            link(("items", "order_id"), ("orders", "order_id")),
            link(("items", "product_id"), ("products", "product_id")),
        ],
        ..SchemaGraph::default()
    });
    let query = "PREDICT COUNT(items.*, 0, 30, days ON orders.placed) FOR EACH products.product_id";
    let validation = resolved(query, &schema);
    let checked = validation.query.as_ref().expect("accepted");
    let NodeKind::Join { target, .. } = &checked.target.kind else {
        panic!("{:?}", checked.target)
    };
    let NodeKind::Aggregation {
        time_column, dated, ..
    } = &target.kind
    else {
        panic!("{target:?}")
    };
    assert_eq!(time_column.as_ref(), Some(&at("orders", &copy)));
    assert_eq!(
        dated,
        &Dated::Row(vec![hop(("items", "order_id"), ("orders", "order_id"))])
    );
    assert_eq!(validation.text.as_deref(), Some(query));
}
