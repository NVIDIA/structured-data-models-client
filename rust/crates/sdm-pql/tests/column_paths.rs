// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A column of another table, read through a join node with hops: by its
//! one link, or by a path written before it, and what is refused.

use sdm_pql::ast::{self, JoinHop, NodeRef};
use sdm_pql::schema::SchemaDefinition;
use sdm_pql::{Mode, Permits, Resolved, Resolving, ValidatedQuery, parse, resolve};

mod fixtures;
#[path = "fixtures/paths.rs"]
mod paths;
use fixtures::{Stated, key, link, table};
use paths::{READER, Refusal, hop, join_of, with_values};

/// Regions of stores and customers, customers' one-to-one details, orders
/// with lines, and shipments billed and shipped to addresses.
fn schema() -> SchemaDefinition {
    let id = |name| (name, "int", "ID");
    SchemaDefinition {
        tables: vec![
            (
                "regions".into(),
                table(
                    "region_id",
                    None,
                    &[
                        id("region_id"),
                        ("name", "string", "categorical"),
                        ("area", "float", "numerical"),
                    ],
                ),
            ),
            (
                "stores".into(),
                table("store_id", None, &[id("store_id"), id("region_id")]),
            ),
            (
                "customers".into(),
                table(
                    "customer_id",
                    None,
                    &[
                        id("customer_id"),
                        id("region_id"),
                        ("city", "string", "categorical"),
                    ],
                ),
            ),
            (
                "customer_details".into(),
                table(
                    "customer_id",
                    None,
                    &[id("customer_id"), ("tier", "string", "categorical")],
                ),
            ),
            (
                "orders".into(),
                table(
                    "order_id",
                    Some("ordered_at"),
                    &[
                        id("order_id"),
                        id("customer_id"),
                        id("store_id"),
                        ("amount", "float", "numerical"),
                        ("status", "string", "categorical"),
                        ("ordered_at", "time", "timestamp"),
                    ],
                ),
            ),
            (
                "order_lines".into(),
                table(
                    "line_id",
                    Some("sold_at"),
                    &[
                        id("line_id"),
                        id("order_id"),
                        ("qty", "int", "numerical"),
                        ("sold_at", "time", "timestamp"),
                    ],
                ),
            ),
            (
                "addresses".into(),
                table(
                    "address_id",
                    None,
                    &[id("address_id"), ("city", "string", "categorical")],
                ),
            ),
            (
                "shipments".into(),
                table(
                    "shipment_id",
                    Some("sent_at"),
                    &[
                        id("shipment_id"),
                        id("bill_to"),
                        id("ship_to"),
                        ("weight", "float", "numerical"),
                        ("sent_at", "time", "timestamp"),
                    ],
                ),
            ),
        ],
        links: vec![
            link("stores.region_id", "regions.region_id"),
            link("customers.region_id", "regions.region_id"),
            link("customer_details.customer_id", "customers.customer_id"),
            link("orders.customer_id", "customers.customer_id"),
            link("orders.store_id", "stores.store_id"),
            link("order_lines.order_id", "orders.order_id"),
            // Declared out of order: a refusal lists them sorted.
            link("shipments.ship_to", "addresses.address_id"),
            link("shipments.bill_to", "addresses.address_id"),
        ],
        left_out: vec![],
    }
}

/// `text`, accepted against the schema.
fn accepted(text: &str) -> ValidatedQuery {
    accepted_with(text, Vec::new())
}

/// `text`, accepted against the schema, the caller listing `candidates`
/// as its routes.
fn accepted_with(text: &str, candidates: Vec<Vec<JoinHop>>) -> ValidatedQuery {
    let schema = schema();
    let routes = Stated { candidates };
    let resolved = paths::resolved(text, &schema, &schema, Vec::new(), &routes);
    paths::accepted(resolved, text)
}

/// What `text` is refused with against the schema, the caller listing
/// `candidates` as its routes.
fn refused_with(text: &str, candidates: Vec<Vec<JoinHop>>) -> Vec<Refusal> {
    let schema = schema();
    let mut routes = Stated::new();
    routes.candidates = candidates;
    paths::refusals(
        paths::resolved(text, &schema, &schema, Vec::new(), &routes),
        text,
    )
}

/// What `text` is refused with, the caller finding no route.
fn refused(text: &str) -> Vec<Refusal> {
    refused_with(text, Vec::new())
}

/// The first join around a column under `node`.
fn column_join(node: &NodeRef) -> Option<NodeRef> {
    if ast::is_join(node) && ast::target(node).is_some_and(|t| ast::is_column(&t)) {
        return Some(node.clone());
    }
    ast::children(node).iter().find_map(column_join)
}

/// Where `item` is written in `text`, after `from`.
fn at(text: &str, from: &str, item: &str) -> usize {
    let start = text.find(from).unwrap();
    start + text[start..].find(item).unwrap()
}

/// A column of another table in an aggregation's filter is joined from the
/// aggregated rows by the one foreign key reaching its table.
///
/// Assumptions:
/// - `orders.customer_id` is the one key of orders to customers, and orders
///   have one key to stores, so the aggregation itself is accepted.
#[test]
fn a_filter_column_joins_by_its_one_key() {
    let validated = accepted(
        "PREDICT SUM(orders.amount WHERE customers.city = 'Paris', 0, 30, days) \
         FOR EACH stores.store_id",
    );
    let joined = column_join(&validated.query.target_ast).expect("a column join");
    assert_eq!(
        join_of(&joined),
        (
            key("orders.customer_id"),
            key("customers.customer_id"),
            vec![hop("orders.customer_id", "customers.customer_id")],
        )
    );
}

/// A column of another table in the entity filter is joined from the
/// entity's rows by the one foreign key reaching its table.
///
/// Assumptions:
/// - `customers.region_id` is the one key of customers to regions.
#[test]
fn an_entity_filter_column_joins_by_its_one_key() {
    let validated = accepted(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
         WHERE regions.name = 'West'",
    );
    let joined = column_join(&validated.query.entity_ast).expect("a column join");
    assert_eq!(
        join_of(&joined).2,
        [hop("customers.region_id", "regions.region_id")]
    );
}

/// The target, a column of another table or a comparison of one, is joined
/// from the entity's rows by the one foreign key reaching its table.
///
/// Assumptions:
/// - `stores.region_id` is the one key of stores to regions.
#[test]
fn a_target_column_joins_by_its_one_key() {
    for text in [
        "PREDICT regions.area FOR EACH stores.store_id",
        "PREDICT regions.area > 10 FOR EACH stores.store_id",
    ] {
        let validated = accepted(text);
        let joined = column_join(&validated.query.target_ast).expect("a column join");
        assert_eq!(
            join_of(&joined),
            (
                key("stores.region_id"),
                key("regions.region_id"),
                vec![hop("stores.region_id", "regions.region_id")],
            ),
            "{text}"
        );
    }
}

/// A column of a one-to-one table, whose key is its link to the entity's
/// table, is one value: joined down that link, in a filter or as the target,
/// with the path written or not.
///
/// Assumptions:
/// - `customer_details.customer_id` is that table's key and points at
///   `customers.customer_id`.
#[test]
fn a_one_to_one_column_joins_down_its_link() {
    for text in [
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
         WHERE customer_details.tier = 'gold'",
        "PREDICT customer_details.tier FOR EACH customers.customer_id",
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
         WHERE customers.customer_id -> customer_details.customer_id -> \
         customer_details.tier = 'gold'",
    ] {
        let validated = accepted(text);
        let parts = [&validated.query.entity_ast, &validated.query.target_ast];
        let joined = parts
            .into_iter()
            .find_map(column_join)
            .expect("a column join");
        assert_eq!(
            join_of(&joined).2,
            [hop("customers.customer_id", "customer_details.customer_id")],
            "{text}"
        );
    }
}

/// A path written before a column gives the join its hops, its first item
/// the start of hop 1, each hop a foreign key to its key.
///
/// Assumptions:
/// - Orders reach regions through customers; no key of orders points at
///   regions, so only the written path joins them.
#[test]
fn a_written_path_gives_the_column_its_hops() {
    let validated = accepted(
        "PREDICT COUNT(order_lines.*, 0, 30, days) FOR EACH orders.order_id \
         WHERE orders.customer_id -> customers.customer_id -> customers.region_id -> \
         regions.region_id -> regions.name = 'West'",
    );
    let joined = column_join(&validated.query.entity_ast).expect("a column join");
    assert_eq!(
        join_of(&joined),
        (
            key("orders.customer_id"),
            key("regions.region_id"),
            vec![
                hop("orders.customer_id", "customers.customer_id"),
                hop("customers.region_id", "regions.region_id"),
            ],
        )
    );
}

/// A column with a written path prints back as written, in a filter and as
/// the target, parsed and once validated.
///
/// Assumptions:
/// - Each path is the links of the test schema, so both are accepted.
#[test]
fn a_column_path_prints_as_written() {
    for text in [
        "PREDICT COUNT(order_lines.*, 0, 30, days) FOR EACH orders.order_id \
         WHERE orders.customer_id -> customers.customer_id -> customers.city = 'Paris'",
        "PREDICT stores.region_id -> regions.region_id -> regions.area FOR EACH stores.store_id",
    ] {
        let parsed = parse(text, Mode::Training, READER).outcome.unwrap();
        assert_eq!(parsed.query.to_string_with(false, false), text);
        assert_eq!(accepted(text).query.to_string_with(false, false), text);
    }
}

/// A table its reader reaches by several links in one row is refused at
/// the column, each link listed as a path, sorted by foreign key.
///
/// Assumptions:
/// - The schema declares `shipments.ship_to` before `shipments.bill_to`.
#[test]
fn several_keys_are_listed_sorted() {
    let text =
        "PREDICT shipments.weight FOR EACH shipments.shipment_id WHERE addresses.city = 'Paris'";
    let got = refused(text);
    assert_eq!(got.len(), 1, "{got:?}");
    let (code, message, span) = &got[0];
    assert_eq!(*code, "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY");
    assert!(
        message.ends_with(
            "Write one of these in place of 'addresses.city': 'shipments.bill_to -> \
             addresses.address_id -> addresses.city', 'shipments.ship_to -> \
             addresses.address_id -> addresses.city'."
        ),
        "{message}"
    );
    let column = at(text, "WHERE", "addresses.city");
    assert_eq!(*span, Some((column, column)));
}

/// With no key to its table, the refusal lists the caller's routes that
/// can be written, each hop reaching one row, in the caller's order.
///
/// Assumptions:
/// - The caller finds two routes up, through customers and through stores,
///   and one that walks down to order lines, which is left out.
#[test]
fn no_key_lists_the_routes_that_can_be_written() {
    let got = refused_with(
        "PREDICT COUNT(order_lines.*, 0, 30, days) FOR EACH orders.order_id \
         WHERE regions.name = 'West'",
        vec![
            vec![
                hop("orders.customer_id", "customers.customer_id"),
                hop("customers.region_id", "regions.region_id"),
            ],
            vec![
                hop("orders.order_id", "order_lines.order_id"),
                hop("order_lines.order_id", "regions.region_id"),
            ],
            vec![
                hop("orders.store_id", "stores.store_id"),
                hop("stores.region_id", "regions.region_id"),
            ],
        ],
    );
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_JOIN_MISSING_FOREIGN_KEY");
    assert!(
        got[0].1.ends_with(
            "Write one of these in place of 'regions.name': 'orders.customer_id -> \
             customers.customer_id -> customers.region_id -> regions.region_id -> \
             regions.name', 'orders.store_id -> stores.store_id -> stores.region_id -> \
             regions.region_id -> regions.name'."
        ),
        "{}",
        got[0].1
    );
}

/// With no key to its table, the column is read along the one route the
/// caller finds whose hops each reach one row, as the path written reads
/// it; a route walking down to many rows does not count.
///
/// Assumptions:
/// - The caller finds a route up through customers and one that walks
///   down to order lines; no key of orders points at regions.
#[test]
fn a_column_reached_by_one_route_is_read_along_it() {
    let route = vec![
        hop("orders.customer_id", "customers.customer_id"),
        hop("customers.region_id", "regions.region_id"),
    ];
    let followed = accepted_with(
        "PREDICT COUNT(order_lines.*, 0, 30, days) FOR EACH orders.order_id \
         WHERE regions.name = 'West'",
        vec![
            route.clone(),
            vec![
                hop("orders.order_id", "order_lines.order_id"),
                hop("order_lines.order_id", "regions.region_id"),
            ],
        ],
    );
    let written = accepted(
        "PREDICT COUNT(order_lines.*, 0, 30, days) FOR EACH orders.order_id \
         WHERE orders.customer_id -> customers.customer_id -> customers.region_id -> \
         regions.region_id -> regions.name = 'West'",
    );
    let join = |validated: &ValidatedQuery| {
        join_of(&column_join(&validated.query.entity_ast).expect("a column join"))
    };
    assert_eq!(join(&followed), join(&written));
    assert_eq!(join(&followed).2, route);
}

/// With no key to its table and no route found, the refusal says that no
/// path can be written.
///
/// Assumptions:
/// - Nothing links orders and addresses.
#[test]
fn no_key_and_no_route_is_refused() {
    let got = refused(
        "PREDICT COUNT(order_lines.*, 0, 30, days) FOR EACH orders.order_id \
         WHERE addresses.city = 'Paris'",
    );
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_JOIN_MISSING_FOREIGN_KEY");
    assert!(
        got[0].1.ends_with(
            "No foreign key of table orders points at table addresses's key, and no path \
             from it to table addresses within 1 links can be written."
        ),
        "{}",
        got[0].1
    );
}

/// An entity filter on a column many rows hold for each entity is refused,
/// showing the count of the rows meeting it, which runs.
///
/// Assumptions:
/// - The caller's one route walks down from customers to orders, which
///   have a time column and one key to customers.
#[test]
fn an_entity_filter_column_of_many_rows_shows_its_count() {
    let got = refused_with(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
         WHERE orders.status = 'paid'",
        vec![vec![hop("customers.customer_id", "orders.customer_id")]],
    );
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER");
    assert!(
        got[0].1.ends_with(
            "To select entities that have matching events, use \
             'COUNT(orders.* WHERE orders.status = 'paid', -INF, 0) > 0'."
        ),
        "{}",
        got[0].1
    );
}

/// Where that count would not run, the refusal shows none.
///
/// Assumptions:
/// - Shipments have two keys to addresses, so a count of them for each
///   address needs a written path.
#[test]
fn an_entity_filter_column_of_many_rows_shows_no_count_that_fails() {
    let got = refused_with(
        "PREDICT addresses.city = 'Paris' FOR EACH addresses.address_id \
         WHERE shipments.weight > 3",
        vec![vec![hop("addresses.address_id", "shipments.bill_to")]],
    );
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER");
    assert!(!got[0].1.contains("COUNT("), "{}", got[0].1);
}

/// A target column many rows hold for each entity is refused, suggesting
/// their last value where that runs, and only rewriting the query where not.
///
/// Assumptions:
/// - Orders have a time column and one key to customers; shipments have two
///   keys to addresses.
#[test]
fn a_target_column_of_many_rows_suggests_its_last_value_where_it_runs() {
    let last = refused_with(
        "PREDICT orders.amount FOR EACH customers.customer_id",
        vec![vec![hop("customers.customer_id", "orders.customer_id")]],
    );
    assert_eq!(last.len(), 1, "{last:?}");
    assert_eq!(last[0].0, "PQL_JOIN_AMBIGUOUS_TARGET_VALUE");
    assert!(
        last[0]
            .1
            .contains("For example: PREDICT LAST(orders.amount, 0, 30, days)."),
        "{}",
        last[0].1
    );
    let none = refused_with(
        "PREDICT shipments.weight FOR EACH addresses.address_id",
        vec![vec![hop("addresses.address_id", "shipments.bill_to")]],
    );
    assert_eq!(none.len(), 1, "{none:?}");
    assert_eq!(none[0].0, "PQL_JOIN_AMBIGUOUS_TARGET_VALUE");
    assert!(
        none[0].1.contains("To fix this, rewrite your query: ") && !none[0].1.contains("LAST("),
        "{}",
        none[0].1
    );
}

/// A column many rows hold for one aggregated row, in the aggregation's
/// filter, is refused with a count over the aggregation's window to write
/// in its place.
///
/// Assumptions:
/// - The caller's one route walks down from orders to their lines, which
///   have one date.
#[test]
fn an_aggregation_filter_column_of_many_rows_is_refused_with_a_count() {
    let got = refused_with(
        "PREDICT SUM(orders.amount WHERE order_lines.qty > 5, 0, 30, days) \
         FOR EACH customers.customer_id",
        vec![vec![hop("orders.order_id", "order_lines.order_id")]],
    );
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_JOIN_MISSING_FOREIGN_KEY");
    assert!(
        got[0].1.ends_with(
            "Table order_lines holds many rows for one row of table orders, so \
             'order_lines.qty' has no single value there. To keep the orders rows that have a \
             matching order_lines row, write 'COUNT(order_lines.* WHERE order_lines.qty > 5, 0, \
             30, days) > 0' in place of 'order_lines.qty > 5'."
        ),
        "{}",
        got[0].1
    );
}

/// Each check of a column's written path refuses with a code of its own, at
/// what it fails on: a first item off the table read on, a start with no
/// end, a hop that is no link, a column off the last hop's table.
///
/// Assumptions:
/// - Every item names a column of the test schema; each query fails one
///   check, in the entity filter of customers.
#[test]
fn a_column_path_that_does_not_hold_is_refused_where_it_fails() {
    let cases = [
        (
            "stores.region_id -> regions.region_id -> regions.name = 'West'",
            "PQL_JOIN_PATH_DISCONNECTED",
            ("stores.region_id", "stores.region_id"),
        ),
        (
            "customers.region_id -> regions.name = 'West'",
            "PQL_JOIN_PATH_INCOMPLETE",
            ("customers.region_id", "customers.region_id"),
        ),
        (
            "customers.city -> regions.region_id -> regions.name = 'West'",
            "PQL_JOIN_PATH_NOT_A_LINK",
            ("customers.city", "regions.region_id"),
        ),
        (
            "customers.region_id -> regions.region_id -> stores.store_id = 1",
            "PQL_JOIN_PATH_DISCONNECTED",
            ("stores.store_id", "stores.store_id"),
        ),
    ];
    for (condition, code, (first, last)) in cases {
        let text = format!(
            "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
             WHERE {condition}"
        );
        let got: Vec<_> = refused(&text).into_iter().map(|e| (e.0, e.2)).collect();
        let span = (at(&text, "WHERE", first), at(&text, "WHERE", last));
        assert_eq!(got, [(code, Some(span))], "{text}");
    }
}

/// A written hop that reaches many rows is refused at that hop, showing
/// what runs instead: a count in the entity filter, the last value in the
/// target, and a count over the aggregation's window in its filter.
///
/// Assumptions:
/// - Each path leaves the table read on by its key, and orders have a
///   time column.
#[test]
fn a_written_hop_to_many_rows_is_refused_with_what_runs() {
    let cases = [
        (
            "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
             WHERE customers.customer_id -> orders.customer_id -> orders.status = 'paid'",
            "WHERE",
            "Write the condition as a count over those rows instead, for example \
             'COUNT(orders.customer_id -> orders.* WHERE orders.status = 'paid', -INF, 0) > 0'.",
        ),
        (
            "PREDICT customers.customer_id -> orders.customer_id -> orders.amount \
             FOR EACH customers.customer_id",
            "PREDICT",
            "Aggregate the values instead, for example \
             'PREDICT LAST(orders.customer_id -> orders.amount, 0, 30, days)'.",
        ),
        (
            "PREDICT SUM(orders.amount WHERE orders.order_id -> order_lines.order_id -> \
             order_lines.qty > 5, 0, 30, days) FOR EACH customers.customer_id",
            "WHERE",
            "Write the condition as a count over those rows instead, for example \
             'COUNT(order_lines.order_id -> order_lines.* WHERE order_lines.qty > 5, 0, 30, \
             days) > 0'.",
        ),
    ];
    for (text, from, ending) in cases {
        let got = refused(text);
        assert_eq!(got.len(), 1, "{got:?}");
        let (code, message, span) = &got[0];
        assert_eq!(*code, "PQL_JOIN_PATH_MANY_ROWS", "{text}");
        assert!(message.ends_with(ending), "{message}");
        let start = at(text, from, " ") + 1;
        let end = start + text[start..].find(" -> ").unwrap() + 4;
        assert_eq!(*span, Some((start, end)), "{text}");
    }
}

/// A column of another table read on a table of values is refused: the
/// table of values has no key to follow, and a query cannot name it.
///
/// Assumptions:
/// - The caller joined the values of `customers.city` and predicts for
///   them; it finds no route from them to regions.
#[test]
fn a_column_read_on_values_is_refused() {
    let schema = schema();
    let (joined, values) = with_values(&schema, "customers.city");
    let text = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.city \
                WHERE regions.name = 'West'";
    let resolved = paths::resolved(text, &schema, &joined, vec![values], &Stated::new());
    let codes: Vec<_> = paths::refusals(resolved, text)
        .into_iter()
        .map(|e| e.0)
        .collect();
    assert_eq!(codes, ["PQL_JOIN_MISSING_FOREIGN_KEY"]);
}

/// The model's check on filtering by a key column still reads a column of
/// another table through its join.
///
/// Assumptions:
/// - An inference model that refuses key columns in filters;
///   `regions.region_id` is regions' key.
#[test]
fn a_key_column_check_reads_through_the_join() {
    let text = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH stores.store_id \
                WHERE regions.region_id = 3";
    let schema = schema();
    let parsed = parse(text, Mode::Inference, READER).outcome.unwrap();
    let resolving = Resolving {
        schema: &schema,
        joined: &schema,
        tables: Vec::new(),
        routes: &Stated::new(),
    };
    let permits = Permits {
        key_columns: false,
        ..Permits::default()
    };
    let Resolved::Refused(response) = resolve(parsed, resolving, Mode::Inference, permits) else {
        panic!("{text} was accepted");
    };
    let codes: Vec<_> = response.errors.iter().map(|e| e.code).collect();
    assert!(
        codes.contains(&"PQL_MODEL_NO_KEY_COLUMN_FILTER"),
        "{codes:?}"
    );
}
