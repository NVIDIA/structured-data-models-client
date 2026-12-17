// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A path written in an aggregation, its columns joined by `->`: how it reads
//! and prints, the joins built with or without one, and what is refused.

use sdm_pql::ast::{self, HopKey, JoinHop, Kind, NodeRef};
use sdm_pql::dates::Reader;
use sdm_pql::schema::{Column, ColumnKey, SchemaDefinition, TableDefinition};
use sdm_pql::types::Stype;
use sdm_pql::validator::values::ValueTable;
use sdm_pql::{Mode, Permits, Resolved, Resolving, Unparsed, ValidatedQuery, parse, resolve};

mod fixtures;
use fixtures::{Stated, link, table};

const READER: Reader = Reader {
    year: Some(2026),
    pads_year: false,
};

/// Employees and managers, orders with lines, customers and products,
/// shipments to two addresses, and promotions linked to orders by a bridge.
fn schema() -> SchemaDefinition {
    let id = |name| (name, "int", "ID");
    SchemaDefinition {
        tables: vec![
            (
                "employees".into(),
                table("employee_id", None, &[id("employee_id"), id("manager_id")]),
            ),
            (
                "customers".into(),
                table(
                    "customer_id",
                    None,
                    &[id("customer_id"), ("city", "string", "categorical")],
                ),
            ),
            (
                "products".into(),
                table("product_id", None, &[id("product_id")]),
            ),
            (
                "orders".into(),
                table(
                    "order_id",
                    Some("ordered_at"),
                    &[
                        id("order_id"),
                        id("employee_id"),
                        id("customer_id"),
                        id("product_id"),
                        ("amount", "float", "numerical"),
                        ("status", "string", "categorical"),
                        ("ordered_at", "time", "timestamp"),
                    ],
                ),
            ),
            (
                "order_lines".into(),
                table(
                    "order_line_id",
                    Some("sold_at"),
                    &[
                        id("order_line_id"),
                        id("order_id"),
                        ("amount", "float", "numerical"),
                        ("sold_at", "time", "timestamp"),
                    ],
                ),
            ),
            (
                "addresses".into(),
                table("address_id", None, &[id("address_id")]),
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
                        ("sent_at", "time", "timestamp"),
                    ],
                ),
            ),
            (
                "promotions".into(),
                table("promotion_id", None, &[id("promotion_id")]),
            ),
            (
                "order_promotions".into(),
                table(
                    "order_promotion_id",
                    Some("added_at"),
                    &[
                        id("order_promotion_id"),
                        id("promotion_id"),
                        id("order_id"),
                        ("added_at", "time", "timestamp"),
                    ],
                ),
            ),
        ],
        links: vec![
            link("employees.manager_id", "employees.employee_id"),
            link("orders.employee_id", "employees.employee_id"),
            link("orders.customer_id", "customers.customer_id"),
            link("orders.product_id", "products.product_id"),
            link("order_lines.order_id", "orders.order_id"),
            link("shipments.bill_to", "addresses.address_id"),
            link("shipments.ship_to", "addresses.address_id"),
            link("order_promotions.promotion_id", "promotions.promotion_id"),
            link("order_promotions.order_id", "orders.order_id"),
        ],
        left_out: vec![],
    }
}

/// `table.column` as a column.
fn column(name: &str) -> ColumnKey {
    let (table, column) = name.split_once('.').unwrap();
    ColumnKey::new(table, column)
}

/// The hop from `start` to `end`, each `table.column`.
fn hop(start: &str, end: &str) -> JoinHop {
    let side = |name: &str| {
        let column = column(name);
        HopKey {
            table: column.table_name,
            columns: vec![column.col_name],
        }
    };
    JoinHop {
        start: side(start),
        end: side(end),
    }
}

/// `schema` with the table of `entity`'s values joined in, named and
/// linked as the caller joins one, and that table, predicted for.
fn with_values(schema: &SchemaDefinition, entity: &str) -> (SchemaDefinition, ValueTable) {
    let held = column(entity);
    let hex = |text: &str| text.bytes().map(|b| format!("{b:02x}")).collect::<String>();
    let name = format!(
        "__kumo_values_{}_{}",
        hex(&held.table_name),
        hex(&held.col_name)
    );
    let dtype = schema
        .table(&held.table_name)
        .and_then(|t| t.cols.iter().find(|c| c.name == held.col_name))
        .unwrap()
        .dtype;
    let mut joined = schema.clone();
    joined.tables.push((
        name.clone(),
        TableDefinition {
            cols: vec![Column {
                name: held.col_name.clone(),
                stype: Stype::Id,
                dtype,
            }],
            pkey: Some(held.col_name.clone()),
            time_col: None,
            end_time_col: None,
            values_of: Some(held.clone()),
        },
    ));
    joined
        .links
        .push(link(entity, &format!("{name}.{}", held.col_name)));
    let values = ValueTable {
        name,
        key: held.col_name.clone(),
        columns: vec![held.clone()],
        entity: Some(held),
        member: None,
        lifted: Vec::new(),
    };
    (joined, values)
}

/// `text` parsed and resolved for training, against `joined` with `tables`.
fn resolved(
    text: &str,
    joined: &SchemaDefinition,
    tables: Vec<ValueTable>,
    routes: &Stated,
) -> Resolved {
    let parsed = parse(text, Mode::Training, READER).outcome.unwrap();
    let schema = schema();
    let resolving = Resolving {
        schema: &schema,
        joined,
        tables,
        routes,
    };
    resolve(parsed, resolving, Mode::Training, Permits::default())
}

fn accepted_with(
    text: &str,
    joined: &SchemaDefinition,
    tables: Vec<ValueTable>,
    routes: &Stated,
) -> ValidatedQuery {
    match resolved(text, joined, tables, routes) {
        Resolved::Accepted(validated) => validated,
        Resolved::Refused(response) => panic!("{text} was refused: {:?}", response.errors),
    }
}

/// `text`, accepted against the schema.
fn accepted(text: &str) -> ValidatedQuery {
    let schema = schema();
    accepted_with(text, &schema, Vec::new(), &Stated::new(&schema))
}

/// A refusal's code, message, and the columns its span starts and ends
/// at, all on row 1.
type Refusal = (&'static str, String, Option<(usize, usize)>);

fn refused_with(text: &str, joined: &SchemaDefinition, routes: &Stated) -> Vec<Refusal> {
    let Resolved::Refused(response) = resolved(text, joined, Vec::new(), routes) else {
        panic!("{text} was accepted");
    };
    response
        .errors
        .into_iter()
        .map(|e| {
            let span = e.span.map(|s| {
                assert_eq!((s.start_row, s.end_row), (1, 1), "{text}");
                (s.start_col, s.end_col)
            });
            (e.code, e.message, span)
        })
        .collect()
}

/// What `text` is refused with against the schema.
fn refused(text: &str) -> Vec<Refusal> {
    let schema = schema();
    refused_with(text, &schema, &Stated::new(&schema))
}

/// The keys and the hops of `node`, a join.
fn join_of(node: &NodeRef) -> (ColumnKey, ColumnKey, Vec<JoinHop>) {
    match &node.borrow().kind {
        Kind::Join {
            lhs_key,
            rhs_key,
            hops,
            ..
        } => (lhs_key.clone(), rhs_key.clone(), hops.clone()),
        _ => panic!("not a join"),
    }
}

/// A query with a written path prints back as written, parsed and once
/// validated; a quoted name in the path stays quoted.
///
/// Assumptions:
/// - Every hop of the first query is a link of the schema, so it is
///   accepted; the second is only parsed.
#[test]
fn a_written_path_prints_as_written() {
    let text = "PREDICT COUNT(employees.manager_id -> employees.employee_id -> \
                orders.employee_id -> orders.* WHERE orders.status = 'open', 0, 30, days) \
                FOR EACH employees.employee_id";
    let parsed = parse(text, Mode::Training, READER).outcome.unwrap();
    assert_eq!(parsed.query.to_string_with(false, false), text);
    assert_eq!(accepted(text).query.to_string_with(false, false), text);
    let quoted = "PREDICT COUNT(`order lines`.order_id -> `order lines`.*, 0, 30, days) \
                  FOR EACH orders.order_id";
    let parsed = parse(quoted, Mode::Training, READER).outcome.unwrap();
    assert_eq!(parsed.query.to_string_with(false, false), quoted);
}

/// `->` anywhere but after a column of an aggregation's path, before the
/// aggregated column, is a syntax error; so is a path item of several
/// columns.
///
/// Assumptions:
/// - The queries are only parsed; no schema is read.
#[test]
fn a_misplaced_arrow_is_a_syntax_error() {
    for text in [
        "PREDICT COUNT(orders.* -> orders.order_id, 0, 30, days) FOR EACH employees.employee_id",
        "PREDICT COUNT(orders.employee_id ->, 0, 30, days) FOR EACH employees.employee_id",
        "PREDICT orders.amount FOR EACH orders.order_id -> orders.customer_id",
        "PREDICT COUNT(orders.(employee_id, customer_id) -> orders.*, 0, 30, days) \
         FOR EACH employees.employee_id",
    ] {
        let Err(Unparsed::Refused(response)) = parse(text, Mode::Training, READER).outcome else {
            panic!("{text} was not refused as text");
        };
        let codes: Vec<_> = response.errors.iter().map(|e| e.code).collect();
        assert_eq!(codes, ["PQL_PARSE_SYNTAX"], "{text}");
    }
}

/// A written path is the join's hops, from the entity's key: the first
/// hop's start is the join's left key and the last hop's end its right.
///
/// Assumptions:
/// - Both hops are links of the test schema, one walked each way.
#[test]
fn a_written_path_is_the_join_s_hops() {
    let validated = accepted(
        "PREDICT COUNT(employees.manager_id -> employees.employee_id -> orders.employee_id \
         -> orders.*, 0, 30, days) FOR EACH employees.employee_id",
    );
    assert_eq!(
        join_of(&validated.query.target_ast),
        (
            column("employees.employee_id"),
            column("orders.employee_id"),
            vec![
                hop("employees.employee_id", "employees.manager_id"),
                hop("employees.employee_id", "orders.employee_id"),
            ],
        )
    );
}

/// The hops from a promotion through its orders to their lines.
fn turning() -> Vec<JoinHop> {
    vec![
        hop("promotions.promotion_id", "order_promotions.promotion_id"),
        hop("order_promotions.order_id", "orders.order_id"),
        hop("orders.order_id", "order_lines.order_id"),
    ]
}

/// A path that turns at a table names the column it arrives at once: the
/// item after it, on another table, ends a hop starting at that column.
///
/// Assumptions:
/// - Each hop is a link of the test schema: `order_promotions` links
///   promotions to orders, and `order_lines.order_id` points at orders.
#[test]
fn a_path_turning_at_a_table_names_its_column_once() {
    let validated = accepted(
        "PREDICT SUM(order_promotions.promotion_id -> order_promotions.order_id -> \
         orders.order_id -> order_lines.order_id -> order_lines.amount, 0, 365, days) \
         FOR EACH promotions.promotion_id",
    );
    assert_eq!(join_of(&validated.query.target_ast).2, turning());
}

/// The column a hop arrives at, written again as the next hop's start,
/// gives the same hops as written once.
///
/// Assumptions:
/// - The path is the one above with `orders.order_id` written twice.
#[test]
fn a_column_written_twice_gives_the_same_hops() {
    let validated = accepted(
        "PREDICT SUM(order_promotions.promotion_id -> order_promotions.order_id -> \
         orders.order_id -> orders.order_id -> order_lines.order_id -> order_lines.amount, \
         0, 365, days) FOR EACH promotions.promotion_id",
    );
    assert_eq!(join_of(&validated.query.target_ast).2, turning());
}

/// A hop that starts with no item after it to end it is refused at its
/// start, the column just reached written again included.
///
/// Assumptions:
/// - The second `orders.order_id` is on the table the hop before reached,
///   so it starts a hop; only the aggregated column follows it.
#[test]
fn a_start_with_no_end_is_refused_at_it() {
    let text = "PREDICT SUM(order_promotions.promotion_id -> order_promotions.order_id -> \
                orders.order_id -> orders.order_id -> order_lines.amount, 0, 365, days) \
                FOR EACH promotions.promotion_id";
    let at = text.rfind("orders.order_id").unwrap();
    let got: Vec<_> = refused(text).into_iter().map(|e| (e.0, e.2)).collect();
    assert_eq!(got, [("PQL_JOIN_PATH_INCOMPLETE", Some((at, at)))]);
}

/// A route a refusal lists that turns at a table is written with that
/// table's column once.
///
/// Assumptions:
/// - No foreign key of `order_lines` points at promotions; the caller's
///   one route runs through orders, as the test states it.
#[test]
fn a_listed_route_turning_at_a_table_names_its_column_once() {
    let schema = schema();
    let mut routes = Stated::new(&schema);
    routes.candidates = vec![turning()];
    let text = "PREDICT SUM(order_lines.amount, 0, 365, days) FOR EACH promotions.promotion_id";
    let got = refused_with(text, &schema, &routes);
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(
        got[0].1.ends_with(
            "Write one of these in place of 'order_lines.amount': 'order_promotions.promotion_id \
             -> order_promotions.order_id -> orders.order_id -> order_lines.order_id -> \
             order_lines.amount'."
        ),
        "{}",
        got[0].1
    );
}

/// Each check of a written path refuses with a code of its own, at what it
/// fails on: a hop that starts and has no end (its start), a hop that is
/// no link (the hop's written items), an aggregated column off the last
/// hop's table (that column).
///
/// Assumptions:
/// - Every item names a column of the test schema, so only the path's
///   checks can refuse; each query fails one check.
/// - An item on the table the hop before reached starts a hop; one on
///   another table ends a hop starting where the one before ended.
#[test]
fn a_written_path_that_does_not_hold_is_refused_where_it_fails() {
    let cases = [
        (
            "COUNT(orders.employee_id -> orders.order_id -> orders.*, 0, 30, days)",
            "PQL_JOIN_PATH_INCOMPLETE",
            ("orders.order_id", "orders.order_id"),
        ),
        (
            "COUNT(orders.order_id -> orders.*, 0, 30, days)",
            "PQL_JOIN_PATH_NOT_A_LINK",
            ("orders.order_id", "orders.order_id"),
        ),
        (
            "COUNT(orders.employee_id -> orders.customer_id -> customers.city -> customers.*, \
             0, 30, days)",
            "PQL_JOIN_PATH_NOT_A_LINK",
            ("orders.customer_id", "customers.city"),
        ),
        (
            "COUNT(orders.employee_id -> customers.customer_id -> orders.customer_id -> \
             orders.*, 0, 30, days)",
            "PQL_JOIN_PATH_NOT_A_LINK",
            ("customers.customer_id", "customers.customer_id"),
        ),
        (
            "COUNT(orders.employee_id -> customers.*, 0, 30, days)",
            "PQL_JOIN_PATH_DISCONNECTED",
            ("customers.*", "customers.*"),
        ),
    ];
    for (target, code, (first, last)) in cases {
        let text = format!("PREDICT {target} FOR EACH employees.employee_id");
        let at = |item: &str| text.find(item).unwrap();
        let got: Vec<_> = refused(&text).into_iter().map(|e| (e.0, e.2)).collect();
        assert_eq!(got, [(code, Some((at(first), at(last))))], "{text}");
    }
}

/// A path item naming no table, or no column, of the schema is refused as
/// any unknown name is, at that item.
///
/// Assumptions:
/// - The rest of each query names columns of the test schema.
#[test]
fn an_unknown_path_item_is_an_unknown_name() {
    for (item, code) in [
        ("ordrs.employee_id", "PQL_SCHEMA_UNKNOWN_TABLE"),
        ("orders.employe_id", "PQL_SCHEMA_UNKNOWN_COLUMN"),
    ] {
        let text = format!(
            "PREDICT COUNT({item} -> orders.*, 0, 30, days) FOR EACH employees.employee_id"
        );
        let at = text.find(item).unwrap();
        let got: Vec<_> = refused(&text).into_iter().map(|e| (e.0, e.2)).collect();
        assert_eq!(got, [(code, Some((at, at)))], "{text}");
    }
}

/// With no path written, a table with one foreign key to the entity's key
/// is joined by that key alone, a link from the table to itself included.
///
/// Assumptions:
/// - `orders.employee_id` and `employees.manager_id` are the only keys to
///   `employees.employee_id`, one on each table.
#[test]
fn one_key_is_the_one_hop() {
    let validated = accepted("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH employees.employee_id");
    assert_eq!(
        join_of(&validated.query.target_ast),
        (
            column("employees.employee_id"),
            column("orders.employee_id"),
            vec![hop("employees.employee_id", "orders.employee_id")],
        )
    );
    let reports =
        accepted("PREDICT COUNT(employees.*, 0, 30, days) FOR EACH employees.employee_id");
    assert_eq!(
        join_of(&reports.query.target_ast).2,
        [hop("employees.employee_id", "employees.manager_id")]
    );
}

/// With no path written, a table with two foreign keys to the entity's key
/// is refused at the aggregation, each key listed as a path to write.
///
/// Assumptions:
/// - `shipments.bill_to` and `shipments.ship_to` both point at
///   `addresses.address_id`, in that order in the schema.
#[test]
fn several_keys_are_refused_with_each_path() {
    let text = "PREDICT COUNT(shipments.*, 0, 30, days) FOR EACH addresses.address_id";
    let got = refused(text);
    assert_eq!(got.len(), 1, "{got:?}");
    let (code, message, span) = &got[0];
    assert_eq!(*code, "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY");
    assert!(
        message.ends_with(
            "Write one of these in place of 'shipments.*': 'shipments.bill_to -> shipments.*', \
             'shipments.ship_to -> shipments.*'."
        ),
        "{message}"
    );
    let aggregation = (text.find("COUNT").unwrap(), text.find(") FOR").unwrap());
    assert_eq!(*span, Some(aggregation));
}

/// Two schemas declaring the same two foreign keys in opposite order give
/// the same refusal text: the paths are listed sorted by key.
///
/// Assumptions:
/// - The schemas differ only in the order of the two `shipments` links.
#[test]
fn several_keys_are_listed_in_one_order() {
    let declared = schema();
    let mut reversed = schema();
    let at = |name: &str| {
        reversed
            .links
            .iter()
            .position(|l| l.from == column(name))
            .unwrap()
    };
    let (bill, ship) = (at("shipments.bill_to"), at("shipments.ship_to"));
    reversed.links.swap(bill, ship);
    let text = "PREDICT COUNT(shipments.*, 0, 30, days) FOR EACH addresses.address_id";
    let messages = |schema: &SchemaDefinition| -> Vec<String> {
        let refusals = refused_with(text, schema, &Stated::new(schema));
        refusals.into_iter().map(|e| e.1).collect()
    };
    assert_eq!(messages(&reversed), messages(&declared));
}

/// With no path written and no foreign key to the entity's key, the
/// refusal lists the caller's routes the query can write. It leaves out a
/// route leaving the entity's table by another column, one passing a table
/// of values, and one over a key of several columns.
///
/// Assumptions:
/// - The routes are the test's, as the caller would find them.
/// - A table of `orders.status`'s values is joined into the schema; the
///   entity is not one.
#[test]
fn no_key_lists_the_routes_that_can_be_written() {
    let (joined, values) = with_values(&schema(), "orders.status");
    let value = format!("{}.status", values.name);
    let mut routes = Stated::new(&joined);
    routes.candidates = vec![
        vec![
            hop("promotions.promotion_id", "order_promotions.promotion_id"),
            hop("order_promotions.order_id", "orders.order_id"),
        ],
        vec![
            hop("promotions.owner_id", "owners.owner_id"),
            hop("owners.owner_id", "orders.owner_id"),
        ],
        vec![
            hop("promotions.promotion_id", "order_promotions.promotion_id"),
            hop("order_promotions.status", &value),
            hop(&value, "orders.status"),
        ],
        vec![
            hop(
                "promotions.promotion_id",
                "order_promotions.__kumo_key_6f72_6964",
            ),
            hop("order_promotions.order_id", "orders.order_id"),
        ],
    ];
    let text = "PREDICT SUM(orders.amount, 0, 30, days) FOR EACH promotions.promotion_id";
    let got = refused_with(text, &joined, &routes);
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_JOIN_MISSING_FOREIGN_KEY");
    assert!(
        got[0].1.ends_with(
            "Write one of these in place of 'orders.amount': 'order_promotions.promotion_id \
             -> order_promotions.order_id -> orders.order_id -> orders.amount'."
        ),
        "{}",
        got[0].1
    );
}

/// With no path written, no foreign key to the entity's key and no route
/// found, the refusal says that no path can be written.
///
/// Assumptions:
/// - No key of `orders` points at `promotions`; the routes list nothing.
#[test]
fn no_key_and_no_route_is_refused() {
    let text = "PREDICT SUM(orders.amount, 0, 30, days) FOR EACH promotions.promotion_id";
    let got = refused(text);
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_JOIN_MISSING_FOREIGN_KEY");
    assert!(
        got[0].1.ends_with(
            "No foreign key of table orders points at promotions.promotion_id, and no path \
             from it to table orders within 1 links can be written."
        ),
        "{}",
        got[0].1
    );
}

/// An aggregation in the entity filter joins from the entity's key, as the
/// target does.
///
/// Assumptions:
/// - `orders.customer_id` is the one key to `customers.customer_id`.
#[test]
fn an_entity_filter_aggregation_joins_from_the_entity() {
    let validated = accepted(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
         WHERE COUNT(orders.*, -INF, 0, days) > 2",
    );
    let entity = validated.query.entity_ast.borrow();
    let Kind::Filter { condition, .. } = &entity.kind else {
        panic!("no entity filter");
    };
    let counted = ast::target(condition).unwrap();
    assert_eq!(
        join_of(&counted).2,
        [hop("customers.customer_id", "orders.customer_id")]
    );
}

/// A count nested in an aggregation's filter joins from the key of the
/// table that aggregation reads.
///
/// Assumptions:
/// - `order_promotions.order_id` is the one key to `orders.order_id`, and
///   `order_promotions` has the time column the nested window needs.
#[test]
fn a_nested_count_joins_from_the_outer_table() {
    let validated = accepted(
        "PREDICT COUNT(orders.* WHERE COUNT(order_promotions.*, -INF, 0, days) > 0, \
         0, 30, days) FOR EACH customers.customer_id",
    );
    let outer = ast::target(&validated.query.target_ast).unwrap();
    let filter = ast::target(&outer).unwrap();
    let filter = filter.borrow();
    let Kind::Filter { condition, .. } = &filter.kind else {
        panic!("no filter");
    };
    let nested = ast::target(condition).unwrap();
    assert_eq!(
        join_of(&nested).2,
        [hop("orders.order_id", "order_promotions.order_id")]
    );
}

/// A target window's filter is read on the rows the caller names for the
/// route's hops: here the path's middle table, which holds the filter's
/// column.
///
/// Assumptions:
/// - The caller names `orders` only when given exactly the written path's
///   two hops. Read on `products` rows instead, the `orders` column would
///   be refused: no link leads up from `products` to `orders`.
#[test]
fn a_window_counts_on_the_table_named_for_its_hops() {
    fn counted(hops: &[JoinHop]) -> Option<String> {
        let route = [
            hop("customers.customer_id", "orders.customer_id"),
            hop("orders.product_id", "products.product_id"),
        ];
        (*hops == route).then(|| "orders".to_owned())
    }
    let schema = schema();
    let mut routes = Stated::new(&schema);
    routes.window = counted;
    accepted_with(
        "PREDICT COUNT(orders.customer_id -> orders.product_id -> products.product_id -> \
         products.* WHERE orders.status = 'open', 0, 30, days) FOR EACH customers.customer_id",
        &schema,
        Vec::new(),
        &routes,
    );
}

/// For each value of a column, an aggregation of the column's own table
/// joins by the step from the table of values to the column alone. A
/// foreign key after `FOR EACH` is such a column: its link is not followed
/// again.
///
/// Assumptions:
/// - The caller joined the column's table of values into the schema and
///   predicts for its values.
#[test]
fn a_value_s_own_table_joins_by_the_step_alone() {
    for (entity, aggregated) in [
        ("orders.status", "orders"),
        ("employees.manager_id", "employees"),
    ] {
        let (joined, values) = with_values(&schema(), entity);
        let key = format!("{}.{}", values.name, values.key);
        let text = format!("PREDICT COUNT({aggregated}.*, 0, 30, days) FOR EACH {entity}");
        let validated = accepted_with(&text, &joined, vec![values], &Stated::new(&joined));
        assert_eq!(
            join_of(&validated.query.target_ast),
            (column(&key), column(entity), vec![hop(&key, entity)]),
            "{text}"
        );
    }
}

/// For each value of a column, an aggregation of another table joins by
/// the step from the table of values to the column, then by the one key
/// from the column's table's key.
///
/// Assumptions:
/// - The caller joined the column's table of values into the schema and
///   predicts for its values.
#[test]
fn a_value_s_route_leaves_its_table_by_the_key() {
    let (joined, values) = with_values(&schema(), "customers.city");
    let key = format!("{}.{}", values.name, values.key);
    let validated = accepted_with(
        "PREDICT SUM(orders.amount, 0, 30, days) FOR EACH customers.city",
        &joined,
        vec![values],
        &Stated::new(&joined),
    );
    assert_eq!(
        join_of(&validated.query.target_ast),
        (
            column(&key),
            column("orders.customer_id"),
            vec![
                hop(&key, "customers.city"),
                hop("customers.customer_id", "orders.customer_id"),
            ],
        )
    );
}

/// Listing the foreign key that points at the entity is refused as a loop.
///
/// Assumptions:
/// - `orders.employee_id` is the one key to `employees.employee_id`.
#[test]
fn listing_the_key_to_the_entity_is_a_loop() {
    let got = refused(
        "PREDICT LIST_DISTINCT(orders.employee_id, 0, 30, days) RANK TOP 5 \
         FOR EACH employees.employee_id",
    );
    let codes: Vec<_> = got.iter().map(|e| e.0).collect();
    assert_eq!(codes, ["PQL_TARGET_EMPTY"]);
}

/// Listing the last hop's end of a longer path is no loop: only the first
/// hop's end points at the entity.
///
/// Assumptions:
/// - The listed column is the join's right key, which an earlier check
///   compared, so the old check would refuse this query.
#[test]
fn listing_the_last_hop_s_end_is_no_loop() {
    let validated = accepted(
        "PREDICT LIST_DISTINCT(employees.manager_id -> employees.employee_id -> \
         orders.employee_id -> orders.employee_id, 0, 30, days) RANK TOP 5 \
         FOR EACH employees.employee_id",
    );
    assert_eq!(
        join_of(&validated.query.target_ast).1,
        column("orders.employee_id")
    );
}
