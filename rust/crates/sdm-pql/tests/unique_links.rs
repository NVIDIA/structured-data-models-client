// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A link to a column declared unique: the column acts as its table's key
//! for that link, in routes with or without a written path, in reads of
//! one row, and in the checks on keys.

use sdm_pql::ast::{Dated, Kind, NodeRef};
use sdm_pql::schema::SchemaDefinition;
use sdm_pql::{Mode, Permits, Resolved, Resolving, ValidatedQuery, parse, resolve};

mod fixtures;
#[path = "fixtures/paths.rs"]
mod paths;
use fixtures::{Stated, link, table};
use paths::{READER, Refusal, column, hop, join_of, with_values};

/// Products keyed by `product_key` and coded by a unique `product_code`,
/// which sales, their lines, returns and swaps link to; brands, sales and
/// employees have unique codes too, each linked to but one of customers'.
fn schema() -> SchemaDefinition {
    let id = |name| (name, "int", "ID");
    let time = |name| (name, "time", "timestamp");
    let amount = ("amount", "float", "numerical");
    let unique = |mut table: sdm_pql::schema::TableDefinition, column: &str| {
        table.unique_cols = vec![column.to_owned()];
        table
    };
    SchemaDefinition {
        tables: vec![
            (
                "customers".into(),
                unique(
                    table(
                        "customer_key",
                        Some("joined_at"),
                        &[id("customer_key"), id("loyalty_code"), time("joined_at")],
                    ),
                    "loyalty_code",
                ),
            ),
            (
                "brands".into(),
                unique(
                    table(
                        "brand_key",
                        None,
                        &[
                            id("brand_key"),
                            id("brand_code"),
                            ("name", "string", "categorical"),
                        ],
                    ),
                    "brand_code",
                ),
            ),
            (
                "products".into(),
                unique(
                    table(
                        "product_key",
                        Some("launched_at"),
                        &[
                            id("product_key"),
                            id("product_code"),
                            id("brand_code"),
                            ("price", "float", "numerical"),
                            time("launched_at"),
                        ],
                    ),
                    "product_code",
                ),
            ),
            (
                "sales".into(),
                unique(
                    table(
                        "sale_key",
                        Some("sold_at"),
                        &[
                            id("sale_key"),
                            id("sale_code"),
                            id("product_code"),
                            id("customer_key"),
                            amount,
                            time("sold_at"),
                        ],
                    ),
                    "sale_code",
                ),
            ),
            (
                "sale_lines".into(),
                table(
                    "sale_line_key",
                    None,
                    &[
                        id("sale_line_key"),
                        id("sale_code"),
                        id("product_code"),
                        ("qty", "float", "numerical"),
                    ],
                ),
            ),
            (
                "refunds".into(),
                table(
                    "refund_key",
                    Some("refunded_at"),
                    &[
                        id("refund_key"),
                        id("sale_code"),
                        amount,
                        time("refunded_at"),
                    ],
                ),
            ),
            (
                "returns".into(),
                table(
                    "return_key",
                    Some("returned_at"),
                    &[
                        id("return_key"),
                        id("product_key"),
                        id("product_code"),
                        amount,
                        time("returned_at"),
                    ],
                ),
            ),
            (
                "swaps".into(),
                table(
                    "swap_key",
                    Some("swapped_at"),
                    &[
                        id("swap_key"),
                        id("customer_key"),
                        id("from_code"),
                        id("to_code"),
                        time("swapped_at"),
                    ],
                ),
            ),
            (
                "employees".into(),
                unique(
                    table(
                        "employee_key",
                        Some("hired_at"),
                        &[
                            id("employee_key"),
                            id("manager_key"),
                            id("badge"),
                            time("hired_at"),
                        ],
                    ),
                    "badge",
                ),
            ),
            (
                "scans".into(),
                table(
                    "scan_key",
                    Some("scanned_at"),
                    &[id("scan_key"), id("badge"), time("scanned_at")],
                ),
            ),
        ],
        links: vec![
            link("products.brand_code", "brands.brand_code"),
            link("sales.product_code", "products.product_code"),
            link("sales.customer_key", "customers.customer_key"),
            link("sale_lines.sale_code", "sales.sale_code"),
            link("sale_lines.product_code", "products.product_code"),
            link("refunds.sale_code", "sales.sale_code"),
            link("returns.product_key", "products.product_key"),
            link("returns.product_code", "products.product_code"),
            link("swaps.customer_key", "customers.customer_key"),
            link("swaps.from_code", "products.product_code"),
            link("swaps.to_code", "products.product_code"),
            link("employees.manager_key", "employees.employee_key"),
            link("scans.badge", "employees.badge"),
        ],
        left_out: vec![],
    }
}

/// `text`, accepted against the schema, the caller's routes `routes`.
fn accepted_with(text: &str, routes: &Stated) -> ValidatedQuery {
    let schema = schema();
    paths::accepted(
        paths::resolved(text, &schema, &schema, Vec::new(), routes),
        text,
    )
}

/// `text`, accepted against the schema.
fn accepted(text: &str) -> ValidatedQuery {
    accepted_with(text, &Stated::new())
}

/// The one refusal of `text` against the schema, the caller's routes
/// `routes`: its code, message, and span.
fn refused_with(text: &str, routes: &Stated) -> Refusal {
    let schema = schema();
    let mut got = paths::refusals(
        paths::resolved(text, &schema, &schema, Vec::new(), routes),
        text,
    );
    assert_eq!(got.len(), 1, "{text}: {got:?}");
    got.remove(0)
}

/// The one refusal of `text` against the schema.
fn refused(text: &str) -> Refusal {
    refused_with(text, &Stated::new())
}

/// The columns where `item` is first written in `text`.
fn at(text: &str, item: &str) -> Option<(usize, usize)> {
    let start = text.find(item).unwrap();
    Some((start, start))
}

/// The paths a refusal lists to write in place of `read`, each quoted.
fn listed(message: &str, read: &str) -> Vec<String> {
    let (_, list) = message
        .split_once(&format!("Write one of these in place of '{read}': "))
        .unwrap_or_else(|| panic!("no list: {message}"));
    list.trim_end_matches('.')
        .split("', '")
        .map(|path| path.trim_matches('\'').to_owned())
        .collect()
}

/// The hops of the join around the first column of `table` under `node`.
fn column_hops(node: &NodeRef, table: &str) -> Option<Vec<sdm_pql::ast::JoinHop>> {
    if let Kind::Join {
        rhs_target, hops, ..
    } = &node.borrow().kind
        && let Kind::Column { name, .. } = &rhs_target.borrow().kind
        && name.table_name == table
    {
        return Some(hops.clone());
    }
    sdm_pql::ast::children(node)
        .iter()
        .find_map(|child| column_hops(child, table))
}

/// With one link from the aggregated table to a unique column of the
/// entity's table, no path is needed: the hop starts at that column, which
/// is the join's left key.
///
/// Assumptions:
/// - `sales.product_code` and `scans.badge` are the only links from those
///   tables to `products` and `employees`, each to a unique column.
#[test]
fn one_link_to_a_unique_column_is_the_one_hop() {
    let sold = accepted("PREDICT SUM(sales.amount, 0, 30, days) FOR EACH products.product_key");
    assert_eq!(
        join_of(&sold.query.target_ast),
        (
            column("products.product_code"),
            column("sales.product_code"),
            vec![hop("products.product_code", "sales.product_code")],
        )
    );
    let scanned = accepted("PREDICT COUNT(scans.*, 0, 30, days) FOR EACH employees.employee_key");
    assert_eq!(
        join_of(&scanned.query.target_ast).2,
        [hop("employees.badge", "scans.badge")]
    );
}

/// A unique column of the entity's table written first is the column the
/// route leaves by: the next item ends the first hop, and the path prints
/// back as written.
///
/// Assumptions:
/// - A link points at `products.product_code`; none joins it to the key.
#[test]
fn a_unique_column_written_first_is_where_the_route_leaves() {
    let text = "PREDICT SUM(products.product_code -> sales.product_code -> sales.amount, 0, 30, \
                days) FOR EACH products.product_key";
    let validated = accepted(text);
    assert_eq!(
        join_of(&validated.query.target_ast).2,
        [hop("products.product_code", "sales.product_code")]
    );
    assert_eq!(validated.query.to_string_with(false, false), text);
}

/// With several links from the aggregated table to the entity's table, to
/// its key or to unique columns, the query is refused, each link listed as
/// a path sorted by foreign key, and each listed path runs when pasted.
///
/// Assumptions:
/// - `returns` links to the key and to the unique code; `swaps` links twice
///   to the unique code.
#[test]
fn several_links_to_the_entity_s_table_are_listed_and_each_runs() {
    for (text, read, paths, first_hops) in [
        (
            "PREDICT SUM(returns.amount, 0, 30, days) FOR EACH products.product_key",
            "returns.amount",
            [
                "products.product_code -> returns.product_code -> returns.amount",
                "returns.product_key -> returns.amount",
            ],
            [
                hop("products.product_code", "returns.product_code"),
                hop("products.product_key", "returns.product_key"),
            ],
        ),
        (
            "PREDICT COUNT(swaps.*, 0, 30, days) FOR EACH products.product_key",
            "swaps.*",
            [
                "products.product_code -> swaps.from_code -> swaps.*",
                "products.product_code -> swaps.to_code -> swaps.*",
            ],
            [
                hop("products.product_code", "swaps.from_code"),
                hop("products.product_code", "swaps.to_code"),
            ],
        ),
    ] {
        let (code, message, _) = refused(text);
        assert_eq!(code, "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY", "{text}");
        assert!(
            message.contains("has 2 links to table products"),
            "{message}"
        );
        assert_eq!(listed(&message, read), paths, "{text}");
        for (path, first) in paths.iter().zip(first_hops) {
            let pasted = text.replacen(read, path, 1);
            let validated = accepted(&pasted);
            assert_eq!(join_of(&validated.query.target_ast).2, [first], "{pasted}");
        }
    }
}

/// A first item joined to the key by a link from the table to itself still
/// ends the first hop, though a route may leave that table by a unique
/// column.
///
/// Assumptions:
/// - `employees.manager_key` links to the key; `employees.badge` is unique
///   and `scans.badge` points at it.
#[test]
fn a_self_link_written_first_still_ends_the_first_hop() {
    let validated = accepted(
        "PREDICT COUNT(employees.manager_key -> employees.*, 0, 30, days) \
         FOR EACH employees.employee_key",
    );
    assert_eq!(
        join_of(&validated.query.target_ast).2,
        [hop("employees.employee_key", "employees.manager_key")]
    );
}

/// A foreign key of the entity's table written first is no column a route
/// leaves by: as before, no link joins it to the key.
///
/// Assumptions:
/// - `sales.customer_key` points at customers; no link points at it.
#[test]
fn a_foreign_key_of_the_entity_s_table_written_first_is_no_link() {
    let text = "PREDICT COUNT(sales.customer_key -> customers.*, 0, 30, days) \
                FOR EACH sales.sale_key";
    let (code, _, span) = refused(text);
    assert_eq!(code, "PQL_JOIN_PATH_NOT_A_LINK");
    assert_eq!(span, at(text, "sales.customer_key"));
}

/// A unique column written first with nothing after it starts a hop that
/// has no end.
///
/// Assumptions:
/// - A link points at `products.product_code`.
#[test]
fn a_unique_column_written_alone_has_no_end() {
    let text = "PREDICT SUM(products.product_code -> sales.amount, 0, 30, days) \
                FOR EACH products.product_key";
    let (code, _, span) = refused(text);
    assert_eq!(code, "PQL_JOIN_PATH_INCOMPLETE");
    assert_eq!(span, at(text, "products.product_code"));
}

/// A column of the table a link to a unique column reaches is one value
/// for each row: in an aggregation's filter, with or without a path, and
/// as a static target.
///
/// Assumptions:
/// - Each sale links to one product by its unique code, and each product to
///   one brand by its unique code.
#[test]
fn a_column_up_a_unique_link_is_one_value() {
    let by_code = vec![hop("sales.product_code", "products.product_code")];
    for filter in [
        "products.price > 5",
        "sales.product_code -> products.product_code -> products.price > 5",
    ] {
        let validated = accepted(&format!(
            "PREDICT SUM(sales.amount WHERE {filter}, 0, 30, days) \
             FOR EACH customers.customer_key"
        ));
        assert_eq!(
            column_hops(&validated.query.target_ast, "products"),
            Some(by_code.clone()),
            "{filter}"
        );
    }
    let named = accepted("PREDICT brands.name FOR EACH products.product_key");
    assert_eq!(
        join_of(&named.query.target_ast).2,
        [hop("products.brand_code", "brands.brand_code")]
    );
}

/// A window's date on the row a link to a unique column reaches is read on
/// that one row, with or without a path.
///
/// Assumptions:
/// - `sale_lines` has no date; each line links to one sale by its unique
///   code, and sales have one date.
#[test]
fn an_on_date_up_a_unique_link_is_read_on_one_row() {
    for on in [
        "sales.sold_at",
        "sale_lines.sale_code -> sales.sale_code -> sales.sold_at",
    ] {
        let validated = accepted(&format!(
            "PREDICT COUNT(sale_lines.*, 0, 30, days ON {on}) FOR EACH products.product_key"
        ));
        let aggregation = sdm_pql::ast::target(&validated.query.target_ast).unwrap();
        let Kind::Aggregation { dated, .. } = &aggregation.borrow().kind else {
            panic!("no aggregation");
        };
        assert_eq!(
            *dated,
            Dated::Row(vec![hop("sale_lines.sale_code", "sales.sale_code")]),
            "{on}"
        );
    }
}

/// A window over a table with no date suggests the date of the row a link
/// to a unique column reaches, and the suggestion runs.
///
/// Assumptions:
/// - `sale_lines` has no date; its link to sales points at their unique
///   code, and its other link at the entity's table.
#[test]
fn a_date_up_a_unique_link_is_suggested() {
    let text = "PREDICT COUNT(sale_lines.*, 0, 30, days) FOR EACH products.product_key";
    let (code, message, _) = refused(text);
    assert_eq!(code, "PQL_TIME_TABLE_HAS_NO_TIME_COLUMN");
    let rewrite = "COUNT(sale_lines.*, 0, 30, days ON sales.sold_at)";
    assert!(message.contains(&format!("'{rewrite}'")), "{message}");
    accepted(&format!("PREDICT {rewrite} FOR EACH products.product_key"));
}

/// A column of a table two links to a unique column reach is refused, each
/// link listed as a path, and each listed path runs when pasted.
///
/// Assumptions:
/// - `swaps.from_code` and `swaps.to_code` both point at
///   `products.product_code`.
#[test]
fn a_column_two_unique_links_reach_lists_each_and_each_runs() {
    let text = "PREDICT COUNT(swaps.* WHERE products.price > 5, 0, 30, days) \
                FOR EACH customers.customer_key";
    let (code, message, _) = refused(text);
    assert_eq!(code, "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY");
    let paths = listed(&message, "products.price");
    assert_eq!(
        paths,
        [
            "swaps.from_code -> products.product_code -> products.price",
            "swaps.to_code -> products.product_code -> products.price",
        ]
    );
    for path in paths {
        accepted(&text.replacen("products.price", &path, 1));
    }
}

/// With no link between the two tables, the caller's routes that leave the
/// entity's table by a unique column are listed, and each runs when pasted.
///
/// Assumptions:
/// - The caller's one route from products to refunds leaves by the unique
///   product code and passes sales by their unique code.
#[test]
fn a_route_leaving_by_a_unique_column_is_listed_and_runs() {
    let routes = Stated {
        candidates: vec![vec![
            hop("products.product_code", "sales.product_code"),
            hop("sales.sale_code", "refunds.sale_code"),
        ]],
    };
    let text = "PREDICT SUM(refunds.amount, 0, 30, days) FOR EACH products.product_key";
    let (code, message, _) = refused_with(text, &routes);
    assert_eq!(code, "PQL_JOIN_MISSING_FOREIGN_KEY");
    let paths = listed(&message, "refunds.amount");
    assert_eq!(
        paths,
        [
            "products.product_code -> sales.product_code -> sales.sale_code -> \
          refunds.sale_code -> refunds.amount"
        ]
    );
    let pasted = text.replacen("refunds.amount", &paths[0], 1);
    assert_eq!(
        join_of(&accepted(&pasted).query.target_ast).2,
        routes.candidates[0]
    );
}

/// A column of the entity's table declared unique is not predicted, as its
/// key is not, whether a link points at it or not.
///
/// Assumptions:
/// - `customers.loyalty_code` is unique and unlinked; a link points at the
///   unique `products.product_code`.
#[test]
fn a_unique_column_of_the_entity_s_table_is_not_predicted() {
    for (target, entity) in [
        ("customers.loyalty_code", "customers.customer_key"),
        ("products.product_code", "products.product_key"),
    ] {
        let text = format!("PREDICT {target} FOR EACH {entity}");
        let (code, message, _) = refused(&text);
        assert_eq!(code, "PQL_TARGET_IS_ENTITY_KEY", "{text}");
        assert!(message.contains(target), "{message}");
    }
}

/// Listing a unique column that a link points at is refused, as listing a
/// key is: it acts as its table's key.
///
/// Assumptions:
/// - Each product links to one brand by its unique code; a link points at
///   `products.product_code`.
#[test]
fn listing_a_unique_column_a_link_points_at_is_refused() {
    let text = "PREDICT LIST_DISTINCT(products.product_code, 0, 30, days) RANK TOP 3 \
                FOR EACH brands.brand_key";
    let (code, _, _) = refused(text);
    assert_eq!(code, "PQL_TARGET_AGGREGATION_ON_PRIMARY_KEY");
}

/// `FOR EACH` a unique column predicts for each of its values, as for any
/// column that is not the key: the route leaves its table as any route
/// does.
///
/// Assumptions:
/// - The caller joined the table of `products.product_code`'s values in and
///   predicts for them.
#[test]
fn for_each_a_unique_column_predicts_for_each_value() {
    let schema = schema();
    let (joined, values) = with_values(&schema, "products.product_code");
    let key = format!("{}.{}", values.name, values.key);
    let text = "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH products.product_code";
    let validated = paths::accepted(
        paths::resolved(text, &schema, &joined, vec![values], &Stated::new()),
        text,
    );
    assert_eq!(
        join_of(&validated.query.target_ast).2,
        [
            hop(&key, "products.product_code"),
            hop("products.product_code", "sales.product_code"),
        ]
    );
}

/// A unique column a link points at is a key to the model and to the type
/// checks, not a foreign key; one no link points at is an ordinary column.
///
/// Assumptions:
/// - An inference model that refuses key columns in filters and references
///   to keys, though not a foreign key's first value; both unique columns
///   are IDs.
#[test]
fn a_unique_column_a_link_points_at_is_a_key() {
    let schema = schema();
    let permits = Permits {
        key_columns: false,
        ..Permits::default()
    };
    let codes = |text: &str| -> Vec<&'static str> {
        let parsed = parse(text, Mode::Inference, READER).outcome.unwrap();
        let resolving = Resolving {
            schema: &schema,
            joined: &schema,
            tables: Vec::new(),
            routes: &Stated::new(),
        };
        match resolve(parsed, resolving, Mode::Inference, permits) {
            Resolved::Accepted(_) => Vec::new(),
            Resolved::Refused(response) => response.errors.iter().map(|e| e.code).collect(),
        }
    };
    let first =
        codes("PREDICT FIRST(products.product_code, 0, 30, days) FOR EACH brands.brand_key");
    assert!(
        first.contains(&"PQL_MODEL_NO_KEY_COLUMN_REFERENCE"),
        "{first:?}"
    );
    let linked = codes(
        "PREDICT COUNT(sales.*, 0, 30, days) FOR EACH products.product_key \
         WHERE products.product_code = 5",
    );
    assert!(
        linked.contains(&"PQL_MODEL_NO_KEY_COLUMN_FILTER"),
        "{linked:?}"
    );
    let unlinked = codes(
        "PREDICT COUNT(sales.*, 0, 30, days) FOR EACH customers.customer_key \
         WHERE customers.loyalty_code = 5",
    );
    assert!(
        !unlinked.contains(&"PQL_MODEL_NO_KEY_COLUMN_FILTER"),
        "{unlinked:?}"
    );
    let (code, _, _) =
        refused("PREDICT SUM(products.product_code, 0, 30, days) FOR EACH brands.brand_key");
    assert_eq!(code, "PQL_TYPE_AGGREGATION_ON_KEY_COLUMN");
}
