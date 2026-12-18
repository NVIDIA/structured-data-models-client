// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `ON`, which names the date a window counts by: how it reads and prints,
//! the date each window counts by and how its row is reached, and what is
//! refused.

use sdm_pql::ast::{self, Dated, Kind, NodeRef};
use sdm_pql::schema::{ColumnKey, SchemaDefinition};
use sdm_pql::{Mode, Permits, Resolved, Resolving, Unparsed, ValidatedQuery, parse, resolve};

mod fixtures;
#[path = "fixtures/paths.rs"]
mod paths;
use fixtures::{Stated, link, table};
use paths::{READER, Refusal, column, hop, join_of, with_values};

/// Customers buy in sales, dated when sold and when shipped, and order
/// lines of products in orders, which are reviewed and carry promotions;
/// transfers move between two stores. Purchases and coupons have no date:
/// a purchase is dated by its day, and a coupon by the day it is issued or
/// expires, each day of a month.
fn schema() -> SchemaDefinition {
    let id = |name| (name, "int", "ID");
    let time = |name| (name, "time", "timestamp");
    let mut sales = table(
        "sale_id",
        Some("sold_at"),
        &[
            id("sale_id"),
            id("customer_id"),
            id("product_id"),
            id("day_key"),
            ("amount", "float", "numerical"),
            time("sold_at"),
            time("shipped_at"),
        ],
    );
    sales.later_time_cols = vec!["shipped_at".into()];
    SchemaDefinition {
        tables: vec![
            (
                "customers".into(),
                table(
                    "customer_id",
                    Some("signup_at"),
                    &[id("customer_id"), time("signup_at")],
                ),
            ),
            (
                "stores".into(),
                table(
                    "store_id",
                    Some("opened_at"),
                    &[id("store_id"), time("opened_at")],
                ),
            ),
            (
                "promotions".into(),
                table(
                    "promotion_id",
                    Some("started_at"),
                    &[id("promotion_id"), time("started_at")],
                ),
            ),
            ("brands".into(), table("brand_id", None, &[id("brand_id")])),
            (
                "products".into(),
                table(
                    "product_id",
                    None,
                    &[
                        id("product_id"),
                        id("brand_id"),
                        ("price", "float", "numerical"),
                    ],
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
                        id("promotion_id"),
                        ("status", "string", "categorical"),
                        time("ordered_at"),
                    ],
                ),
            ),
            (
                "order_lines".into(),
                table(
                    "order_line_id",
                    None,
                    &[
                        id("order_line_id"),
                        id("order_id"),
                        id("product_id"),
                        ("amount", "float", "numerical"),
                    ],
                ),
            ),
            ("sales".into(), sales),
            (
                "reviews".into(),
                table(
                    "review_id",
                    Some("reviewed_at"),
                    &[id("review_id"), id("order_id"), time("reviewed_at")],
                ),
            ),
            (
                "transfers".into(),
                table(
                    "transfer_id",
                    None,
                    &[
                        id("transfer_id"),
                        id("customer_id"),
                        id("from_store"),
                        id("to_store"),
                    ],
                ),
            ),
            (
                "purchases".into(),
                table(
                    "purchase_id",
                    None,
                    &[
                        id("purchase_id"),
                        id("customer_id"),
                        id("product_id"),
                        id("day_key"),
                    ],
                ),
            ),
            (
                "coupons".into(),
                table(
                    "coupon_id",
                    None,
                    &[
                        id("coupon_id"),
                        id("promotion_id"),
                        id("product_id"),
                        id("issued_key"),
                        id("expires_key"),
                    ],
                ),
            ),
            (
                "days".into(),
                table(
                    "day_key",
                    Some("day"),
                    &[id("day_key"), id("month_key"), time("day")],
                ),
            ),
            (
                "months".into(),
                table(
                    "month_key",
                    Some("begins"),
                    &[id("month_key"), time("begins")],
                ),
            ),
        ],
        links: vec![
            link("orders.customer_id", "customers.customer_id"),
            link("orders.store_id", "stores.store_id"),
            link("orders.promotion_id", "promotions.promotion_id"),
            link("order_lines.order_id", "orders.order_id"),
            link("order_lines.product_id", "products.product_id"),
            link("products.brand_id", "brands.brand_id"),
            link("sales.customer_id", "customers.customer_id"),
            link("sales.product_id", "products.product_id"),
            link("reviews.order_id", "orders.order_id"),
            link("transfers.customer_id", "customers.customer_id"),
            link("transfers.from_store", "stores.store_id"),
            link("transfers.to_store", "stores.store_id"),
            link("sales.day_key", "days.day_key"),
            link("purchases.customer_id", "customers.customer_id"),
            link("purchases.product_id", "products.product_id"),
            link("purchases.day_key", "days.day_key"),
            link("coupons.promotion_id", "promotions.promotion_id"),
            link("coupons.product_id", "products.product_id"),
            link("coupons.issued_key", "days.day_key"),
            link("coupons.expires_key", "days.day_key"),
            link("days.month_key", "months.month_key"),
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

/// What `text` is refused with against the schema, the caller's routes
/// `routes`.
fn refused_with(text: &str, routes: &Stated) -> Vec<Refusal> {
    let schema = schema();
    paths::refusals(
        paths::resolved(text, &schema, &schema, Vec::new(), routes),
        text,
    )
}

/// What `text` is refused with against the schema.
fn refused(text: &str) -> Vec<Refusal> {
    refused_with(text, &Stated::new())
}

/// The one refusal of `text`: its code, message, and span.
fn one_refusal(text: &str) -> Refusal {
    let mut got = refused(text);
    assert_eq!(got.len(), 1, "{text}: {got:?}");
    got.remove(0)
}

/// The columns where `item` is written in `text`, its first.
fn at(text: &str, item: &str) -> Option<(usize, usize)> {
    let start = text.find(item).unwrap();
    Some((start, start))
}

/// What each aggregation under `node` counts by, outer first: its date,
/// the columns `ON` writes, and how each aggregated row reaches the date.
fn dates(node: &NodeRef) -> Vec<(Option<ColumnKey>, Vec<ColumnKey>, Dated)> {
    let mut out = Vec::new();
    if let Kind::Aggregation {
        time_col,
        on,
        dated,
        ..
    } = &node.borrow().kind
    {
        let written = on.iter().flat_map(|item| item.key.column_keys()).collect();
        out.push((time_col.clone(), written, dated.clone()));
    }
    for child in ast::children(node) {
        out.extend(dates(&child));
    }
    out
}

/// `ON` prints back as written: after the window's unit, or after its end
/// with the unit the window defaults to, and with a path.
///
/// Assumptions:
/// - Each query is parsed alone; the first is also validated.
#[test]
fn on_prints_as_written() {
    for (text, printed) in [
        (
            "PREDICT COUNT(sales.*, 0, 30, days ON sales.shipped_at) \
             FOR EACH customers.customer_id",
            None,
        ),
        (
            "PREDICT COUNT(sales.*, 0, 30 ON sales.shipped_at) FOR EACH customers.customer_id",
            Some(
                "PREDICT COUNT(sales.*, 0, 30, days ON sales.shipped_at) \
                 FOR EACH customers.customer_id",
            ),
        ),
        (
            "PREDICT COUNT(order_lines.*, 0, 30, days ON order_lines.order_id -> \
             orders.order_id -> orders.ordered_at) FOR EACH products.product_id",
            None,
        ),
    ] {
        let parsed = parse(text, Mode::Training, READER).outcome.unwrap();
        assert_eq!(
            parsed.query.to_string_with(false, false),
            printed.unwrap_or(text)
        );
    }
    let text = "PREDICT COUNT(sales.*, 0, 30, days ON sales.shipped_at) \
                FOR EACH customers.customer_id";
    assert_eq!(accepted(text).query.to_string_with(false, false), text);
}

/// `ON` with no window before it is a syntax error, which says so.
///
/// Assumptions:
/// - The query is only parsed.
#[test]
fn on_with_no_window_is_a_syntax_error() {
    let text = "PREDICT COUNT(sales.* ON sales.sold_at) FOR EACH customers.customer_id";
    let Err(Unparsed::Refused(response)) = parse(text, Mode::Training, READER).outcome else {
        panic!("{text} was not refused as text");
    };
    let got: Vec<_> = response.errors.iter().map(|e| e.code).collect();
    assert_eq!(got, ["PQL_PARSE_SYNTAX"]);
    assert!(
        response.errors[0].message.contains("a window before ON"),
        "{}",
        response.errors[0].message
    );
}

/// A window over a table of one date counts by it, with `ON` naming it or
/// not.
///
/// Assumptions:
/// - `orders.ordered_at` is the one date of `orders`.
#[test]
fn one_date_needs_no_on() {
    for (written, on) in [
        ("", vec![]),
        (" ON orders.ordered_at", vec![column("orders.ordered_at")]),
    ] {
        let text =
            format!("PREDICT COUNT(orders.*, 0, 30, days{written}) FOR EACH customers.customer_id");
        assert_eq!(
            dates(&accepted(&text).query.target_ast),
            [(Some(column("orders.ordered_at")), on, Dated::Own)],
            "{text}"
        );
    }
}

/// A window over a table of several dates and no `ON` is refused, listing
/// them, with a rewrite naming the first that runs.
///
/// Assumptions:
/// - `sales` has two dates, `sold_at` first.
#[test]
fn several_dates_need_on() {
    let text = "PREDICT COUNT(sales.*, 0, 30, days) FOR EACH customers.customer_id";
    let (code, message, span) = one_refusal(text);
    assert_eq!(code, "PQL_TIME_WINDOW_SEVERAL_CLOCKS");
    assert_eq!(
        span,
        Some((text.find("COUNT").unwrap(), text.find(") FOR").unwrap()))
    );
    let rewrite = "COUNT(sales.*, 0, 30, days ON sales.sold_at)";
    assert!(
        message.contains("sales.sold_at, sales.shipped_at") && message.contains(rewrite),
        "{message}"
    );
    accepted(&format!("PREDICT {rewrite} FOR EACH customers.customer_id"));
}

/// `ON` picks one of a table's several dates, the later one included.
///
/// Assumptions:
/// - `sales.shipped_at` is the second date of `sales`.
#[test]
fn on_picks_one_of_several_dates() {
    let text = "PREDICT COUNT(sales.*, 0, 30, days ON sales.shipped_at) \
                FOR EACH customers.customer_id";
    let date = column("sales.shipped_at");
    assert_eq!(
        dates(&accepted(text).query.target_ast),
        [(Some(date.clone()), vec![date], Dated::Own)]
    );
}

/// A window over a table with no date and no `ON` is refused, saying a date
/// of another table must be named, with a rewrite that runs: here the date
/// of the one order each line belongs to.
///
/// Assumptions:
/// - `order_lines` has no date; one link leads to `orders`, which has one;
///   its other link leads to the entity's table.
#[test]
fn no_date_names_one_with_on() {
    let text = "PREDICT COUNT(order_lines.*, 0, 30, days) FOR EACH products.product_id";
    let (code, message, _) = one_refusal(text);
    assert_eq!(code, "PQL_TIME_TABLE_HAS_NO_TIME_COLUMN");
    let rewrite = "COUNT(order_lines.*, 0, 30, days ON orders.ordered_at)";
    assert!(message.contains(&format!("'{rewrite}'")), "{message}");
    accepted(&format!("PREDICT {rewrite} FOR EACH products.product_id"));
}

/// Where no table a window reaches has a date `ON` could name, the refusal
/// still says a window needs one, and suggests no rewrite.
///
/// Assumptions:
/// - `products` has no date, and its one link leads to the entity's table,
///   which has none either.
#[test]
fn no_date_and_none_to_name_suggests_no_rewrite() {
    let text = "PREDICT COUNT(products.*, 0, 30, days) FOR EACH brands.brand_id";
    let (code, message, _) = one_refusal(text);
    assert_eq!(code, "PQL_TIME_TABLE_HAS_NO_TIME_COLUMN");
    assert!(
        message.contains("with ON") && !message.contains("such as"),
        "{message}"
    );
}

/// `ON` naming a column that is no date of its table is refused at it,
/// listing the table's dates.
///
/// Assumptions:
/// - `orders.status` is a column of `orders`, not a date.
#[test]
fn on_naming_no_date_is_refused() {
    let text = "PREDICT COUNT(orders.*, 0, 30, days ON orders.status) \
                FOR EACH customers.customer_id";
    let (code, message, span) = one_refusal(text);
    assert_eq!(code, "PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE");
    assert_eq!(span, at(text, "orders.status"));
    assert!(message.contains("orders.ordered_at"), "{message}");
}

/// A table with a date of its own is counted by its own dates: `ON` naming
/// another table's is refused.
///
/// Assumptions:
/// - `reviews` has its own date; `orders`, which each review belongs to,
///   has another.
#[test]
fn another_table_s_date_for_rows_with_their_own_is_refused() {
    let text = "PREDICT COUNT(orders.customer_id -> orders.order_id -> reviews.order_id -> \
                reviews.*, 0, 30, days ON orders.ordered_at) FOR EACH customers.customer_id";
    let (code, message, span) = one_refusal(text);
    assert_eq!(code, "PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE");
    assert_eq!(span, at(text, "orders.ordered_at"));
    assert!(message.contains("reviews.reviewed_at"), "{message}");
}

/// No window counts by a date of the entity's own table, even of the one
/// row each aggregated row links to.
///
/// Assumptions:
/// - `transfers` has no date and one link to the entity's table,
///   `customers`, which has one.
#[test]
fn the_entity_s_date_is_refused() {
    let text = "PREDICT COUNT(transfers.*, 0, 30, days ON customers.signup_at) \
                FOR EACH customers.customer_id";
    let (code, _, span) = one_refusal(text);
    assert_eq!(code, "PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE");
    assert_eq!(span, at(text, "customers.signup_at"));
}

/// An `ON` column the schema does not hold is refused as any unknown name
/// is, at it.
///
/// Assumptions:
/// - `orders` holds no column `ordred_at`.
#[test]
fn an_unknown_on_column_is_an_unknown_name() {
    let text = "PREDICT COUNT(orders.*, 0, 30, days ON orders.ordred_at) \
                FOR EACH customers.customer_id";
    let (code, _, span) = one_refusal(text);
    assert_eq!(code, "PQL_SCHEMA_UNKNOWN_COLUMN");
    assert_eq!(span, at(text, "orders.ordred_at"));
}

/// A column of many rows in the entity filter suggests no count where the
/// count would need `ON`: the counted table has several dates.
///
/// Assumptions:
/// - The caller's one route from `customers` to `sales` goes down to each
///   customer's many sales; `sales` has two dates.
#[test]
fn no_count_is_suggested_where_it_would_need_on() {
    let routes = Stated {
        candidates: vec![vec![hop("customers.customer_id", "sales.customer_id")]],
    };
    let text = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
                WHERE sales.amount > 5";
    let got = refused_with(text, &routes);
    let (code, message, _) = &got[0];
    assert_eq!(
        (got.len(), *code),
        (1, "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER")
    );
    assert!(!message.contains("COUNT(sales"), "{message}");
}

/// A date of the one row each aggregated row links to is read by that one
/// link, with no path written; a written path gives the same hops, and
/// more where the row is further.
///
/// Assumptions:
/// - Each order line belongs to one order, and each order to one
///   promotion; `order_lines` has no date.
#[test]
fn a_linked_row_s_date_is_read_by_its_hops() {
    let lines = hop("order_lines.order_id", "orders.order_id");
    let promotion = hop("orders.promotion_id", "promotions.promotion_id");
    for (on, hops) in [
        ("orders.ordered_at", vec![lines.clone()]),
        (
            "order_lines.order_id -> orders.order_id -> orders.ordered_at",
            vec![lines.clone()],
        ),
        (
            "order_lines.order_id -> orders.order_id -> orders.promotion_id -> \
             promotions.promotion_id -> promotions.started_at",
            vec![lines.clone(), promotion],
        ),
    ] {
        let text = format!(
            "PREDICT COUNT(order_lines.*, 0, 30, days ON {on}) FOR EACH products.product_id"
        );
        let got = dates(&accepted(&text).query.target_ast);
        assert_eq!(got[0].2, Dated::Row(hops), "{text}");
    }
}

/// Each check of a written `ON` path refuses as a column's path does, at
/// what it fails on, the date's own row reached one row at each hop.
///
/// Assumptions:
/// - `order_lines` has no date; every item names a column of the schema,
///   so only the path's checks can refuse; each fails one check.
#[test]
fn an_on_path_that_does_not_hold_is_refused_where_it_fails() {
    for (on, code, (first, last)) in [
        (
            "orders.order_id -> orders.promotion_id -> promotions.promotion_id -> \
             promotions.started_at",
            "PQL_JOIN_PATH_DISCONNECTED",
            ("orders.order_id", "orders.order_id"),
        ),
        (
            "order_lines.order_id -> orders.ordered_at",
            "PQL_JOIN_PATH_INCOMPLETE",
            ("order_lines.order_id", "order_lines.order_id"),
        ),
        (
            "order_lines.product_id -> orders.order_id -> orders.ordered_at",
            "PQL_JOIN_PATH_NOT_A_LINK",
            ("order_lines.product_id", "orders.order_id"),
        ),
        (
            "order_lines.order_id -> orders.order_id -> reviews.order_id -> reviews.reviewed_at",
            "PQL_JOIN_PATH_MANY_ROWS",
            ("reviews.order_id", "reviews.order_id"),
        ),
        (
            "order_lines.order_id -> orders.order_id -> promotions.started_at",
            "PQL_JOIN_PATH_DISCONNECTED",
            ("promotions.started_at", "promotions.started_at"),
        ),
    ] {
        let text = format!(
            "PREDICT COUNT(order_lines.*, 0, 30, days ON {on}) FOR EACH products.product_id"
        );
        let (got, _, span) = one_refusal(&text);
        let at = |item: &str| text.find(item).unwrap();
        assert_eq!((got, span), (code, Some((at(first), at(last)))), "{text}");
    }
}

/// With no path written, a date of a table each aggregated row reaches by
/// several links is refused, each link listed as an `ON` path to write,
/// and one of them runs.
///
/// Assumptions:
/// - `transfers` has no date and links twice to `stores`, which has one.
#[test]
fn several_links_to_the_date_s_table_are_listed() {
    let text = "PREDICT COUNT(transfers.*, 0, 30, days ON stores.opened_at) \
                FOR EACH customers.customer_id";
    let (code, message, span) = one_refusal(text);
    assert_eq!(code, "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY");
    assert_eq!(span, at(text, "stores.opened_at"));
    let from = "transfers.from_store -> stores.store_id -> stores.opened_at";
    let to = "transfers.to_store -> stores.store_id -> stores.opened_at";
    assert!(message.contains(&format!("'{from}', '{to}'")), "{message}");
    accepted(&format!(
        "PREDICT COUNT(transfers.*, 0, 30, days ON {from}) FOR EACH customers.customer_id"
    ));
}

/// A date of a table neither on the route nor one link from each
/// aggregated row is read along the one route the caller finds to it, one
/// row at each hop, with no path written: as the path written reads it.
///
/// Assumptions:
/// - The caller's one route from `order_lines` to `promotions` passes
///   `orders`, one row at each hop; no link joins the two directly.
#[test]
fn a_date_reached_by_one_route_is_read_along_it() {
    let routes = Stated {
        candidates: vec![vec![
            hop("order_lines.order_id", "orders.order_id"),
            hop("orders.promotion_id", "promotions.promotion_id"),
        ]],
    };
    let followed = accepted_with(
        "PREDICT COUNT(order_lines.*, 0, 30, days ON promotions.started_at) \
         FOR EACH products.product_id",
        &routes,
    );
    let path = "order_lines.order_id -> orders.order_id -> orders.promotion_id -> \
                promotions.promotion_id -> promotions.started_at";
    let written = accepted(&format!(
        "PREDICT COUNT(order_lines.*, 0, 30, days ON {path}) FOR EACH products.product_id"
    ));
    let dated = dates(&followed.query.target_ast)[0].2.clone();
    assert_eq!(dated, dates(&written.query.target_ast)[0].2);
    assert_eq!(dated, Dated::Row(routes.candidates[0].clone()));
}

/// A date of a table the route passes before the aggregated one counts
/// that table's rows: the ranking of brands bought dates each sale.
///
/// Assumptions:
/// - Many sales of one product reach it, so the route back from `products`
///   reaches many rows; `products` has no date.
#[test]
fn a_route_table_s_date_counts_its_rows() {
    let validated = accepted(
        "PREDICT LIST_DISTINCT(sales.customer_id -> sales.product_id -> products.product_id \
         -> products.brand_id, 0, 30, days ON sales.sold_at) RANK TOP 3 \
         FOR EACH customers.customer_id",
    );
    let target = &validated.query.target_ast;
    assert_eq!(
        join_of(target).2,
        [
            hop("customers.customer_id", "sales.customer_id"),
            hop("sales.product_id", "products.product_id"),
        ]
    );
    assert_eq!(
        dates(target),
        [(
            Some(column("sales.sold_at")),
            vec![column("sales.sold_at")],
            Dated::Route(1, vec![])
        )]
    );
}

/// The filter of a window that counts a route table's rows is read on
/// those rows.
///
/// Assumptions:
/// - `sales.amount` is a column of the sales the window counts; read on
///   `products` rows instead it would be refused, many sales to a product.
#[test]
fn a_route_table_s_rows_are_what_the_filter_reads() {
    let text = "PREDICT COUNT(sales.customer_id -> sales.product_id -> products.product_id -> \
                products.* WHERE sales.amount > 5, 0, 30, days ON sales.sold_at) \
                FOR EACH customers.customer_id";
    let got = dates(&accepted(text).query.target_ast);
    assert_eq!(got[0].2, Dated::Route(1, vec![]));
}

/// A sum read by a route table's date is refused, since a row of the
/// aggregated table may count more than once; the count it suggests runs.
///
/// Assumptions:
/// - Many sales reach one product; `products` has no date.
#[test]
fn a_sum_by_a_route_table_s_date_is_refused() {
    let text = "PREDICT SUM(sales.customer_id -> sales.product_id -> products.product_id -> \
                products.price, 0, 30, days ON sales.sold_at) FOR EACH customers.customer_id";
    let (code, message, span) = one_refusal(text);
    assert_eq!(code, "PQL_TIME_AGGREGATION_UNSUPPORTED");
    assert!(span.is_some());
    let count = "COUNT(sales.customer_id -> sales.product_id -> products.product_id -> \
                 products.*, 0, 30, days ON sales.sold_at)";
    assert!(message.contains(&format!("'{count}'")), "{message}");
    accepted(&format!("PREDICT {count} FOR EACH customers.customer_id"));
}

/// A table on the route that is also the one row each aggregated row
/// links to dates each row by its link: the two readings count the same
/// rows, so a sum is accepted.
///
/// Assumptions:
/// - Each order line belongs to one order, the order the route reached it
///   through; `order_lines` has no date.
#[test]
fn a_linked_row_on_the_route_dates_each_row_by_its_link() {
    let text = "PREDICT SUM(orders.customer_id -> orders.order_id -> order_lines.order_id -> \
                order_lines.amount, 0, 30, days ON orders.ordered_at) \
                FOR EACH customers.customer_id";
    let got = dates(&accepted(text).query.target_ast);
    assert_eq!(
        got[0].2,
        Dated::Row(vec![hop("order_lines.order_id", "orders.order_id")])
    );
}

/// `ON` works in every clause with a window: the entity filter, a count
/// nested in an aggregation's filter, and `ASSUMING`.
///
/// Assumptions:
/// - `sales` has two dates; `order_lines` has none, and each belongs to one
///   order.
/// - The nested window covers the window it is in.
#[test]
fn on_names_the_date_in_every_clause() {
    let shipped = column("sales.shipped_at");
    let filtered = accepted(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
         WHERE COUNT(sales.*, -30, 0, days ON sales.shipped_at) > 0",
    );
    assert_eq!(
        dates(&filtered.query.entity_ast),
        [(Some(shipped.clone()), vec![shipped.clone()], Dated::Own)]
    );
    let nested = accepted(
        "PREDICT COUNT(orders.* WHERE COUNT(order_lines.*, -INF, 30, days ON orders.ordered_at) \
         > 0, 0, 30, days) FOR EACH customers.customer_id",
    );
    assert_eq!(
        dates(&nested.query.target_ast)[1].2,
        Dated::Row(vec![hop("order_lines.order_id", "orders.order_id")])
    );
    let assumed = accepted(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id \
         ASSUMING COUNT(sales.*, 0, 7, days ON sales.shipped_at) > 2",
    );
    let whatif = assumed.query.whatif_ast.as_ref().unwrap();
    assert_eq!(
        dates(whatif),
        [(Some(shipped.clone()), vec![shipped], Dated::Own)]
    );
}

/// A table with no date of its own is counted by one date in a query: two
/// windows over it by different dates are refused, by the same date not.
///
/// Assumptions:
/// - `order_lines` has no date; each line's order and that order's
///   promotion each have one.
#[test]
fn a_table_with_no_date_is_counted_by_one_date() {
    let target = "PREDICT COUNT(order_lines.*, 0, 30, days ON orders.ordered_at) \
                  FOR EACH products.product_id";
    let promoted = format!(
        "{target} WHERE COUNT(order_lines.*, -30, 0, days ON order_lines.order_id -> \
         orders.order_id -> orders.promotion_id -> promotions.promotion_id -> \
         promotions.started_at) > 0"
    );
    let (code, message, _) = one_refusal(&promoted);
    assert_eq!(code, "PQL_TIME_WINDOW_SEVERAL_CLOCKS");
    assert!(
        message.contains("orders.ordered_at") && message.contains("promotions.started_at"),
        "{message}"
    );
    accepted(&format!(
        "{target} WHERE COUNT(order_lines.*, -30, 0, days ON orders.ordered_at) > 0"
    ));
}

/// A window refused for looking back suggests a filter that names the
/// same date.
///
/// Assumptions:
/// - `sales` has two dates; a target window may not look back.
#[test]
fn a_rewritten_window_keeps_its_on() {
    let text = "PREDICT COUNT(sales.*, -30, 0, days ON sales.shipped_at) \
                FOR EACH customers.customer_id";
    let (code, message, _) = one_refusal(text);
    assert_eq!(code, "PQL_TIME_PAST_NOT_ALLOWED");
    let filter = "WHERE COUNT(sales.*, -30, 0, days ON sales.shipped_at) > 0";
    assert!(message.contains(filter), "{message}");
    accepted(&format!(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id {filter}"
    ));
}

/// The advice to give a static aggregation a window names the date a table
/// of several dates needs.
///
/// Assumptions:
/// - An inference model, which answers no static aggregation; `sales` has
///   two dates.
#[test]
fn a_suggested_window_names_one_of_several_dates() {
    let text = "PREDICT COUNT(sales.*) FOR EACH customers.customer_id";
    let schema = schema();
    let parsed = parse(text, Mode::Inference, READER).outcome.unwrap();
    let resolving = Resolving {
        schema: &schema,
        joined: &schema,
        tables: Vec::new(),
        routes: &Stated::new(),
    };
    let Resolved::Refused(response) =
        resolve(parsed, resolving, Mode::Inference, Permits::default())
    else {
        panic!("{text} was accepted");
    };
    let refusal = &response.errors[0];
    assert_eq!(refusal.code, "PQL_TIME_AGGREGATION_NEEDS_RANGE");
    assert!(
        refusal.message.contains("(0, 30, days ON sales.sold_at)"),
        "{}",
        refusal.message
    );
}

/// For each value of a column, a condition on another column of its table
/// is refused with no count to write where that table has several dates:
/// the count would have to name one.
///
/// Assumptions:
/// - The caller joined the table of `sales.product_id`'s values in, predicts
///   for them, and lists the route down to sales; `sales` has two dates.
#[test]
fn a_condition_on_a_table_of_several_dates_has_no_count_to_write() {
    let schema = schema();
    let (joined, values) = with_values(&schema, "sales.product_id");
    let down = Stated {
        candidates: vec![vec![hop(
            &format!("{}.{}", values.name, values.key),
            "sales.product_id",
        )]],
    };
    let text = "PREDICT COUNT(sales.*, 0, 30, days ON sales.sold_at) \
                FOR EACH sales.product_id WHERE sales.product_id = 1 OR sales.amount > 5";
    let got = paths::refusals(
        paths::resolved(text, &schema, &joined, vec![values], &down),
        text,
    );
    let [(code, message, _)] = got.as_slice() else {
        panic!("{got:?}");
    };
    assert_eq!(*code, "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER");
    assert!(
        message.ends_with("Move this condition inside an aggregation."),
        "{message}"
    );
}

/// The route of a basket query: customers down to their orders, down to the
/// order lines, up to the products they hold.
const BASKET: &str = "orders.customer_id -> orders.order_id -> order_lines.order_id -> \
                      order_lines.product_id -> products.product_id";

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
    ast::children(node)
        .iter()
        .find_map(|child| column_hops(child, table))
}

/// A window dated on a table before the route's turn counts the rows of the
/// turn, each dated on the one row of that table it reaches: the basket
/// counts order lines, each dated by its order.
///
/// Assumptions:
/// - Customers reach orders and their lines going down, then products going
///   up; only orders have a date.
#[test]
fn a_window_dated_before_the_turn_counts_the_turn_s_rows() {
    let validated = accepted(&format!(
        "PREDICT COUNT({BASKET} -> products.*, 0, 30, days ON orders.ordered_at) \
         FOR EACH customers.customer_id"
    ));
    let date = column("orders.ordered_at");
    assert_eq!(
        dates(&validated.query.target_ast),
        [(
            Some(date.clone()),
            vec![date],
            Dated::Route(2, vec![hop("order_lines.order_id", "orders.order_id")])
        )]
    );
}

/// The filters of a basket window, as a ranking's candidates write them,
/// are read on the order lines it counts: a column of the product, and one
/// of the order that dates each line, each one row away.
///
/// Assumptions:
/// - Each order line holds one product and belongs to one order.
#[test]
fn a_basket_window_s_filters_are_read_on_its_lines() {
    let ranked = accepted(&format!(
        "PREDICT LIST_DISTINCT({BASKET} -> products.brand_id, 0, 30, days ON orders.ordered_at) \
         RANK TOP 1 FOR EACH customers.customer_id"
    ));
    assert_eq!(
        dates(&ranked.query.target_ast)[0].2,
        Dated::Route(2, vec![hop("order_lines.order_id", "orders.order_id")])
    );
    for (filter, table, from_line) in [
        (
            "products.price > 5",
            "products",
            hop("order_lines.product_id", "products.product_id"),
        ),
        (
            "orders.status = 'paid'",
            "orders",
            hop("order_lines.order_id", "orders.order_id"),
        ),
    ] {
        let validated = accepted(&format!(
            "PREDICT COUNT({BASKET} -> products.* WHERE {filter}, 0, 30, days \
             ON orders.ordered_at) FOR EACH customers.customer_id"
        ));
        assert_eq!(
            column_hops(&validated.query.target_ast, table),
            Some(vec![from_line]),
            "{filter}"
        );
    }
}

/// A date one link from the turn's rows is read on them, written as a path
/// from the turn or with no path: each purchase is dated by its day.
///
/// Assumptions:
/// - Customers reach purchases going down, then products going up;
///   purchases have no date, and one link leads from them to days.
#[test]
fn a_date_one_link_from_the_turn_dates_its_rows() {
    for on in ["purchases.day_key -> days.day_key -> days.day", "days.day"] {
        let validated = accepted(&format!(
            "PREDICT LIST_DISTINCT(purchases.customer_id -> purchases.product_id -> \
             products.product_id -> products.brand_id, 0, 30, days ON {on}) RANK TOP 3 \
             FOR EACH customers.customer_id"
        ));
        assert_eq!(
            dates(&validated.query.target_ast)[0].2,
            Dated::Route(1, vec![hop("purchases.day_key", "days.day_key")]),
            "{on}"
        );
    }
}

/// A date many rows away from each row of the turn is refused at it.
///
/// Assumptions:
/// - Customers reach orders going down, their promotion going up, its
///   coupons going down and their products going up: one coupon reaches
///   many orders of its promotion.
#[test]
fn a_date_many_rows_from_the_turn_is_refused() {
    let text = "PREDICT COUNT(orders.customer_id -> orders.promotion_id -> \
                promotions.promotion_id -> coupons.promotion_id -> coupons.product_id -> \
                products.product_id -> products.*, 0, 30, days ON orders.ordered_at) \
                FOR EACH customers.customer_id";
    let (code, message, span) = one_refusal(text);
    assert_eq!(code, "PQL_JOIN_PATH_MANY_ROWS");
    assert_eq!(span, at(text, "orders.ordered_at"));
    assert!(message.contains("table coupons"), "{message}");
}

/// The rows of a turn with a date of its own are counted by their own date:
/// another table's, with or without a path, is refused.
///
/// Assumptions:
/// - Customers reach sales going down, then products going up; sales have
///   dates of their own, and one link leads from them to days.
#[test]
fn a_turn_with_its_own_date_is_counted_by_it() {
    for on in ["days.day", "sales.day_key -> days.day_key -> days.day"] {
        let text = format!(
            "PREDICT COUNT(sales.customer_id -> sales.product_id -> products.product_id -> \
             products.*, 0, 30, days ON {on}) FOR EACH customers.customer_id"
        );
        let (code, message, _) = one_refusal(&text);
        assert_eq!(code, "PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE", "{text}");
        assert!(
            message.contains("sales.sold_at, sales.shipped_at"),
            "{message}"
        );
    }
}

/// An `ON` path starting on a table off the route is refused at its first
/// column.
///
/// Assumptions:
/// - Orders are not on the route from customers to products by purchases.
#[test]
fn an_on_path_starting_off_the_route_is_refused() {
    let text = "PREDICT COUNT(purchases.customer_id -> purchases.product_id -> \
                products.product_id -> products.*, 0, 30, days ON orders.store_id -> \
                stores.store_id -> stores.opened_at) FOR EACH customers.customer_id";
    let (code, _, span) = one_refusal(text);
    assert_eq!(code, "PQL_JOIN_PATH_DISCONNECTED");
    assert_eq!(span, at(text, "orders.store_id"));
}

/// A sum over the rows a turn's window reaches is refused, since a product
/// may be reached through many lines; the count it suggests runs.
///
/// Assumptions:
/// - The basket route; only orders have a date.
#[test]
fn a_sum_through_the_turn_s_rows_is_refused() {
    let text = format!(
        "PREDICT SUM({BASKET} -> products.price, 0, 30, days ON orders.ordered_at) \
         FOR EACH customers.customer_id"
    );
    let (code, message, _) = one_refusal(&text);
    assert_eq!(code, "PQL_TIME_AGGREGATION_UNSUPPORTED");
    let count = format!("COUNT({BASKET} -> products.*, 0, 30, days ON orders.ordered_at)");
    assert!(message.contains(&format!("'{count}'")), "{message}");
    accepted(&format!("PREDICT {count} FOR EACH customers.customer_id"));
}

/// With no path, a date the turn's rows reach by several links is refused,
/// each link listed as a path from the turn, and each runs when pasted.
///
/// Assumptions:
/// - The coupon route; coupons link twice to days, by the issue day and the
///   expiry day.
#[test]
fn several_links_from_the_turn_are_listed_and_each_runs() {
    let text = "PREDICT COUNT(orders.customer_id -> orders.promotion_id -> \
                promotions.promotion_id -> coupons.promotion_id -> coupons.product_id -> \
                products.product_id -> products.*, 0, 30, days ON days.day) \
                FOR EACH customers.customer_id";
    let (code, message, _) = one_refusal(text);
    assert_eq!(code, "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY");
    let paths = [
        "coupons.expires_key -> days.day_key -> days.day",
        "coupons.issued_key -> days.day_key -> days.day",
    ];
    let quoted: Vec<String> = paths.iter().map(|path| format!("'{path}'")).collect();
    assert!(message.contains(&quoted.join(", ")), "{message}");
    for path in paths {
        let validated = accepted(&text.replacen("ON days.day", &format!("ON {path}"), 1));
        let Dated::Route(3, hops) = &dates(&validated.query.target_ast)[0].2 else {
            panic!("{path} does not count the coupons");
        };
        assert_eq!(hops.len(), 1, "{path}");
    }
}

/// With no link from the turn's rows to the date's table, the date is read
/// along the one route the caller finds from the turn, with no path
/// written: as the path written reads it, counting the turn's rows.
///
/// Assumptions:
/// - The caller's one route from purchases to months passes days, one row
///   at each hop.
#[test]
fn a_date_reached_from_the_turn_by_one_route_is_read_along_it() {
    let routes = Stated {
        candidates: vec![vec![
            hop("purchases.day_key", "days.day_key"),
            hop("days.month_key", "months.month_key"),
        ]],
    };
    let text = "PREDICT COUNT(purchases.customer_id -> purchases.product_id -> \
                products.product_id -> products.*, 0, 30, days ON months.begins) \
                FOR EACH customers.customer_id";
    let followed = accepted_with(text, &routes);
    let path = "purchases.day_key -> days.day_key -> days.month_key -> months.month_key -> \
                months.begins";
    let written = accepted(&text.replacen("ON months.begins", &format!("ON {path}"), 1));
    let dated = dates(&followed.query.target_ast)[0].2.clone();
    assert_eq!(dated, dates(&written.query.target_ast)[0].2);
    assert!(matches!(dated, Dated::Route(1, _)), "{dated:?}");
}

/// A window over a table with no date and no `ON` suggests the date its
/// turn's rows are read by, and the suggestion runs.
///
/// Assumptions:
/// - Purchases have no date and one link to days; in the basket, orders are
///   dated and lines are not.
#[test]
fn no_date_suggests_the_date_of_the_turn_s_rows() {
    for (aggregation, on) in [
        (
            "LIST_DISTINCT(purchases.customer_id -> purchases.product_id -> \
             products.product_id -> products.brand_id, 0, 30, days",
            "days.day",
        ),
        (
            &*format!("COUNT({BASKET} -> products.*, 0, 30, days"),
            "orders.ordered_at",
        ),
    ] {
        let rank = if aggregation.starts_with("LIST") {
            " RANK TOP 3"
        } else {
            ""
        };
        let text = format!("PREDICT {aggregation}){rank} FOR EACH customers.customer_id");
        let (code, message, _) = one_refusal(&text);
        assert_eq!(code, "PQL_TIME_TABLE_HAS_NO_TIME_COLUMN", "{text}");
        let rewrite = format!("{aggregation} ON {on})");
        assert!(message.contains(&format!("'{rewrite}'")), "{message}");
        accepted(&format!(
            "PREDICT {rewrite}{rank} FOR EACH customers.customer_id"
        ));
    }
}

/// An `ON` path starting at a route table with a date of its own is
/// refused: that table's own date is named instead, with no path.
///
/// Assumptions:
/// - The basket route; orders have a date of their own and one link to
///   stores; order lines, which the window counts, have none.
#[test]
fn an_on_path_from_a_table_with_its_own_date_is_refused() {
    let text = format!(
        "PREDICT COUNT({BASKET} -> products.*, 0, 30, days ON orders.store_id -> \
         stores.store_id -> stores.opened_at) FOR EACH customers.customer_id"
    );
    let (code, message, span) = one_refusal(&text);
    assert_eq!(code, "PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE");
    assert_eq!(span, at(&text, "orders.store_id"));
    assert!(message.contains("orders.ordered_at"), "{message}");
}
