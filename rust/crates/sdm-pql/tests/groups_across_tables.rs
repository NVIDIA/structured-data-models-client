// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `FOR EACH` a group across tables: each part a column reached from the
//! summed table by its written path, or by the one route the caller lists.
//! The validated query holds, for each part, its column and its hops.

use sdm_pql::ast::{self, JoinHop, Kind};
use sdm_pql::dates::Reader;
use sdm_pql::schema::ColumnKey;
use sdm_pql::{
    Mode, Permits, Resolved, Resolving, Routes, Unparsed, ValidatedQuery, parse, resolve,
};

mod fixtures;
#[path = "fixtures/shop.rs"]
mod shop;
use fixtures::{Stated, key, link, table};

/// What every query here predicts: each group's spending.
const SPEND: &str = "PREDICT SUM(order_lines.amount, 0, 30, days)";

/// Order lines to their customers' gender, written.
const GENDER: &str = "order_lines.order_id -> orders.order_id -> orders.customer_id -> \
                      customers.customer_id -> customers.gender";

/// Order lines to the promotions of their orders, written.
const PROMOTION: &str = "order_lines.order_id -> orders.order_id -> order_promotions.order_id \
                         -> order_promotions.promotion_id";

/// `text` resolved for a pretrained model against the shop, the caller
/// listing its routes; a text that does not parse is refused as it is.
fn resolved(text: &str) -> Result<ValidatedQuery, Vec<(&'static str, String)>> {
    resolved_along(text, &shop::Routed)
}

/// [`resolved`], the caller listing `routes`.
fn resolved_along(
    text: &str,
    routes: &dyn Routes,
) -> Result<ValidatedQuery, Vec<(&'static str, String)>> {
    resolved_in(shop::schema(), text, routes)
}

/// [`resolved_along`] against `schema`.
fn resolved_in(
    schema: sdm_pql::schema::SchemaDefinition,
    text: &str,
    routes: &dyn Routes,
) -> Result<ValidatedQuery, Vec<(&'static str, String)>> {
    let reader = Reader {
        year: Some(2026),
        pads_year: false,
    };
    let parsed = match parse(text, Mode::Inference, reader).outcome {
        Ok(parsed) => parsed,
        Err(Unparsed::Refused(response)) => {
            return Err(response
                .errors
                .into_iter()
                .map(|e| (e.code, e.message))
                .collect());
        }
        Err(other) => panic!("{text}: {other:?}"),
    };
    let resolving = Resolving {
        schema: &schema,
        joined: &schema,
        tables: Vec::new(),
        routes,
    };
    match resolve(parsed, resolving, Mode::Inference, Permits::default()) {
        Resolved::Accepted(validated) => Ok(validated),
        Resolved::Refused(response) => Err(response
            .errors
            .into_iter()
            .map(|e| (e.code, e.message))
            .collect()),
    }
}

/// The query `text` resolves to; panics with its errors where refused.
#[track_caller]
fn accepted(text: &str) -> ValidatedQuery {
    resolved(text).unwrap_or_else(|errors| panic!("{text} was refused: {errors:?}"))
}

/// The one refusal of `text`, which has `code`: its message.
#[track_caller]
fn refused_with(text: &str, code: &str) -> String {
    let errors = match resolved(text) {
        Ok(_) => panic!("{text} was accepted"),
        Err(errors) => errors,
    };
    let [(got, message)] = errors.as_slice() else {
        panic!("{text}: {errors:?}");
    };
    assert_eq!(*got, code, "{text}: {message}");
    message.clone()
}

/// The validated group: its summed table, and each part's column and hops.
fn group(validated: &ValidatedQuery) -> (String, Vec<(ColumnKey, Vec<JoinHop>)>) {
    let group = validated.query.group.as_ref().expect("a group");
    let parts = group
        .parts
        .iter()
        .map(|p| (p.column.clone(), p.hops.clone()))
        .collect();
    (group.summed.clone(), parts)
}

/// The hop from `start` to `end`.
fn hop(start: &str, end: &str) -> JoinHop {
    JoinHop {
        start: key(start),
        end: key(end),
    }
}

/// The hops of [`GENDER`].
fn gender_hops() -> (ColumnKey, Vec<JoinHop>) {
    (
        ColumnKey::new("customers", "gender"),
        vec![
            hop("order_lines.order_id", "orders.order_id"),
            hop("orders.customer_id", "customers.customer_id"),
        ],
    )
}

/// The hops of [`PROMOTION`].
fn promotion_hops() -> (ColumnKey, Vec<JoinHop>) {
    (
        ColumnKey::new("order_promotions", "promotion_id"),
        vec![
            hop("order_lines.order_id", "orders.order_id"),
            hop("orders.order_id", "order_promotions.order_id"),
        ],
    )
}

/// The full spelling gives each part the hops its path writes, from the
/// summed table; the target counts that table and joins nothing, as the
/// caller joins each group's rows.
///
/// Assumptions:
/// - Order lines lead up to orders and customers, and down from orders to
///   the promotions' bridge; each link is declared.
#[test]
fn the_full_spelling_gives_each_part_its_written_hops() {
    let validated = accepted(&format!("{SPEND} FOR EACH {GENDER}, {PROMOTION}"));
    assert_eq!(
        group(&validated),
        (
            "order_lines".to_owned(),
            vec![gender_hops(), promotion_hops()]
        )
    );
    assert!(ast::is_aggregation(&validated.query.target_ast));
}

/// The short spelling follows the one route the caller lists from the
/// summed table to each part's table: the same group as the full spelling.
///
/// Assumptions:
/// - The caller lists one route from order lines to customers and one to
///   the promotions' bridge.
#[test]
fn the_short_spelling_follows_the_one_route_of_each_part() {
    let short = accepted(&format!(
        "{SPEND} FOR EACH (customers.gender, order_promotions.promotion_id)"
    ));
    let full = accepted(&format!("{SPEND} FOR EACH {GENDER}, {PROMOTION}"));
    assert_eq!(group(&short), group(&full));
}

/// A part's path may end at the key its last item links to: the group of
/// the short spelling of that key, whose one route the path writes.
///
/// Assumptions:
/// - The caller lists one route from order lines to promotions, through
///   the promotions' bridge.
#[test]
fn a_part_may_end_at_the_key_its_last_item_links_to() {
    let written = accepted(&format!(
        "{SPEND} FOR EACH {GENDER}, {PROMOTION} -> promotions.promotion_id"
    ));
    let short = accepted(&format!(
        "{SPEND} FOR EACH (customers.gender, promotions.promotion_id)"
    ));

    assert_eq!(group(&written), group(&short));
    assert_eq!(
        group(&written).1[1],
        (
            ColumnKey::new("promotions", "promotion_id"),
            vec![
                hop("order_lines.order_id", "orders.order_id"),
                hop("orders.order_id", "order_promotions.order_id"),
                hop("order_promotions.promotion_id", "promotions.promotion_id"),
            ]
        )
    );
}

/// A part of one hop may end at the key its one item links to.
///
/// Assumptions:
/// - Order lines link to orders by `order_id`.
#[test]
fn a_part_of_one_hop_may_end_at_the_key_it_links_to() {
    let validated = accepted(&format!(
        "{SPEND} FOR EACH {GENDER}, order_lines.order_id -> orders.order_id"
    ));

    assert_eq!(
        group(&validated).1[1],
        (
            ColumnKey::new("orders", "order_id"),
            vec![hop("order_lines.order_id", "orders.order_id")]
        )
    );
}

/// A part the caller lists several routes to is refused, each route written
/// to paste in its place; one pasted back is followed, beside a short part.
///
/// Assumptions:
/// - The caller lists two routes from order lines to regions: through the
///   customer, and through the order's shipping region.
#[test]
fn a_part_with_several_routes_is_refused_with_each_route_to_write() {
    let text = format!("{SPEND} FOR EACH (customers.gender, regions.label)");
    let message = refused_with(&text, "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY");
    let shipped = "order_lines.order_id -> orders.order_id -> orders.ship_region -> \
                   regions.region_id -> regions.label";
    assert!(
        message.ends_with(&format!(
            "Write one of these in place of 'regions.label': 'order_lines.order_id -> \
             orders.order_id -> orders.customer_id -> customers.customer_id -> \
             customers.region_id -> regions.region_id -> regions.label', '{shipped}'."
        )),
        "{message}"
    );
    let pasted = accepted(&text.replace("regions.label", shipped));
    assert_eq!(
        group(&pasted).1[1],
        (
            ColumnKey::new("regions", "label"),
            vec![
                hop("order_lines.order_id", "orders.order_id"),
                hop("orders.ship_region", "regions.region_id"),
            ]
        )
    );
}

/// Paths that start at different tables are refused at the path that
/// starts apart.
///
/// Assumptions:
/// - The second path starts at orders, the first at order lines.
#[test]
fn paths_that_start_at_different_tables_are_refused() {
    let apart = "orders.order_id -> order_promotions.order_id -> order_promotions.promotion_id";
    let text = format!("{SPEND} FOR EACH {GENDER}, {apart}");
    let message = refused_with(&text, "PQL_SCHEMA_GROUP_PATHS_START");
    let at = text.find(apart).unwrap();
    assert!(
        message.starts_with(&format!(
            "row 1, column {at}: The path of '{apart}' starts at"
        )) && message.ends_with("start this one at a column of table order_lines."),
        "{message}"
    );
}

/// An aggregation of another table than the summed one is refused, in the
/// target and in the entity filter.
///
/// Assumptions:
/// - The paths start at order lines.
#[test]
fn an_aggregation_of_another_table_is_refused() {
    for text in [
        format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH {GENDER}"),
        format!("{SPEND} FOR EACH {GENDER} WHERE COUNT(orders.*, -30, 0, days) > 1"),
    ] {
        let message = refused_with(&text, "PQL_TARGET_GROUP_OTHER_TABLE");
        assert!(
            message.ends_with(
                "counts table orders, and the group's paths start at table order_lines. Every \
                 aggregation of a group counts the rows its paths start from: aggregate table \
                 order_lines."
            ),
            "{message}"
        );
    }
}

/// Each step of a written path is checked, refused at that step: a hop that
/// is no link, a column off the last hop's table, a start with no end.
///
/// Assumptions:
/// - No link joins order lines and customers; the column of the second
///   path is not on orders.
#[test]
fn each_step_of_a_written_path_is_checked() {
    for (path, code) in [
        (
            "order_lines.order_id -> customers.customer_id -> customers.gender",
            "PQL_JOIN_PATH_NOT_A_LINK",
        ),
        (
            "order_lines.order_id -> orders.order_id -> customers.gender",
            "PQL_JOIN_PATH_DISCONNECTED",
        ),
        (
            "order_lines.order_id -> customers.gender",
            "PQL_JOIN_PATH_INCOMPLETE",
        ),
    ] {
        refused_with(&format!("{SPEND} FOR EACH {path}"), code);
    }
}

/// A part whose semantic type is not an ID, a category or a time is
/// refused, named with its type.
///
/// Assumptions:
/// - `customers.age` is a numerical integer.
#[test]
fn a_part_of_another_type_is_refused() {
    let message = refused_with(
        &format!("{SPEND} FOR EACH (customers.gender, customers.age)"),
        "PQL_SCHEMA_GROUP_COLUMN_TYPE",
    );
    assert!(
        message.contains("The group's part customers.age is numerical"),
        "{message}"
    );
}

/// A part on the summed table itself needs no path and has no hops; one
/// declared unique there is refused, as each of its values is one row. A
/// column unique on another table is a part like any other.
///
/// Assumptions:
/// - `order_lines.code` is declared unique; `customers.email` is declared
///   unique on customers.
#[test]
fn a_part_on_the_summed_table_needs_no_path() {
    let validated = accepted(&format!("{SPEND} FOR EACH order_lines.channel, {GENDER}"));
    assert_eq!(
        group(&validated).1,
        [
            (ColumnKey::new("order_lines", "channel"), Vec::new()),
            gender_hops()
        ]
    );
    refused_with(
        &format!("{SPEND} FOR EACH order_lines.code, {GENDER}"),
        "PQL_SCHEMA_GROUP_UNIQUE_COLUMN",
    );
    accepted(&format!(
        "{SPEND} FOR EACH (customers.email, order_promotions.promotion_id)"
    ));
}

/// The parts of a group's ID come in the order the query writes them, and
/// the query is written back that way.
///
/// Assumptions:
/// - Both parts have one route from order lines.
#[test]
fn the_parts_come_in_the_order_written() {
    let validated = accepted(&format!(
        "{SPEND} FOR EACH (order_promotions.promotion_id, customers.gender)"
    ));
    assert_eq!(group(&validated).1, [promotion_hops(), gender_hops()]);
    assert!(
        validated
            .query
            .to_string_with(false, false)
            .ends_with("FOR EACH order_promotions.promotion_id, customers.gender"),
        "{}",
        validated.query.to_string_with(false, false)
    );
}

/// In the entity filter, a condition on a part, written `table.column`, is
/// read as that part's value, and an aggregation of the summed table as
/// counted for each group: neither joins anything.
///
/// Assumptions:
/// - Order lines are dated.
#[test]
fn the_entity_filter_reads_parts_and_aggregations_of_the_summed_table() {
    let validated = accepted(&format!(
        "{SPEND} FOR EACH {GENDER}, {PROMOTION} WHERE customers.gender = 'F' AND \
         COUNT(order_lines.*, -30, 0, days) > 2"
    ));
    let Kind::Filter { condition, .. } = &validated.query.entity_ast.borrow().kind else {
        panic!("no entity filter");
    };
    assert_eq!(
        ast::to_string(condition),
        "(customers.gender = 'F') AND (COUNT(order_lines.*, -30, 0, days) > 2)"
    );
    let mut joined = false;
    let mut found = vec![condition.clone()];
    while let Some(node) = found.pop() {
        joined |= matches!(node.borrow().kind, Kind::Join { .. });
        found.extend(ast::children(&node));
    }
    assert!(!joined, "{}", ast::to_string(condition));
}

/// In the entity filter, any other column is refused as for any entity with
/// many such rows; for a column of the summed table, with the count to
/// write in its place, which is accepted.
///
/// Assumptions:
/// - Order lines have one date; customers have none.
#[test]
fn the_entity_filter_refuses_any_other_column() {
    let condition = "order_lines.channel = 'web'";
    let text = format!("{SPEND} FOR EACH {GENDER} WHERE {condition}");
    let message = refused_with(&text, "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER");
    let count = "COUNT(order_lines.* WHERE order_lines.channel = 'web', -INF, 0) > 0";
    assert!(message.ends_with(&format!("use '{count}'.")), "{message}");
    accepted(&text.replace(condition, count));
    refused_with(
        &format!("{SPEND} FOR EACH {GENDER} WHERE customers.age > 30"),
        "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER",
    );
}

/// One path alone is a group of one part, on another table than the
/// summed one.
///
/// Assumptions:
/// - Order lines lead up to customers.
#[test]
fn one_path_is_a_group_of_one() {
    let validated = accepted(&format!("{SPEND} FOR EACH {GENDER}"));
    assert_eq!(
        group(&validated),
        ("order_lines".to_owned(), vec![gender_hops()])
    );
}

/// A summed table with no key is refused: each of its rows counts once for
/// each group it reaches.
///
/// Assumptions:
/// - Visits have no key and lead up to customers.
#[test]
fn a_summed_table_with_no_key_is_refused() {
    let message = refused_with(
        "PREDICT COUNT(visits.*, 0, 30, days) FOR EACH visits.customer_id -> \
         customers.customer_id -> customers.gender",
        "PQL_SCHEMA_ENTITY_NOT_PRIMARY_KEY",
    );
    assert!(
        message.contains("Table visits, which the group counts, has no primary key."),
        "{message}"
    );
}

/// A target reading a column is refused: each group holds many rows.
///
/// Assumptions:
/// - The path starts at order lines.
#[test]
fn a_target_must_aggregate() {
    refused_with(
        &format!("PREDICT order_lines.amount FOR EACH {GENDER}"),
        "PQL_TARGET_GROUP_NOT_AGGREGATED",
    );
}

/// A short part the caller lists no route to is refused, saying to write
/// the path from the summed table.
///
/// Assumptions:
/// - The caller lists no route at all.
#[test]
fn a_part_with_no_route_is_refused() {
    let text = format!("{SPEND} FOR EACH (customers.gender, order_lines.channel)");
    let Err(errors) = resolved_along(&text, &Stated::new()) else {
        panic!("{text} was accepted");
    };
    let [(code, message)] = errors.as_slice() else {
        panic!("{errors:?}");
    };
    assert_eq!(*code, "PQL_JOIN_MISSING_FOREIGN_KEY");
    assert!(
        message.ends_with(
            "No path from table order_lines, which the group counts, to table customers \
             within 1 links can be written. Write the path from a column of table \
             order_lines to 'customers.gender'."
        ),
        "{message}"
    );
}

/// A part with more than five routes is refused with the five shortest,
/// shortest first and ties in the order found, and how many more there are.
///
/// Assumptions:
/// - The shop with four more tables, `w1` to `w4`, each named by a column of
///   orders and naming a region: six routes from order lines to regions, the
///   shipping region's of two links, the others of three.
/// - The caller lists them through the customer first, then through `w1` to
///   `w4`, the shortest last; the gender's path is written.
#[test]
fn a_part_with_more_than_five_routes_is_refused_with_the_five_shortest() {
    let mut schema = shop::schema();
    let walls = ["w1", "w2", "w3", "w4"];
    for (name, held) in schema.tables.iter_mut() {
        if name == "orders" {
            held.cols.extend(walls.map(|wall| sdm_pql::schema::Column {
                name: format!("{wall}_id"),
                dtype: sdm_pql::types::Dtype::parse("int").unwrap(),
                stype: sdm_pql::types::Stype::parse("ID").unwrap(),
            }));
        }
    }
    for wall in walls {
        schema.tables.push((
            wall.into(),
            table(
                "id",
                None,
                &[("id", "int", "ID"), ("region_id", "int", "ID")],
            ),
        ));
        schema
            .links
            .push(link(&format!("orders.{wall}_id"), &format!("{wall}.id")));
        schema
            .links
            .push(link(&format!("{wall}.region_id"), "regions.region_id"));
    }
    let to_orders = hop("order_lines.order_id", "orders.order_id");
    let mut routes = Stated::new();
    routes.candidates.push(vec![
        to_orders.clone(),
        hop("orders.customer_id", "customers.customer_id"),
        hop("customers.region_id", "regions.region_id"),
    ]);
    for wall in walls {
        routes.candidates.push(vec![
            to_orders.clone(),
            hop(&format!("orders.{wall}_id"), &format!("{wall}.id")),
            hop(&format!("{wall}.region_id"), "regions.region_id"),
        ]);
    }
    routes.candidates.push(vec![
        to_orders,
        hop("orders.ship_region", "regions.region_id"),
    ]);
    let text = format!("{SPEND} FOR EACH ({GENDER}, regions.label)");
    let errors = resolved_in(schema, &text, &routes).expect_err("refused");
    let [(code, message)] = errors.as_slice() else {
        panic!("{errors:?}");
    };
    assert_eq!(*code, "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY");
    let through = |wall: &str| {
        format!(
            "'order_lines.order_id -> orders.order_id -> orders.{wall}_id -> {wall}.id -> \
             {wall}.region_id -> regions.region_id -> regions.label'"
        )
    };
    let listed = [
        "'order_lines.order_id -> orders.order_id -> orders.ship_region -> regions.region_id -> \
         regions.label'"
            .to_owned(),
        "'order_lines.order_id -> orders.order_id -> orders.customer_id -> \
         customers.customer_id -> customers.region_id -> regions.region_id -> regions.label'"
            .to_owned(),
        through("w1"),
        through("w2"),
        through("w3"),
    ];
    assert!(
        message.contains("reaches table regions by 6 routes"),
        "{message}"
    );
    assert!(
        message.ends_with(&format!(
            "Write one of these in place of 'regions.label': {}, and 1 more.",
            listed.join(", ")
        )),
        "{message}"
    );
}
