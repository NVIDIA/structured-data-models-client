// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A join path read as the rows each table holds of the one before it,
//! from either end: what a condition that rows exist along the path is
//! written from, such as the window check a context draw sends with its
//! sample, "this entity has rows of the aggregated table in the window".

use sdm_contract::plan::JoinPath;

/// One table reached along a path: the rows of `table` whose `key` holds
/// the value of the previous table's `column`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hop {
    /// The column of the previous table (the end read from, for the
    /// first hop).
    pub column: String,
    pub table: String,
    /// The column of `table` holding the previous table's `column`.
    pub key: String,
    /// Whether a row of the previous table may reach more than one row of
    /// `table`: the hop walks a link down, from a parent to its children.
    /// A hop up reaches the one parent row a link names, at most.
    pub many: bool,
}

/// Which end of a path it is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// The aggregated table's, where its steps start.
    Start,
    /// The table the path reaches, such as the entity's.
    Goal,
}

/// `path` read from its end `from` to the other, as hops; none where a
/// link is of several columns (the core folds those first).
///
/// A hop into a table followed by a hop out of it by the same column is
/// one hop, past it: the pass through a table of values, up into it and
/// down out of it by the value, and the shared parent of a path that
/// climbs to a parent and comes down to its other children. The rows
/// that hold a value of the first are then those that hold the same
/// value in the last; whether the table between holds a row for that
/// value is not asked, so a condition written from the hops may hold for
/// more rows than one written over every table, never for fewer.
pub fn hops(path: &JoinPath, from: End) -> Option<Vec<Hop>> {
    let forward = from == End::Start;
    let ordered: Vec<_> = if forward {
        path.steps.iter().collect()
    } else {
        path.steps.iter().rev().collect()
    };
    let mut hops: Vec<Hop> = Vec::with_capacity(ordered.len());
    for step in ordered {
        let (child, parent) = step.link.single()?;
        // Read from the start, a step up goes from the child to its
        // parent; from the goal, the same step is walked the other way.
        let to_parent = step.up == forward;
        let hop = if to_parent {
            Hop {
                column: child.to_owned(),
                table: step.link.parent.clone(),
                key: parent.to_owned(),
                many: false,
            }
        } else {
            Hop {
                column: parent.to_owned(),
                table: step.link.child.clone(),
                key: child.to_owned(),
                many: true,
            }
        };
        match hops.last_mut() {
            Some(last) if last.key == hop.column => {
                last.table = hop.table;
                last.key = hop.key;
                last.many |= hop.many;
            }
            _ => hops.push(hop),
        }
    }
    Some(hops)
}

#[cfg(test)]
mod tests {
    use sdm_contract::graph::GraphLink;

    use super::*;

    fn path(start: &str, goal: &str, steps: &[(GraphLink, bool)]) -> JoinPath {
        let (links, up): (Vec<GraphLink>, Vec<bool>) = steps.iter().cloned().unzip();
        JoinPath::new(start, goal, links, up, &|t| t.starts_with("__values"))
    }

    fn hop(column: &str, table: &str, key: &str, many: bool) -> Hop {
        Hop {
            column: column.into(),
            table: table.into(),
            key: key.into(),
            many,
        }
    }

    fn orders_to_users() -> GraphLink {
        GraphLink::one("orders", "user_id", "users", "user_id")
    }

    #[test]
    fn a_path_up_is_read_down_from_its_goal_and_up_from_its_start() {
        let up = path("orders", "users", &[(orders_to_users(), true)]);
        assert_eq!(
            hops(&up, End::Goal),
            Some(vec![hop("user_id", "orders", "user_id", true)])
        );
        assert_eq!(
            hops(&up, End::Start),
            Some(vec![hop("user_id", "users", "user_id", false)])
        );
    }

    #[test]
    fn a_self_link_is_read_by_its_end_not_by_its_table() {
        // A customer's referrals: customers.referred_by -> customers.
        let referred = GraphLink::one("customers", "referred_by", "customers", "id");
        let own = path("customers", "customers", &[(referred, true)]);
        assert_eq!(
            hops(&own, End::Goal),
            Some(vec![hop("id", "customers", "referred_by", true)])
        );
    }

    #[test]
    fn a_chain_of_parents_is_one_hop_each() {
        // items -> orders -> users, read from the user.
        let chain = path(
            "items",
            "users",
            &[
                (GraphLink::one("items", "order_id", "orders", "id"), true),
                (GraphLink::one("orders", "user_id", "users", "id"), true),
            ],
        );
        assert_eq!(
            hops(&chain, End::Goal),
            Some(vec![
                hop("id", "orders", "user_id", true),
                hop("id", "items", "order_id", true),
            ])
        );
    }

    #[test]
    fn a_shared_parent_is_passed_by_the_column_both_children_hold() {
        // facts -> accounts <- cards, read from the card.
        let shared = path(
            "facts",
            "cards",
            &[
                (
                    GraphLink::one("facts", "account_id", "accounts", "id"),
                    true,
                ),
                (
                    GraphLink::one("cards", "account_id", "accounts", "id"),
                    false,
                ),
            ],
        );
        assert_eq!(
            hops(&shared, End::Goal),
            Some(vec![hop("account_id", "facts", "account_id", true)])
        );
    }

    #[test]
    fn a_bridge_is_read_through_its_link_table() {
        // orders <- order_promotions -> promotions, read from the promotion.
        let bridge = path(
            "orders",
            "promotions",
            &[
                (
                    GraphLink::one("order_promotions", "order_id", "orders", "id"),
                    false,
                ),
                (
                    GraphLink::one("order_promotions", "promotion_id", "promotions", "id"),
                    true,
                ),
            ],
        );
        assert_eq!(
            hops(&bridge, End::Goal),
            Some(vec![
                hop("id", "order_promotions", "promotion_id", true),
                hop("order_id", "orders", "id", false),
            ])
        );
    }

    #[test]
    fn two_turns_pass_the_middle_parent() {
        // sales -> products <- stock -> shops, read from the shop.
        let turns = path(
            "sales",
            "shops",
            &[
                (
                    GraphLink::one("sales", "product_id", "products", "id"),
                    true,
                ),
                (
                    GraphLink::one("stock", "product_id", "products", "id"),
                    false,
                ),
                (GraphLink::one("stock", "shop_id", "shops", "id"), true),
            ],
        );
        assert_eq!(
            hops(&turns, End::Goal),
            Some(vec![
                hop("id", "stock", "shop_id", true),
                hop("product_id", "sales", "product_id", true),
            ])
        );
    }

    #[test]
    fn down_up_down_passes_the_parent_between() {
        // orders <- order_promotions -> promotions <- notes, from the note.
        let shape = path(
            "orders",
            "notes",
            &[
                (
                    GraphLink::one("order_promotions", "order_id", "orders", "id"),
                    false,
                ),
                (
                    GraphLink::one("order_promotions", "promotion_id", "promotions", "id"),
                    true,
                ),
                (
                    GraphLink::one("notes", "promotion_id", "promotions", "id"),
                    false,
                ),
            ],
        );
        assert_eq!(
            hops(&shape, End::Goal),
            Some(vec![
                hop("promotion_id", "order_promotions", "promotion_id", true),
                hop("order_id", "orders", "id", false),
            ])
        );
    }

    #[test]
    fn a_pass_through_a_table_of_values_is_never_read() {
        // sales.city -> V(shops.city) <- shops.city, shops -> regions,
        // read from the region.
        let values = path(
            "sales",
            "regions",
            &[
                (
                    GraphLink::one("sales", "city", "__values_city", "city"),
                    true,
                ),
                (
                    GraphLink::one("shops", "city", "__values_city", "city"),
                    false,
                ),
                (GraphLink::one("shops", "region_id", "regions", "id"), true),
            ],
        );
        assert_eq!(
            hops(&values, End::Goal),
            Some(vec![
                hop("id", "shops", "region_id", true),
                hop("city", "sales", "city", true),
            ])
        );
    }
}
