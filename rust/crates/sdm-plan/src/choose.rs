// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which path a column read on another table follows when its table
//! reaches the other by more than one, chosen by the rules of
//! [`crate::order`] in order until one is left: the first kind; fewest
//! links; the most rows reaching the other table (reach, OWNER DECISION
//! D1); the first by its link columns, as text.
//!
//! The planner orders the paths by the rules that need no data, and the
//! plan holds the first. Reach is the core's to read, once per request,
//! for the paths [`reach_needed`] names alone; it hands the counts back to
//! [`choose_references`]. Whenever there is more than one path, the run
//! warns, naming the path followed, the rule that chose it and every path
//! found.

use sdm_contract::names;
use sdm_contract::plan::{Choice, JoinPath, Plan, Reference, Use};
use sdm_contract::{CoreWarning, Detail, Scalar, Sentence};

use crate::order::{column_text, decide, shortest};

fn count(n: usize) -> Detail {
    Detail::Scalar(Scalar::UInt64(u64::try_from(n).unwrap_or(u64::MAX)))
}

/// The most routes a warning lists; it counts the rest.
const ROUTES_LISTED: usize = 10;

/// The paths whose reach decides a choice of `plan`: the shortest paths of
/// each column read on another table, where more than one is shortest,
/// each once, in the plan's order. Empty where no choice needs the data:
/// no row is read.
pub fn reach_needed(plan: &Plan) -> Vec<JoinPath> {
    let mut needed: Vec<JoinPath> = Vec::new();
    let choices = plan
        .references
        .iter()
        .filter(|r| chosen_alone(plan, r))
        .map(|r| Choice {
            paths: r.found.clone(),
        });
    for choice in choices {
        let shortest = shortest(&choice);
        if shortest.len() > 1 {
            for path in shortest {
                if !needed.contains(path) {
                    needed.push(path.clone());
                }
            }
        }
    }
    needed
}

/// Whether `reference` is chosen on its own, not along the path of an
/// aggregation of the same two tables.
fn chosen_alone(plan: &Plan, reference: &Reference) -> bool {
    reference.found.len() > 1 && plan.path(&reference.home, &reference.table).is_none()
}

/// The reach of `path`, of those [`reach_needed`] named, in its order.
fn reach_of<'a>(plan: &Plan, reach: &'a [u64]) -> impl Fn(&JoinPath) -> u64 + 'a {
    let needed = reach_needed(plan);
    move |path: &JoinPath| {
        needed
            .iter()
            .position(|p| p == path)
            .and_then(|at| reach.get(at).copied())
            .unwrap_or(0)
    }
}

/// Each column `plan` reads of another table reached by more than one
/// path, not along an aggregation of the same two tables, made to follow
/// the path the rules choose, `reach` the rows each path [`reach_needed`]
/// named brings to the other table, in its order; and its warning, in the
/// order the query names them: the path read along, the rule that chose
/// it and every path found. A path read another way than the query was
/// checked with (one row or many) is never taken: the reference keeps its
/// own.
pub fn choose_references(plan: &mut Plan, reach: &[u64]) -> Vec<CoreWarning> {
    let reach_of = reach_of(plan, reach);
    let mut said = Vec::new();
    let alone: Vec<usize> = (0..plan.references.len())
        .filter(|&at| chosen_alone(plan, &plan.references[at]))
        .collect();
    for at in alone {
        let reference = &plan.references[at];
        let choice = Choice {
            paths: reference.found.clone(),
        };
        let (chosen, rule) = decide(&choice, Some(&reach_of));
        let chosen = if Use::of(chosen) == reference.uses {
            chosen.clone()
        } else {
            reference.path.clone()
        };
        let table = names::shown_table(&reference.table);
        let column = reference
            .columns
            .iter()
            .map(|c| format!("{table}.{c}"))
            .collect::<Vec<_>>()
            .join(", ");
        let more = choice.paths.len().saturating_sub(ROUTES_LISTED);
        let (sentence, message) = if more == 0 {
            (
                Sentence::ReferenceRouteChosen,
                "a column of another table is reached by more than one route",
            )
        } else {
            (
                Sentence::ReferenceRouteChosenMany,
                "a column of another table is reached by more than ten routes",
            )
        };
        said.push(CoreWarning::new(sentence, message).with_fields([
            ("home", Detail::text(names::shown_table(&reference.home))),
            ("table", Detail::text(&table)),
            ("column", Detail::text(&column)),
            ("chosen", Detail::text(route_text(&chosen))),
            ("rule", Detail::text(rule.code())),
            ("decided_by", Detail::text(rule.said())),
            ("routes", routes_listed(&choice)),
            ("more", count(more)),
        ]));
        plan.references[at].path = chosen;
    }
    said
}

/// The paths of `choice` a warning lists, at most [`ROUTES_LISTED`].
fn routes_listed(choice: &Choice) -> Detail {
    Detail::List(
        choice
            .paths
            .iter()
            .take(ROUTES_LISTED)
            .map(|r| Scalar::Utf8(route_text(r)))
            .collect(),
    )
}

/// A route as a message names it: its tables in the order walked, each
/// link up (`->`) or down (`<-`), then the column each link follows,
/// `details -> orders -> territories (details.oid, orders.tid)`;
/// `transactions -> customers <- cards (transactions.customer_id,
/// cards.customer_id)`; `sales <- sale_promotions -> promotions
/// (sale_promotions.sale_id, sale_promotions.promotion_id)`.
fn route_text(route: &JoinPath) -> String {
    let mut text = names::shown_table(&route.start);
    for step in &route.steps {
        if step.up {
            text.push_str(&format!(" -> {}", names::shown_table(&step.link.parent)));
        } else {
            text.push_str(&format!(" <- {}", names::shown_table(&step.link.child)));
        }
    }
    let columns: Vec<String> = route.links().map(column_text).collect();
    format!("{text} ({})", columns.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::order::Rule;
    use sdm_contract::graph::GraphLink;
    use sdm_contract::plan::Use;

    fn link(from: &str, to: &str) -> GraphLink {
        let (child, column) = from.split_once('.').unwrap();
        let (parent, key) = to.split_once('.').unwrap();
        GraphLink::one(child, column, parent, key)
    }

    /// The path of `links`, each walked up where `up` says, from the table
    /// the first leaves.
    fn walked(links: Vec<GraphLink>, up: Vec<bool>) -> JoinPath {
        let start = if up[0] {
            links[0].child.clone()
        } else {
            links[0].parent.clone()
        };
        let goal = links.iter().zip(&up).fold(start.clone(), |at, (l, up)| {
            let next = if *up { &l.parent } else { &l.child };
            assert!(
                at == if *up {
                    l.child.clone()
                } else {
                    l.parent.clone()
                }
            );
            next.clone()
        });
        JoinPath::new(&start, &goal, links, up, &|_| false)
    }

    fn up(links: Vec<GraphLink>) -> JoinPath {
        let up = vec![true; links.len()];
        walked(links, up)
    }

    /// `events` with a role link and a plain link into `orders`, each its
    /// own route of two links up to `users`; then a longer one.
    fn choice() -> Choice {
        let to_users = link("orders.user_id", "users.user_id");
        Choice {
            paths: vec![
                up(vec![
                    link("events.order_id", "orders.order_id"),
                    to_users.clone(),
                ]),
                up(vec![
                    link("events.a_order_id", "orders.order_id"),
                    to_users.clone(),
                ]),
                up(vec![
                    link("events.b_order_id", "orders.order_id"),
                    to_users.clone(),
                ]),
                up(vec![
                    link("events.shop_id", "shops.shop_id"),
                    link("shops.mall_id", "malls.mall_id"),
                    link("malls.user_id", "users.user_id"),
                ]),
            ],
        }
    }

    /// The reach of each path, by its first link's column; 100 where
    /// `reach` names none.
    fn by(reach: &[(&str, u64)]) -> impl Fn(&JoinPath) -> u64 {
        let reach: Vec<(String, u64)> = reach.iter().map(|(c, r)| ((*c).into(), *r)).collect();
        move |path: &JoinPath| {
            let name = column_text(&path.steps[0].link);
            reach
                .iter()
                .find(|(c, _)| *c == name)
                .map_or(100, |(_, r)| *r)
        }
    }

    #[test]
    fn a_link_of_a_key_of_several_columns_is_ordered_by_its_real_columns() {
        // `events` reaches `offers` by two links of two columns each, both
        // plain: `(a, z)`, whose hidden name's hexadecimal sorts after
        // `(ab, c)`'s, comes first by its real columns
        // (`composite-keys.md`, point 10).
        let folded = |columns: &[&str]| {
            names::folded_key(&columns.iter().map(|c| (*c).to_owned()).collect::<Vec<_>>())
        };
        let a = folded(&["a", "z"]);
        let b = folded(&["ab", "c"]);
        assert!(b < a);
        let to_users = link("offers.user_id", "users.user_id");
        let choice = Choice {
            paths: vec![
                up(vec![
                    link(&format!("events.{b}"), &format!("offers.{b}")),
                    to_users.clone(),
                ]),
                up(vec![
                    link(&format!("events.{a}"), &format!("offers.{a}")),
                    to_users,
                ]),
            ],
        };
        let (chosen, rule) = decide(&choice, Some(&by(&[])));
        assert_eq!(rule, Rule::Alphabetical);
        assert_eq!(chosen.steps[0].link.child_columns[0], a);
    }

    #[test]
    fn the_most_rows_reaching_decides() {
        let choice = choice();
        let (chosen, rule) = decide(
            &choice,
            Some(&by(&[("events.order_id", 50), ("events.a_order_id", 99)])),
        );
        assert_eq!(rule, Rule::Reach);
        assert_eq!(chosen.steps[0].link.child_columns[0], "b_order_id");
    }

    #[test]
    fn equal_reach_falls_to_the_first_by_name() {
        // The planner hands paths over in the schema's order (`first_kind`).
        let mut choice = choice();
        choice.paths.sort_by_cached_key(crate::order::order_key);
        let (chosen, rule) = decide(&choice, Some(&by(&[])));
        assert_eq!(rule, Rule::Alphabetical);
        assert_eq!(chosen.steps[0].link.child_columns[0], "a_order_id");
    }

    #[test]
    fn reach_never_beats_fewer_links() {
        let choice = choice();
        // The longer path reaches more rows, and still loses.
        let (chosen, rule) = decide(&choice, Some(&by(&[("events.shop_id", 1000)])));
        assert_ne!(chosen.steps[0].link.child_columns[0], "shop_id");
        assert_eq!(rule, Rule::Alphabetical);
    }

    #[test]
    fn two_role_links_alone_are_told_apart_by_name() {
        let mut choice = choice();
        choice.paths.remove(0);
        let (chosen, rule) = decide(&choice, Some(&by(&[])));
        assert_eq!(rule, Rule::Alphabetical);
        assert_eq!(chosen.steps[0].link.child_columns[0], "a_order_id");
    }

    #[test]
    fn one_shortest_route_is_the_fewest_links() {
        let mut choice = choice();
        choice.paths.drain(1..3);
        let (chosen, rule) = decide(&choice, Some(&by(&[])));
        assert_eq!(rule, Rule::FewestLinks);
        assert_eq!(chosen.len(), 2);
        assert_eq!(rule.code(), "fewest_links");
    }

    /// Transactions and cards meet at customers, two links, or at
    /// countries through merchants, four.
    fn shared_choice() -> Choice {
        Choice {
            paths: vec![
                walked(
                    vec![
                        link("transactions.customer_id", "customers.customer_id"),
                        link("cards.customer_id", "customers.customer_id"),
                    ],
                    vec![true, false],
                ),
                walked(
                    vec![
                        link("transactions.merchant_id", "merchants.merchant_id"),
                        link("merchants.country_id", "countries.country_id"),
                        link("customers.country_id", "countries.country_id"),
                        link("cards.customer_id", "customers.customer_id"),
                    ],
                    vec![true, true, false, false],
                ),
            ],
        }
    }

    #[test]
    fn one_shared_parent_route_is_the_only_one() {
        let mut choice = shared_choice();
        choice.paths.truncate(1);
        let (_, rule) = decide(&choice, Some(&by(&[])));
        assert_eq!(rule, Rule::Only);
    }

    #[test]
    fn a_reference_reached_two_ways_follows_the_most_rows_and_is_warned_of() {
        use sdm_contract::plan::Reference;
        let role = up(vec![link("sales.ship_store_id", "stores.store_id")]);
        let plain = up(vec![link("sales.store_id", "stores.store_id")]);
        let mut plan = Plan {
            paths: vec![],
            tables: vec![],
            references: vec![Reference {
                home: "sales".into(),
                table: "stores".into(),
                path: plain.clone(),
                uses: Use::Read,
                columns: vec!["city".into()],
                found: vec![plain, role.clone()],
            }],
            clocks: vec![],
        };
        assert_eq!(reach_needed(&plan).len(), 2);
        let said = choose_references(&mut plan, &[10, 90]);
        assert_eq!(said.len(), 1);
        assert_eq!(said[0].sentence, Sentence::ReferenceRouteChosen);
        assert_eq!(said[0].fields["rule"], Detail::text("reach"));
        assert_eq!(said[0].fields["column"], Detail::text("stores.city"));
        assert_eq!(
            said[0].fields["chosen"],
            Detail::text("sales -> stores (sales.ship_store_id)")
        );
        assert_eq!(plan.references[0].path, role);
    }
}
