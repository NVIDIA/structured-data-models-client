// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which path an aggregation follows when its table reaches the other by
//! more than one, chosen by these rules in order until one is left:
//!
//! 1. fewest links;
//! 2. coverage: a path whose links hold a key on clearly fewer rows than
//!    the best's, by [`CLEARLY`] or more, is left aside; a smaller
//!    difference does not decide, so the choice does not flip as the data
//!    changes a little;
//! 3. fewest role links, a link whose column is not named as the key it
//!    points to (`return_order_id` to `orders.order_id`);
//! 4. the first by its link columns (`table.column`, in order), as text.
//!
//! The planner orders the paths by rules 1, 3 and 4, which need no data,
//! and the plan holds the first. Coverage is the core's to read, once per
//! request, for the links [`counts_needed`] names alone: by one
//! `key_counts` request on a source, or from the frames in memory; it
//! hands the shares back to [`choose`]. Whenever there is more than one
//! path, the run warns, naming the path followed, the rule that chose it,
//! and every path found.
//!
//! Where no path goes only upward from the aggregated table to the
//! entity's, the paths are those that meet the entity's rows at a shared
//! parent, chosen by the same rules over the whole path, and the run
//! always warns: naming the parent, what each label counts, and how many
//! of the entity's rows the labels read reach no parent and get no label,
//! which it knows only once the labels are read
//! ([`Decision::after_labels`]).

use sdm_contract::graph::GraphLink;
use sdm_contract::names;
use sdm_contract::plan::{Choice, Decision, JoinPath, Plan};
use sdm_contract::{CoreWarning, Detail, Scalar, Sentence};

fn count(n: usize) -> Detail {
    Detail::Scalar(Scalar::UInt64(u64::try_from(n).unwrap_or(u64::MAX)))
}

/// The difference in coverage, as a share of rows, that decides.
const CLEARLY: f64 = 0.10;

/// The most routes a warning lists; it counts the rest.
const ROUTES_LISTED: usize = 10;

/// The rule that left one route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rule {
    FewestLinks,
    Coverage,
    PlainName,
    Alphabetical,
    /// There was one route, through a shared parent.
    Only,
}

impl Rule {
    fn code(self) -> &'static str {
        match self {
            Rule::FewestLinks => "fewest_links",
            Rule::Coverage => "coverage",
            Rule::PlainName => "plain_name",
            Rule::Alphabetical => "alphabetical",
            Rule::Only => "only",
        }
    }

    fn said(self) -> &'static str {
        match self {
            Rule::FewestLinks => "it has the fewest links",
            Rule::Coverage => {
                "its links hold a key on clearly more rows than those of the other routes as short"
            }
            Rule::PlainName => {
                "its link columns are named as the keys they point to, where those of the other \
                 routes as short are not"
            }
            Rule::Alphabetical => {
                "its link columns come first in alphabetical order among the routes as short"
            }
            Rule::Only => "it is the only route found",
        }
    }
}

/// The links whose share of rows holding a key decides a choice of `plan`:
/// the links walked up of each choice's shortest paths, where more than
/// one is shortest, each once, in the choices' order. Empty where no
/// choice needs the data: no count is read.
pub fn counts_needed(plan: &Plan) -> Vec<GraphLink> {
    let mut measured: Vec<GraphLink> = Vec::new();
    for choice in &plan.choices {
        let shortest = shortest(choice);
        if shortest.len() > 1 {
            for link in shortest.iter().flat_map(|r| up_links(r)) {
                if !measured.contains(link) {
                    measured.push(link.clone());
                }
            }
        }
    }
    measured
}

/// The path these rules choose for each choice of `plan`, `shares` the
/// share of rows holding a key of each link [`counts_needed`] named, in
/// its order; `plan` made to hold the chosen paths. One decision per
/// choice, in the choices' order.
pub fn choose(plan: &mut Plan, shares: &[f64]) -> Vec<Decision> {
    let measured = counts_needed(plan);
    let share_of = |link: &GraphLink| {
        measured
            .iter()
            .position(|l| l == link)
            .and_then(|at| shares.get(at).copied())
            .unwrap_or(1.0)
    };
    let mut decisions = Vec::new();
    for choice in &plan.choices {
        let (chosen, rule) = decide(choice, &share_of);
        decisions.push(Decision {
            validated: choice.paths[0].key(),
            chosen: chosen.clone(),
            warning: warning(choice, chosen, rule),
            after_labels: chosen.shared_parent().is_some(),
        });
    }
    for decision in &decisions {
        let chosen = &decision.chosen;
        if let Some(path) = plan
            .paths
            .iter_mut()
            .find(|p| p.start == chosen.start && p.goal == chosen.goal)
        {
            *path = chosen.clone();
        }
    }
    decisions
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

/// A link's column, `table.column`, as a message names it.
fn column_text(link: &GraphLink) -> String {
    format!("{}.{}", link.child, link.child_columns.join(", "))
}

fn role_links(route: &JoinPath) -> usize {
    route
        .links()
        .filter(|l| l.child_columns != l.parent_columns)
        .count()
}

/// The links of `route` it walks up, which coverage is read over: a link
/// walked down says nothing of how many rows reach the entity.
fn up_links(route: &JoinPath) -> impl Iterator<Item = &GraphLink> {
    route.steps.iter().filter(|s| s.up).map(|s| &s.link)
}

/// The routes of `choice` with the fewest links.
fn shortest(choice: &Choice) -> Vec<&JoinPath> {
    let fewest = choice
        .paths
        .iter()
        .map(JoinPath::steps_len)
        .min()
        .unwrap_or(0);
    choice
        .paths
        .iter()
        .filter(|r| r.steps_len() == fewest)
        .collect()
}

/// The route the rules leave of `choice`, and the rule that left it alone;
/// `share` is each link's share of its table's rows that hold a key.
fn decide<'c>(choice: &'c Choice, share: &dyn Fn(&GraphLink) -> f64) -> (&'c JoinPath, Rule) {
    let mut left = shortest(choice);
    if choice.paths.len() == 1 {
        return (left[0], Rule::Only);
    }
    if left.len() == 1 {
        return (left[0], Rule::FewestLinks);
    }
    // The share of the first table's rows that reach the entity, were each
    // link's keys missing independently of the others'.
    let covered = |route: &JoinPath| up_links(route).map(share).product::<f64>();
    let best = left.iter().map(|r| covered(r)).fold(f64::MIN, f64::max);
    left.retain(|r| best - covered(r) < CLEARLY);
    if left.len() == 1 {
        return (left[0], Rule::Coverage);
    }
    let fewest = left.iter().map(|r| role_links(r)).min().unwrap_or(0);
    left.retain(|r| role_links(r) == fewest);
    if left.len() == 1 {
        return (left[0], Rule::PlainName);
    }
    // The validator ordered the routes by their link columns; a link of a
    // key of several columns is ordered by its real columns, never by the
    // hidden column it is folded into (`composite-keys.md`, point 10).
    let folded = |route: &&JoinPath| {
        route.links().any(|l| {
            l.child_columns
                .iter()
                .any(|c| c.starts_with(names::FOLDED_PREFIX))
        })
    };
    if left.iter().any(folded) {
        left.sort_by_key(|route| {
            route
                .links()
                .map(|l| names::shown(&column_text(l)))
                .collect::<Vec<_>>()
        });
    }
    (left[0], Rule::Alphabetical)
}

/// The warning of a choice among routes: the route followed, the rule that
/// chose it, and every route found, at most [`ROUTES_LISTED`], with how many
/// more there are. Where another route ends with a different link, it
/// offers the first such link as the entity, `FOR EACH <table>.<link
/// column>`, which chooses it; where every route ends with the chosen
/// one's last link, naming a link cannot choose, and it says so and how
/// to leave a link out of the schema instead.
fn warning(choice: &Choice, chosen: &JoinPath, rule: Rule) -> CoreWarning {
    let last = &chosen.steps[chosen.steps.len() - 1].link;
    let alternative = choice
        .paths
        .iter()
        .filter(|r| !r.turns())
        .filter_map(|r| r.steps.last().map(|s| &s.link))
        .find(|l| *l != last);
    let more = choice.paths.len().saturating_sub(ROUTES_LISTED);
    let turned = chosen.turns() && chosen.shared_parent().is_none();
    let (sentence, message) = match (chosen.shared_parent(), more, alternative) {
        _ if turned => (
            Sentence::RouteBothWays,
            "the aggregated table reaches the entity's only by following links both ways",
        ),
        (None, 0, Some(_)) => (
            Sentence::RouteChosen,
            "the aggregated table reaches the entity's by more than one route",
        ),
        (None, _, Some(_)) => (
            Sentence::RouteChosenMany,
            "the aggregated table reaches the entity's by more than ten routes",
        ),
        (None, 0, None) => (
            Sentence::RouteChosenSameLastLink,
            "the aggregated table reaches the entity's by more than one route, all ending with \
             the same link",
        ),
        (None, _, None) => (
            Sentence::RouteChosenSameLastLinkMany,
            "the aggregated table reaches the entity's by more than ten routes, all ending with \
             the same link",
        ),
        (Some(_), 0, _) => (
            Sentence::RouteSharedParent,
            "the aggregated table reaches the entity's only through a shared parent",
        ),
        (Some(_), _, _) => (
            Sentence::RouteSharedParentMany,
            "the aggregated table reaches the entity's only through a shared parent, by more \
             than ten routes",
        ),
    };
    let said = CoreWarning::new(sentence, message).with_fields([
        ("aggregated", Detail::text(&chosen.start)),
        ("entity", Detail::text(names::shown_table(&chosen.goal))),
        ("chosen", Detail::text(route_text(chosen))),
        ("rule", Detail::text(rule.code())),
        ("decided_by", Detail::text(rule.said())),
        (
            "routes",
            Detail::List(
                choice
                    .paths
                    .iter()
                    .take(ROUTES_LISTED)
                    .map(|r| Scalar::Utf8(route_text(r)))
                    .collect(),
            ),
        ),
        ("more", count(more)),
    ]);
    match chosen.shared_parent() {
        // The entity's own link to the parent is never offered as the
        // entity: naming it would change what each label is for.
        Some(parent) => said.with_field("parent", Detail::text(names::shown_table(parent))),
        // A route both ways offers its own last link, which makes sure of
        // it however the schema grows.
        None if turned => said.with_field("last_link", Detail::text(column_text(last))),
        // The link offered as the entity: an alternative last link, which
        // chooses a route the rules did not; or, where every route ends
        // with the chosen one's, that link, which cannot choose.
        None => {
            let offered = alternative.unwrap_or(last);
            said.with_field("last_link", Detail::text(column_text(offered)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn by(shares: &[(&str, f64)]) -> impl Fn(&GraphLink) -> f64 {
        let shares: Vec<(String, f64)> = shares.iter().map(|(c, s)| ((*c).into(), *s)).collect();
        move |l: &GraphLink| {
            let name = column_text(l);
            shares
                .iter()
                .find(|(c, _)| *c == name)
                .map_or(1.0, |(_, s)| *s)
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
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::Alphabetical);
        assert_eq!(chosen.steps[0].link.child_columns[0], a);
    }

    #[test]
    fn clearly_more_coverage_decides() {
        let choice = choice();
        let (chosen, rule) = decide(
            &choice,
            &by(&[("events.order_id", 0.5), ("events.a_order_id", 0.55)]),
        );
        assert_eq!(rule, Rule::Coverage);
        // A role link, past the plain name and the first by name.
        assert_eq!(chosen.steps[0].link.child_columns[0], "b_order_id");
    }

    #[test]
    fn a_small_difference_in_coverage_leaves_the_plain_name_to_decide() {
        let choice = choice();
        let (chosen, rule) = decide(&choice, &by(&[("events.order_id", 0.95)]));
        assert_eq!(rule, Rule::PlainName);
        assert_eq!(chosen.steps[0].link.child_columns[0], "order_id");
    }

    #[test]
    fn two_role_links_alone_are_told_apart_by_name() {
        let mut choice = choice();
        choice.paths.remove(0);
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::Alphabetical);
        assert_eq!(chosen.steps[0].link.child_columns[0], "a_order_id");
    }

    #[test]
    fn one_shortest_route_is_the_fewest_links() {
        let mut choice = choice();
        choice.paths.drain(1..3);
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::FewestLinks);
        assert_eq!(chosen.len(), 2);
        assert_eq!(rule.code(), "fewest_links");
    }

    #[test]
    fn past_ten_routes_the_warning_lists_ten_and_counts_the_rest() {
        let paths: Vec<JoinPath> = (0..13)
            .map(|k| up(vec![link(&format!("events.k{k:02}"), "users.user_id")]))
            .collect();
        let choice = Choice { paths };
        let said = warning(&choice, &choice.paths[0], Rule::Alphabetical);
        assert_eq!(said.sentence, Sentence::RouteChosenMany);
        let Detail::List(listed) = &said.fields["routes"] else {
            panic!("{said:?}");
        };
        assert_eq!(listed.len(), 10);
        assert_eq!(said.fields["more"], count(3));
        assert_eq!(said.fields["rule"], Detail::text("alphabetical"));
        let short = Choice {
            paths: choice.paths[..2].to_vec(),
        };
        let said = warning(&short, &short.paths[0], Rule::Alphabetical);
        assert_eq!(said.sentence, Sentence::RouteChosen);
    }

    #[test]
    fn the_warning_offers_another_last_link_never_the_chosen_one() {
        let choice = Choice {
            paths: vec![
                up(vec![link("orders.bill_to", "addresses.address_id")]),
                up(vec![link("orders.ship_to", "addresses.address_id")]),
            ],
        };
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(chosen.steps[0].link.child_columns[0], "bill_to");
        let said = warning(&choice, chosen, rule);
        assert_eq!(said.sentence, Sentence::RouteChosen);
        assert_eq!(said.fields["last_link"], Detail::text("orders.ship_to"));
        // Chosen by coverage, the other is offered.
        let (chosen, rule) = decide(&choice, &by(&[("orders.bill_to", 0.5)]));
        assert_eq!(rule, Rule::Coverage);
        let said = warning(&choice, chosen, rule);
        assert_eq!(said.fields["last_link"], Detail::text("orders.bill_to"));
    }

    #[test]
    fn routes_sharing_their_last_link_offer_no_link_to_name() {
        let ship = link("orders.ship_to", "addresses.address_id");
        let choice = Choice {
            paths: vec![
                up(vec![
                    link("details.a_order_id", "orders.order_id"),
                    ship.clone(),
                ]),
                up(vec![link("details.b_order_id", "orders.order_id"), ship]),
            ],
        };
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::Alphabetical);
        let said = warning(&choice, chosen, rule);
        assert_eq!(said.sentence, Sentence::RouteChosenSameLastLink);
        assert_eq!(said.fields["last_link"], Detail::text("orders.ship_to"));
        let text = sdm_contract::wording::template(said.sentence).text;
        assert!(
            text.contains("differ only before their last link"),
            "{text}"
        );
        assert!(text.contains("out of the schema"), "{text}");
        assert!(!text.contains("FOR EACH"), "{text}");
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
    fn the_nearer_shared_parent_is_chosen_and_named_without_the_entity_link() {
        let choice = shared_choice();
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::FewestLinks);
        assert_eq!(chosen.shared_parent(), Some("customers"));
        let said = warning(&choice, chosen, rule);
        assert_eq!(said.sentence, Sentence::RouteSharedParent);
        assert_eq!(said.fields["parent"], Detail::text("customers"));
        assert_eq!(said.fields["entity"], Detail::text("cards"));
        assert!(!said.fields.contains_key("last_link"), "{said:?}");
        assert_eq!(
            said.fields["chosen"],
            Detail::text(
                "transactions -> customers <- cards (transactions.customer_id, cards.customer_id)"
            )
        );
        let Detail::List(listed) = &said.fields["routes"] else {
            panic!("{said:?}");
        };
        assert_eq!(listed.len(), 2);
    }

    #[test]
    fn one_shared_parent_route_is_the_only_one() {
        let mut choice = shared_choice();
        choice.paths.truncate(1);
        let (_, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::Only);
    }

    #[test]
    fn the_plan_asks_the_counts_it_needs_and_holds_the_path_chosen() {
        let choice = choice();
        let mut plan = Plan {
            paths: vec![choice.paths[0].clone()],
            tables: vec![],
            link_warnings: vec![],
            choices: vec![choice.clone()],
        };
        // The up links of the three shortest paths, each once.
        let needed = counts_needed(&plan);
        let names: Vec<String> = needed.iter().map(column_text).collect();
        assert_eq!(
            names,
            [
                "events.order_id",
                "orders.user_id",
                "events.a_order_id",
                "events.b_order_id"
            ]
        );
        let shares = [0.5, 1.0, 0.55, 1.0];
        let [decision] = choose(&mut plan, &shares).try_into().unwrap();
        assert_eq!(decision.validated, choice.paths[0].key());
        assert_eq!(decision.chosen, choice.paths[2]);
        assert!(!decision.after_labels);
        assert_eq!(decision.warning.fields["rule"], Detail::text("coverage"));
        assert_eq!(plan.paths, [choice.paths[2].clone()]);
        // No choice among the shortest: nothing to count.
        plan.choices = vec![Choice {
            paths: vec![choice.paths[0].clone(), choice.paths[3].clone()],
        }];
        assert!(counts_needed(&plan).is_empty());
    }
}
