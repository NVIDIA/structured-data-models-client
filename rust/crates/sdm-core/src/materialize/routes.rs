// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which route an aggregation follows when its table reaches the entity's
//! by more than one, chosen by these rules in order until one is left:
//!
//! 1. fewest links;
//! 2. coverage: a route whose links hold a key on clearly fewer rows than
//!    the best's, by [`CLEARLY`] or more, is left aside; a smaller
//!    difference does not decide, so the choice does not flip as the data
//!    changes a little;
//! 3. fewest role links, a link whose column is not named as the key it
//!    points to (`return_order_id` to `orders.order_id`);
//! 4. the first by its link columns (`table.column`, in order), as text.
//!
//! The validator orders the routes by rules 1, 3 and 4, which need no data
//! ([`crate::pql::RouteChoice`]), and the validated query carries its
//! first; coverage is read here, once per request, for the links of the
//! shortest routes alone: by one `key_counts` request on a source, or from
//! the frames in memory. Whenever there is more than one route, the run
//! warns, naming the route followed, the rule that chose it, and every
//! route found.
//!
//! Where no route goes only upward from the aggregated table to the
//! entity's, the routes are those that meet the entity's rows at a shared
//! parent, chosen by the same rules over the whole route, and the run
//! always warns: naming the parent, what each label counts, and how many
//! of the entity's rows the labels read reach no parent and get no label,
//! which it knows only once the labels are read ([`SharedWarning`]).

use sdm_contract::data::TableKey;
use sdm_contract::pql::Link;

use super::*;
use crate::FrameGraph;
use crate::pql::{Route, RouteChoice};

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

/// A route as the graph's edges, in the order walked from the aggregated
/// table, and whether each is walked up.
fn edges(route: &Route) -> RouteKey {
    let edges = route
        .links
        .iter()
        .map(|l| GraphLink::one(&l.from.table, &l.from.column, &l.to.table, &l.to.column))
        .collect();
    (edges, route.up.clone())
}

/// The table a route starts at: the aggregated table.
fn start(route: &Route) -> &str {
    match (route.links.first(), route.up.first()) {
        (Some(link), Some(false)) => &link.to.table,
        (Some(link), _) => &link.from.table,
        _ => "",
    }
}

/// A route as a message names it: its tables in the order walked, each
/// link up (`->`) or down (`<-`), then the column each link follows,
/// `details -> orders -> territories (details.oid, orders.tid)`;
/// `transactions -> customers <- cards (transactions.customer_id,
/// cards.customer_id)`; `sales <- sale_promotions -> promotions
/// (sale_promotions.sale_id, sale_promotions.promotion_id)`.
fn route_text(route: &Route) -> String {
    let mut text = sdm_contract::names::shown_table(start(route));
    for (link, up) in route.links.iter().zip(&route.up) {
        if *up {
            text.push_str(&format!(
                " -> {}",
                sdm_contract::names::shown_table(&link.to.table)
            ));
        } else {
            text.push_str(&format!(
                " <- {}",
                sdm_contract::names::shown_table(&link.from.table)
            ));
        }
    }
    let columns: Vec<String> = route
        .links
        .iter()
        .map(|l| format!("{}.{}", l.from.table, l.from.column))
        .collect();
    format!("{text} ({})", columns.join(", "))
}

fn role_links(route: &Route) -> usize {
    route
        .links
        .iter()
        .filter(|l| l.from.column != l.to.column)
        .count()
}

/// The links of `route` it walks up, which coverage is read over: a link
/// walked down says nothing of how many rows reach the entity.
fn up_links(route: &Route) -> impl Iterator<Item = &Link> {
    route
        .links
        .iter()
        .zip(&route.up)
        .filter(|(_, up)| **up)
        .map(|(link, _)| link)
}

/// The warning of a route through a shared parent, given once the labels
/// are read, when how many of the entity's rows reach no parent is known.
pub(super) struct SharedWarning {
    /// The route followed, as the graph's edges and their directions.
    pub(super) route: RouteKey,
    warning: CoreWarning,
}

impl SharedWarning {
    /// The warning, counting `unlabelled` rows of the entity's table that
    /// the labels read and that reach no row of the parent.
    pub(super) fn said(self, unlabelled: usize) -> CoreWarning {
        self.warning.with_field("unlabelled", count(unlabelled))
    }
}

/// Each windowed aggregation of `asked` whose route the validator chose
/// among several made to follow the route these rules choose, and a warning
/// for each such choice: given here for a route going only upward, and
/// handed back for one through a shared parent, to be given once the
/// labels are read.
pub(super) async fn choose(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    asked: &mut Asked,
    choices: &[RouteChoice],
) -> Result<Vec<SharedWarning>, CoreError> {
    let mut shared = Vec::new();
    if choices.is_empty() {
        return Ok(shared);
    }
    // The links of each choice's shortest routes, where more than one is
    // shortest, each once.
    let mut measured: Vec<Link> = Vec::new();
    for choice in choices {
        let shortest = shortest(choice);
        if shortest.len() > 1 {
            for link in shortest.iter().flat_map(|r| up_links(r)) {
                if !measured.contains(link) {
                    measured.push(link.clone());
                }
            }
        }
    }
    let shares = coverage(asker, frames, graph, &measured).await?;
    let share_of = |link: &Link| {
        measured
            .iter()
            .position(|l| l == link)
            .map_or(1.0, |at| shares[at])
    };
    for choice in choices {
        let (chosen, rule) = decide(choice, &share_of);
        let validated = edges(&choice.routes[0]);
        let followed = edges(chosen);
        let mut windows = Vec::new();
        asked.target.windowed_mut(&mut windows);
        for shape in &mut asked.choosing {
            shape.windowed_mut(&mut windows);
        }
        for windowed in windows {
            if windowed.key() == validated {
                (windowed.route, windowed.up) = followed.clone();
            }
        }
        if chosen.shared_parent().is_some() {
            shared.push(SharedWarning {
                route: followed,
                warning: warning(choice, chosen, rule),
            });
        } else {
            asker.warn(warning(choice, chosen, rule));
        }
    }
    Ok(shared)
}

/// The routes of `choice` with the fewest links.
fn shortest(choice: &RouteChoice) -> Vec<&Route> {
    let fewest = choice
        .routes
        .iter()
        .map(Route::steps_len)
        .min()
        .unwrap_or(0);
    choice
        .routes
        .iter()
        .filter(|r| r.steps_len() == fewest)
        .collect()
}

/// The route the rules leave of `choice`, and the rule that left it alone;
/// `share` is each link's share of its table's rows that hold a key.
fn decide<'c>(choice: &'c RouteChoice, share: &dyn Fn(&Link) -> f64) -> (&'c Route, Rule) {
    let mut left = shortest(choice);
    if choice.routes.len() == 1 {
        return (left[0], Rule::Only);
    }
    if left.len() == 1 {
        return (left[0], Rule::FewestLinks);
    }
    // The share of the first table's rows that reach the entity, were each
    // link's keys missing independently of the others'.
    let covered = |route: &Route| up_links(route).map(share).product::<f64>();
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
    let folded = |route: &&Route| {
        route.links.iter().any(|l| {
            l.from
                .column
                .starts_with(sdm_contract::names::FOLDED_PREFIX)
        })
    };
    if left.iter().any(folded) {
        left.sort_by_key(|route| {
            route
                .links
                .iter()
                .map(|l| sdm_contract::names::shown(&format!("{}.{}", l.from.table, l.from.column)))
                .collect::<Vec<_>>()
        });
    }
    (left[0], Rule::Alphabetical)
}

/// The share of each of `links`' table's rows that hold a value of its
/// column: from the frames, or by one `key_counts` request of the source.
async fn coverage(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    links: &[Link],
) -> Result<Vec<f64>, CoreError> {
    let share = |rows: u64, present: u64| {
        if rows == 0 {
            0.0
        } else {
            present as f64 / rows as f64
        }
    };
    if links.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(frames) = frames {
        return links
            .iter()
            .map(|l| {
                let (rows, present) = frames.non_null(&l.from.table, &l.from.column)?;
                Ok(share(rows as u64, present as u64))
            })
            .collect();
    }
    let keys = links
        .iter()
        .map(|l| {
            let table = graph
                .table(&l.from.table)
                .ok_or_else(|| internal("a table of a route is not in the graph"))?;
            Ok(TableKey {
                table: table.source.clone(),
                columns: vec![l.from.column.clone()],
                label: None,
                unique: false,
            })
        })
        .collect::<Result<Vec<_>, CoreError>>()?;
    let answered = ask(asker, DataRequest::KeyCounts { keys }).await?;
    let counts = sdm_schema::catalog::key_counts(&answered.batches)?;
    let mut shares = vec![None; links.len()];
    for count in counts {
        let at = usize::try_from(count.position)
            .ok()
            .filter(|at| *at < links.len())
            .ok_or_else(|| {
                crate::run::schema_mismatch("expected", None, "a key count names no key asked")
            })?;
        let rows = u64::try_from(count.rows).unwrap_or(0);
        let missing = u64::try_from(count.missing).unwrap_or(0);
        shares[at] = Some(share(rows, rows.saturating_sub(missing)));
    }
    shares
        .into_iter()
        .map(|s| {
            s.ok_or_else(|| {
                crate::run::schema_mismatch("expected", None, "a key asked was not counted")
            })
        })
        .collect()
}

/// The warning of a choice among routes: the route followed, the rule that
/// chose it, and every route found, at most [`ROUTES_LISTED`], with how many
/// more there are. Where another route ends with a different link, it
/// offers the first such link as the entity, `FOR EACH <table>.<link
/// column>`, which chooses it; where every route ends with the chosen
/// one's last link, naming a link cannot choose, and it says so and how
/// to leave a link out of the schema instead.
fn warning(choice: &RouteChoice, chosen: &Route, rule: Rule) -> CoreWarning {
    let last = &chosen.links[chosen.links.len() - 1];
    let alternative = choice
        .routes
        .iter()
        .filter(|r| !r.turns())
        .filter_map(|r| r.links.last())
        .find(|l| *l != last);
    let more = choice.routes.len().saturating_sub(ROUTES_LISTED);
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
    let entity = crate::pql::route_end(start(chosen), &chosen.links);
    let said = CoreWarning::new(sentence, message).with_fields([
        ("aggregated", Detail::text(start(chosen))),
        (
            "entity",
            Detail::text(sdm_contract::names::shown_table(&entity)),
        ),
        ("chosen", Detail::text(route_text(chosen))),
        ("rule", Detail::text(rule.code())),
        ("decided_by", Detail::text(rule.said())),
        (
            "routes",
            Detail::List(
                choice
                    .routes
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
        Some(parent) => said.with_field(
            "parent",
            Detail::text(sdm_contract::names::shown_table(parent)),
        ),
        // A route both ways offers its own last link, which makes sure of
        // it however the schema grows.
        None if turned => said.with_field(
            "last_link",
            Detail::text(format!("{}.{}", last.from.table, last.from.column)),
        ),
        // The link offered as the entity: an alternative last link, which
        // chooses a route the rules did not; or, where every route ends
        // with the chosen one's, that link, which cannot choose.
        None => {
            let offered = alternative.unwrap_or(last);
            said.with_field(
                "last_link",
                Detail::text(format!("{}.{}", offered.from.table, offered.from.column)),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdm_contract::ops::ColumnRef;

    fn link(from: &str, to: &str) -> Link {
        let at = |text: &str| {
            let (table, column) = text.split_once('.').unwrap();
            ColumnRef {
                table: table.into(),
                column: column.into(),
            }
        };
        Link {
            from: at(from),
            to: at(to),
        }
    }

    fn up(links: Vec<Link>) -> Route {
        let up = vec![true; links.len()];
        Route { links, up }
    }

    /// `events` with a role link and a plain link into `orders`, each its
    /// own route of two links up to `users`; then a longer one.
    fn choice() -> RouteChoice {
        let to_users = link("orders.user_id", "users.user_id");
        RouteChoice {
            routes: vec![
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

    fn by(shares: &[(&str, f64)]) -> impl Fn(&Link) -> f64 {
        let shares: Vec<(String, f64)> = shares.iter().map(|(c, s)| ((*c).into(), *s)).collect();
        move |l: &Link| {
            let name = format!("{}.{}", l.from.table, l.from.column);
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
            sdm_contract::names::folded_key(
                &columns.iter().map(|c| (*c).to_owned()).collect::<Vec<_>>(),
            )
        };
        let a = folded(&["a", "z"]);
        let b = folded(&["ab", "c"]);
        assert!(b < a);
        let to_users = link("offers.user_id", "users.user_id");
        let choice = RouteChoice {
            routes: vec![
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
        assert_eq!(chosen.links[0].from.column, a);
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
        assert_eq!(chosen.links[0].from.column, "b_order_id");
    }

    #[test]
    fn a_small_difference_in_coverage_leaves_the_plain_name_to_decide() {
        let choice = choice();
        let (chosen, rule) = decide(&choice, &by(&[("events.order_id", 0.95)]));
        assert_eq!(rule, Rule::PlainName);
        assert_eq!(chosen.links[0].from.column, "order_id");
    }

    #[test]
    fn two_role_links_alone_are_told_apart_by_name() {
        let mut choice = choice();
        choice.routes.remove(0);
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::Alphabetical);
        assert_eq!(chosen.links[0].from.column, "a_order_id");
    }

    #[test]
    fn one_shortest_route_is_the_fewest_links() {
        let mut choice = choice();
        choice.routes.drain(1..3);
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::FewestLinks);
        assert_eq!(chosen.len(), 2);
        assert_eq!(rule.code(), "fewest_links");
    }

    #[test]
    fn past_ten_routes_the_warning_lists_ten_and_counts_the_rest() {
        let routes: Vec<Route> = (0..13)
            .map(|k| up(vec![link(&format!("events.k{k:02}"), "users.user_id")]))
            .collect();
        let choice = RouteChoice { routes };
        let said = warning(&choice, &choice.routes[0], Rule::Alphabetical);
        assert_eq!(said.sentence, Sentence::RouteChosenMany);
        let Detail::List(listed) = &said.fields["routes"] else {
            panic!("{said:?}");
        };
        assert_eq!(listed.len(), 10);
        assert_eq!(said.fields["more"], count(3));
        assert_eq!(said.fields["rule"], Detail::text("alphabetical"));
        let short = RouteChoice {
            routes: choice.routes[..2].to_vec(),
        };
        let said = warning(&short, &short.routes[0], Rule::Alphabetical);
        assert_eq!(said.sentence, Sentence::RouteChosen);
    }

    #[test]
    fn the_warning_offers_another_last_link_never_the_chosen_one() {
        let choice = RouteChoice {
            routes: vec![
                up(vec![link("orders.bill_to", "addresses.address_id")]),
                up(vec![link("orders.ship_to", "addresses.address_id")]),
            ],
        };
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(chosen.links[0].from.column, "bill_to");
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
        let choice = RouteChoice {
            routes: vec![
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
    fn shared_choice() -> RouteChoice {
        RouteChoice {
            routes: vec![
                Route {
                    links: vec![
                        link("transactions.customer_id", "customers.customer_id"),
                        link("cards.customer_id", "customers.customer_id"),
                    ],
                    up: vec![true, false],
                },
                Route {
                    links: vec![
                        link("transactions.merchant_id", "merchants.merchant_id"),
                        link("merchants.country_id", "countries.country_id"),
                        link("customers.country_id", "countries.country_id"),
                        link("cards.customer_id", "customers.customer_id"),
                    ],
                    up: vec![true, true, false, false],
                },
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
        choice.routes.truncate(1);
        let (_, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::Only);
    }
}
