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

use sdm_contract::data::TableKey;
use sdm_contract::pql::Link;

use super::*;
use crate::FrameGraph;
use crate::pql::RouteChoice;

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
}

impl Rule {
    fn code(self) -> &'static str {
        match self {
            Rule::FewestLinks => "fewest_links",
            Rule::Coverage => "coverage",
            Rule::PlainName => "plain_name",
            Rule::Alphabetical => "alphabetical",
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
        }
    }
}

/// A route as the graph's edges.
fn edges(route: &[Link]) -> Vec<Edge> {
    route
        .iter()
        .map(|l| Edge {
            src: l.from.table.clone(),
            fkey: l.from.column.clone(),
            dst: l.to.table.clone(),
        })
        .collect()
}

/// A route as a message names it: its tables in order, then the column each
/// link follows, `details -> orders -> territories (details.oid,
/// orders.tid)`.
fn route_text(route: &[Link]) -> String {
    let mut tables: Vec<&str> = route.iter().map(|l| l.from.table.as_str()).collect();
    if let Some(last) = route.last() {
        tables.push(&last.to.table);
    }
    let columns: Vec<String> = route
        .iter()
        .map(|l| format!("{}.{}", l.from.table, l.from.column))
        .collect();
    format!("{} ({})", tables.join(" -> "), columns.join(", "))
}

fn role_links(route: &[Link]) -> usize {
    route
        .iter()
        .filter(|l| l.from.column != l.to.column)
        .count()
}

/// Each windowed aggregation of `asked` whose route the validator chose
/// among several made to follow the route these rules choose, and a warning
/// for each such choice.
pub(super) async fn choose(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    asked: &mut Asked,
    choices: &[RouteChoice],
) -> Result<(), CoreError> {
    if choices.is_empty() {
        return Ok(());
    }
    // The links of each choice's shortest routes, where more than one is
    // shortest, each once.
    let mut measured: Vec<Link> = Vec::new();
    for choice in choices {
        let shortest = shortest(choice);
        if shortest.len() > 1 {
            for link in shortest.iter().flat_map(|r| r.iter()) {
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
            if windowed.route == validated {
                windowed.route = followed.clone();
            }
        }
        asker.warn(warning(choice, chosen, rule));
    }
    Ok(())
}

/// The routes of `choice` with the fewest links.
fn shortest(choice: &RouteChoice) -> Vec<&Vec<Link>> {
    let fewest = choice.routes.iter().map(Vec::len).min().unwrap_or(0);
    choice.routes.iter().filter(|r| r.len() == fewest).collect()
}

/// The route the rules leave of `choice`, and the rule that left it alone;
/// `share` is each link's share of its table's rows that hold a key.
fn decide<'c>(choice: &'c RouteChoice, share: &dyn Fn(&Link) -> f64) -> (&'c [Link], Rule) {
    let mut left = shortest(choice);
    if left.len() == 1 {
        return (left[0], Rule::FewestLinks);
    }
    // The share of the first table's rows that reach the entity, were each
    // link's keys missing independently of the others'.
    let covered = |route: &Vec<Link>| route.iter().map(share).product::<f64>();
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
    // The validator ordered the routes by their link columns already.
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
/// more there are.
fn warning(choice: &RouteChoice, chosen: &[Link], rule: Rule) -> CoreWarning {
    let first = &chosen[0];
    let last = &chosen[chosen.len() - 1];
    let more = choice.routes.len().saturating_sub(ROUTES_LISTED);
    let (sentence, message) = if more == 0 {
        (
            Sentence::RouteChosen,
            "the aggregated table reaches the entity's by more than one route",
        )
    } else {
        (
            Sentence::RouteChosenMany,
            "the aggregated table reaches the entity's by more than ten routes",
        )
    };
    CoreWarning::new(sentence, message).with_fields([
        ("aggregated", Detail::text(&first.from.table)),
        ("entity", Detail::text(&last.to.table)),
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
        (
            "last_link",
            Detail::text(format!("{}.{}", last.from.table, last.from.column)),
        ),
    ])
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

    /// `events` with a role link and a plain link into `orders`, each its
    /// own route of two links up to `users`; then a longer one.
    fn choice() -> RouteChoice {
        let up = link("orders.user_id", "users.user_id");
        RouteChoice {
            routes: vec![
                vec![link("events.order_id", "orders.order_id"), up.clone()],
                vec![link("events.a_order_id", "orders.order_id"), up.clone()],
                vec![link("events.b_order_id", "orders.order_id"), up.clone()],
                vec![
                    link("events.shop_id", "shops.shop_id"),
                    link("shops.mall_id", "malls.mall_id"),
                    link("malls.user_id", "users.user_id"),
                ],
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
    fn clearly_more_coverage_decides() {
        let choice = choice();
        let (chosen, rule) = decide(
            &choice,
            &by(&[("events.order_id", 0.5), ("events.a_order_id", 0.55)]),
        );
        assert_eq!(rule, Rule::Coverage);
        // A role link, past the plain name and the first by name.
        assert_eq!(chosen[0].from.column, "b_order_id");
    }

    #[test]
    fn a_small_difference_in_coverage_leaves_the_plain_name_to_decide() {
        let choice = choice();
        let (chosen, rule) = decide(&choice, &by(&[("events.order_id", 0.95)]));
        assert_eq!(rule, Rule::PlainName);
        assert_eq!(chosen[0].from.column, "order_id");
    }

    #[test]
    fn two_role_links_alone_are_told_apart_by_name() {
        let mut choice = choice();
        choice.routes.remove(0);
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::Alphabetical);
        assert_eq!(chosen[0].from.column, "a_order_id");
    }

    #[test]
    fn one_shortest_route_is_the_fewest_links() {
        let mut choice = choice();
        choice.routes.drain(1..3);
        let (chosen, rule) = decide(&choice, &by(&[]));
        assert_eq!(rule, Rule::FewestLinks);
        assert_eq!(chosen.len(), 2);
    }

    #[test]
    fn past_ten_routes_the_warning_lists_ten_and_counts_the_rest() {
        let routes: Vec<Vec<Link>> = (0..13)
            .map(|k| vec![link(&format!("events.k{k:02}"), "users.user_id")])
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
}
