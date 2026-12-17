// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which time a window counts by (`window-clock.md`, owner decision D2).
//!
//! A window has one clock: the time of one table on the query's path from
//! the entity to the aggregated table. The entity's own table never
//! counts. A table's time is its own time column, or one read up its links
//! (`time_columns={'order_items': 'order_id.order_date'}`), which is the
//! same clock as the column it reads. The aggregated table's time, where it
//! has one, is the clock, whatever the tables between hold. Else exactly
//! one clock: it is used. None or several: refused, unless `window_on`
//! names one. Nothing is guessed.
//!
//! The window counts event rows: the aggregated table's, where the path
//! reaches it going down from the entity; else those of the last table
//! the path reaches going down ([`JoinPath::turn`]), each of which reaches
//! one aggregated row going up. The clock is read on them going up.

use sdm_contract::graph::SchemaGraph;
use sdm_contract::names;
use sdm_contract::plan::{Clock, JoinPath, NoClock};

/// Where a table's time is read: the table holding the column, and the
/// column, as the table's time column says, read up its links.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Held {
    table: String,
    column: String,
}

/// How a table's time is written: its time column as the caller wrote it
/// (a hidden derived column read back to its spelling).
fn written(graph: &SchemaGraph, table: &str) -> Option<String> {
    let column = graph.table(table)?.time_column.clone()?;
    Some(names::derived_time_written(&column).unwrap_or(column))
}

/// Where `table`'s time is held: the column its written time names, read
/// up the links its leading parts name; none for a table with no time.
fn held(graph: &SchemaGraph, table: &str) -> Option<Held> {
    let written = written(graph, table)?;
    let mut at = table.to_owned();
    let parts: Vec<&str> = written.split('.').collect();
    for (i, part) in parts.iter().enumerate() {
        if i + 1 == parts.len() {
            return Some(Held {
                table: at,
                column: (*part).to_owned(),
            });
        }
        let Some(link) = graph
            .links
            .iter()
            .find(|l| l.child == at && l.child_columns == [(*part).to_owned()])
        else {
            // A column whose name holds a dot: the table's own.
            return Some(Held {
                table: table.to_owned(),
                column: written,
            });
        };
        at = link.parent.clone();
    }
    None
}

/// The tables the event rows reach going up along `path`, the counted
/// table first, by their index in [`JoinPath::tables`].
fn climb(path: &JoinPath, counted: usize) -> Vec<usize> {
    let mut out = vec![counted];
    // Toward the aggregated table: back along steps walked down.
    let mut i = counted;
    while i > 0 && !path.steps[i - 1].up {
        i -= 1;
        out.push(i);
    }
    // Toward the entity: every step after the last walked down is up.
    out.extend(counted + 1..=path.steps.len());
    out
}

/// The clock of a window over `path`, from the aggregated table
/// (`path.start`) to the entity's table (`path.goal`), with `window_on`
/// the table the caller named, if any.
pub fn clock(
    graph: &SchemaGraph,
    path: &JoinPath,
    window_on: Option<&str>,
) -> Result<Clock, NoClock> {
    let tables = path.tables();
    let entity = tables.len() - 1;
    // The entity's own table, and, for an entity of a column's values,
    // the tables holding them: their times say when the entity began, never
    // when an event happened.
    let held_values = names::value_table_parts(tables[entity]).map(|(table, _)| table);
    let own: Vec<&str> = std::iter::once(tables[entity])
        .chain(held_values.as_deref())
        .chain(
            graph
                .value_tables
                .iter()
                .filter(|v| v.name == tables[entity])
                // The referenced column is last; the others only link to it.
                .filter_map(|v| v.columns.last().map(|c| c.table.as_str())),
        )
        .collect();
    // Each clock on the path, once, in the path's order, named by the
    // table holding it where that one is on the path, else by the table
    // reading it.
    let mut clocks: Vec<(Held, String)> = Vec::new();
    for (i, table) in tables.iter().enumerate() {
        // The aggregated table always counts, even where it holds the
        // entity's values.
        if i > 0 && own.contains(table) {
            continue;
        }
        let Some(held) = held(graph, table) else {
            continue;
        };
        if clocks.iter().any(|(h, _)| *h == held) {
            continue;
        }
        let name = if tables[..entity].contains(&held.table.as_str()) {
            held.table.clone()
        } else {
            (*table).to_owned()
        };
        clocks.push((held, name));
    }
    let names: Vec<String> = clocks.iter().map(|(_, n)| n.clone()).collect();
    let chosen = match window_on {
        Some(asked) => {
            let on_path =
                tables[..entity].contains(&asked) && (asked == path.start || !own.contains(&asked));
            let found = on_path
                .then(|| held(graph, asked))
                .flatten()
                .and_then(|h| clocks.iter().find(|(c, _)| *c == h))
                .or_else(|| clocks.iter().find(|(_, n)| n == asked));
            match found {
                Some(found) => found.clone(),
                None => {
                    return Err(NoClock::NotACandidate {
                        asked: asked.to_owned(),
                        candidates: names,
                    });
                }
            }
        }
        None => match clocks.as_slice() {
            // The aggregated table's own time: a middle table's plays no part.
            [first, ..] if held(graph, &path.start).as_ref() == Some(&first.0) => first.clone(),
            [one] => one.clone(),
            [] => return Err(NoClock::None),
            _ => return Err(NoClock::Several { candidates: names }),
        },
    };
    let key = graph
        .table(&path.start)
        .map(|t| t.key.clone())
        .unwrap_or_default();
    // The aggregated table's own time: its rows are the ones counted, as
    // every path already counts them.
    if held(graph, &path.start).as_ref() == Some(&chosen.0) {
        return Ok(Clock {
            table: path.start.clone(),
            counted: path.start.clone(),
            timed: chosen.1,
            written: None,
            key,
        });
    }
    let counted_at = path
        .turn()
        .and_then(|turn| tables.iter().position(|t| *t == turn))
        .unwrap_or(0);
    let counted = tables[counted_at].to_owned();
    // The nearest table the event rows reach going up whose time is the
    // chosen clock.
    let reader = climb(path, counted_at)
        .into_iter()
        .filter(|i| *i == 0 || !own.contains(&tables[*i]))
        .find(|i| held(graph, tables[*i]).as_ref() == Some(&chosen.0));
    let Some(reader) = reader else {
        return Err(NoClock::NotUpward {
            timed: chosen.1,
            candidates: names,
        });
    };
    if reader == counted_at {
        return Ok(Clock {
            table: path.start.clone(),
            counted,
            timed: chosen.1,
            written: None,
            key,
        });
    }
    if held(graph, &counted).is_some() {
        return Err(NoClock::OwnTimeElsewhere {
            counted,
            timed: chosen.1,
        });
    }
    // The links from the event rows up to the reader, then its time.
    let mut links = Vec::new();
    if reader > counted_at {
        for step in &path.steps[counted_at..reader] {
            links.push(step.link.child_columns.join(","));
        }
    } else {
        for step in path.steps[reader..counted_at].iter().rev() {
            links.push(step.link.child_columns.join(","));
        }
    }
    let read = written(graph, tables[reader]).unwrap_or_default();
    links.push(read);
    Ok(Clock {
        table: path.start.clone(),
        counted,
        timed: chosen.1,
        written: Some(links.join(".")),
        key,
    })
}

#[cfg(test)]
mod tests {
    use sdm_contract::graph::{GraphLink, GraphTable};
    use sdm_contract::plan::PathStep;

    use super::*;

    fn table(name: &str, time: Option<&str>) -> GraphTable {
        GraphTable {
            name: name.into(),
            columns: Vec::new(),
            key: Vec::new(),
            time_column: time.map(str::to_owned),
            later_time_columns: Vec::new(),
            end_time_column: None,
        }
    }

    fn link(child: &str, column: &str, parent: &str) -> GraphLink {
        GraphLink {
            child: child.into(),
            child_columns: vec![column.into()],
            parent: parent.into(),
            parent_columns: vec![column.into()],
        }
    }

    fn step(link: &GraphLink, up: bool) -> PathStep {
        PathStep {
            link: link.clone(),
            up,
            through_values: false,
            keyed: false,
            estimate: None,
        }
    }

    /// customers <- orders <- order_items -> products, and reviews -> orders.
    fn shop(items: Option<&str>, products: Option<&str>) -> SchemaGraph {
        SchemaGraph {
            tables: vec![
                table("customers", None),
                table("orders", Some("order_date")),
                table("order_items", items),
                table("products", products),
                table("reviews", Some("review_date")),
            ],
            links: vec![
                link("orders", "customer_id", "customers"),
                link("order_items", "order_id", "orders"),
                link("order_items", "product_id", "products"),
                link("reviews", "order_id", "orders"),
            ],
            ..SchemaGraph::default()
        }
    }

    fn products_path(graph: &SchemaGraph) -> JoinPath {
        JoinPath {
            start: "products".into(),
            goal: "customers".into(),
            steps: vec![
                step(&graph.links[2], false),
                step(&graph.links[1], true),
                step(&graph.links[0], true),
            ],
        }
    }

    fn up_path(graph: &SchemaGraph, start: &str, from: usize) -> JoinPath {
        JoinPath {
            start: start.into(),
            goal: "customers".into(),
            steps: vec![step(&graph.links[from], true), step(&graph.links[0], true)],
        }
    }

    #[test]
    fn products_bought_are_timed_by_their_order() {
        let graph = shop(None, None);
        let got = clock(&graph, &products_path(&graph), None).unwrap();
        assert_eq!(got.counted, "order_items");
        assert_eq!(got.timed, "orders");
        assert_eq!(got.written.as_deref(), Some("order_id.order_date"));
    }

    /// Products with a time of their own count by it, whatever the orders
    /// between them and the customer hold; `window_on` still picks either.
    ///
    /// Assumptions:
    /// - Products and orders both have a time; order items have none.
    #[test]
    fn an_aggregated_table_s_own_time_is_its_clock_and_window_on_picks_another() {
        let graph = shop(None, Some("created_at"));
        let path = products_path(&graph);
        let own = clock(&graph, &path, None).unwrap();
        assert_eq!(
            (own.counted.as_str(), own.timed.as_str(), own.written),
            ("products", "products", None)
        );
        let orders = clock(&graph, &path, Some("orders")).unwrap();
        assert_eq!(orders.written.as_deref(), Some("order_id.order_date"));
        let products = clock(&graph, &path, Some("products")).unwrap();
        assert_eq!(
            (products.counted.as_str(), products.written),
            ("products", None)
        );
    }

    #[test]
    fn a_time_read_through_a_link_is_the_clock_it_reads() {
        let graph = shop(Some("order_id.order_date"), None);
        let got = clock(&graph, &up_path(&graph, "order_items", 1), None).unwrap();
        assert_eq!((got.counted.as_str(), got.written), ("order_items", None));
        let picked = clock(
            &graph,
            &up_path(&graph, "order_items", 1),
            Some("order_items"),
        );
        assert_eq!(picked.unwrap().timed, "orders");
    }

    #[test]
    fn items_take_their_order_date() {
        let graph = shop(None, None);
        let got = clock(&graph, &up_path(&graph, "order_items", 1), None).unwrap();
        assert_eq!(got.written.as_deref(), Some("order_id.order_date"));
    }

    #[test]
    fn a_table_timed_alone_keeps_its_own() {
        let graph = shop(None, None);
        let path = JoinPath {
            start: "orders".into(),
            goal: "customers".into(),
            steps: vec![step(&graph.links[0], true)],
        };
        let got = clock(&graph, &path, None).unwrap();
        assert_eq!((got.counted.as_str(), got.written), ("orders", None));
    }

    /// Reviews count by their own time, though the orders they reach have
    /// one; `window_on` naming the orders is refused.
    ///
    /// Assumptions:
    /// - Reviews and orders both have a time.
    #[test]
    fn reviews_count_by_their_own_time_and_window_on_cannot_pick_orders() {
        let graph = shop(None, None);
        let path = up_path(&graph, "reviews", 3);
        let own = clock(&graph, &path, None).unwrap();
        assert_eq!(
            (own.counted.as_str(), own.timed.as_str(), own.written),
            ("reviews", "reviews", None)
        );
        assert_eq!(clock(&graph, &path, Some("reviews")).unwrap().written, None);
        assert!(matches!(
            clock(&graph, &path, Some("orders")),
            Err(NoClock::OwnTimeElsewhere { .. })
        ));
    }

    #[test]
    fn window_on_off_the_path_or_the_entity_is_refused() {
        let graph = shop(None, None);
        let path = up_path(&graph, "order_items", 1);
        for asked in ["customers", "reviews", "nowhere"] {
            assert!(matches!(
                clock(&graph, &path, Some(asked)),
                Err(NoClock::NotACandidate { .. })
            ));
        }
    }

    #[test]
    fn no_clock_on_the_path_is_refused() {
        let graph = shop(None, None);
        let path = JoinPath {
            start: "order_items".into(),
            goal: "products".into(),
            steps: vec![step(&graph.links[2], true)],
        };
        assert_eq!(clock(&graph, &path, None), Err(NoClock::None));
    }
}
