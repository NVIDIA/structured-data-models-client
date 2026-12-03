// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A join path read in one statement (`path_rows`, `path_totals`): the
//! core's walk from each example's entity to the aggregated table, written
//! once over [`SqlDialect`] for every dialect.
//!
//! The statement unpacks the seeds as the dialect's key reads do
//! ([`SqlDialect::seeds_prelude`]), then follows the hops from the
//! distinct entity keys, each (entity, key) pair once (`SELECT DISTINCT`),
//! as the core's step-by-step walk does:
//!
//! - the climb's hops keep each entity beside the keys it reaches, and an
//!   entity reaching none has no group, so its examples go unlabelled;
//! - where every entity's climb ends at one key, the entities sharing it
//!   share a group, numbered by that key; otherwise each entity is its own
//!   group. A group's number counts from the statement's first seed, so
//!   the groups of a key set split into chunks never meet;
//! - past the climb, each group's keys are followed on, and its rows of the
//!   aggregated table are those within the widest window of its examples.
//!
//! `path_rows` answers those rows, each once per group, then each
//! example's group. `path_totals` answers each example's total over its
//! own window, from running totals over one ordered stream of each group's
//! rows and its examples' bounds, so the database sorts the rows reached
//! once, never a copy of them per example; a least or greatest value over
//! a window with a start is grouped from a join of the examples' windows.

use sdm_contract::data::{
    BATCH_COLUMN, DataRequest, PATH_COUNT, PATH_GROUP, PATH_HIGH, PATH_LOW, PATH_VALUE,
    PathAggregation, PathRead, PathTotal,
};
use sdm_contract::{CoreError, Sentence};

use crate::plan::{SqlParam, SqlResultConversion};
use crate::sql::{self, SeedRead, SqlDialect};

/// 2**32, the base of a sum's two parts.
const HALF: &str = "4294967296";

/// The statement answering `request`, which reads `path`, with the key set
/// it binds; its groups numbered from `offset`, the seeds of the chunks
/// before its own.
pub(crate) fn statement(
    d: &dyn SqlDialect,
    request: &DataRequest,
    path: &PathRead,
    offset: usize,
    conversions: &[SqlResultConversion],
) -> Result<(String, SqlParam), CoreError> {
    // The seeds' key is typed by the first column it is compared with: the
    // first hop's, or the aggregated table's where there is none.
    let (key_relation, key_column) = match path.hops.first() {
        Some(hop) => (&hop.table, &hop.key),
        None => (&path.table, &path.key),
    };
    let key = [key_column.clone()];
    let columns: &[String] = match request {
        DataRequest::PathRows { columns, .. } => columns,
        _ => &[],
    };
    let read = SeedRead {
        dialect: d,
        request,
        table: sql::from(d, request, "table", &path.table)?,
        relation: &path.table,
        key_relation,
        seeds_name: d.seeds_for(request, &path.table),
        key: &key,
        columns,
        seeds: &path.seeds,
        window: Some(&path.window),
        offset,
        result_conversions: conversions,
    };
    let prelude = d.seeds_prelude(&read)?;
    let mut ctes = Ctes::new(prelude);
    let n = |name: &str| d.identifier(name);
    let (e, v, g, one, b, hi, lo) = (n("e"), n("v"), n("g"), n("one"), n("b"), n("hi"), n("lo"));
    let bounded = path.window.lower.is_some();
    let seeds = read.seeds();
    let seed_key = d.path_seed_key(&read, "s");

    // The distinct entities, and the climb from them.
    let entities = ctes.push(
        "__sdm_e",
        format!("SELECT DISTINCT {seed_key} AS {e} FROM {seeds} s WHERE {seed_key} IS NOT NULL"),
    );
    let mut held = ctes.push(
        "__sdm_c0",
        format!("SELECT {e}, {e} AS {v} FROM {entities}"),
    );
    let climb = path.climb as usize;
    for (at, hop) in path.hops[..climb].iter().enumerate() {
        held = ctes.push(
            &format!("__sdm_c{}", at + 1),
            hop_select(d, request, &e, &v, &held, hop)?,
        );
    }
    // Where the climb ends: one group per key it ends at, where every
    // entity's ends at one, else one per entity.
    let once = ctes.push(
        "__sdm_one",
        format!(
            "SELECT CASE WHEN COUNT(*) = COUNT(DISTINCT {e}) THEN 1 ELSE 0 END AS {one} FROM {held}"
        ),
    );
    let numbered = ctes.push(
        "__sdm_g",
        format!(
            "SELECT c.{e}, c.{v}, CASE WHEN o.{one} = 1 THEN DENSE_RANK() OVER (ORDER BY c.{v}) \
             ELSE DENSE_RANK() OVER (ORDER BY c.{e}) END + {offset} AS {g}\nFROM {held} c CROSS JOIN {once} o"
        ),
    );
    let mut walked = ctes.push(
        "__sdm_w0",
        format!("SELECT DISTINCT {g}, {v} FROM {numbered}"),
    );
    for (at, hop) in path.hops[climb..].iter().enumerate() {
        walked = ctes.push(
            &format!("__sdm_w{}", at + 1),
            hop_select(d, request, &g, &v, &walked, hop)?,
        );
    }
    // Each example's group and window, and each group's widest window.
    let batch = d.path_seed_batch(&read, "s");
    let end = d.path_seed_bound(
        &read,
        &path
            .window
            .upper
            .as_ref()
            .map(|u| u.seed_column.clone())
            .unwrap_or_default(),
    );
    let start = path
        .window
        .lower
        .as_ref()
        .map(|l| d.path_seed_bound(&read, &l.seed_column));
    let examples = ctes.push(
        "__sdm_s",
        format!(
            "SELECT {batch} AS {b}, x.{g}, {end} AS {hi}{}\nFROM {seeds} s\nLEFT JOIN (SELECT DISTINCT {e}, {g} FROM {numbered}) x ON x.{e} = {seed_key}",
            start
                .as_ref()
                .map(|start| format!(", {start} AS {lo}"))
                .unwrap_or_default()
        ),
    );
    let widest = ctes.push(
        "__sdm_b",
        format!(
            "SELECT {g}, MAX({hi}) AS {hi}{} FROM {examples} WHERE {g} IS NOT NULL GROUP BY {g}",
            if bounded {
                format!(", MIN({lo}) AS {lo}")
            } else {
                String::new()
            }
        ),
    );
    let keyed = ctes.push(
        "__sdm_k",
        format!(
            "SELECT w.{g}, w.{v}, x.{hi}{} FROM {walked} w JOIN {widest} x ON x.{g} = w.{g}",
            if bounded {
                format!(", x.{lo}")
            } else {
                String::new()
            }
        ),
    );
    // The aggregated rows each group's widest window holds, joined as the
    // dialect's windowed read joins its seeds.
    let time = d.path_time(&read, "t.");
    let mut within = format!("t.{} = k.{v}\n AND {time} <= k.{hi}", n(&path.key));
    if bounded {
        within.push_str(&format!("\n AND {time} > k.{lo}"));
    }
    let joined = format!("FROM {keyed} k\nJOIN {} t\n  ON {within}", read.table);
    let big = |value: &str| format!("CAST({value} AS BIGINT)");
    let text = match request {
        DataRequest::PathRows { columns, .. } => {
            let projected = columns
                .iter()
                .enumerate()
                .map(|(at, c)| sql::transferred(d, &format!("t.{}", n(c)), at + 2, conversions))
                .collect::<Vec<_>>()
                .join(", ");
            // The examples' rows hold the table's columns null, each read
            // from no row of the table so it keeps the column's own type
            // (a bare NULL would make a Postgres numeric lose its scale).
            format!(
                "SELECT {} AS {}, k.{g} AS {}, {projected}\n{joined}\nUNION ALL\nSELECT s.{b}, s.{g}, {projected}\nFROM {examples} s\nLEFT JOIN (SELECT * FROM {} LIMIT 0) t ON 1 = 1",
                big("NULL"),
                n(BATCH_COLUMN),
                n(PATH_GROUP),
                read.table,
            )
        }
        DataRequest::PathTotals { total, .. } => {
            totals(d, &mut ctes, total, &joined, &time, &examples, bounded)
        }
        _ => {
            return Err(CoreError::new(
                Sentence::Internal,
                "a request that reads no join path reached the join path statement",
            ));
        }
    };
    Ok((format!("{}{text}", ctes.text()), sql::key_set(&read)))
}

/// One hop's `SELECT`: each (`carried`, key) pair of `from` to each value
/// of the hop's `to` column its rows whose `from` column holds the key
/// give, once, a null giving none.
fn hop_select(
    d: &dyn SqlDialect,
    request: &DataRequest,
    carried: &str,
    v: &str,
    from: &str,
    hop: &sdm_contract::data::PathHop,
) -> Result<String, CoreError> {
    let table = sql::from(d, request, "hops", &hop.table)?;
    let to = d.identifier(&hop.column);
    Ok(format!(
        "SELECT DISTINCT p.{carried}, t.{to} AS {v}\nFROM {from} p\nJOIN {table} t ON t.{} = p.{v}\nWHERE t.{to} IS NOT NULL",
        d.identifier(&hop.key)
    ))
}

/// The `path_totals` answer's `SELECT`: each example's batch and group,
/// and its total over its own window, null where its window has a null
/// bound (no row is within it).
fn totals(
    d: &dyn SqlDialect,
    ctes: &mut Ctes,
    total: &PathTotal,
    joined: &str,
    time: &str,
    examples: &str,
    bounded: bool,
) -> String {
    let n = |name: &str| d.identifier(name);
    let (g, b, hi, lo, ts, x, kind) =
        (n("g"), n("b"), n("hi"), n("lo"), n("ts"), n("x"), n("kind"));
    let big = |value: &str| format!("CAST({value} AS BIGINT)");
    let value = match &total.column {
        Some(column) => format!("t.{}", n(column)),
        None => "1".to_owned(),
    };
    let rows = ctes.push(
        "__sdm_t",
        format!("SELECT k.{g}, {time} AS {ts}, {value} AS {x}\n{joined}"),
    );
    let header = format!(
        "SELECT s.{b} AS {}, s.{g} AS {}",
        n(BATCH_COLUMN),
        n(PATH_GROUP)
    );
    let empty = if bounded {
        format!("s.{hi} IS NULL OR s.{lo} IS NULL")
    } else {
        format!("s.{hi} IS NULL")
    };
    let extreme = match total.aggregation {
        PathAggregation::Min => Some("MIN"),
        PathAggregation::Max => Some("MAX"),
        PathAggregation::Count | PathAggregation::Sum => None,
    };
    if let (Some(extreme), true) = (extreme, bounded) {
        // A least or greatest value over windows with a start: the rows of
        // each example's window, grouped.
        return format!(
            "{header}, {} AS {}, {} AS {}, {} AS {}, {} AS {}\nFROM {examples} s\nLEFT JOIN {rows} t\n  ON t.{g} = s.{g} AND t.{ts} <= s.{hi} AND t.{ts} > s.{lo}\nGROUP BY s.{b}, s.{g}",
            big(&format!("COUNT(t.{x})")),
            n(PATH_COUNT),
            big("NULL"),
            n(PATH_HIGH),
            big("NULL"),
            n(PATH_LOW),
            big(&format!("{extreme}(t.{x})")),
            n(PATH_VALUE),
        );
    }
    // One stream per group: its rows (kind 0) and its examples' ends (1)
    // and starts (2), each bound after the rows at its time, so a running
    // total at a bound holds the rows not after it.
    let mut stream = format!(
        "SELECT {g}, {ts}, 0 AS {kind}, {} AS {b}, {x} FROM {rows}\nUNION ALL\nSELECT {g}, {hi}, 1, {b}, NULL FROM {examples} WHERE {g} IS NOT NULL AND {hi} IS NOT NULL",
        big("NULL")
    );
    if bounded {
        stream.push_str(&format!(
            "\nUNION ALL\nSELECT {g}, {lo}, 2, {b}, NULL FROM {examples} WHERE {g} IS NOT NULL AND {lo} IS NOT NULL"
        ));
    }
    let events = ctes.push("__sdm_ev", stream);
    let over = format!(
        "OVER (PARTITION BY {g} ORDER BY {ts}, {kind} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
    );
    // A sum in two exact parts, `x = high * 2**32 + low` with `low` in
    // [0, 2**32), each summed within 64 bits.
    let low = format!("((({x}) % {HALF}) + {HALF}) % {HALF}");
    let high = d.exact_quotient(&format!("{x} - {low}"), HALF);
    let running = ctes.push(
        "__sdm_r",
        format!(
            "SELECT {kind}, {b}, {} AS {n_}, {} AS {h_}, {} AS {l_}, {} AS {m_}\nFROM {events}",
            big(&format!("COUNT({x}) {over}")),
            big(&format!("SUM({high}) {over}")),
            big(&format!("SUM({low}) {over}")),
            big(&format!("{}({x}) {over}", extreme.unwrap_or("MIN"))),
            n_ = n("n"),
            h_ = n("h"),
            l_ = n("l"),
            m_ = n("m"),
        ),
    );
    let part = |name: &str| {
        let at_end = format!("COALESCE(e.{}, 0)", n(name));
        if bounded {
            format!("{at_end} - COALESCE(st.{}, 0)", n(name))
        } else {
            at_end
        }
    };
    let or_null = |value: String| format!("CASE WHEN {empty} THEN NULL ELSE {value} END");
    let sums = matches!(total.aggregation, PathAggregation::Sum);
    format!(
        "{header}, {} AS {}, {} AS {}, {} AS {}, {} AS {}\nFROM {examples} s\nLEFT JOIN {running} e ON e.{kind} = 1 AND e.{b} = s.{b}{}",
        or_null(part("n")),
        n(PATH_COUNT),
        if sums {
            or_null(part("h"))
        } else {
            big("NULL")
        },
        n(PATH_HIGH),
        if sums {
            or_null(part("l"))
        } else {
            big("NULL")
        },
        n(PATH_LOW),
        if extreme.is_some() {
            or_null(format!("e.{}", n("m")))
        } else {
            big("NULL")
        },
        n(PATH_VALUE),
        if bounded {
            format!("\nLEFT JOIN {running} st ON st.{kind} = 2 AND st.{b} = s.{b}")
        } else {
            String::new()
        },
    )
}

/// The common table expressions of a statement, after the dialect's own
/// prelude (its key set's, or nothing).
struct Ctes {
    prelude: String,
    parts: Vec<(String, String)>,
}

impl Ctes {
    fn new(prelude: String) -> Ctes {
        Ctes {
            prelude,
            parts: Vec::new(),
        }
    }

    /// Adds `name` as `body`, and gives its name as a statement reads it.
    fn push(&mut self, name: &str, body: String) -> String {
        self.parts.push((name.to_owned(), body));
        name.to_owned()
    }

    /// The `WITH` clause, with its trailing line break.
    fn text(&self) -> String {
        let parts = self
            .parts
            .iter()
            .map(|(name, body)| format!("{name} AS (\n{body}\n)"))
            .collect::<Vec<_>>()
            .join(",\n");
        let prelude = self.prelude.trim_end();
        if prelude.is_empty() {
            format!("WITH {parts}\n")
        } else {
            format!("{prelude},\n{parts}\n")
        }
    }
}
