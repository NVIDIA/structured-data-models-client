// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Completeness of the selected multi-hop target, independent of sampled entities.

use super::*;
use sdm_contract::data::{Bound, Filter, FilterKind};
use sdm_engine::keys::Key;

#[derive(Default)]
pub(super) struct Checked {
    windows: BTreeSet<(PathKey, i64, i64)>,
    bytes: u64,
}

fn limited(which: &str, most: u64) -> CoreError {
    CoreError::new(
        Sentence::NotYetMaterialize,
        "complete target-path validation exceeds its read limit",
    )
    .with_field("operation", Detail::text("materialize"))
    .with_field("rule", Detail::text("target_path_validation_limit"))
    .with_field("limit", Detail::text(which))
    .with_field("most", Detail::Scalar(Scalar::UInt64(most)))
}

fn allowance(asker: &Asker) -> Result<(u64, u64), CoreError> {
    let fallback = asker
        .data()
        .and_then(|data| data.capabilities().fallback)
        .map(|_| asker.fallback_limits())
        .transpose()?;
    Ok((
        fallback.map_or(u64::MAX, |f| f.max_rows),
        fallback
            .map_or(u64::MAX, |f| f.max_bytes)
            .min(asker.memory().map_or(u64::MAX, |m| m.available)),
    ))
}

fn key_bytes(key: &Key) -> u64 {
    256 + match key {
        Key::Text(value) => value.capacity() as u64,
        _ => 0,
    }
}

fn insert(
    set: &mut BTreeSet<Key>,
    bytes: &mut u64,
    key: Key,
    most: u64,
) -> Result<bool, CoreError> {
    if set.contains(&key) {
        return Ok(false);
    }
    let next = bytes.saturating_add(key_bytes(&key));
    if next > most {
        return Err(limited("max_bytes", most));
    }
    *bytes = next;
    set.insert(key);
    Ok(true)
}

/// Small source pages are released after their keys have been reduced. No
/// vector of every source row or every matching relationship pair is retained.
async fn visit(
    asker: &Asker,
    times: &Times,
    table: &Table,
    columns: Vec<String>,
    filters: Vec<Filter>,
    mut held: u64,
    mut consume: impl FnMut(&RecordBatch) -> Result<u64, CoreError> + Send,
) -> Result<(), CoreError> {
    let (max_rows, max_bytes) = allowance(asker)?;
    if let Some(frames) = &times.frames {
        let arrays = columns
            .iter()
            .map(|c| frames.column(&table.name, c))
            .collect::<Result<Vec<_>, _>>()?;
        let fields = columns
            .iter()
            .zip(&arrays)
            .map(|(c, a)| arrow_schema::Field::new(c, a.data_type().clone(), true))
            .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
            .map_err(|_| internal("target integrity columns do not align"))?;
        // Frame columns already belong to the caller; only bounded slices
        // and reduced key sets are newly retained by validation.
        for start in (0..batch.num_rows()).step_by(256) {
            let page = batch.slice(start, 256.min(batch.num_rows() - start));
            let working = (page.num_rows() as u64).saturating_mul(256);
            if held.saturating_add(working) > max_bytes {
                return Err(limited("max_bytes", max_bytes));
            }
            held = consume(&times.read(asker, table, page)?)?;
        }
        return Ok(());
    }
    let mut read = asker.fetch(DataRequest::Scan {
        table: table.source.clone(),
        columns,
        filters,
        limit: max_rows.checked_add(1),
    })?;
    let mut scanned = 0_u64;
    loop {
        let budget = crate::run::Budget {
            rows: max_rows.saturating_sub(scanned),
            bytes: max_bytes.saturating_sub(held),
            copies: 4,
            per_row: 256,
            past_rows: limited("max_rows", max_rows),
            past_bytes: limited("max_bytes", max_bytes),
        };
        let Some(reply) = read.next_page(budget).await else {
            break;
        };
        let data = crate::describe::data(reply, "scan")?;
        for page in data.batches {
            scanned = scanned.saturating_add(page.num_rows() as u64);
            held = consume(&times.read(asker, table, page)?)?;
            if held > max_bytes {
                return Err(limited("max_bytes", max_bytes));
            }
        }
    }
    Ok(())
}

/// Safe narrowing only. The exact window is always rechecked on decoded rows.
fn time_filter(
    asker: &Asker,
    times: &Times,
    table: &Table,
    lower: Option<i64>,
    upper: i64,
) -> Result<Vec<Filter>, CoreError> {
    let Some(column) = &table.time_column else {
        return Ok(Vec::new());
    };
    if times.frames.is_some() || !asker.capabilities()?.filters.contains(&FilterKind::Compare) {
        return Ok(Vec::new());
    }
    let native = table.column(column).is_some_and(|c| {
        matches!(
            c.received.to_arrow(),
            DataType::Timestamp(..) | DataType::Date32 | DataType::Date64
        )
    });
    if !native && !asker.derives(&table.source) {
        return Ok(Vec::new());
    }
    const DAY: i64 = 86_400_000_000_000;
    let bound = |value| Bound {
        value: Scalar::Timestamp {
            unit: Unit::Ns,
            zone: None,
            value,
        },
        inclusive: true,
    };
    Ok(vec![Filter::TimeRange {
        column: column.clone(),
        lower: lower.map(|v| bound(v.saturating_sub(DAY))),
        upper: Some(bound(upper.saturating_add(DAY))),
    }])
}

pub(super) async fn validate(
    asker: &Asker,
    times: &Times,
    description: &SourceDescription,
    graph: &Graph,
    target: &Shape,
    anchors: &[i64],
    checked: &mut Checked,
) -> Result<(), CoreError> {
    let mut windows = Vec::new();
    target.windowed(&mut windows);
    for window in windows {
        // A single logical relationship can be represented by two links
        // through a generated table of values. Keep its existing permissive
        // semantics, including explicitly allowed unlinked alternate keys.
        let real_tables = window
            .path
            .steps
            .iter()
            .filter(|step| {
                let name = if step.up {
                    &step.link.parent
                } else {
                    &step.link.child
                };
                !sdm_contract::names::is_value_table(name)
            })
            .count()
            + usize::from(!sdm_contract::names::is_value_table(&window.path.start));
        if real_tables < 3 {
            continue;
        }
        let mut groups: BTreeMap<Option<i64>, Vec<(i64, i64)>> = BTreeMap::new();
        let timed = window
            .path
            .steps
            .iter()
            .take(window.path.len() - 1)
            .any(|step| {
                let name = if step.up {
                    &step.link.parent
                } else {
                    &step.link.child
                };
                graph
                    .table(name)
                    .is_some_and(|table| table.time_column.is_some())
            });
        for &anchor in anchors {
            let lower = window
                .start
                .map(|start| start.add_to(anchor, "anchor_time"))
                .transpose()?
                .unwrap_or(i64::MIN);
            let upper = window.end.add_to(anchor, "anchor_time")?;
            if checked.windows.contains(&(window.path.key(), lower, upper)) {
                continue;
            }
            let bounds = groups.entry(timed.then_some(upper)).or_default();
            if !bounds.contains(&(lower, upper)) {
                bounds.push((lower, upper));
            }
        }
        for (cutoff, bounds) in groups {
            let scoped = asker.with_retained_memory(checked.bytes);
            complete(
                &scoped,
                times,
                description,
                graph,
                &window.path,
                cutoff,
                &bounds,
            )
            .await?;
            let (_, most) = allowance(asker)?;
            for (lower, upper) in bounds {
                // Charge each owned path, its strings, bounds and tree node.
                checked.bytes = checked.bytes.saturating_add(
                    (format!("{:?}", window.path).len() as u64)
                        .saturating_mul(4)
                        .saturating_add(1024),
                );
                if checked.bytes > most {
                    return Err(limited("max_bytes", most));
                }
                checked.windows.insert((window.path.key(), lower, upper));
            }
        }
    }
    Ok(())
}

async fn complete(
    asker: &Asker,
    times: &Times,
    description: &SourceDescription,
    graph: &Graph,
    path: &JoinPath,
    cutoff: Option<i64>,
    bounds: &[(i64, i64)],
) -> Result<(), CoreError> {
    let mut names = vec![path.start.clone()];
    let mut joins = Vec::new();
    for step in &path.steps {
        let (child, parent) = step
            .link
            .single()
            .ok_or_else(|| internal("target integrity received an unfolded key"))?;
        joins.push(if step.up {
            (child.to_owned(), parent.to_owned())
        } else {
            (parent.to_owned(), child.to_owned())
        });
        names.push(if step.up {
            step.link.parent.clone()
        } else {
            step.link.child.clone()
        });
    }
    // Generated value tables implement one logical link. Validate the real
    // endpoints so their declared permissions survive that representation.
    let real: Vec<usize> = names
        .iter()
        .enumerate()
        .filter_map(|(i, name)| (!sdm_contract::names::is_value_table(name)).then_some(i))
        .collect();
    let allowed: Vec<bool> = real
        .windows(2)
        .map(|pair| {
            let (from, to) = (pair[0], pair[1]);
            // A parent need not have an optional child entity (for example,
            // customer details). Required links before that final descent
            // still hold; an intermediate bridge must still have entries.
            // A value-table implementation also descends into a declared
            // forward alternate-key parent; that link remains required.
            let forward = description.links.iter().any(|link| {
                matches_link(
                    link,
                    &names[from],
                    &joins[from].0,
                    &names[to],
                    &joins[to - 1].1,
                )
            });
            let optional_entity = to == real[real.len() - 1] && !path.steps[to - 1].up && !forward;
            optional_entity
                || allows_unlinked(
                    description,
                    &names[from],
                    &joins[from].0,
                    &names[to],
                    &joins[to - 1].1,
                )
        })
        .collect();
    let broken = |hop: usize, missing: usize| {
        let (from, to) = (real[hop], real[hop + 1]);
        CoreError::new(
            Sentence::TargetPathIncomplete,
            "required target links do not reach an entity",
        )
        .with_field("table", Detail::text(&path.start))
        .with_field("entity", Detail::text(&path.goal))
        .with_field(
            "source",
            Detail::text(format!("{}.{}", names[from], joins[from].0)),
        )
        .with_field(
            "target",
            Detail::text(format!("{}.{}", names[to], joins[to - 1].1)),
        )
        .with_field("missing", count(missing))
    };
    let (_, max_bytes) = allowance(asker)?;
    let table = graph
        .table(&path.start)
        .ok_or_else(|| internal("target fact table absent"))?;
    let column = &joins[0].0;
    let clock = table
        .time_column
        .as_ref()
        .ok_or_else(|| internal("target completeness needs its clock"))?;
    let lower = bounds
        .iter()
        .map(|(lower, _)| *lower)
        .min()
        .expect("nonempty windows");
    let upper = bounds
        .iter()
        .map(|(_, upper)| *upper)
        .max()
        .expect("nonempty windows");
    let mut columns = vec![column.clone(), clock.clone()];
    columns.sort();
    columns.dedup();
    let mut demanded = BTreeSet::new();
    let mut bytes = 0;
    let mut missing = 0;
    visit(
        asker,
        times,
        table,
        columns,
        time_filter(asker, times, table, Some(lower), upper)?,
        bytes,
        |page| {
            let keys = crate::subgraph::key_values(table, column, named(page, column)?)?;
            let dates = times_ns(named(page, clock)?, clock)?;
            for (key, date) in keys.into_iter().zip(dates) {
                if !date.is_some_and(|date| {
                    bounds
                        .iter()
                        .any(|(lower, upper)| *lower < date && date <= *upper)
                }) {
                    continue;
                }
                match key {
                    Some(key) => {
                        insert(&mut demanded, &mut bytes, key, max_bytes)?;
                    }
                    None if !allowed[0] => missing += 1,
                    None => {}
                }
            }
            Ok(bytes)
        },
    )
    .await?;
    if missing > 0 {
        return Err(broken(0, missing));
    }

    // Walk every demanded relationship forward. This checks all bridge rows,
    // including a broken edge alongside another edge that reaches the entity.
    // Only distinct keys are retained, never all matching row pairs.
    for (hop, pair) in real.windows(2).enumerate() {
        if demanded.is_empty() {
            break;
        }
        let at = pair[1];
        // The final reverse step imposes no completeness or uniqueness
        // obligation. Do not read every optional entity merely to discard
        // its keys; the ordinary label read handles entity eligibility.
        if hop + 2 == real.len() && allowed[hop] && !path.steps[at - 1].up {
            break;
        }
        let table = graph
            .table(&names[at])
            .ok_or_else(|| internal("target path table absent"))?;
        let incoming = &joins[at - 1].1;
        let outgoing = real.get(hop + 2).map(|_| &joins[at].0);
        let time = cutoff
            .and(table.time_column.as_ref())
            .filter(|_| outgoing.is_some());
        // Alternate unique keys represented through value tables have their
        // uniqueness checked by relationships::validate before this walk.
        let unique = path.steps[at - 1].up;
        let mut columns = vec![incoming.clone()];
        columns.extend(outgoing.cloned());
        columns.extend(time.cloned());
        columns.sort();
        columns.dedup();
        let mut found = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut next = BTreeSet::new();
        let mut missing = 0;
        // Read physical relationships independently of their availability.
        // A future-dated row proves that a required link exists, although
        // its outgoing relationship must not contribute to this window.
        visit(asker, times, table, columns, Vec::new(), bytes, |page| {
            let keys = crate::subgraph::key_values(table, incoming, named(page, incoming)?)?;
            let following = outgoing
                .map(|column| crate::subgraph::key_values(table, column, named(page, column)?))
                .transpose()?;
            let dates = time
                .map(|column| times_ns(named(page, column)?, column))
                .transpose()?;
            for (row, key) in keys.into_iter().enumerate() {
                let Some(key) = key.filter(|key| demanded.contains(key)) else {
                    continue;
                };
                if unique && !insert(&mut seen, &mut bytes, key.clone(), max_bytes)? {
                    return Err(CoreError::new(
                        Sentence::RelationshipTargetRepeated,
                        "a required target-path parent is not unique",
                    )
                    .with_field(
                        "target",
                        Detail::text(format!("{}.{}", table.name, incoming)),
                    )
                    .with_field("duplicates", count(1)));
                }
                insert(&mut found, &mut bytes, key, max_bytes)?;
                if dates.as_ref().is_some_and(|dates| {
                    dates[row].is_none_or(|date| date > cutoff.expect("timed path"))
                }) {
                    continue;
                }
                if let Some(following) = &following {
                    match &following[row] {
                        Some(key) => {
                            insert(&mut next, &mut bytes, key.clone(), max_bytes)?;
                        }
                        None if !allowed[hop + 1] => missing += 1,
                        None => {}
                    }
                }
            }
            Ok(bytes)
        })
        .await?;
        if !allowed[hop] {
            let unmatched = demanded.len() - found.len();
            if unmatched > 0 {
                return Err(broken(hop, unmatched));
            }
        }
        if missing > 0 {
            return Err(broken(hop + 1, missing));
        }
        bytes = next.iter().map(key_bytes).sum();
        demanded = next;
    }
    Ok(())
}

fn matches_link(
    link: &[ColumnRef],
    from_table: &str,
    from_column: &str,
    to_table: &str,
    to_column: &str,
) -> bool {
    let end_matches = |parts: &[ColumnRef], table: &str, column: &str| {
        !parts.is_empty()
            && parts.iter().all(|part| part.table == table)
            && (parts.len() == 1 && parts[0].column == column
                || sdm_contract::names::folded_key(
                    &parts
                        .iter()
                        .map(|part| part.column.clone())
                        .collect::<Vec<_>>(),
                ) == column)
    };
    let (from, to) = sdm_schema::fold::ends(link);
    end_matches(from, from_table, from_column) && end_matches(to, to_table, to_column)
}

/// Permission belongs to the named direction of a real relationship, never
/// to its reverse traversal or to a later required relationship on the path.
fn allows_unlinked(
    description: &SourceDescription,
    from_table: &str,
    from_column: &str,
    to_table: &str,
    to_column: &str,
) -> bool {
    let matches =
        |link: &[ColumnRef]| matches_link(link, from_table, from_column, to_table, to_column);
    description.inference.as_ref().is_some_and(|state| {
        state
            .unique_links
            .iter()
            .any(|link| link.allow_unlinked && matches(&link.link))
            || state
                .composite_links
                .iter()
                .any(|link| sdm_schema::fold::is_composite(link) && matches(link))
    })
}
