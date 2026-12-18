// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A relationship's column read whole, for the checks of links of several
//! columns; and the rows each link a route follows leaves unlinked.

use std::collections::BTreeSet;

use arrow_array::{Array, StringArray};
use sdm_contract::data::{DataRequest, Filter, FilterKind};
use sdm_contract::graph::GraphLink;
use sdm_contract::names;
use sdm_contract::ops::{ColumnRef, DescribedTable, SourceDescription};
use sdm_contract::{ColumnType, CoreError, CoreWarning, Detail, Scalar, Sentence};

use super::frames::FrameGraph;
use super::{count, named, one_batch, row_count};
use crate::run::{Asker, Budget, internal};

fn limit(which: &str, most: u64) -> CoreError {
    CoreError::new(
        Sentence::NotYetMaterialize,
        "relationship validation exceeds its read limit",
    )
    .with_field("operation", Detail::text("materialize"))
    .with_field("rule", Detail::text("relationship_validation_limit"))
    .with_field("limit", Detail::text(which))
    .with_field("most", Detail::Scalar(Scalar::UInt64(most)))
}

pub(super) async fn keys(
    asker: &Asker,
    schema: &SourceDescription,
    frames: Option<&FrameGraph>,
    columns: &[ColumnRef],
    held_bytes: u64,
) -> Result<StringArray, CoreError> {
    let column = columns
        .first()
        .ok_or_else(|| internal("relationship key is empty"))?;
    if columns.iter().any(|part| part.table != column.table) {
        return Err(internal("relationship key spans tables"));
    }
    let table = schema
        .tables
        .iter()
        .find(|t| t.name == column.table)
        .ok_or_else(|| internal("a constrained relationship names an absent table"))?;
    let values = if let Some(frames) = frames {
        let values = columns
            .iter()
            .map(|column| frames.column(&column.table, &column.column))
            .collect::<Result<Vec<_>, _>>()?;
        let max_bytes = asker.memory().map_or(u64::MAX, |memory| memory.available);
        let bytes = values
            .iter()
            .map(|value| value.get_array_memory_size() as u64)
            .sum::<u64>()
            .saturating_mul(4)
            .saturating_add((values[0].len() as u64).saturating_mul(64))
            .saturating_add(held_bytes);
        if bytes > max_bytes {
            return Err(limit("max_bytes", max_bytes));
        }
        values
    } else {
        let fallback = asker.capabilities()?.fallback;
        let max_rows = fallback.map_or(u64::MAX, |limits| limits.max_rows);
        let max_bytes = fallback
            .map_or(u64::MAX, |limits| limits.max_bytes)
            .min(asker.memory().map_or(u64::MAX, |memory| memory.available));
        let budget = Budget {
            rows: max_rows,
            bytes: max_bytes.saturating_sub(held_bytes),
            copies: 4,
            per_row: 64,
            past_rows: limit("max_rows", max_rows),
            past_bytes: limit("max_bytes", max_bytes),
        };
        let reply = asker
            .fetch_within(
                DataRequest::Scan {
                    table: table.source.clone(),
                    columns: columns.iter().map(|column| column.column.clone()).collect(),
                    filters: Vec::new(),
                    limit: max_rows.checked_add(1),
                },
                budget,
            )?
            .await;
        let rows = one_batch(&crate::describe::data(reply, "scan")?)?;
        columns
            .iter()
            .map(|column| named(&rows, &column.column).cloned())
            .collect::<Result<Vec<_>, _>>()?
    };
    let names: Vec<_> = columns.iter().map(|column| column.column.clone()).collect();
    let exact: Vec<_> = names
        .iter()
        .map(|name| {
            table
                .columns
                .iter()
                .find(|c| &c.name == name)
                .is_some_and(|c| c.exact_number.is_some())
        })
        .collect();
    sdm_engine::fold::encode_arrays(&values, &names, &exact)
}

/// Warns, for each of `links` a route follows, of the rows of its child
/// whose link is empty (null or NaN) or names no row of its parent: they
/// link to nothing and count for no entity. A source that checks a link's
/// rows itself counts them; any other's columns are read whole ([`keys`]),
/// as are a link's to a table the run holds ([`Asker::hold`]).
/// A link whose columns would pass a read limit is said uncounted, and the
/// run goes on. Each link is counted once a run. A link of several columns
/// is [`super::composite::warn_unlinked`]'s.
pub(super) async fn warn_unlinked(
    asker: &Asker,
    schema: &SourceDescription,
    frames: Option<&FrameGraph>,
    links: &[&GraphLink],
) -> Result<(), CoreError> {
    let mut report = Report {
        asker,
        schema,
        frames,
        counts: frames.is_none() && asker.capabilities()?.filters.contains(&FilterKind::HasRows),
        held_bytes: 0,
    };
    for link in followed(schema, links) {
        if asker.first_count(&link.source, &link.target) {
            report.say(&link).await?;
        }
    }
    Ok(())
}

/// A link a route follows, as the report reads and names it.
struct Followed<'a> {
    link: &'a GraphLink,
    child: &'a DescribedTable,
    parent: &'a DescribedTable,
    /// The child's column and the parent's, as the run reads them.
    fkey: &'a str,
    to: &'a str,
    /// The same as a person names them: a key of one date the run folds
    /// into a hidden column (`date-keys.md`) by the column it holds.
    source: String,
    target: String,
    /// Whether an end is such a hidden column, which no source filters on.
    folded: bool,
}

/// The links of `links` the report counts, each once by the names it
/// gives them: one folded from a date key before its twin by the written
/// columns, so the run's own join is counted.
fn followed<'a>(schema: &'a SourceDescription, links: &[&'a GraphLink]) -> Vec<Followed<'a>> {
    let table = |name: &str| schema.tables.iter().find(|t| t.name == name);
    let written = |table: &DescribedTable, column: &str| {
        crate::folding::folded_from(column, table.columns.iter().map(|c| c.name.as_str()))
            .unwrap_or_else(|| column.to_owned())
    };
    let mut followed: Vec<Followed<'a>> = Vec::new();
    for link in links {
        let Some((fkey, to)) = link.single() else {
            continue;
        };
        // A table of values the run adds holds no rows of a source.
        let (Some(child), Some(parent)) = (table(&link.child), table(&link.parent)) else {
            continue;
        };
        if names::decode(fkey).is_some() || names::decode(to).is_some() {
            continue;
        }
        let (source, target) = (written(child, fkey), written(parent, to));
        followed.push(Followed {
            link,
            child,
            parent,
            fkey,
            to,
            folded: source != fkey || target != to,
            source: format!("{}.{source}", link.child),
            target: format!("{}.{target}", link.parent),
        });
    }
    followed.sort_by_key(|link| !link.folded);
    let mut named = BTreeSet::new();
    followed.retain(|link| named.insert((link.source.clone(), link.target.clone())));
    followed
}

/// What the report reads by, and what it holds of the columns read whole.
struct Report<'a> {
    asker: &'a Asker,
    schema: &'a SourceDescription,
    frames: Option<&'a FrameGraph>,
    /// Whether the source counts a link's rows itself.
    counts: bool,
    held_bytes: u64,
}

impl Report<'_> {
    /// Says `link`'s empty and unmatched rows, none where there are none,
    /// or that they were not counted within a read limit.
    async fn say(&mut self, link: &Followed<'_>) -> Result<(), CoreError> {
        // A source counts NaN as a value: a float link is read whole, where
        // NaN is empty as a null is ([`sdm_engine::fold`]).
        let float = link
            .child
            .columns
            .iter()
            .find(|c| c.name == link.fkey)
            .is_some_and(|c| matches!(c.received, ColumnType::Float32 | ColumnType::Float64));
        // A member filter's table, which the run holds, is read in memory,
        // where no filter reads another table's rows
        // ([`crate::value_filter`]): a link to it is read whole.
        let held = self.asker.holds(&link.parent.source);
        let (missing, unmatched) = if self.counts && !float && !link.folded && !held {
            counted(self.asker, link.child, link.parent, link.fkey, link.to).await?
        } else {
            match self.whole(link).await {
                Ok(counts) => counts,
                Err(error) => {
                    let warning = uncounted(&error, &link.source, &link.target).ok_or(error)?;
                    self.asker.warn(warning);
                    return Ok(());
                }
            }
        };
        if let Some(warning) = unlinked(&link.source, &link.target, missing, unmatched) {
            self.asker.warn(warning);
        }
        Ok(())
    }

    /// `link`'s empty and unmatched rows, both its columns read whole.
    async fn whole(&mut self, link: &Followed<'_>) -> Result<(usize, usize), CoreError> {
        let column = |table: &str, column: &str| ColumnRef {
            table: table.to_owned(),
            column: column.to_owned(),
        };
        let target = [column(&link.link.parent, link.to)];
        let targets: BTreeSet<String> = keys(
            self.asker,
            self.schema,
            self.frames,
            &target,
            self.held_bytes,
        )
        .await?
        .iter()
        .flatten()
        .map(str::to_owned)
        .collect();
        self.held_bytes = self
            .held_bytes
            .saturating_add(targets.iter().map(|key| key.len() as u64 + 64).sum::<u64>());
        let source = [column(&link.link.child, link.fkey)];
        let values = keys(
            self.asker,
            self.schema,
            self.frames,
            &source,
            self.held_bytes,
        )
        .await?;
        let unmatched = values
            .iter()
            .flatten()
            .filter(|value| !targets.contains(*value))
            .count();
        Ok((values.null_count(), unmatched))
    }
}

/// The warning that `missing` rows of `source` hold no value and
/// `unmatched` name no row of `target`, said in the number each count
/// takes and leaving out a count of none; none where both are none.
pub(super) fn unlinked(
    source: &str,
    target: &str,
    missing: usize,
    unmatched: usize,
) -> Option<CoreWarning> {
    use Sentence as S;
    let sentence = match (missing, unmatched) {
        (0, 0) => return None,
        (1, 0) => S::UnlinkedRowsMissingOne,
        (_, 0) => S::UnlinkedRowsMissingSeveral,
        (0, 1) => S::UnlinkedRowsUnmatchedOne,
        (0, _) => S::UnlinkedRowsUnmatchedSeveral,
        (1, 1) => S::UnlinkedRowsMissingOneUnmatchedOne,
        (1, _) => S::UnlinkedRowsMissingOneUnmatchedSeveral,
        (_, 1) => S::UnlinkedRowsMissingSeveralUnmatchedOne,
        _ => S::UnlinkedRowsMissingSeveralUnmatchedSeveral,
    };
    Some(
        CoreWarning::new(
            sentence,
            "empty or unmatched link values count for no entity",
        )
        .with_field("source", Detail::text(source))
        .with_field("target", Detail::text(target))
        .with_field("missing", count(missing))
        .with_field("unmatched", count(unmatched)),
    )
}

/// The warning that the rows of `source` linking to no row of `target`
/// were not counted, where `error` is a column read whole past its limit
/// ([`limit`]); none for any other error.
pub(super) fn uncounted(error: &CoreError, source: &str, target: &str) -> Option<CoreWarning> {
    if error.fields.get("rule") != Some(&Detail::text("relationship_validation_limit")) {
        return None;
    }
    Some(
        CoreWarning::new(
            Sentence::UnlinkedRowsUncounted,
            "a link's unlinked rows were not counted within a read limit",
        )
        .with_field("source", Detail::text(source))
        .with_field("target", Detail::text(target))
        .with_field("limit", error.fields.get("limit")?.clone())
        .with_field("most", error.fields.get("most")?.clone()),
    )
}

/// How many of `child`'s rows leave their link `fkey` empty, and how many
/// name no row of `parent` by its column `to`, as the source counts them.
async fn counted(
    asker: &Asker,
    child: &DescribedTable,
    parent: &DescribedTable,
    fkey: &str,
    to: &str,
) -> Result<(usize, usize), CoreError> {
    let rows = |filters: Vec<Filter>| DataRequest::CountRows {
        table: child.source.clone(),
        filters,
    };
    let answers = crate::describe::ask_all_vec(
        asker,
        vec![
            rows(vec![Filter::IsNull {
                column: fkey.to_owned(),
            }]),
            rows(vec![Filter::NotNull {
                column: fkey.to_owned(),
            }]),
            rows(vec![Filter::HasRows {
                column: fkey.to_owned(),
                table: parent.source.clone(),
                key: to.to_owned(),
                filters: Vec::new(),
                at_least: 1,
            }]),
        ],
    )
    .await?;
    let [missing, present, matched] = answers.as_slice() else {
        return Err(internal("a link's row counts do not match the requests"));
    };
    let as_count = |answer| -> Result<usize, CoreError> {
        usize::try_from(row_count(answer)?).map_err(|_| internal("a row count exceeds memory"))
    };
    Ok((
        as_count(missing)?,
        as_count(present)?.saturating_sub(as_count(matched)?),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each count of none, one row or several picks the sentence of its
    /// number, under the code `UNLINKED_ROWS`; none is said where both
    /// counts are none.
    #[test]
    fn each_count_picks_the_sentence_of_its_number() {
        use Sentence as S;
        assert!(unlinked("a.b", "c.d", 0, 0).is_none());
        for (missing, unmatched, said) in [
            (1, 0, S::UnlinkedRowsMissingOne),
            (3, 0, S::UnlinkedRowsMissingSeveral),
            (0, 1, S::UnlinkedRowsUnmatchedOne),
            (0, 3, S::UnlinkedRowsUnmatchedSeveral),
            (1, 1, S::UnlinkedRowsMissingOneUnmatchedOne),
            (1, 3, S::UnlinkedRowsMissingOneUnmatchedSeveral),
            (3, 1, S::UnlinkedRowsMissingSeveralUnmatchedOne),
            (3, 3, S::UnlinkedRowsMissingSeveralUnmatchedSeveral),
        ] {
            let warning = unlinked("a.b", "c.d", missing, unmatched).unwrap();
            assert_eq!(
                (warning.sentence, warning.code.as_str()),
                (said, "UNLINKED_ROWS"),
                "{missing} {unmatched}"
            );
        }
    }
}
