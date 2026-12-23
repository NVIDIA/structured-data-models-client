// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Check exact literals against the visible column, never a sample or target window.

use super::*;
use sdm_contract::data::FilterKind;

#[derive(Clone, Default)]
pub(crate) struct Checks(BTreeMap<(String, String), BTreeMap<String, PqlLiteral>>);

impl Checks {
    pub(super) fn collect(query: &CheckedQuery) -> Self {
        let mut checks = Self::default();
        checks.visit(&query.entity, false);
        checks.visit(&query.target, false);
        if let Some(condition) = &query.assuming {
            checks.visit(condition, true);
        }
        checks
    }

    fn visit(&mut self, node: &PqlNode, filtering: bool) {
        match &node.kind {
            NodeKind::Filter { target, condition } => {
                self.visit(target, filtering);
                self.visit(condition, true);
            }
            NodeKind::Aggregation { target, .. } | NodeKind::Join { target, .. } => {
                self.visit(target, filtering);
            }
            NodeKind::Logical { left, right, .. } => {
                self.visit(left, filtering);
                if let Some(right) = right {
                    self.visit(right, filtering);
                }
            }
            NodeKind::Condition {
                target,
                op,
                value,
                from_like,
            } => {
                self.visit(target, filtering);
                let operand = match &target.kind {
                    NodeKind::Join { target, .. } => target.as_ref(),
                    _ => target.as_ref(),
                };
                if filtering
                    && !from_like
                    && matches!(op, ConditionOp::Eq | ConditionOp::In | ConditionOp::IsIn)
                    && let Some(column) = column_of(operand)
                    && let NodeKind::Constant { literal } = &value.kind
                {
                    for item in literals(literal) {
                        let value = match item {
                            PqlLiteral::String { value } | PqlLiteral::Int { value } => {
                                value.clone()
                            }
                            PqlLiteral::Float { text } => text.clone(),
                            PqlLiteral::Bool { value } => value.to_string(),
                            _ => continue,
                        };
                        self.0
                            .entry((column.table.clone(), column.column.clone()))
                            .or_default()
                            .insert(value, item.clone());
                    }
                }
            }
            NodeKind::Constant { .. } | NodeKind::Column { .. } | NodeKind::Key { .. } => {}
        }
    }

    pub(super) async fn validate(
        self,
        asker: &Asker,
        frames: Option<&frames::FrameGraph>,
        graph: &Graph,
        plan: &Plan,
    ) -> Result<(), CoreError> {
        for ((name, column), values) in self.0 {
            // Group columns are checked before the temporary table exists.
            // Read each part from its source, even for a folded key or repeated names.
            let (name, column) = if let Some(group) = plan.tables.iter().find(|t| t.name == name) {
                let original = group
                    .key
                    .iter()
                    .zip(&group.columns)
                    .find_map(|(key, part)| (key == &column).then_some(part))
                    .ok_or_else(|| internal("a group filter names no grouping column"))?;
                (original.table.clone(), original.column.clone())
            } else {
                (name, column)
            };
            let Some(table) = graph.table(&name) else {
                continue;
            };
            let text = text_column(frames, table, &column)?;
            if !text
                && !table
                    .column(&column)
                    .is_some_and(|c| c.stype == Stype::Categorical)
            {
                continue;
            }
            let mut wanted = BTreeMap::new();
            for (name, literal) in values {
                if let Some(value) = constant(&literal)? {
                    wanted.insert(name, value);
                }
            }
            if let Some(error) = check(asker, frames, table, &column, wanted, text, "query").await?
            {
                return Err(error);
            }
        }
        Ok(())
    }
}

fn text_column(
    frames: Option<&frames::FrameGraph>,
    table: &Table,
    column: &str,
) -> Result<bool, CoreError> {
    let Some(field) = table.column(column) else {
        return Ok(false);
    };
    let dtype = match frames {
        Some(graph) => graph.column_type(&table.name, column)?,
        None => field.received.to_arrow(),
    };
    Ok(matches!(
        dtype,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Dictionary(..)
    ))
}

pub(super) async fn missing_id(
    asker: &Asker,
    frames: Option<&frames::FrameGraph>,
    table: &Table,
    key: &str,
    error: CoreError,
) -> Result<CoreError, CoreError> {
    if error.sentence == Sentence::NotInTable
        && !names::is_value_table(&table.name)
        && !names::is_reserved(key)
        && text_column(frames, table, key)?
        && let Some(Detail::List(keys)) = error.fields.get("keys")
        && let Some(Scalar::Utf8(value)) = keys.first()
        && let Some(mut unknown) = check(
            asker,
            frames,
            table,
            key,
            BTreeMap::from([(value.clone(), labels::Constant::Text(value.clone()))]),
            true,
            "indices",
        )
        .await?
        && unknown.sentence == Sentence::UnknownFilterValueWithMatches
    {
        unknown.fields.extend(error.fields);
        return Ok(unknown);
    }
    Ok(error)
}

struct Search {
    wanted: BTreeMap<String, labels::Constant>,
    text: bool,
    suggestions: BTreeMap<String, BTreeSet<String>>,
}

impl Search {
    fn probe(
        &self,
        table: &Table,
        column: &str,
        taken: &BTreeSet<FilterKind>,
        width: usize,
    ) -> Option<Filter> {
        let test = if taken.contains(&FilterKind::Compare)
            && (width == 1 || !taken.contains(&FilterKind::In))
        {
            Test::Compare(labels::RelOp::Eq, self.wanted.values().next().cloned())
        } else {
            Test::In(self.wanted.values().take(width).cloned().collect())
        };
        pushdown::kept(pushdown::tested(table, column, &test, false)?, taken)
    }

    fn observe(&mut self, array: &ArrayRef) -> Result<(), CoreError> {
        if !self.text {
            let rows = (0..array.len()).collect::<Vec<_>>();
            let column = condition_column(array, &rows)?;
            let mut missing = BTreeMap::new();
            for (name, value) in std::mem::take(&mut self.wanted) {
                if !labels::contains_value(&column, &value)? {
                    missing.insert(name, value);
                }
            }
            self.wanted = missing;
            return Ok(());
        }
        let strings = arrow_cast::cast(array, &DataType::Utf8)
            .map_err(|_| internal("text filter column could not be read"))?;
        for value in strings.as_string::<i32>().iter().flatten() {
            if self.wanted.remove(value).is_some() && self.wanted.is_empty() {
                break;
            }
            if !self.suggestions.is_empty()
                && let Some(matches) = self.suggestions.get_mut(&value.trim().to_lowercase())
                && !matches.contains(value)
            {
                matches.insert(value.to_owned());
                if matches.len() > 5 {
                    matches.pop_last();
                }
            }
        }
        Ok(())
    }
}

async fn check(
    asker: &Asker,
    frames: Option<&frames::FrameGraph>,
    table: &Table,
    column: &str,
    wanted: BTreeMap<String, labels::Constant>,
    text: bool,
    field: &str,
) -> Result<Option<CoreError>, CoreError> {
    let mut search = Search {
        wanted,
        text,
        suggestions: BTreeMap::new(),
    };
    // A filtered first read could choose a later duplicate as the row to keep.
    if frames.is_none() && field == "query" && !asker.keeps_first(&table.source) {
        let taken = &asker.capabilities()?.filters;
        // Duplicates can fill a page. Shrink the next probe to the number
        // of distinct matches, and stop if the source returns no new value.
        let mut width = search.wanted.len();
        while let Some(filter) = search.probe(table, column, taken, width) {
            let before = search.wanted.len();
            scan(asker, table, column, Some(filter), &mut search).await?;
            if search.wanted.is_empty() {
                return Ok(None);
            }
            let found = before - search.wanted.len();
            if found == 0 {
                break;
            }
            width = found.min(search.wanted.len());
        }
    }
    if text {
        for value in search.wanted.keys() {
            search
                .suggestions
                .entry(value.trim().to_lowercase())
                .or_default();
        }
    }
    if let Some(graph) = frames {
        search.observe(&graph.column(&table.name, column)?)?;
    } else {
        scan(asker, table, column, None, &mut search).await?;
    }
    let Some(value) = search.wanted.keys().next() else {
        return Ok(None);
    };
    let matches = search
        .suggestions
        .remove(&value.trim().to_lowercase())
        .unwrap_or_default();
    Ok(Some(unknown(table, column, value, field, matches)))
}

fn unknown(
    table: &Table,
    column: &str,
    value: &str,
    field: &str,
    matches: BTreeSet<String>,
) -> CoreError {
    let sentence = if matches.is_empty() {
        Sentence::UnknownFilterValue
    } else {
        Sentence::UnknownFilterValueWithMatches
    };
    invalid(sentence, "unknown filter value", field)
        .with_field("table", Detail::text(&table.name))
        .with_field("column", Detail::text(column))
        .with_field("value", Detail::text(value))
        .with_field(
            "suggestions",
            Detail::List(matches.into_iter().map(Scalar::Utf8).collect()),
        )
}

async fn scan(
    asker: &Asker,
    table: &Table,
    column: &str,
    filter: Option<Filter>,
    search: &mut Search,
) -> Result<(), CoreError> {
    let limits = asker.fallback_limits()?;
    // A narrow probe can confirm values, never prove absence. A source may
    // return extra rows or the same matching value multiple times.
    let limit = match &filter {
        Some(Filter::In { values, .. }) => Some(limits.max_rows.min(values.len() as u64)),
        Some(_) => Some(1),
        None => limits.max_rows.checked_add(1),
    };
    let request = DataRequest::Scan {
        table: table.source.clone(),
        columns: vec![column.to_owned()],
        filters: filter.into_iter().collect(),
        limit,
    };
    let mut budget = Budget {
        rows: limits.max_rows,
        bytes: limits.max_bytes,
        copies: 2,
        per_row: if search.text { 0 } else { 40 },
        past_rows: crate::fallback::over(&request, "max_rows", limits.max_rows),
        past_bytes: crate::fallback::over(&request, "max_bytes", limits.max_bytes),
    };
    let mut read = asker.fetch_within(request, budget.clone())?;
    while let Some(reply) = read.next_page(budget.clone()).await {
        for page in crate::describe::data(reply, "scan")?.batches {
            budget.rows = budget.rows.saturating_sub(page.num_rows() as u64);
            let (page, _) = conform_batch(table, page)?;
            search.observe(named(&page, column)?)?;
            if search.wanted.is_empty() {
                return Ok(());
            }
        }
    }
    Ok(())
}
