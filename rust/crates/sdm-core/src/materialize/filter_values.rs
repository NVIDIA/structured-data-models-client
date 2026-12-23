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
        checks.visit(&query.entity, None);
        checks.visit(&query.target, None);
        if let Some(condition) = &query.assuming {
            checks.visit(condition, Some(true));
        }
        checks
    }

    // None outside a filter. NOT reverses the polarity of a filter, but a
    // nested WHERE always starts a new predicate.
    fn visit(&mut self, node: &PqlNode, positive: Option<bool>) {
        match &node.kind {
            NodeKind::Filter { target, condition } => {
                self.visit(target, positive);
                self.visit(condition, Some(true));
            }
            NodeKind::Aggregation { target, .. } | NodeKind::Join { target, .. } => {
                self.visit(target, positive);
            }
            NodeKind::Logical { left, right, .. } => {
                if let Some(right) = right {
                    self.visit(left, positive);
                    self.visit(right, positive);
                } else {
                    self.visit(left, positive.map(|value| !value));
                }
            }
            NodeKind::Condition {
                target,
                op,
                value,
                from_like,
            } => {
                self.visit(target, positive);
                let operand = match &target.kind {
                    NodeKind::Join { target, .. } => target.as_ref(),
                    _ => target.as_ref(),
                };
                let exact = matches!(
                    (positive, op),
                    (
                        Some(true),
                        ConditionOp::Eq | ConditionOp::In | ConditionOp::IsIn
                    ) | (Some(false), ConditionOp::Ne)
                );
                if exact
                    && !from_like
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
) -> CoreError {
    if error.sentence == Sentence::NotInTable
        && !names::is_value_table(&table.name)
        && !names::is_reserved(key)
        && let Some(Detail::List(keys)) = error.fields.get("keys")
        && let [Scalar::Utf8(value)] = keys.as_slice()
        && matches!(text_column(frames, table, key), Ok(true))
        && let Ok(Some(mut unknown)) = check(
            asker,
            frames,
            table,
            key,
            BTreeMap::from([(value.clone(), labels::Constant::Text(value.clone()))]),
            true,
            "indices",
        )
        .await
        && unknown.sentence == Sentence::UnknownFilterValueWithMatches
    {
        unknown.fields.extend(error.fields);
        return unknown;
    }
    error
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
    ) -> Option<(Filter, usize)> {
        let supported =
            |test| pushdown::kept(pushdown::tested(table, column, &test, false)?, taken);
        // Numeric membership may need AnyOf even on a Source that takes IN.
        if taken.contains(&FilterKind::In)
            && (width > 1 || !taken.contains(&FilterKind::Compare))
            && let Some(filter) = supported(Test::In(
                self.wanted.values().take(width).cloned().collect(),
            ))
        {
            return Some((filter, width));
        }
        let first = self.wanted.values().next()?.clone();
        Some((supported(Test::Compare(labels::RelOp::Eq, Some(first)))?, 1))
    }

    /// True when all literals were checked. Otherwise scan the visible column.
    async fn probe_values(
        &mut self,
        asker: &Asker,
        table: &Table,
        column: &str,
    ) -> Result<bool, CoreError> {
        // Filtering before choosing the first row could keep a later duplicate.
        if asker.keeps_first(&table.source) {
            return Ok(false);
        }
        let taken = &asker.capabilities()?.filters;
        let mut width = self.wanted.len();
        let mut membership = taken.contains(&FilterKind::In);
        let mut absent = BTreeMap::new();
        while !self.wanted.is_empty() {
            let requested = if membership { width } else { 1 };
            let Some((filter, count)) = self.probe(table, column, taken, requested) else {
                self.wanted.append(&mut absent);
                return Ok(false);
            };
            membership &= count == requested;
            let before = self.wanted.len();
            let exhausted = scan(
                asker,
                table,
                column,
                Read::Probe(filter.clone(), count),
                self,
            )
            .await?;
            let found = before - self.wanted.len();
            if found > 0 {
                // A page of duplicates can hide rarer matches.
                width = found.min(self.wanted.len());
                continue;
            }
            if membership && width < before {
                width = before;
                continue;
            }
            // The source can return extra rows and applies its limit before
            // missing dates and incomplete keys are removed.
            if !exhausted || asker.drops_rows(&table.source) || asker.dates_rows_of(&table.source) {
                scan(asker, table, column, Read::Verify(Some(filter)), self).await?;
            }
            if count == before {
                break;
            }
            // A Source without a usable membership filter checks one literal at a time.
            if self.wanted.len() == before
                && let Some((name, value)) = self.wanted.pop_first()
            {
                absent.insert(name, value);
            }
            width = self.wanted.len();
        }
        self.wanted.append(&mut absent);
        Ok(true)
    }

    fn observe(&mut self, array: &ArrayRef, admitted: Option<&[usize]>) -> Result<(), CoreError> {
        // Expand only referenced dictionary entries, one bounded slice at a time.
        const CHUNK: usize = 8192;
        let admitted = admitted.filter(|rows| rows.len() != array.len());
        let len = admitted.map_or(array.len(), <[usize]>::len);
        for start in (0..len).step_by(CHUNK) {
            let end = (start + CHUNK).min(len);
            let chunk = match admitted {
                Some(rows) => take(array, &rows[start..end])?,
                None => array.slice(start, end - start),
            };
            self.observe_chunk(&chunk)?;
            if self.wanted.is_empty() {
                break;
            }
        }
        Ok(())
    }

    fn observe_chunk(&mut self, array: &ArrayRef) -> Result<(), CoreError> {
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
    let confirmed = frames.is_none()
        && (field == "indices" || search.probe_values(asker, table, column).await?);
    if text {
        for value in search.wanted.keys().take(5) {
            search
                .suggestions
                .entry(value.trim().to_lowercase())
                .or_default();
        }
    }
    if let Some(graph) = frames {
        search.observe(
            &graph.column(&table.name, column)?,
            Some(graph.admitted_indices(&table.name)?),
        )?;
    } else if !confirmed {
        scan(asker, table, column, Read::Verify(None), &mut search).await?;
    } else if text && !search.wanted.is_empty() {
        // Diagnostics must never replace a proven absence with a read error.
        let _ = scan(asker, table, column, Read::Suggest, &mut search).await;
    }
    let Some(value) = search.wanted.keys().next() else {
        return Ok(None);
    };
    let matches = search
        .suggestions
        .remove(&value.trim().to_lowercase())
        .unwrap_or_default();
    let mut error = unknown(table, column, value, field, matches);
    if search.wanted.len() > 1 {
        let values: Vec<_> = search.wanted.into_keys().map(Scalar::Utf8).collect();
        let mut shown = values.iter().take(5).cloned().collect::<Vec<_>>();
        if values.len() > shown.len() {
            shown.push(Scalar::Utf8(format!(
                "and {} more",
                values.len() - shown.len()
            )));
        }
        error = error
            .with_field("shown", Detail::List(shown))
            .with_field("values", Detail::List(values));
    }
    Ok(Some(error))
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
        .with_field("shown", Detail::text(value))
        .with_field(
            "suggestions",
            Detail::List(matches.into_iter().map(Scalar::Utf8).collect()),
        )
}

enum Read {
    Probe(Filter, usize),
    Verify(Option<Filter>),
    Suggest,
}

/// A filtered read proves absence only when it exhausted the matching rows.
/// A full page can contain duplicates or non-exact collation matches.
async fn scan(
    asker: &Asker,
    table: &Table,
    column: &str,
    read: Read,
    search: &mut Search,
) -> Result<bool, CoreError> {
    let limits = asker.fallback_limits()?;
    let suggest = matches!(read, Read::Suggest);
    let max_rows = if suggest {
        limits.max_rows.min(4096)
    } else {
        limits.max_rows
    };
    let (filters, limit) = match read {
        Read::Probe(filter, width) => (vec![filter], Some(limits.max_rows.min(width as u64))),
        Read::Suggest => (vec![], Some(max_rows)),
        Read::Verify(filter) => (filter.into_iter().collect(), limits.max_rows.checked_add(1)),
    };
    let request = DataRequest::Scan {
        table: table.source.clone(),
        columns: vec![column.to_owned()],
        filters,
        limit,
    };
    let mut budget = Budget {
        rows: max_rows,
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
            search.observe(named(&page, column)?, None)?;
            if search.wanted.is_empty() || (suggest && budget.rows == 0) {
                return Ok(false);
            }
        }
    }
    Ok(limit.is_some_and(|n| max_rows - budget.rows < n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggestions_keep_the_five_lexicographically_smallest_admitted_spellings() {
        let mut search = Search {
            wanted: BTreeMap::from([("paid".into(), labels::Constant::Text("paid".into()))]),
            text: true,
            suggestions: BTreeMap::from([("paid".into(), BTreeSet::new())]),
        };
        let values = Arc::new(arrow_array::StringArray::from(vec![
            "paid", " paid ", "Paid", "pAid", "paId", "paiD", "PAID", "PAid", "Paid",
        ])) as ArrayRef;
        search
            .observe(&values, Some(&[2, 3, 4, 5, 6, 7, 8]))
            .unwrap();
        assert!(search.wanted.contains_key("paid"));
        assert_eq!(
            search.suggestions["paid"]
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["PAID", "PAid", "Paid", "pAid", "paId"]
        );
    }
}
