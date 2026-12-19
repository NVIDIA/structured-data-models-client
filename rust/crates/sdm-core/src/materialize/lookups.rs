// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scalar references require one current row per non-missing lookup key.

use super::*;
use sdm_contract::data::TableKey;

pub(super) fn repeated(table: &Table, key: &str, duplicates: u64) -> CoreError {
    let key = match names::decode(key) {
        Some(names::Hidden::FoldedKey(parts)) => format!("({})", parts.join(", ")),
        _ => key.to_owned(),
    };
    CoreError::new(
        Sentence::RelationshipTargetRepeated,
        "scalar lookup key is not unique",
    )
    .with_field("target", Detail::text(format!("{}.{key}", table.name)))
    .with_field("duplicates", Detail::Scalar(Scalar::UInt64(duplicates)))
}

/// Whether the run keeps the first row of each key of `table`, a key whose
/// repeats `description` counted: frames drop the later rows as they
/// prepare their graph, a source's reads leave them out ([`crate::kept`]).
fn keeps_first(
    asker: &Asker,
    frames: bool,
    description: &SourceDescription,
    table: &Table,
) -> bool {
    if !frames {
        return asker.keeps_first(&table.source);
    }
    description.tables.iter().any(|t| {
        t.name == table.name
            && matches!(t.duplicate_keys, Some(Scalar::UInt64(repeats)) if repeats > 0)
    })
}

/// Refuses a run whose reads would look up a repeated value: each table one
/// of `references` reaches, by the column its step joins on there; each
/// column declared unique that one of `links` points at; and the column
/// each of `climbed` points at, its key included, but a key the run keeps
/// one row of, as `description` counted its repeats ([`keeps_first`]).
pub(super) async fn validate(
    asker: &Asker,
    frames: Option<&frames::FrameGraph>,
    graph: &Graph,
    description: &SourceDescription,
    references: &[sdm_contract::plan::Reference],
    links: &[&GraphLink],
    climbed: &[GraphLink],
) -> Result<(), CoreError> {
    let mut parents = BTreeMap::new();
    for reference in references {
        let tables = reference.path.tables().into_iter().skip(1);
        for (name, step) in tables.zip(&reference.path.steps) {
            let table = graph
                .table(name)
                .ok_or_else(|| internal("lookup table absent"))?;
            let column = reached_column(step)?;
            parents.insert((name.to_owned(), column.clone()), (table, column));
        }
    }
    for link in links {
        let (_, to) = link
            .single()
            .ok_or_else(|| internal("a link of several columns was read as a link of one"))?;
        let table = graph
            .table(&link.parent)
            .ok_or_else(|| internal("lookup table absent"))?;
        if table.primary_key.as_deref() != Some(to) {
            parents.insert((link.parent.clone(), to.to_owned()), (table, to.to_owned()));
        }
    }
    for link in climbed {
        let (_, to) = link
            .single()
            .ok_or_else(|| internal("a link of several columns was read as a link of one"))?;
        let table = graph
            .table(&link.parent)
            .ok_or_else(|| internal("lookup table absent"))?;
        if table.primary_key.as_deref() == Some(to)
            && keeps_first(asker, frames.is_some(), description, table)
        {
            continue;
        }
        parents.insert((link.parent.clone(), to.to_owned()), (table, to.to_owned()));
    }
    if parents.is_empty() {
        return Ok(());
    }
    if let Some(frames) = frames {
        for (table, key) in parents.values() {
            // Read admitted keys, before graph sanitization discards repeats.
            let keys = frames.column(&table.name, key)?;
            let available = asker.memory().map_or(u64::MAX, |memory| memory.available);
            let bytes = (keys.get_array_memory_size() as u64)
                .saturating_mul(4)
                .saturating_add((keys.len() as u64).saturating_mul(64));
            if bytes > available {
                return Err(not_yet("lookup_validation_limit"));
            }
            let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                key,
                keys.data_type().clone(),
                true,
            )]));
            let rows = RecordBatch::try_new(schema.clone(), vec![keys])
                .map_err(|_| internal("lookup keys do not align"))?;
            let counts =
                sdm_schema::keys::count_frame(&schema, &[rows], std::slice::from_ref(key))?;
            let duplicates = counts.rows - counts.missing - counts.distinct;
            if duplicates > 0 {
                return Err(repeated(table, key, duplicates));
            }
        }
        return Ok(());
    }
    let keys = parents
        .values()
        .map(|(table, key)| TableKey {
            table: table.source.clone(),
            columns: vec![key.clone()],
            label: None,
            unique: false,
        })
        .collect();
    let reply = crate::describe::ask(asker, DataRequest::KeyCounts { keys }).await?;
    let mut counts = sdm_schema::catalog::key_counts(&reply.batches)?;
    counts.sort_by_key(|c| c.position);
    if counts.len() != parents.len() {
        return Err(internal(
            "lookup key counts do not match the requested tables",
        ));
    }
    for (position, ((table, key), count)) in parents.values().zip(counts).enumerate() {
        if usize::try_from(count.position).ok() != Some(position)
            || count.rows < 0
            || count.distinct < 0
            || count.missing < 0
            || count.missing > count.rows
            || count.distinct > count.rows - count.missing
        {
            return Err(internal("invalid lookup key population"));
        }
        let duplicates = count.rows - count.missing - count.distinct;
        if duplicates > 0 {
            return Err(repeated(table, key, duplicates as u64));
        }
    }
    Ok(())
}
