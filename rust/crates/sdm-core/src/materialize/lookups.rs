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

pub(super) async fn validate(
    asker: &Asker,
    frames: Option<&frames::FrameGraph>,
    graph: &Graph,
    plan: &Plan,
) -> Result<(), CoreError> {
    let mut parents = BTreeMap::new();
    for reference in plan.references.iter().filter(|r| r.uses == Use::Read) {
        for name in reference.path.tables().into_iter().skip(1) {
            let table = graph
                .table(name)
                .ok_or_else(|| internal("lookup table absent"))?;
            parents.insert(name, (table, graph_key(table)?));
        }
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
