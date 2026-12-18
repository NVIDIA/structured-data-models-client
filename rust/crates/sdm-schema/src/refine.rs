// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit schema refinement over fresh observations, without changing data or sampling.
use crate::assemble::{self, HostTypes};
use sdm_contract::CoreError;
use sdm_contract::ops::{InferenceOrigin, LinkOrigin, SchemaInference, SourceDescription, Stype};
use std::collections::BTreeSet;

pub fn state(schema: &SourceDescription) -> SchemaInference {
    schema.inference.clone().unwrap_or_else(|| SchemaInference {
        unknown_tables: schema
            .tables
            .iter()
            .map(|table| table.name.clone())
            .collect(),
        links: schema
            .links
            .iter()
            .map(|link| LinkOrigin {
                link: link.clone(),
                origin: InferenceOrigin::Unknown,
            })
            .collect(),
        ..Default::default()
    })
}

pub fn retain(schema: &SourceDescription, state: &mut SchemaInference) {
    // A composite link whose table, column or referenced key is gone goes
    // with it (`composite-keys.md`).
    state.composite_links = crate::fold::retained(&schema.tables, &state.composite_links);
    let pairs = &state.composite_links;
    // Each link's origin, a link of pairs' as its pairs stand now; one with
    // no origin recorded, as on a schema saved before, is unknown.
    state.links.retain_mut(|origin| {
        if !crate::fold::is_composite(&origin.link) {
            return schema.links.contains(&origin.link);
        }
        match pairs
            .iter()
            .find(|held| crate::fold::same_pairs(held, &origin.link))
        {
            Some(held) => {
                origin.link.clone_from(held);
                true
            }
            None => false,
        }
    });
    for link in schema.links.iter().chain(pairs) {
        if !state.links.iter().any(|origin| &origin.link == link) {
            state.links.push(LinkOrigin {
                link: link.clone(),
                origin: InferenceOrigin::Unknown,
            });
        }
    }
    // Follow schema ordering, including idempotent edits and reordered
    // relationships; links of pairs after those of one column.
    let at = |link: &Vec<_>| {
        schema
            .links
            .iter()
            .position(|held| held == link)
            .or_else(|| {
                pairs
                    .iter()
                    .position(|held| held == link)
                    .map(|at| schema.links.len() + at)
            })
    };
    state.links.sort_by_key(|origin| at(&origin.link));
    state.times.retain(|name, choice| {
        schema.tables.iter().any(|table| {
            &table.name == name
                && choice
                    .column
                    .as_ref()
                    .is_none_or(|column| table.columns.iter().any(|c| &c.name == column))
        })
    });
    // A pick stands while the table keeps a key the caller did not name.
    let declared = &state.key_declared;
    state.key_inferred.retain(|name| {
        !declared.contains(name)
            && schema
                .tables
                .iter()
                .any(|table| &table.name == name && !table.primary_key.is_empty())
    });
    if let Some(typed) = &mut state.stype_declared {
        typed.retain(|at| {
            schema.tables.iter().any(|table| {
                table.name == at.table && table.columns.iter().any(|c| c.name == at.column)
            })
        });
    }
}

pub fn settle(schema: &mut SourceDescription, state: &SchemaInference) {
    let linked: BTreeSet<_> = schema
        .links
        .iter()
        .filter_map(|link| link.get(1))
        .map(|column| column.table.clone())
        .collect();
    for table in &mut schema.tables {
        if state.time_declared.contains(&table.name) || state.unknown_tables.contains(&table.name) {
            continue;
        }
        if let Some(choice) = state.times.get(&table.name) {
            let chosen = if choice.only_unlinked && linked.contains(&table.name) {
                None
            } else {
                choice.column.clone()
            };
            if chosen.as_ref().is_some_and(|c| {
                table.primary_key == [c.clone()] || table.end_time_column.as_ref() == Some(c)
            }) {
                continue;
            }
            table.time_column = chosen;
        }
    }
}

pub fn infer(
    schema: &mut SourceDescription,
    state: &mut SchemaInference,
    candidate: &SourceDescription,
    links: bool,
    types: &HostTypes,
) -> Result<(), CoreError> {
    if links {
        let (pairs, catalog): (Vec<_>, Vec<_>) = candidate
            .inference
            .as_ref()
            .map(|s| {
                s.links
                    .iter()
                    .filter(|v| v.origin == InferenceOrigin::Declared)
                    .map(|v| v.link.clone())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
            .into_iter()
            .partition(|link| crate::fold::is_composite(link));
        // The links of pairs declared, each joining as the schema stands;
        // none is found by names.
        for link in pairs {
            if let Ok(kept) = crate::fold::settled(&schema.tables, &link)
                && !state.composite_links.contains(&kept)
            {
                state.composite_links.push(kept.clone());
                state.links.push(LinkOrigin {
                    link: kept,
                    origin: InferenceOrigin::Declared,
                });
            }
        }
        // A column of a link of pairs refers through it, so no name guesses
        // another link for it, as in assembly.
        let covered: BTreeSet<(String, String)> = state
            .composite_links
            .iter()
            .flat_map(|link| crate::fold::ends(link).0)
            .map(|c| (c.table.clone(), c.column.clone()))
            .collect();
        let by_name = assemble::by_name(&schema.tables)
            .into_iter()
            .filter(|link| !covered.contains(&(link[0].table.clone(), link[0].column.clone())));
        for link in catalog.iter().cloned().chain(by_name) {
            if schema.links.iter().any(|old| old.first() == link.first()) {
                continue;
            }
            if assemble::checked(&schema.tables, &link, types).is_err() {
                continue;
            }
            let origin = if catalog.contains(&link) {
                InferenceOrigin::Declared
            } else {
                InferenceOrigin::Inferred
            };
            schema.links.push(link.clone());
            state.links.push(LinkOrigin { link, origin });
        }
    } else {
        for table in &mut schema.tables {
            if state.unknown_tables.contains(&table.name) {
                continue;
            }
            let Some(fresh) = candidate
                .tables
                .iter()
                .find(|fresh| fresh.name == table.name)
            else {
                continue;
            };
            if table.primary_key.is_empty()
                && !state.key_declared.contains(&table.name)
                && !fresh.primary_key.iter().any(|key| {
                    // A key of several columns may hold the time column
                    // (`composite-keys.md`, point 9).
                    (fresh.primary_key.len() == 1 && table.time_column.as_ref() == Some(key))
                        || table.end_time_column.as_ref() == Some(key)
                })
                && fresh
                    .primary_key
                    .iter()
                    .all(|key| table.columns.iter().any(|column| &column.name == key))
            {
                table.primary_key.clone_from(&fresh.primary_key);
                table.duplicate_keys.clone_from(&fresh.duplicate_keys);
                // As fresh inference took it: the source's key, or a pick.
                if candidate
                    .inference
                    .as_ref()
                    .is_some_and(|s| s.key_inferred.contains(&table.name))
                {
                    state.key_inferred.insert(table.name.clone());
                }
            }
            if table.time_column.is_none()
                && !state.time_declared.contains(&table.name)
                && let Some(choice) = candidate
                    .inference
                    .as_ref()
                    .and_then(|s| s.times.get(&table.name))
                && choice.column.as_ref().is_none_or(|name| {
                    table.columns.iter().any(|column| {
                        &column.name == name
                            && column.stype == Stype::Timestamp
                            && table.end_time_column.as_ref() != Some(name)
                    })
                })
            {
                state.times.insert(table.name.clone(), choice.clone());
            }
        }
    }
    Ok(())
}
