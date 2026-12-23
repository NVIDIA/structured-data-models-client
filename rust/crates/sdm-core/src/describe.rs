// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-description orchestration through the typed data port.
//! Catalog answers and Arrow previews feed schema inference and assembly.
//! The data layer normalizes dialect-specific metadata before this module reads it.
//! Caller-supplied table names, keys, time columns and relationships are applied
//! before final validation; warnings travel as structured codes and fields.

mod sample;

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_schema::TimeUnit;
use sdm_contract::catalog::{CatalogAnswer, CatalogForeignKey, KeyKind};
use sdm_contract::data::{DataRequest, DescribePart, Filter, ProviderError, Relation, TableKey};
use sdm_contract::ops::{
    CatalogDeclaration, ColumnRef, DescribedSource, DescribedTable, HeldSchema, HeldTable,
    NamedTable, OperationResult, SourceDescription, SourceFacts, SourceSpec,
};
use sdm_contract::{CoreError, Detail, ErrorCode, HostFacts, Scalar, Sentence, Unit};
use sdm_engine::time::text::Reader;
use sdm_engine::time::{Instant, Zones};
use sdm_schema::assemble::{self, Assembled, Given};
use sdm_schema::catalog;
use sdm_schema::infer::{self, InferredTable};
use sdm_schema::keys;

use crate::discover::falls_back;
use crate::run::{
    ArrowData, Ask, Asker, Attachment, FetchResult, Reply, internal, schema_mismatch,
};

pub(crate) fn all_excluded<'a>(names: impl Iterator<Item = &'a String>) -> CoreError {
    let names = names.map(String::as_str).collect::<Vec<_>>().join(", ");
    sdm_schema::inputs::invalid(format!(
        "No table remains after excluding secrets and unapproved columns from {names}. Review the column permissions."
    ))
}

/// The reader of text times for a run whose clock is `facts.now`: its
/// year, in UTC, places a two-digit year, as the date literals' reader
/// placed one before; date literals now read the year in the local
/// zone (`pql::local_year`).
pub(crate) fn text_reader(facts: &HostFacts) -> Result<Reader, CoreError> {
    let Scalar::Timestamp { unit, value, .. } = &facts.now else {
        return Err(internal("the host's clock is not a ts scalar"));
    };
    let unit = match unit {
        Unit::Ns => TimeUnit::Nanosecond,
        Unit::Us => TimeUnit::Microsecond,
    };
    Ok(Reader::new(Instant::from_count(*value, unit).civil(0).year))
}

/// A zone's offset at an instant, as the run resolves zones (decision
/// H14): local mean time before the zone's first transition, the rule its
/// database ends with past its last (`Instant::to_local`). Inference's
/// first-value check reads a timestamp's wall clock by it (P1B-81).
struct ZoneClocks<'a>(&'a dyn Zones);

impl infer::WallClocks for ZoneClocks<'_> {
    fn offset_seconds(&self, zone: &str, utc_micros: i64) -> Option<i32> {
        let zone = self.0.zone(zone).ok()?;
        Some(
            Instant::from_count(utc_micros, TimeUnit::Microsecond)
                .to_local(&zone)
                .offset_seconds,
        )
    }
}

/// The body of a `describe_source` run.
pub(crate) async fn run(
    asker: Asker,
    mut spec: SourceSpec,
    check_keys: bool,
    facts: HostFacts,
    zones: Arc<dyn Zones>,
) -> Result<OperationResult, CoreError> {
    let reader = text_reader(&facts)?;
    let clocks = ZoneClocks(&*zones);
    // The tables named, each under the schema's name and read by the
    // source's (`_require_table_names`); none named, every table the
    // source lists, under its own name.
    let named = named_tables(&spec)?;
    let caller_named = !named.is_empty();
    let names: Vec<NamedTable> = if named.is_empty() {
        let listed = table_names(
            describe(
                &asker,
                DataRequest::Describe {
                    tables: vec![],
                    part: DescribePart::Tables,
                },
            )
            .await?,
        )?;
        if listed.is_empty() {
            return Err(CoreError::new(
                Sentence::NoTables,
                "the source holds no table to describe",
            )
            .with_field("field", Detail::text("tables")));
        }
        // Each listed under its own name, which must be one the schema
        // may give a table.
        let mut tables = Vec::with_capacity(listed.len());
        for name in listed {
            assemble::check_table_name(&name)?;
            tables.push(NamedTable {
                source: Relation::named(name.clone()),
                columns: None,
                name,
            });
        }
        tables
    } else {
        named
    };

    let mut tables = Vec::with_capacity(names.len());
    // Catalog types retained for big-integer key casts and temporal windows.
    let mut source_types = Vec::with_capacity(names.len());
    // Every column as its catalog declares it, which a later run compares
    // with the catalog then.
    let mut catalogs = Vec::with_capacity(names.len());
    let mut primary_constraints = Vec::with_capacity(names.len());
    sdm_schema::inputs::check_tables(&spec.input_policy, names.iter().map(|t| t.name.as_str()))?;
    sdm_schema::inputs::check_physical_names(
        &spec.input_policy,
        names.iter().map(|t| t.source.dotted()),
    )?;
    let mut roles = sdm_schema::inputs::roles(&spec.input_policy);
    let mut excluded = std::collections::BTreeSet::new();
    let mut seen = std::collections::BTreeMap::new();
    for table in &names {
        let physical = table.source.dotted().to_ascii_lowercase();
        let rules = spec.input_policy.permissions.get(&table.name);
        if let Some(previous) = seen.insert(physical, rules)
            && previous != rules
        {
            return Err(sdm_schema::inputs::invalid(
                "Aliases of the same table need identical column permissions.",
            ));
        }
    }
    let multiple = names.len() > 1;
    for mut table in names {
        let mut catalog = crate::discover::inspect(&asker, &table, caller_named).await?;
        let Some(blocked) = sdm_schema::inputs::exclusions(
            &spec.input_policy,
            &table.name,
            &table.source.dotted(),
            catalog.declared.iter().map(|c| c.name.as_str()),
            |w| asker.warn(w),
        )?
        else {
            roles.remove(&table.name);
            spec.primary_keys.remove(&table.name);
            spec.time_columns.remove(&table.name);
            spec.timestamp_formats.remove(&table.name);
            spec.unique_columns.remove(&table.name);
            excluded.insert(table.name);
            continue;
        };
        if !blocked.is_empty() || spec.input_policy.permissions.contains_key(&table.name) {
            sdm_schema::inputs::check_required(
                &spec,
                &table.name,
                &blocked,
                &catalog.declared,
                &catalog.keys,
            )?;
        }
        if !blocked.is_empty() {
            sdm_schema::inputs::record_exclusions(&mut roles, &table.name, &blocked);
            catalog.declared.retain(|c| !blocked.contains(&c.name));
            catalog
                .keys
                .retain(|k| !k.columns.iter().any(|c| blocked.contains(c)));
            if let Some(kept) = &mut table.columns {
                kept.retain(|name| !blocked.contains(name));
            }
        }
        // The table read as `materialize` reads a column it holds no facts
        // of (crate::discover): its catalog, its preview, each big
        // integer's tier and each exact number's type.
        let mut discovered = crate::discover::read(&asker, &table, catalog, None).await?;
        let (previewed, mut evidence) = sample::collect(
            &asker,
            &table,
            &mut discovered,
            spec.primary_keys
                .get(&table.name)
                .and_then(|given| given.value()),
            check_keys,
            &reader,
        )
        .await?;
        let crate::discover::Discovered {
            declared,
            constraints,
            preview,
            source_types: types,
            ..
        } = discovered;
        source_types.push(types);
        catalogs.push(
            declared
                .iter()
                .map(|c| (c.name.clone(), CatalogDeclaration::from(c)))
                .collect::<Vec<_>>(),
        );
        primary_constraints.push(
            constraints
                .iter()
                .find(|key| key.kind == KeyKind::Primary)
                .map(|key| key.columns.clone())
                .unwrap_or_default(),
        );
        // A preview that may have left rows unread: the time column's
        // choice reads its timestamps over every row, as the reference's
        // asks its source (`full_range`), in one statement.
        let clocks_asked = previewed.whole_table_columns();
        let asked = evidence
            .request(&asker, &table.source, &clocks_asked, &preview)
            .await?;
        let inferred = if asked.is_empty() {
            infer::first_values_past_the_years(&previewed, &clocks)?;
            infer::finish(previewed, None)?
        } else {
            // A fallback range scan can also check the key already chosen
            // from this preview. Keep only its exact counts and one duplicate
            // example for the later schema checks, avoiding a second scan.
            if check_keys
                && !evidence.counted_key
                && !asker
                    .capabilities()?
                    .optional
                    .contains(&sdm_contract::data::OptionalRequest::KeyCounts)
                && !asker
                    .capabilities()?
                    .optional
                    .contains(&sdm_contract::data::OptionalRequest::ColumnRanges)
            {
                let key = match spec.primary_keys.get(&table.name) {
                    Some(given) => given
                        .value()
                        .and_then(Option::as_ref)
                        .cloned()
                        .unwrap_or_default(),
                    None => previewed.table().primary_key.clone(),
                };
                if !key.is_empty()
                    && key.iter().all(|name| {
                        previewed
                            .table()
                            .columns
                            .iter()
                            .any(|column| &column.name == name)
                    })
                {
                    asker.schema_key(table.source.clone(), key);
                }
            }
            let asking = DataRequest::ColumnRanges {
                table: table.source.clone(),
                columns: asked.clone(),
            };
            // The reference reads the rows of its preview when its one
            // query over the whole table raises, whatever the error (a
            // timeout on a large view, most often), and says so of a column
            // it then takes unchecked; so does the core, where the provider
            // fails the request or does not answer it (P1B-38 rejected by
            // the owner, 2026-10-13). The reference catches only what its
            // fetch raises, so only the provider's error, or a refusal of
            // the request as undeclared, falls back; any other error, and an
            // answer of another shape, stays the core's.
            // The reference asks before its choice reads the first values
            // (`_WholeTable`, then `_refused_for_values`).
            let answer = match evidence.ranges.take() {
                Some(read) => Ok(read),
                None => ask(&asker, asking).await,
            };
            match answer {
                Ok(read) => {
                    check_ranges(&read, &asked, &preview, clocks_asked.len())?;
                    let mut whole = infer::whole_table(&asked, &read.batches, &reader)?;
                    evidence.record(&whole);
                    whole.columns.truncate(clocks_asked.len());
                    infer::first_values_past_the_years(&previewed, &clocks)?;
                    infer::finish(previewed, (!clocks_asked.is_empty()).then_some(&whole))?
                }
                Err(failed) if falls_back(&failed) => {
                    infer::first_values_past_the_years(&previewed, &clocks)?;
                    infer::finish_unchecked(previewed)?
                }
                Err(failed) => return Err(failed),
            }
        };
        evidence.report(
            &asker,
            &inferred,
            multiple && !spec.time_columns.contains_key(&table.name),
        );
        // The engine says what it dropped as it reads each table, and the
        // day-first formats it guessed as it typed its columns, before
        // anything later can refuse.
        for warning in assemble::unread_times(&inferred)
            .into_iter()
            .chain(assemble::day_first(&inferred))
        {
            asker.warn(warning);
        }
        tables.push(inferred);
    }
    // Then, every table typed, the columns that tied for each table's key,
    // and the columns each leaves out, as the reference says them.
    for warning in assemble::after_reading(&tables) {
        asker.warn(warning);
    }

    if tables.is_empty() {
        return Err(all_excluded(excluded.iter()));
    }
    if let Some(links) = &mut spec.relationships {
        links.retain(|link| link.iter().all(|end| !excluded.contains(&end.table)));
    }
    let asking: Vec<DataRequest> = tables
        .iter()
        .map(|table| DataRequest::Describe {
            tables: vec![table.source.clone()],
            part: DescribePart::ForeignKeys,
        })
        .collect();
    let foreign = if asker.capabilities()?.keys_optional {
        // Each table's foreign keys alone, a failure read as none.
        let mut answers = Vec::with_capacity(asking.len());
        for request in asking {
            answers.push(match describe(&asker, request).await {
                Err(failed) if failed.code == ErrorCode::ProviderError => {
                    CatalogAnswer::ForeignKeys(Vec::new())
                }
                other => other?,
            });
        }
        answers
    } else {
        describe_vec(&asker, asking).await?
    };
    // Each table's name as its source's catalog writes the table a foreign
    // key refers to: its relation read under the source's namespace, its
    // parts joined by dots (Databricks's `catalog.schema.table`).
    let qualified: Vec<String> = tables
        .iter()
        .map(|t| asker.read_as(&t.source).dotted())
        .collect();
    let mut declared = Vec::new();
    for (table, answer) in tables.iter().zip(foreign) {
        declared.extend(declared_links(
            table,
            &foreign_keys(answer)?,
            &tables,
            &qualified,
        ));
    }
    let given = spec.relationships.as_deref();
    if given.is_none() {
        // A keyless table keyed by the one column the declared foreign keys
        // refer to, before the keys are counted, as the reference keys it.
        assemble::key_by_reference(&mut tables, &declared)?;
    }
    // The keys and time columns named, between the reading and the count.
    for table in &mut tables {
        if let Some(formats) = spec.timestamp_formats.get(&table.name) {
            for column in &mut table.columns {
                column.timestamp_format = formats.get(&column.name).cloned();
            }
        }
    }
    assemble::apply_keys_and_times(
        &mut tables,
        &spec.primary_keys,
        &spec.time_columns,
        &spec.unique_columns,
    )?;

    // The keys counted and held to the reference's rules, before the links
    // are inferred: a declined key is one no link can point at.
    let counted = if check_keys {
        let stated = spec.primary_keys.keys().cloned().collect();
        let held = count_keys(
            &asker,
            &mut tables,
            &primary_constraints,
            &stated,
            given.is_none(),
        )
        .await?;
        for warning in held.warnings {
            asker.warn(warning);
        }
        Some(held.duplicates)
    } else {
        None
    };
    let duplicates = counted.as_ref().map(|_| Scalar::UInt64(0));
    let timed = spec.time_columns.keys().cloned().collect();

    // The schema as the reference's client assembles it: the links, the
    // edit stamps they settle, the columns joined on marked, and the
    // warnings, given in the reference's order.
    let Assembled {
        mut description,
        warnings,
    } = assemble::assemble(
        tables,
        declared,
        Given {
            time_columns: Some(&timed),
            relationships: given,
        },
        duplicates,
    )?;
    if let Some(state) = &mut description.inference {
        state.key_declared.extend(spec.primary_keys.keys().cloned());
        if !roles.is_empty() {
            state.input_roles = Some(Box::new(roles));
        }
    }
    sdm_schema::inputs::validate_roles(&description)?;
    for warning in warnings {
        asker.warn(warning);
    }
    for ((table, types), catalog) in description
        .tables
        .iter_mut()
        .zip(source_types)
        .zip(catalogs)
    {
        for column in &mut table.columns {
            column.declared_type = types
                .iter()
                .find(|(name, _)| *name == column.name)
                .map(|(_, declared)| declared.clone());
            column.catalog = catalog
                .iter()
                .find(|(name, _)| *name == column.name)
                .map(|(_, declared)| declared.clone());
        }
    }
    // Each table's repeated keys, as the reference's count sets them; and
    // its rows with no date, where it has a time column of its own, which
    // a run then leaves out as frames do (`crate::kept`).
    if let Some(counted) = counted {
        for (table, repeats) in description.tables.iter_mut().zip(counted) {
            table.duplicate_keys = Some(Scalar::UInt64(repeats));
        }
        for table in &mut description.tables {
            // A count the source fails leaves the rows uncounted, as a
            // whole-table read it fails falls back to the preview.
            table.null_time_rows = match undated(&asker, table).await {
                Ok(rows) => rows.map(Scalar::UInt64),
                Err(failed) if failed.code == ErrorCode::ProviderError => None,
                Err(failed) => return Err(failed),
            };
        }
    }
    let bytes = serde_json::to_vec(&description)
        .map_err(|_| internal("a source description does not serialize"))?;
    let id = asker.attach(Attachment::Bytes(bytes))?;
    Ok(OperationResult::DescribeSource(DescribedSource {
        description: id,
        notes: Vec::new(),
    }))
}

/// Holds the answer to a `column_ranges` request over `asked` to its
/// shape, which the contract leaves the columns' own types to (`Discover`):
/// one row; the table's rows, then each column's smallest value, largest
/// value and rows holding one, each count a non-null 64-bit integer and
/// each value of the type the column's preview returned.
fn check_ranges(
    read: &ArrowData,
    asked: &[String],
    preview: &ArrowData,
    clocks: usize,
) -> Result<(), CoreError> {
    let fields = read.schema.fields();
    if fields.len() != 1 + 3 * asked.len() {
        return Err(schema_mismatch(
            "expected",
            None,
            "the column ranges hold another number of columns than asked",
        ));
    }
    if read.batches.iter().map(|b| b.num_rows()).sum::<usize>() != 1 {
        return Err(schema_mismatch(
            "expected",
            None,
            "the column ranges are not one row",
        ));
    }
    let counts = std::iter::once(0).chain((0..asked.len()).map(|at| 3 + 3 * at));
    for index in counts {
        let nulls: usize = read
            .batches
            .iter()
            .map(|b| b.column(index).null_count())
            .sum();
        if *fields[index].data_type() != arrow_schema::DataType::Int64 || nulls > 0 {
            return Err(schema_mismatch(
                "expected",
                None,
                "a count of the column ranges is not a 64-bit integer",
            ));
        }
    }
    for (at, name) in asked.iter().take(clocks).enumerate() {
        let previewed = preview
            .schema
            .field_with_name(name)
            .map_err(|_| internal("a column asked over the whole table is not the preview's"))?
            .data_type();
        for index in [1 + 3 * at, 2 + 3 * at] {
            if fields[index].data_type() != previewed {
                return Err(schema_mismatch(
                    "expected",
                    Some(name),
                    "a column's range is not of the type its preview returned",
                ));
            }
        }
    }
    Ok(())
}

/// The tables `spec` names, checked as the reference checks a mapping of
/// them (`_require_table_names`): each source name non-empty, no name
/// twice, and each name one the schema may give a table
/// ([`assemble::check_table_name`]). Refusals are `INVALID_REQUEST`
/// naming the field.
pub(crate) fn named_tables(spec: &SourceSpec) -> Result<Vec<NamedTable>, CoreError> {
    let refuse = |sentence, message: &'static str, table: &str| {
        CoreError::new(sentence, message)
            .with_field("field", Detail::text("tables"))
            .with_field("table", Detail::text(table))
    };
    let mut seen = std::collections::BTreeSet::new();
    for table in &spec.tables {
        assemble::check_table_name(&table.name)?;
        // A relation of no part is no source's: refused
        // by its rule here, whatever reads it; how many parts a source takes
        // is its dialect's or provider's to refuse.
        if table.source.source.is_empty() {
            return Err(refuse(
                Sentence::SourceNoPart,
                "a relation names no part",
                &table.name,
            ));
        }
        if table.source.source.iter().any(String::is_empty) {
            return Err(refuse(
                Sentence::SourceNameEmpty,
                "a table's name in the source is empty",
                &table.name,
            ));
        }
        if !seen.insert(table.name.as_str()) {
            return Err(refuse(
                Sentence::TableNamedTwice,
                "a table is named twice",
                &table.name,
            ));
        }
    }
    Ok(spec.tables.clone())
}

/// The foreign keys `table` declares to tables of the source, as links
/// `[foreign key, referenced key]` by the schema's names: a constraint of
/// one column pair whose referenced table, a name in the source, is a
/// table described, and whose columns both tables hold. The referenced
/// table is found as the reference finds it (`_declared_links`,
/// `_table_named`): through a map from each source name to the schema's
/// name, the last table described under a source name holding it, then by
/// the exact source name or, failing that, the one source name equal to
/// it in any case. A column declared twice keeps its first place and its
/// last constraint, as the reference's mapping by column does.
fn declared_links(
    table: &InferredTable,
    parts: &[CatalogForeignKey],
    tables: &[InferredTable],
    qualified: &[String],
) -> Vec<Vec<ColumnRef>> {
    // Source name to the table described under it, the last one winning,
    // in the order each source name first appears: a relation of one part
    // by that part, and each relation also by its name read under the
    // source's namespace, as a catalog names a referenced table
    // (`qualified`, Databricks's `catalog.schema.table`).
    let mut by_source: Vec<(&str, &InferredTable)> = Vec::new();
    for (described, dotted) in tables.iter().zip(qualified) {
        let names =
            described.source.single().into_iter().chain(
                (Some(dotted.as_str()) != described.source.single()).then_some(dotted.as_str()),
            );
        for name in names {
            match by_source.iter_mut().find(|(source, _)| *source == name) {
                Some(slot) => slot.1 = described,
                None => by_source.push((name, described)),
            }
        }
    }
    let mut keys: Vec<(&String, &CatalogForeignKey)> = Vec::new();
    for part in parts {
        let pairs = parts.iter().filter(|p| p.key == part.key).count();
        let ([column], [_, ..]) = (part.columns.as_slice(), part.referenced_columns.as_slice())
        else {
            continue;
        };
        if pairs != 1 {
            continue;
        }
        match keys.iter_mut().find(|(name, _)| *name == column) {
            Some(slot) => slot.1 = part,
            None => keys.push((column, part)),
        }
    }
    // The table a foreign key refers to, by the source name its catalog
    // gives: exactly, or the one equal to it in any case.
    let resolve = |name: &str| -> Option<&InferredTable> {
        let exact = by_source.iter().find(|(source, _)| *source == name);
        let folded: Vec<&(&str, &InferredTable)> = by_source
            .iter()
            .filter(|(source, _)| source.to_lowercase() == name.to_lowercase())
            .collect();
        match (exact, folded.as_slice()) {
            (Some((_, target)), _) => Some(*target),
            (None, [(_, target)]) => Some(*target),
            _ => None,
        }
    };
    let mut links = Vec::new();
    for (column, part) in keys {
        let Some(target) = resolve(&part.referenced_table) else {
            continue;
        };
        let referenced = &part.referenced_columns[0];
        if table.column(column).is_none() || target.column(referenced).is_none() {
            continue;
        }
        links.push(vec![
            ColumnRef {
                table: table.name.clone(),
                column: column.clone(),
            },
            ColumnRef {
                table: target.name.clone(),
                column: referenced.clone(),
            },
        ]);
    }
    // A foreign key of several column pairs, read whole in the catalog's
    // order (`composite-keys.md`): a composite link, the foreign key's
    // columns then the referenced key's, which assembling the schema
    // orders as the referenced key and keeps apart from the links of one
    // column.
    let mut seen = std::collections::BTreeSet::new();
    for part in parts {
        if !seen.insert(part.key) {
            continue;
        }
        let rows: Vec<&CatalogForeignKey> = parts.iter().filter(|p| p.key == part.key).collect();
        let columns: Vec<&String> = rows.iter().flat_map(|p| &p.columns).collect();
        let referenced: Vec<&String> = rows.iter().flat_map(|p| &p.referenced_columns).collect();
        if columns.len() < 2 || columns.len() != referenced.len() {
            continue;
        }
        let Some(target) = resolve(&part.referenced_table) else {
            continue;
        };
        if columns.iter().any(|c| table.column(c).is_none())
            || referenced.iter().any(|c| target.column(c).is_none())
        {
            continue;
        }
        links.push(
            columns
                .iter()
                .map(|c| ColumnRef {
                    table: table.name.clone(),
                    column: (*c).clone(),
                })
                .chain(referenced.iter().map(|c| ColumnRef {
                    table: target.name.clone(),
                    column: (*c).clone(),
                }))
                .collect(),
        );
    }
    links
}

/// The characters of a column name the reference's `Schema.from_source`
/// leaves the column out for (`_INVALID_NAME_CHARS`): its query language
/// cannot say such a name. The core keeps the column.
const UNSAYABLE: [char; 4] = ['`', '\n', '\r', '.'];

/// Whether the reference leaves the column `name` out ([`UNSAYABLE`]).
fn unsayable(name: &str) -> bool {
    name.contains(UNSAYABLE)
}

/// What [`key_labels`] reads of a table's key: whether it has one, whether
/// the key-count request asks it (a key the source does not enforce), and
/// whether a column of it is one the reference leaves out.
#[derive(Debug, Clone, Copy)]
struct KeyShape {
    keyed: bool,
    asked: bool,
    unsayable: bool,
}

/// The keys the key-count request asks, each with the label its row
/// carries, in label order: as the reference labels them, each by its
/// table's place among the tables with a key it reads (those the source
/// enforces included). A table whose key holds a column the
/// reference leaves out has no key there: it takes no place, so the keys
/// after it are numbered as the reference numbers them, and its own key,
/// still counted, takes a label past every one the reference gives.
fn key_labels(tables: &[KeyShape]) -> Vec<(usize, u64)> {
    let numbered = tables.iter().filter(|t| t.keyed && !t.unsayable).count() as u64;
    let mut place = 0_u64;
    let mut past = numbered;
    let mut out = Vec::new();
    for (i, table) in tables.iter().enumerate() {
        if !table.keyed {
            continue;
        }
        let label = if table.unsayable {
            past += 1;
            past - 1
        } else {
            place += 1;
            place - 1
        };
        if table.asked {
            out.push((i, label));
        }
    }
    out.sort_by_key(|&(_, label)| label);
    out
}

/// Enforcement learned only for the key-count operation. Keeping these
/// facts separate from inferred column uniqueness preserves lookup checks
/// when a reading role masks an enforced stored key.
async fn enforced_primary_keys(
    asker: &Asker,
    tables: &[InferredTable],
    primary: &[Vec<String>],
) -> Result<Vec<bool>, CoreError> {
    let mut enforced = vec![false; tables.len()];
    if !asker.capabilities()?.key_enforcement {
        return Ok(enforced);
    }
    let mut namespaces = std::collections::BTreeMap::<Vec<String>, Vec<String>>::new();
    for (at, (table, primary)) in tables.iter().zip(primary).enumerate() {
        if primary.is_empty() || !primary.iter().all(|c| table.primary_key.contains(c)) {
            continue;
        }
        let relation = asker.read_as(&table.source);
        let Some((name, namespace)) = relation.source.split_last() else {
            continue;
        };
        let names = if let Some(names) = namespaces.get(namespace) {
            names
        } else {
            let request = DataRequest::Describe {
                tables: vec![table.source.clone()],
                part: DescribePart::KeyEnforcement,
            };
            // An unavailable or unrecognizable listing establishes no
            // enforcement, so the ordinary key count still runs.
            let names = match describe(asker, request).await {
                Ok(CatalogAnswer::KeyEnforcement(names)) => names,
                _ => Vec::new(),
            };
            namespaces.entry(namespace.to_vec()).or_insert(names)
        };
        enforced[at] = names.contains(name);
    }
    Ok(enforced)
}

/// Counts every key the source does not enforce in one request, then, for
/// each that repeats a value, reads one such value (`repeated_key`), in
/// table order, as the reference's `count_keys` does, and holds the keys to
/// the reference's rules ([`keys::hold`]): a named key holding a null or a
/// named or declared key repeating in more than 1% of its rows refused, an
/// inferred key under 99% distinct declined, a key kept with nulls or
/// repeats said. `stated` names the tables whose key `primary_keys` named;
/// `infer_links` says whether the links are inferred.
async fn count_keys(
    asker: &Asker,
    tables: &mut [InferredTable],
    primary_constraints: &[Vec<String>],
    stated: &std::collections::BTreeSet<String>,
    infer_links: bool,
) -> Result<keys::Held, CoreError> {
    let enforced = enforced_primary_keys(asker, tables, primary_constraints).await?;
    let shapes: Vec<KeyShape> = tables
        .iter()
        .enumerate()
        .map(|(at, t)| {
            let never_null = t
                .primary_key
                .iter()
                .all(|name| t.columns.iter().any(|c| &c.name == name && !c.nullable));
            KeyShape {
                keyed: !t.primary_key.is_empty(),
                asked: !t.primary_key.is_empty()
                    && !(t.enforces(&t.primary_key) || (enforced[at] && never_null)),
                unsayable: t.primary_key.iter().any(|c| unsayable(c)),
            }
        })
        .collect();
    let labelled = key_labels(&shapes);
    if labelled.is_empty() {
        return keys::hold(tables, &[], stated, infer_links);
    }
    let positions: Vec<usize> = labelled.iter().map(|&(i, _)| i).collect();
    // Each key labelled by its table's place among the tables with a key,
    // as the reference labels it ([`key_labels`]); the label given only
    // where it is not the key's position among those asked.
    let asked: Vec<TableKey> = labelled
        .iter()
        .enumerate()
        .map(|(at, &(i, label))| TableKey {
            // A key the source keeps unique, counted as the reference
            // counts one (`_key_count_sql`, carried row P2--3).
            unique: enforced[i] || tables[i].keeps_unique(&tables[i].primary_key),
            table: tables[i].source.clone(),
            columns: tables[i].primary_key.clone(),
            label: (label != at as u64).then_some(label),
        })
        .collect();
    let answered = ask(
        asker,
        DataRequest::KeyCounts {
            keys: asked.clone(),
        },
    )
    .await?;
    let mut counts = catalog::key_counts(&answered.batches)?;
    // One row per key, each read by its label, as the reference reads it.
    counts.sort_by_key(|c| c.position);
    if counts.len() != asked.len()
        || counts
            .iter()
            .zip(&asked)
            .enumerate()
            .any(|(at, (c, key))| u64::try_from(c.position).ok() != Some(key.label_at(at)))
    {
        return Err(schema_mismatch(
            "expected",
            None,
            "a key count does not hold one row per key",
        ));
    }
    let mut counted = Vec::with_capacity(counts.len());
    for ((&at, key), count) in positions.iter().zip(&asked).zip(counts) {
        let number = |n: i64| {
            u64::try_from(n)
                .map_err(|_| schema_mismatch("expected", None, "a key count is negative"))
        };
        let mut found = keys::Counted {
            rows: number(count.rows)?,
            distinct: number(count.distinct)?,
            missing: number(count.missing)?,
            example: None,
        };
        if found.distinct + found.missing > found.rows {
            return Err(schema_mismatch(
                "expected",
                None,
                "a key count holds more values than rows",
            ));
        }
        if found.repeats() > 0 {
            let read = ask(
                asker,
                DataRequest::RepeatedKey {
                    table: key.table.clone(),
                    key: key.columns.clone(),
                },
            )
            .await?;
            found.example = keys::example(&read.batches);
        }
        counted.push((at, found));
    }
    // A declared key the source does not hold its rows to is refused naming
    // the source's database, as the reference names its backend.
    keys::hold(tables, &counted, stated, infer_links).map_err(|refused| {
        if refused.sentence != Sentence::KeyNotUniqueUnenforced {
            return refused;
        }
        match asker.source_database() {
            Some(database) => refused.with_field("database", Detail::text(database)),
            // With no database to name, the key is said as any other.
            None => refused.saying(Sentence::KeyNotUniqueColumn),
        }
    })
}

/// How many rows of `table` hold no value of its time column, by one count
/// the source makes itself; none where it has no time column of its own,
/// or does not count such rows itself.
async fn undated(asker: &Asker, table: &DescribedTable) -> Result<Option<u64>, CoreError> {
    let Some(time) = table
        .time_column
        .as_ref()
        .filter(|time| table.columns.iter().any(|c| &c.name == *time))
    else {
        return Ok(None);
    };
    let count = |filters: Vec<Filter>| async {
        let counted = DataRequest::CountRows {
            table: table.source.clone(),
            filters,
        };
        crate::materialize::row_count(&ask(asker, counted).await?)
    };
    // A source that does not count them itself, in one count it declares,
    // is sent nothing: the rows stay uncounted.
    if !asker.counts_nulls()? {
        return Ok(None);
    }
    let column = time.clone();
    Ok(Some(count(vec![Filter::IsNull { column }]).await?))
}

/// The data a request's answer holds, or the provider's error.
pub(crate) async fn ask(asker: &Asker, request: DataRequest) -> Result<ArrowData, CoreError> {
    let name = request.name();
    data(asker.fetch(request)?.await, name)
}

/// The data a request's answer holds, or the provider's own error, kept
/// whole so the data layer can say what it means
/// (`DataAccess::failure`): a semantic model's conversion reads each failure
/// by what it asked.
pub(crate) async fn attempt(
    asker: &Asker,
    request: DataRequest,
) -> Result<Result<ArrowData, ProviderError>, CoreError> {
    let name = request.name();
    match asker.fetch(request)?.await {
        Reply::Fetch(FetchResult::Error(error)) => Ok(Err(error)),
        reply => data(reply, name).map(Ok),
    }
}

/// The run's asker, its provider's namespace settled first where it leaves
/// a part to the connection inside one it gives (`DataAccess::unsettled`):
/// the source's current parts read once (`describe` of its namespace) and
/// every later relation read under them, as the reference reads a
/// Databricks source naming its catalog alone under the session's current
/// schema (`SELECT current_catalog, current_schema`).
pub(crate) async fn settled(asker: Asker) -> Result<Asker, CoreError> {
    let Some(data) = asker.data().filter(|data| data.unsettled()).cloned() else {
        return Ok(asker);
    };
    let asked = DataRequest::Describe {
        tables: vec![],
        part: DescribePart::Namespace,
    };
    match describe(&asker, asked).await? {
        CatalogAnswer::Namespace(parts) => Ok(asker.with_access(data.settled(parts))),
        _ => Err(another_part()),
    }
}

/// The schema the run reads, once every input check of the request is made
/// and before any row is sampled, where the host handed one to read
/// (`pending`); none otherwise, the run reading `description` as handed.
///
/// A source's tables (a built-in database's) are read as they stand at this run
/// and nothing of them is remembered between runs : each table's location (a part the provider leaves to the
/// connection read from the session once), its catalog (a table the source
/// does not hold refused by name, every later read of it naming the
/// columns the catalog lists, [`Asker::guard`]) and, where the catalog
/// declares a column otherwise than when it was read, its preview (a table
/// of no rows refused, `Table '…' is empty`), every column of the schema read
/// by the type the source holds now, the caller's meanings kept. A column
/// the schema names that the source does not hold is refused by name
/// (`column_not_in_source`), and so is a type the caller gave a column
/// that the source's does not match (`column_type_unmatched`), the owner's
/// items 1 and 3. A host provider's columns that hold no facts are read
/// from it, and the schema read without one it does not hold.
/// Once a run, the answer kept for its later parts.
pub(crate) async fn initialize(
    asker: &Asker,
    pending: Option<&HeldSchema>,
    facts: &HostFacts,
) -> Result<Option<SourceDescription>, CoreError> {
    let Some(held) = pending else {
        return Ok(None);
    };
    if let Some(located) = asker.located() {
        return Ok(Some(located));
    }
    let located = if asker.data().is_some_and(|data| data.view().is_some()) {
        // A semantic model, read again as it stands (plan B).
        let reader = text_reader(facts)?;
        asker.asking_for(Some(sdm_contract::run::FetchPurpose::Locate));
        let located = crate::view::located(asker, held, &reader).await;
        asker.asking_for(None);
        located?
    } else if asker
        .data()
        .is_some_and(crate::compose::DataAccess::reads_a_source)
    {
        as_it_stands(asker, held).await?
    } else {
        let found = crate::discover::facts(asker, held).await?;
        sdm_schema::held::read(held.clone(), &found, false)?.by_the_source()
    };
    asker.locate(located.clone());
    Ok(Some(located))
}

/// `held` as its source holds it now: each relation it names read once
/// ([`initialize`]), each column by the facts that read gives; every fetch
/// of it marked as plan B's read of a table as it stands
/// ([`FetchPurpose::Locate`](sdm_contract::run::FetchPurpose)), so a
/// comparison of the run with the old client's can take exactly those out.
async fn as_it_stands(asker: &Asker, held: &HeldSchema) -> Result<SourceDescription, CoreError> {
    asker.asking_for(Some(sdm_contract::run::FetchPurpose::Locate));
    let located = read_as_it_stands(asker, held).await;
    asker.asking_for(None);
    located
}

async fn read_as_it_stands(
    asker: &Asker,
    held: &HeldSchema,
) -> Result<SourceDescription, CoreError> {
    let mut projected = held.clone();
    for table in &mut projected.tables {
        let original_source = table.source.clone();
        table.source = crate::sql_column::project(
            &table.source,
            table
                .columns
                .iter()
                .filter(|c| !table.calculated_columns.iter().any(|x| x.name == c.name))
                .map(|c| c.name.clone()),
            &table.calculated_columns,
        )?;
        // Preserve existing numeric admission evidence while resolving the source.
        for column in &mut table.columns {
            if let Some(facts) = &mut column.source
                && facts.relation == original_source
            {
                facts.relation = table.source.clone();
            }
        }
    }
    let held = &projected;
    let unsettled = asker
        .data()
        .is_some_and(crate::compose::DataAccess::unsettled);
    let mut relations: Vec<&Relation> = Vec::new();
    for table in &held.tables {
        if !relations.contains(&&table.source) {
            relations.push(&table.source);
        }
    }
    if unsettled && relations.iter().any(|r| r.single().is_some()) {
        let asked = DataRequest::Describe {
            tables: vec![],
            part: DescribePart::Namespace,
        };
        let CatalogAnswer::Namespace(parts) = describe(asker, asked).await? else {
            return Err(another_part());
        };
        // The parts the source gives kept, the session's for the others.
        if let Some(settled) = asker.data().map(|data| data.settled(parts)) {
            for relation in relations.iter().filter(|r| r.single().is_some()) {
                asker.pin(relation, settled.read_as(relation));
            }
        }
    }
    let mut found = std::collections::BTreeMap::new();
    for relation in relations {
        let tables: Vec<_> = held
            .tables
            .iter()
            .filter(|t| t.source == *relation)
            .collect();
        if let Some(kept) = unchanged(asker, relation, &tables).await? {
            found.extend(kept);
            continue;
        }
        // The table's catalog whole, which says which columns the source
        // holds, and the preview and facts of the columns the schema uses
        // only, as the reference's gather copies of a table only the
        // schema's columns (`sources.py:81-88`): one rule for the fresh
        // read, the columns the schema uses checked against the source's
        // current facts by the rules describe applies to them, and the
        // columns it does not use left alone.
        let mut columns: Vec<String> = Vec::new();
        for column in tables.iter().flat_map(|t| &t.columns) {
            if !columns.contains(&column.name) {
                columns.push(column.name.clone());
            }
        }
        let named = NamedTable {
            name: tables[0].name.clone(),
            source: relation.clone(),
            columns: Some(columns),
        };
        let read = crate::discover::table(asker, &named, true, None).await?;
        for table in &tables {
            if table
                .calculated_columns
                .iter()
                .any(|c| read.physical_names.contains(&c.name))
            {
                return Err(CoreError::new(
                    Sentence::SchemaRefinement,
                    "calculated column conflicts with a source-owned column",
                )
                .with_field(
                    "reason",
                    Detail::text("calculated column conflicts with a source-owned column"),
                ));
            }
        }
        // Which columns the source holds is its catalog's to say, before
        // its rows are read.
        for table in &tables {
            if let Some(column) = table
                .columns
                .iter()
                .find(|c| !read.declared.iter().any(|d| d.name == c.name))
            {
                return Err(not_in_source(
                    &table.name,
                    &column.name,
                    &asker.read_as(relation),
                ));
            }
        }
        let rows: usize = read.preview.batches.iter().map(|b| b.num_rows()).sum();
        if rows == 0 {
            return Err(infer::empty_table(&asker.read_as(relation)));
        }
        let received_schema = Arc::clone(&read.preview.schema);
        let facts = crate::discover::facts_read(&tables[0].name, relation, read)?;
        for table in &tables {
            for ((_, column), source) in &facts {
                let mut source = source.clone();
                let held_facts = table
                    .columns
                    .iter()
                    .find(|held| held.name == *column)
                    .and_then(|held| sdm_schema::held::facts_held(table, held));
                if let (Some(held_facts), Ok(field)) =
                    (held_facts, received_schema.field_with_name(column))
                {
                    crate::big_integer::preserve_tier(held_facts, &mut source, field);
                }
                found.insert((table.name.clone(), column.clone()), source);
            }
        }
    }
    // A source whose columns hold affinities only (SQLite's) holds no type
    // a caller's must match: the old client reads its values as the
    // caller's type.
    let typed = asker
        .data()
        .is_none_or(crate::compose::DataAccess::holds_column_types);
    if typed {
        sdm_schema::held::check_source_types(held, &found)?;
    }
    Ok(sdm_schema::held::read(held.clone(), &found, false)?.by_the_source())
}

/// The facts `tables` hold of their columns, where the catalog of
/// `relation` declares each of them now as it did when they were read (its
/// type, nullability and keys): the run then reads neither the table's keys
/// nor its preview again. None where a column is gone, is declared
/// otherwise or holds no declaration, where the table projects its source,
/// and where the source's columns hold affinities rather than types
/// (SQLite's), whose values decide a column's type: the whole read then
/// says what changed. So too where a fact rests on the table's keys, which
/// its catalog's columns do not list: a column of exact numbers, read as
/// text or as a number by whether a key declares it, and one kept free of
/// nulls by a key rather than by `NOT NULL`. A catalog that cannot be read
/// is refused as the whole read refuses it.
async fn unchanged(
    asker: &Asker,
    relation: &Relation,
    tables: &[&HeldTable],
) -> Result<Option<Vec<((String, String), SourceFacts)>>, CoreError> {
    let typed = asker
        .data()
        .is_none_or(crate::compose::DataAccess::holds_column_types);
    if !typed || relation.is_derived() || tables.iter().any(|t| !t.calculated_columns.is_empty()) {
        return Ok(None);
    }
    let mut kept = Vec::new();
    for table in tables {
        for column in &table.columns {
            let Some(facts) = sdm_schema::held::facts_held(table, column)
                .filter(|facts| facts.catalog.is_some() && facts.exact_number.is_none())
            else {
                return Ok(None);
            };
            kept.push(((table.name.clone(), column.name.clone()), facts.clone()));
        }
    }
    let declared = crate::discover::catalog(asker, relation).await?;
    let same = kept.iter().all(|((_, name), facts)| {
        declared.iter().any(|c| {
            c.name == *name
                && facts.catalog.as_ref() == Some(&CatalogDeclaration::from(c))
                && (facts.nullable || c.not_null)
        })
    });
    Ok(same.then_some(kept))
}

/// The refusal of `table.column`, a column of the schema that the source's
/// `relation` does not hold (the owner's item 1).
fn not_in_source(table: &str, column: &str, relation: &Relation) -> CoreError {
    CoreError::new(
        Sentence::ColumnNotInSource,
        "a column of the schema is not one its source holds",
    )
    .with_field("field", Detail::text("schema"))
    .with_field("table", Detail::text(table))
    .with_field("column", Detail::text(column))
    .with_field(
        "source",
        Detail::List(relation.source.iter().cloned().map(Scalar::Utf8).collect()),
    )
}

/// The catalog's answer to `request`, a `describe`: fetched, admitted,
/// then read by the run's data layer.
pub(crate) async fn describe(
    asker: &Asker,
    request: DataRequest,
) -> Result<CatalogAnswer, CoreError> {
    let data = ask(asker, request.clone()).await?;
    asker.read(&request, &data)
}

async fn describe_vec(
    asker: &Asker,
    requests: Vec<DataRequest>,
) -> Result<Vec<CatalogAnswer>, CoreError> {
    let answers = ask_all_vec(asker, requests.clone()).await?;
    requests
        .iter()
        .zip(&answers)
        .map(|(request, data)| asker.read(request, data))
        .collect()
}

/// The refusal of a catalog answer the data layer read as another part
/// than the one asked for.
pub(crate) fn another_part() -> CoreError {
    internal("the data layer read another part of the catalog than was asked for")
}

pub(crate) fn table_names(answer: CatalogAnswer) -> Result<Vec<String>, CoreError> {
    match answer {
        CatalogAnswer::Tables(names) => Ok(names),
        _ => Err(another_part()),
    }
}

fn foreign_keys(answer: CatalogAnswer) -> Result<Vec<CatalogForeignKey>, CoreError> {
    match answer {
        CatalogAnswer::ForeignKeys(keys) => Ok(keys),
        _ => Err(another_part()),
    }
}

pub(crate) async fn ask_all_vec(
    asker: &Asker,
    requests: Vec<DataRequest>,
) -> Result<Vec<ArrowData>, CoreError> {
    let names: Vec<&'static str> = requests.iter().map(DataRequest::name).collect();
    replies(asker, requests)
        .await?
        .into_iter()
        .zip(names)
        .map(|(reply, name)| data(reply, name))
        .collect()
}

/// The replies to `requests`, asked together in one step, in order, a
/// provider's failure among them as it failed: for a step that reads what
/// the failure says (`Asker::failure`).
pub(crate) async fn replies(
    asker: &Asker,
    requests: Vec<DataRequest>,
) -> Result<Vec<Reply>, CoreError> {
    let asks = requests
        .into_iter()
        .map(|request| asker.fetch(request))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Together::new(asks).await)
}

/// The data a fetch's reply holds, or the provider's error naming the
/// request it failed (`request`, its name: never the driver's text, H17),
/// so no provider error leaves the core saying nothing of where it failed.
pub(crate) fn data(reply: Reply, request: &'static str) -> Result<ArrowData, CoreError> {
    match reply {
        Reply::Fetch(FetchResult::Data(data)) => Ok(data),
        Reply::Fetch(FetchResult::Refused(error)) => Err(error),
        Reply::Fetch(FetchResult::Error(error)) => {
            Err(CoreError::provider(&error).with_field("request", Detail::text(request)))
        }
        Reply::Model(_) => Err(internal("a fetch was answered by the model")),
        // The run reads a provider's pages as one answer before it reaches
        // the body.
        Reply::Fetch(FetchResult::Page { .. }) => Err(internal("a page reached the body")),
    }
}

/// Requests awaited together: each is asked at the first poll, so they make
/// one step, and the answers come back in the order asked.
struct Together {
    asks: Vec<Option<Ask>>,
    answers: Vec<Option<Reply>>,
}

impl Together {
    fn new(asks: Vec<Ask>) -> Self {
        let answers = asks.iter().map(|_| None).collect();
        Together {
            asks: asks.into_iter().map(Some).collect(),
            answers,
        }
    }
}

impl Future for Together {
    type Output = Vec<Reply>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Vec<Reply>> {
        let this = self.get_mut();
        for (slot, answer) in this.asks.iter_mut().zip(this.answers.iter_mut()) {
            if let Some(ask) = slot
                && let Poll::Ready(reply) = Pin::new(ask).poll(cx)
            {
                *answer = Some(reply);
                *slot = None;
            }
        }
        if this.asks.iter().any(Option::is_some) {
            return Poll::Pending;
        }
        Poll::Ready(this.answers.iter_mut().filter_map(Option::take).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::{KeyShape, key_labels, unsayable};

    /// A key holding a column the reference leaves out (`items."i.d"`)
    /// takes no place: the keys after it are numbered as the reference
    /// numbers them, and it is counted under a label past theirs.
    #[test]
    fn a_key_the_reference_leaves_out_takes_no_place_among_the_labels() {
        let shape = |keyed, asked, unsayable| KeyShape {
            keyed,
            asked,
            unsayable,
        };
        assert!(unsayable("i.d") && unsayable("a`b") && unsayable("a\nb"));
        assert!(!unsayable("item_id"));
        // buys (enforced), items ("i.d", not enforced), orders, users.
        let tables = [
            shape(true, false, false),
            shape(true, true, true),
            shape(true, true, false),
            shape(true, true, false),
        ];
        assert_eq!(key_labels(&tables), [(2, 1), (3, 2), (1, 3)]);
        // Without such a key, each table's place among the keyed, as before.
        let plain = [
            shape(true, false, false),
            shape(false, false, false),
            shape(true, true, false),
            shape(true, true, false),
        ];
        assert_eq!(key_labels(&plain), [(2, 1), (3, 2)]);
    }

    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray};
    use arrow_schema::{DataType, Field, Schema, TimeUnit};
    use sdm_contract::ErrorCode;

    use super::{ArrowData, check_ranges};
    use crate::discover::falls_back;

    fn stamp() -> DataType {
        DataType::Timestamp(TimeUnit::Microsecond, None)
    }

    /// Data of one row (or `rows` rows), each column given as its type
    /// and a value of it.
    fn data(columns: &[(&str, DataType)], rows: usize, null_count: bool) -> ArrowData {
        let schema = Arc::new(Schema::new(
            columns
                .iter()
                .map(|(name, t)| Field::new(*name, t.clone(), true))
                .collect::<Vec<_>>(),
        ));
        let arrays: Vec<ArrayRef> = columns
            .iter()
            .enumerate()
            .map(|(at, (_, t))| -> ArrayRef {
                match t {
                    DataType::Int64 if null_count && at == 0 => {
                        Arc::new(Int64Array::from(vec![None::<i64>; rows]))
                    }
                    DataType::Int64 => Arc::new(Int64Array::from(vec![3; rows])),
                    DataType::Utf8 => Arc::new(StringArray::from(vec!["x"; rows])),
                    _ => Arc::new(TimestampMicrosecondArray::from(vec![0; rows])),
                }
            })
            .collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), arrays).unwrap();
        ArrowData::new(schema, vec![batch])
    }

    fn preview() -> ArrowData {
        data(&[("id", DataType::Int64), ("ts", stamp())], 2, false)
    }

    fn mismatch(read: &ArrowData) -> bool {
        check_ranges(read, &["ts".to_owned()], &preview(), 1)
            .is_err_and(|err| err.code == ErrorCode::ProviderSchemaMismatch)
    }

    #[test]
    fn the_column_ranges_are_held_to_their_shape() {
        // The control: the rows, then the column's low, high and count.
        let good = [
            ("n", DataType::Int64),
            ("lo", stamp()),
            ("hi", stamp()),
            ("c", DataType::Int64),
        ];
        assert!(check_ranges(&data(&good, 1, false), &["ts".to_owned()], &preview(), 1).is_ok());
        // Seeded faults, each refused: no row or two; a column missing or
        // one more; a count null or of another type; a range of another
        // type than the preview's.
        assert!(mismatch(&data(&good, 0, false)));
        assert!(mismatch(&data(&good, 2, false)));
        assert!(mismatch(&data(&good[..3], 1, false)));
        let mut more = good.to_vec();
        more.push(("x", DataType::Int64));
        assert!(mismatch(&data(&more, 1, false)));
        assert!(mismatch(&data(&good, 1, true)));
        let mut retyped = good.to_vec();
        retyped[3] = ("c", DataType::Utf8);
        assert!(mismatch(&data(&retyped, 1, false)));
        let mut retyped = good.to_vec();
        retyped[0] = ("n", stamp());
        assert!(mismatch(&data(&retyped, 1, false)));
        let mut text = good.to_vec();
        text[1] = ("lo", DataType::Utf8);
        assert!(mismatch(&data(&text, 1, false)));
    }

    #[test]
    fn only_a_provider_s_failure_or_an_undeclared_request_falls_back() {
        use sdm_contract::{CoreError, Detail, Sentence};
        let error = |sentence| CoreError::new(sentence, "x");
        assert!(falls_back(&error(Sentence::ProviderFailed)));
        let ranges =
            |sentence| error(sentence).with_field("request", Detail::text("column_ranges"));
        assert!(falls_back(&ranges(Sentence::Undeclared)));
        assert!(!falls_back(&ranges(Sentence::FallbackLimit)));
        // Another request undeclared, a rule not ported, a plan's refusal,
        // a mismatch and an internal error stay the core's.
        let other = error(Sentence::Undeclared).with_field("request", Detail::text("preview"));
        assert!(!falls_back(&other));
        let rule = error(Sentence::NotYetDescribe).with_field("rule", Detail::text("column_type"));
        assert!(!falls_back(&rule));
        assert!(!falls_back(&error(Sentence::DataRequestRefused)));
        assert!(!falls_back(&error(Sentence::ProviderSchemaMismatch)));
        assert!(!falls_back(&error(Sentence::Internal)));
    }
}
