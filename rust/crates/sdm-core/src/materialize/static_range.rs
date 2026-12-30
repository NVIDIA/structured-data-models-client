// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit per-entity outcomes use full event rows and the shared SUM reducer.
//! No graph walk, derived feature, target column or inferred range relationship.

use super::*;
use crate::run::{Attachments, Run};
use arrow_array::{Date64Array, Float32Array, StringArray};
use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
use jiff::tz::TimeZone;
use sdm_contract::examples::ExampleSource;
use sdm_contract::ops::{DescribedColumn, DescribedTable};
use sdm_contract::static_range::{Overlap, RangeBounds, StaticRangeCall, StaticRangeLabels};
use sdm_engine::time::{Span, Zones, localize};

fn invalid(field: &str, reason: &str) -> CoreError {
    CoreError::new(Sentence::LabelsInvalid, reason)
        .with_field("field", Detail::text(field))
        .with_field("reason", Detail::text(reason))
}

fn exceeded(which: &str, most: u64) -> CoreError {
    CoreError::new(
        Sentence::NotYetMaterialize,
        "static range labels exceed the read budget",
    )
    .with_field("operation", Detail::text("static_range_labels"))
    .with_field("rule", Detail::text("static_range_limit"))
    .with_field("limit", Detail::text(which))
    .with_field("most", Detail::Scalar(Scalar::UInt64(most)))
}

pub(crate) fn start(
    root: &crate::compose::CompositionRoot,
    request: StaticRangeLabels,
    attachments: Attachments,
    facts: HostFacts,
    zones: Arc<dyn Zones>,
) -> Result<Run, CoreError> {
    match &request.source {
        ExampleSource::Sql { provider, .. } => {
            let data = root
                .data_access(provider)?
                .reading_text_by(crate::describe::text_reader(&facts)?);
            Ok(Run::with_data(data, move |asker| async move {
                run(asker, request, attachments, facts, zones).await
            }))
        }
        ExampleSource::Frames { .. } => Ok(Run::new(move |asker| async move {
            run(asker, request, attachments, facts, zones).await
        })),
    }
}

fn table<'a>(
    description: &'a SourceDescription,
    name: &str,
) -> Result<&'a DescribedTable, CoreError> {
    description
        .tables
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| invalid(name, "table is absent from the schema"))
}

fn column<'a>(table: &'a DescribedTable, name: &str) -> Result<&'a DescribedColumn, CoreError> {
    table
        .columns
        .iter()
        .find(|c| c.name == name)
        .ok_or_else(|| invalid(name, "column is absent from the table"))
}

/// Recover original key parts when frame preparation folded them for sampling.
fn key_parts(table: &DescribedTable, frames: Option<&frames::FrameGraph>) -> Vec<String> {
    if let [key] = table.primary_key.as_slice()
        && let Some(fold) = frames.and_then(|f| {
            f.folds()
                .iter()
                .find(|f| f.table == table.name && f.column == *key)
        })
    {
        return fold.parts.clone();
    }
    table.primary_key.clone()
}

async fn read(
    asker: &Asker,
    table: &DescribedTable,
    frames: Option<&frames::FrameGraph>,
    columns: &[String],
    held: u64,
    most_bytes: u64,
) -> Result<RecordBatch, CoreError> {
    if let Some(frames) = frames {
        // These are the raw columns, including rows normal sampling removes.
        // Rejecting invalid event IDs avoids silently undercounting their amounts.
        let arrays: Vec<_> = columns
            .iter()
            .map(|c| {
                frames
                    .original_time_text(&table.name, c)
                    .map_or_else(|| frames.column(&table.name, c), Ok)
            })
            .collect::<Result<_, _>>()?;
        let fields: Vec<_> = columns
            .iter()
            .zip(&arrays)
            .map(|(name, a)| ArrowField::new(name, a.data_type().clone(), true))
            .collect();
        let rows = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), arrays)
            .map_err(|_| internal("static range frame columns differ in length"))?;
        check_memory(&rows, held, most_bytes)?;
        return Ok(rows);
    }
    let max_rows = asker
        .capabilities()?
        .fallback
        .map_or(u64::MAX, |f| f.max_rows);
    let budget = Budget {
        rows: max_rows,
        bytes: most_bytes.saturating_sub(held),
        copies: 4,
        per_row: 128,
        past_rows: exceeded("max_rows", max_rows),
        past_bytes: exceeded("max_bytes", most_bytes),
    };
    // Full bounded scans make completeness explicit. No source-side predicate
    // is trusted to select or truncate the rows that contribute to a label.
    let reply = asker
        .fetch_within(
            DataRequest::Scan {
                table: table.source.clone(),
                columns: columns.to_vec(),
                filters: vec![],
                limit: max_rows.checked_add(1),
            },
            budget,
        )?
        .await;
    let rows = one_batch(&crate::describe::data(reply, "scan")?)?;
    check_memory(&rows, held, most_bytes)?;
    Ok(rows)
}

fn cost(rows: &RecordBatch) -> Result<u64, CoreError> {
    Ok(crate::memory::batch_bytes(rows)?
        .saturating_mul(4)
        .saturating_add((rows.num_rows() as u64).saturating_mul(128)))
}

fn check_memory(rows: &RecordBatch, held: u64, most: u64) -> Result<(), CoreError> {
    if cost(rows)?.saturating_add(held) > most {
        return Err(exceeded("max_bytes", most));
    }
    Ok(())
}

fn keys(
    rows: &RecordBatch,
    table: &DescribedTable,
    parts: &[String],
) -> Result<StringArray, CoreError> {
    let exact = parts
        .iter()
        .map(|p| column(table, p).map(|c| c.exact_number.is_some()))
        .collect::<Result<Vec<_>, _>>()?;
    sdm_engine::fold::encode(rows, parts, &exact)
}

fn unique_ids(
    rows: &RecordBatch,
    table: &DescribedTable,
    parts: &[String],
) -> Result<(), CoreError> {
    if parts.is_empty() {
        return Err(invalid(
            &table.name,
            "configure a stable unique primary key",
        ));
    }
    let keys = keys(rows, table, parts)?;
    let mut seen = BTreeSet::new();
    for key in keys.iter() {
        let key =
            key.ok_or_else(|| invalid(&table.name, "primary key values must not be missing"))?;
        if !seen.insert(key) {
            return Err(invalid(&table.name, "primary key values must be unique"));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Time {
    at: i64,
    calendar: bool,
    wall: Instant,
    zoned: bool,
}

fn local(wall: Instant, zone: &TimeZone, field: &str) -> Result<i64, CoreError> {
    localize(&wall.civil(0), zone)
        .map_err(|_| invalid(field, "local time is ambiguous or nonexistent in timezone"))?
        .to_count(ArrowUnit::Nanosecond, field)
}

fn scalar_time(value: &Scalar, zone: &TimeZone, field: &str) -> Result<i64, CoreError> {
    match value {
        Scalar::Date32(days) => local(Instant::from_days(*days), zone, field),
        Scalar::Timestamp {
            unit,
            zone: stored,
            value,
        } => {
            let unit = match unit {
                Unit::Us => ArrowUnit::Microsecond,
                Unit::Ns => ArrowUnit::Nanosecond,
            };
            let at = Instant::from_count(*value, unit);
            if stored.is_some() {
                at.to_count(ArrowUnit::Nanosecond, field)
            } else {
                local(at, zone, field)
            }
        }
        _ => Err(invalid(
            field,
            "confirmed coverage must be a timestamp or date",
        )),
    }
}

fn times(
    values: &ArrayRef,
    description: &DescribedColumn,
    received: Option<&DataType>,
    zone: &TimeZone,
    reader: Reader,
    zones: &dyn Zones,
) -> Result<Vec<Time>, CoreError> {
    let field = &description.name;
    let epoch = description
        .timestamp_format
        .as_deref()
        .filter(|format| matches!(*format, "s" | "ms" | "us" | "ns"));
    let mut result = Vec::with_capacity(values.len());
    for row in 0..values.len() {
        if values.is_null(row) {
            return Err(invalid(field, "range and event dates must not be missing"));
        }
        let (wall, calendar, zoned) = match values.data_type() {
            DataType::Date32 => (
                Instant::from_days(values.as_primitive::<Date32Type>().value(row)),
                true,
                false,
            ),
            DataType::Date64 => {
                let days = values
                    .as_any()
                    .downcast_ref::<Date64Array>()
                    .unwrap()
                    .value(row);
                (
                    Instant::from_count(days, ArrowUnit::Millisecond),
                    true,
                    false,
                )
            }
            DataType::Timestamp(unit, stored) => {
                let count = match unit {
                    ArrowUnit::Second => values.as_primitive::<TimestampSecondType>().value(row),
                    ArrowUnit::Millisecond => {
                        values.as_primitive::<TimestampMillisecondType>().value(row)
                    }
                    ArrowUnit::Microsecond => {
                        values.as_primitive::<TimestampMicrosecondType>().value(row)
                    }
                    ArrowUnit::Nanosecond => {
                        values.as_primitive::<TimestampNanosecondType>().value(row)
                    }
                };
                let calendar = matches!(received, Some(DataType::Date32 | DataType::Date64));
                // Frame normalization removes the physical numeric type, but
                // configured Unix epochs remain absolute instants.
                let zoned = stored.is_some()
                    || matches!(received, Some(DataType::Timestamp(_, Some(_))))
                    || (epoch.is_some() && received.is_some_and(DataType::is_numeric));
                (Instant::from_count(count, *unit), calendar, zoned)
            }
            dtype if dtype.is_numeric() && epoch.is_some() => {
                let text = arrow_cast::display::array_value_to_string(values, row)
                    .map_err(|_| invalid(field, "epoch value could not be read"))?;
                let at = sdm_engine::time::text::epoch_nanos(&text, epoch.unwrap())
                    .ok_or_else(|| invalid(field, "epoch does not match timestamp_format"))?;
                (Instant::from_count(at, ArrowUnit::Nanosecond), false, true)
            }
            DataType::Utf8 | DataType::LargeUtf8 => {
                let text = if values.data_type() == &DataType::Utf8 {
                    values.as_string::<i32>().value(row)
                } else {
                    values.as_string::<i64>().value(row)
                };
                if let Some(format) = description.timestamp_format.as_deref() {
                    let parsed = jiff::fmt::strtime::parse(format, text.trim())
                        .map_err(|_| invalid(field, "date does not match timestamp_format"))?;
                    let at = sdm_engine::time::text::formatted(text, format, zones)
                        .ok_or_else(|| invalid(field, "date does not match timestamp_format"))?;
                    (
                        Instant::from_count(at, ArrowUnit::Nanosecond),
                        parsed.hour().is_none()
                            && parsed.minute().is_none()
                            && parsed.second().is_none()
                            && parsed.subsec_nanosecond().is_none()
                            && parsed.timestamp().is_none(),
                        parsed.offset().is_some()
                            || parsed.iana_time_zone().is_some()
                            || parsed.timestamp().is_some(),
                    )
                } else {
                    let shape =
                        sdm_engine::time::text_shapes::shape(text.trim()).ok_or_else(|| {
                            invalid(field, "provide valid parsed calendar dates or timestamps")
                        })?;
                    let read = reader
                        .each(&[Some(text)])
                        .map_err(|_| invalid(field, "date is invalid"))?;
                    let at = read[0].ok_or_else(|| invalid(field, "date is invalid"))?;
                    (
                        at,
                        shape.time.is_none(),
                        shape.time.is_some_and(|t| t.zone.is_some()),
                    )
                }
            }
            _ => return Err(invalid(field, "provide calendar dates or timestamps")),
        };
        let at = if zoned {
            wall.to_count(ArrowUnit::Nanosecond, field)?
        } else {
            local(wall, zone, field)?
        };
        result.push(Time {
            at,
            calendar,
            wall,
            zoned,
        });
    }
    Ok(result)
}

fn next_day(value: Time, zone: &TimeZone, field: &str) -> Result<i64, CoreError> {
    let next = value
        .wall
        .checked_add(Span::from_nanos(DAY_NS))
        .ok_or_else(|| invalid(field, "date is outside the supported range"))?;
    local(next, zone, field)
}

fn edges(
    start: Time,
    end: Time,
    bounds: RangeBounds,
    zone: &TimeZone,
) -> Result<(i64, i64), CoreError> {
    if start.at > end.at {
        return Err(invalid("range", "start must not follow end"));
    }
    let left = matches!(bounds, RangeBounds::Both | RangeBounds::Left);
    let right = matches!(bounds, RangeBounds::Both | RangeBounds::Right);
    let lo = if left {
        start.at
    } else if start.calendar {
        next_day(start, zone, "start")?
    } else {
        start
            .at
            .checked_add(1)
            .ok_or_else(|| invalid("start", "timestamp exceeds range"))?
    };
    let hi = if !right {
        end.at
    } else if end.calendar {
        next_day(end, zone, "end")?
    } else {
        end.at
            .checked_add(1)
            .ok_or_else(|| invalid("end", "timestamp exceeds range"))?
    };
    if lo >= hi {
        return Err(invalid("range", "range bounds select an empty interval"));
    }
    Ok((lo, hi))
}

fn shown_ids(
    rows: &RecordBatch,
    table: &DescribedTable,
    parts: &[String],
    frames: Option<&frames::FrameGraph>,
) -> Result<ArrayRef, CoreError> {
    if parts.len() == 1 {
        let name = &parts[0];
        let values = named(rows, name)?;
        let received = &column(table, name)?.received;
        if matches!(received, ColumnType::Date32 | ColumnType::Timestamp { .. }) {
            let encoded: ArrayRef = Arc::new(keys(rows, table, parts)?);
            return crate::folding::unfolded_column(&encoded, &received.to_arrow());
        }
        return Ok(values.clone());
    }
    let fields = parts
        .iter()
        .map(|part| {
            let received = match frames.and_then(|f| f.identity_type(&table.name, part)) {
                Some(dtype) => ColumnType::from_arrow(part, dtype)?,
                None => column(table, part)?.received.clone(),
            };
            Ok(sdm_contract::data::field(part, received, false))
        })
        .collect::<Result<Vec<_>, CoreError>>()?;
    let dtype = ColumnType::Struct { fields };
    let encoded: ArrayRef = Arc::new(keys(rows, table, parts)?);
    sdm_request::temporal_ids::tuple_column(&encoded, &dtype)
}

async fn run(
    asker: Asker,
    request: StaticRangeLabels,
    mut attachments: Attachments,
    facts: HostFacts,
    zones: Arc<dyn Zones>,
) -> Result<OperationResult, CoreError> {
    let call: StaticRangeCall = crate::attached::take_json(&mut attachments, request.input)?;
    let zone = zones
        .zone(&call.timezone)
        .map_err(|_| invalid("timezone", "timezone is unknown"))?;
    let observed_start = scalar_time(&call.observed_start, &zone, "observed_start")?;
    let observed_end = scalar_time(&call.observed_end, &zone, "observed_end")?;
    if observed_start > observed_end {
        return Err(invalid("observed_end", "coverage end precedes start"));
    }
    let (description, frames) = match request.source {
        ExampleSource::Frames { graph } => {
            let Some(Attachment::FrameGraph(owner)) = attachments.remove(&graph) else {
                return Err(internal("range graph owner absent"));
            };
            (owner.description(), Some(owner))
        }
        ExampleSource::Sql { schema, .. } => {
            let held = crate::attached::take_json(&mut attachments, schema)?;
            let described = crate::describe::initialize(&asker, Some(&held), &facts)
                .await?
                .ok_or_else(|| internal("range source not initialized"))?;
            (described, None)
        }
    };
    let entity = table(&description, &call.entity_table)?;
    let event = table(&description, &call.event_table)?;
    let entity_parts = key_parts(entity, frames.as_ref());
    let event_parts = key_parts(event, frames.as_ref());
    if entity_parts.is_empty() || event_parts.is_empty() {
        return Err(invalid(
            "primary_key",
            "both tables require stable unique primary keys",
        ));
    }
    let mut entity_columns = entity_parts.clone();
    entity_columns.extend([
        call.entity_product_key.clone(),
        call.start_column.clone(),
        call.end_column.clone(),
    ]);
    let mut event_columns = event_parts.clone();
    event_columns.extend([
        call.event_product_key.clone(),
        call.event_time_column.clone(),
        call.amount_column.clone(),
    ]);
    entity_columns.sort();
    entity_columns.dedup();
    event_columns.sort();
    event_columns.dedup();
    for name in &entity_columns {
        column(entity, name)?;
    }
    for name in &event_columns {
        column(event, name)?;
    }
    let fallback = if frames.is_none() {
        asker.capabilities()?.fallback
    } else {
        None
    };
    let max_bytes = fallback
        .map_or(u64::MAX, |f| f.max_bytes)
        .min(asker.memory().map_or(u64::MAX, |m| m.available));
    let entities = read(
        &asker,
        entity,
        frames.as_ref(),
        &entity_columns,
        0,
        max_bytes,
    )
    .await?;
    let events = read(
        &asker,
        event,
        frames.as_ref(),
        &event_columns,
        cost(&entities)?,
        max_bytes,
    )
    .await?;
    unique_ids(&entities, entity, &entity_parts)?;
    unique_ids(&events, event, &event_parts)?;
    let entity_key = keys(
        &entities,
        entity,
        std::slice::from_ref(&call.entity_product_key),
    )?;
    let event_key = keys(
        &events,
        event,
        std::slice::from_ref(&call.event_product_key),
    )?;
    if entity_key.null_count() != 0 || event_key.null_count() != 0 {
        return Err(invalid("product_key", "product keys must not be missing"));
    }
    let product_kind = |array: &ArrayRef, field: &DescribedColumn| {
        let dtype = array.data_type();
        if dtype.is_numeric() || field.exact_number.is_some() {
            "numeric"
        } else if matches!(
            dtype,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            "text"
        } else if matches!(
            dtype,
            DataType::Date32 | DataType::Date64 | DataType::Timestamp(..)
        ) {
            "time"
        } else if *dtype == DataType::Boolean {
            "boolean"
        } else {
            "unsupported"
        }
    };
    let entity_kind = product_kind(
        named(&entities, &call.entity_product_key)?,
        column(entity, &call.entity_product_key)?,
    );
    let event_kind = product_kind(
        named(&events, &call.event_product_key)?,
        column(event, &call.event_product_key)?,
    );
    if entity_kind == "unsupported" || entity_kind != event_kind {
        return Err(invalid(
            "product_key",
            "product key columns need compatible exact types; values are not rounded or converted from text",
        ));
    }
    let reader = crate::describe::text_reader(&facts)?;
    let starts = times(
        named(&entities, &call.start_column)?,
        column(entity, &call.start_column)?,
        frames
            .as_ref()
            .and_then(|f| f.received_type(&entity.name, &call.start_column)),
        &zone,
        reader,
        zones.as_ref(),
    )?;
    let ends = times(
        named(&entities, &call.end_column)?,
        column(entity, &call.end_column)?,
        frames
            .as_ref()
            .and_then(|f| f.received_type(&entity.name, &call.end_column)),
        &zone,
        reader,
        zones.as_ref(),
    )?;
    let event_times = times(
        named(&events, &call.event_time_column)?,
        column(event, &call.event_time_column)?,
        frames
            .as_ref()
            .and_then(|f| f.received_type(&event.name, &call.event_time_column)),
        &zone,
        reader,
        zones.as_ref(),
    )?;
    let event_clock = column(event, &call.event_time_column)?;
    if frames.is_none()
        && matches!(
            event_clock.received.to_arrow(),
            DataType::Utf8 | DataType::LargeUtf8
        )
        && event_clock.timestamp_format.is_none()
        && event_times.iter().any(|time| time.zoned)
    {
        return Err(invalid(
            &call.event_time_column,
            "an offset-text event clock needs parsed timezone-aware timestamps or an explicit timestamp_format so labels and model-input cutoffs use the same clock",
        ));
    }
    // Normal materialization keeps naive event timestamps on their wall
    // clock and zoned ones on UTC. A UTC label anchor cannot safely sample
    // a non-UTC naive event clock: future outcomes could enter the context.
    if !zone
        .to_fixed_offset()
        .is_ok_and(|offset| offset.seconds() == 0)
        && event_times.iter().any(|time| !time.zoned)
    {
        return Err(invalid(
            &call.event_time_column,
            "non-UTC timezone with timezone-naive event times cannot preserve the materialization cutoff; supply parsed timezone-aware event timestamps, or normalize every time to UTC and use timezone='UTC'",
        ));
    }
    let mut products = BTreeMap::<String, usize>::new();
    let mut intervals: BTreeMap<String, Vec<(i64, i64)>> = BTreeMap::new();
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut group_of = Vec::new();
    for (row, (start, end)) in starts.iter().zip(&ends).enumerate() {
        let (lo, hi) = edges(*start, *end, call.bounds, &zone)?;
        let key = entity_key.value(row);
        let next = products.len();
        let group = *products.entry(key.to_owned()).or_insert(next);
        // Incomplete ranges contribute no target, even with invalid amounts.
        group_of.push((lo >= observed_start && hi - 1 <= observed_end).then_some(group));
        lower.push(lo);
        upper.push(hi);
        intervals.entry(key.to_owned()).or_default().push((lo, hi));
    }
    if call.overlap == Overlap::Reject {
        for spans in intervals.values_mut() {
            spans.sort_unstable();
            if spans.windows(2).any(|w| w[0].1 > w[1].0) {
                return Err(invalid(
                    "overlap",
                    "periods for the same product overlap; use overlap='each' to count a sale in each matching period",
                ));
            }
        }
    }
    let groups_count = products.len();
    // One group per product avoids duplicating event storage for overlapping periods.
    let mut seed_groups: Vec<Vec<usize>> = (0..groups_count).map(|g| vec![g]).collect();
    seed_groups.push(vec![]);
    let seed_of: Vec<_> = event_key
        .iter()
        .map(|k| {
            k.and_then(|k| products.get(k).copied())
                .unwrap_or(groups_count)
        })
        .collect();
    let times: Vec<_> = event_times.iter().map(|t| t.at).collect();
    let groups = labels::Groups::new(&times, &seed_of, &seed_groups, &group_of, groups_count)?;
    // Shared aggregation windows use (start,end]; convert the explicit [lo,hi) exactly.
    let left: Vec<_> = lower
        .iter()
        .map(|t| {
            t.checked_sub(1)
                .ok_or_else(|| invalid("start", "timestamp exceeds range"))
        })
        .collect::<Result<_, _>>()?;
    let right: Vec<_> = upper.iter().map(|t| t - 1).collect();
    let bounds = labels::Bounds {
        starts: Some(&left),
        ends: &right,
    };
    let values = label_values(named(&events, &call.amount_column)?)?;
    check_amounts(
        &call.event_table,
        &call.amount_column,
        &values,
        &groups,
        bounds,
        labels::Kept::Every,
    )?;
    let total = labels::fold(
        labels::Aggregation::Sum,
        &groups,
        &values,
        bounds,
        labels::Kept::Every,
    )?;
    let missing_values = labels::Values::Int(match &values {
        labels::Values::Float(values) => values
            .iter()
            .map(|v| Some(i64::from(v.is_none_or(|v| v.is_nan()))))
            .collect(),
        labels::Values::Int(values) => values
            .iter()
            .map(|v| Some(i64::from(v.is_none())))
            .collect(),
        labels::Values::Decimal { values, .. } => values
            .iter()
            .map(|v| Some(i64::from(v.is_none())))
            .collect(),
        labels::Values::Ones(n) => vec![Some(0); *n],
    });
    let absent = labels::fold(
        labels::Aggregation::Sum,
        &groups,
        &missing_values,
        bounds,
        labels::Kept::Every,
    )?;
    let mut kept = Vec::new();
    let mut incomplete = 0;
    let mut missing = 0;
    for row in 0..entities.num_rows() {
        if lower[row] < observed_start || right[row] > observed_end {
            incomplete += 1;
        } else if absent.values[row] > 0.0 {
            missing += 1;
        } else {
            kept.push(row);
        }
    }
    for (counted, sentence) in [
        (incomplete, Sentence::StaticRangeIncomplete),
        (missing, Sentence::StaticRangeMissingAmounts),
    ] {
        if counted != 0 {
            asker.warn(
                CoreWarning::new(sentence, "static range labels exclude incomplete outcomes")
                    .with_field("count", count(counted))
                    .with_field("table", Detail::text(&call.entity_table)),
            );
        }
    }
    let ids = shown_ids(&entities, entity, &entity_parts, frames.as_ref())?;
    let positions = take_indices(&kept);
    let ids = arrow_select::take::take(ids.as_ref(), positions.as_ref(), None)
        .map_err(|_| internal("range label IDs cannot be selected"))?;
    let anchors: ArrayRef = Arc::new(TimestampNanosecondArray::from(
        kept.iter().map(|i| left[*i]).collect::<Vec<_>>(),
    ));
    let targets: ArrayRef = Arc::new(Float32Array::from(
        kept.iter().map(|i| total.values[*i]).collect::<Vec<_>>(),
    ));
    let fields = vec![
        ArrowField::new("ENTITY", ids.data_type().clone(), false),
        ArrowField::new("ANCHOR_TIMESTAMP", anchors.data_type().clone(), false),
        ArrowField::new("TARGET", DataType::Float32, false),
    ];
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(fields)),
        vec![ids, anchors, targets],
    )
    .map_err(|_| internal("range labels do not align"))?;
    super::label_query::finish(&asker, ArrowData::new(batch.schema(), vec![batch]))
}
