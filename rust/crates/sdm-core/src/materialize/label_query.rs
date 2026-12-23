// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production ground-truth extraction. No request payload or neighbor walk.
use super::*;
use arrow_array::{
    BooleanArray, Float32Array, Float64Array, Int64Array, ListArray, StringArray, UInt64Array,
};
use arrow_buffer::{OffsetBuffer, ScalarBuffer};
use arrow_schema::Field as ArrowField;
use sdm_contract::RefusalReason;
use sdm_contract::question::Question;

/// Only label inputs: no model options, request state, neighbors or scoring rows.
pub(crate) struct Inputs {
    pub frames: Option<frames::FrameGraph>,
    pub description: SourceDescription,
    pub query: Question,
    pub pending: Option<sdm_contract::ops::HeldSchema>,
    pub types: sdm_schema::assemble::HostTypes,
    pub facts: HostFacts,
    pub zones: Arc<dyn sdm_engine::time::Zones>,
    pub anchor_time: Option<Scalar>,
    pub accuracy_coverage: Option<serde_json::Value>,
    pub anchor_entity: bool,
    pub seed: Option<Seed>,
    pub unseeded: bool,
    pub source: String,
}

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Options {
    pub size: u64,
    pub max_iterations: u64,
}

pub(crate) fn source(
    root: &crate::compose::CompositionRoot,
    request: sdm_contract::labels::LabelsSource,
    mut attachments: crate::run::Attachments,
    facts: HostFacts,
    zones: Arc<dyn sdm_engine::time::Zones>,
) -> Result<crate::run::Run, CoreError> {
    let held: sdm_contract::ops::HeldSchema =
        crate::attached::take_json(&mut attachments, request.schema)?;
    let call: sdm_contract::labels::LabelsCall =
        crate::attached::take_json(&mut attachments, request.input)?;
    let access = root
        .data_access(&request.provider)?
        .reading_text_by(crate::describe::text_reader(&facts)?);
    Ok(crate::run::Run::with_data(
        access,
        move |asker| async move {
            let source_tables = asker
                .data()
                .is_some_and(crate::compose::DataAccess::reads_a_source);
            let lacking = !sdm_schema::held::lacking_facts(&held).is_empty();
            let read = sdm_schema::held::read(held.clone(), &BTreeMap::new(), lacking)?;
            meanings_carried(&read.description, Some(&read.types))?;
            sdm_schema::assemble::check_links(&read.description, &read.types)?;
            let description = read.by_the_source();
            for table in &description.tables {
                asker.guard_held(
                    &table.source,
                    table
                        .columns
                        .iter()
                        .map(|column| column.name.clone())
                        .collect(),
                );
            }
            let inputs = Inputs {
                frames: None,
                description,
                query: call.query,
                pending: (source_tables || lacking).then_some(held),
                types: read.types,
                facts,
                zones,
                anchor_time: call.anchor_time,
                accuracy_coverage: call.accuracy_coverage,
                anchor_entity: call.anchor_entity,
                seed: call.seed,
                unseeded: call.unseeded,
                source: "labels".into(),
            };
            let rows = extract(
                &asker,
                inputs,
                Options {
                    size: call.size,
                    max_iterations: call.max_iterations,
                },
            )
            .await?;
            finish(&asker, rows)
        },
    ))
}

/// A date as frames hold it: the timestamp of its midnight, in
/// nanoseconds, of no zone.
fn midnight_type() -> DataType {
    DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, None)
}

pub(crate) fn finish(asker: &Asker, rows: ArrowData) -> Result<OperationResult, CoreError> {
    let data = asker.attach(crate::run::Attachment::Arrow(rows))?;
    Ok(OperationResult::Labels(sdm_contract::labels::LabelRows {
        data,
    }))
}

fn invalid_option(field: &str, message: &str) -> CoreError {
    CoreError::new(Sentence::LabelsInvalid, message)
        .with_field("field", Detail::text(field))
        .with_field("reason", Detail::text(message))
}

/// Warns `sentence`, naming each of `times` (nanoseconds) as `materialize`
/// names an anchor's times.
fn warn_times<const N: usize>(
    asker: &Asker,
    sentence: Sentence,
    message: &str,
    times: [(&str, i64); N],
) {
    asker.warn(
        CoreWarning::new(sentence, message).with_fields(times.map(|(name, value)| {
            let at = Scalar::Timestamp {
                unit: Unit::Ns,
                zone: None,
                value,
            };
            (name, Detail::Scalar(at))
        })),
    );
}

pub(crate) async fn extract(
    asker: &Asker,
    mut inputs: Inputs,
    options: Options,
) -> Result<ArrowData, CoreError> {
    if options.max_iterations == 0 {
        return Err(invalid_option(
            "max_iterations",
            "max_iterations must be positive",
        ));
    }
    let size = usize::try_from(options.size)
        .map_err(|_| invalid_option("size", "size exceeds this platform"))?;
    let trials = options
        .size
        .checked_mul(options.max_iterations)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid_option("size", "size times max_iterations exceeds this platform"))?;
    let mut frames = inputs.frames.clone();
    let mut memo = Memo {
        asker,
        memo: SamplerMemo {
            source: inputs.source.clone(),
            ..SamplerMemo::default()
        },
    };
    consistent(&mut inputs.description, &inputs.types)?;
    if let Some(located) =
        crate::describe::initialize(asker, inputs.pending.as_ref(), &inputs.facts).await?
    {
        inputs.description = located;
        sdm_schema::assemble::mark_keys(&mut inputs.description);
    }
    kept_checks(&inputs.description)?;
    super::date_keys::validate(asker, &inputs.description, frames.as_ref()).await?;
    let reader = crate::describe::text_reader(&inputs.facts)?;
    super::composite::prepare(asker, &inputs.description, frames.as_ref(), &reader).await?;
    // Each table with no date of its own, dated for this query by the row
    // its windows' `ON` reads through links.
    if let Some(timed) = super::clock::timed(
        &inputs.description,
        frames.as_ref(),
        &inputs.query,
        &inputs.facts,
        &*inputs.zones,
    )? {
        match &frames {
            None => inputs.description = timed,
            Some(graph) => {
                let times = Times::for_frames(crate::describe::text_reader(&inputs.facts)?);
                let (graph, description) = graph.timed(asker, &times, &timed)?;
                times.warn_far(asker);
                frames = Some(graph);
                inputs.description = description;
            }
        }
    }
    // Each key of several columns folded into one hidden column, which
    // every read of a source folds alike (`composite-keys.md`). A part the
    // source stores as text, and the run reads as a time, is folded as that
    // time. A key of one column holding a declared time as text is read by
    // key sets of times. A frame graph's description was folded as the
    // graph was prepared.
    let mut folds = match &frames {
        Some(frames) => frames.folds().to_vec(),
        None => {
            super::derived::validate_paths(asker, &inputs.description).await?;
            let folded = sdm_schema::fold::operational(&inputs.description);
            let reader = crate::describe::text_reader(&inputs.facts)?;
            let utc = asker.capabilities()?.text_times == Some(TextTimes::ClientRules);
            asker.fold(
                crate::folding::Folds::new(&folded.folds, &folded.description)
                    .times_of(
                        &folded.description,
                        &crate::folding::timed_keys(&folded.folds, &folded.description),
                        reader,
                        utc,
                    )
                    .with_time_keys(&folded.description, reader, utc),
            );
            inputs.description = folded.description;
            folded.folds
        }
    };
    let derived_times = if frames.is_none() {
        let (operational, derived) = super::derived::operational(asker, &inputs.description)?;
        inputs.description = operational;
        derived
    } else {
        Vec::new()
    };
    // Each table of the source whose key repeats, kept to one row a key;
    // each whose time column is empty in some rows, read without them.
    if frames.is_none() {
        crate::kept::keep_first_of(asker, &inputs.description, &folds, &derived_times);
        crate::kept::drop_undated(asker, &inputs.description, &derived_times);
    }
    let mut graph = match &frames {
        Some(frame) => frame.graph(),
        None => Graph::new(&inputs.description)?,
    };
    let profile = Profile::resolve(&ProfileSpec {
        name: ProfileName::Relational,
        model: None,
        capabilities: Default::default(),
    });
    let mut schema = sdm_schema::graph::from_description(&inputs.description)?;
    schema.folds = folds.clone();
    let validation = crate::pql::resolve(
        &inputs.query,
        &schema,
        &profile,
        &inputs.facts,
        &*inputs.zones,
    )?;
    // A key of several columns the entity names, in declared order.
    let composite_parts = validation.entity_parts();
    let mut value_tables =
        values::tables(validation.plan.as_ref().map_or(&[], |p| &p.tables), &folds);
    // A group whose membership rows the source serves is read through them.
    if frames.is_none() {
        values::serve(
            &mut value_tables,
            &graph,
            asker,
            &inputs.description,
            &folds,
        )
        .await?;
    }
    let served = value_tables.iter().any(|t| t.served);
    // A table of several columns' combinations is read by the column they
    // fold into, as a key of several columns is.
    let value_folds = values::folds(&value_tables);
    // The parts read as times from a source's text: of each key of several
    // columns, then of each group's.
    let mut timed = crate::folding::timed_keys(&folds, &inputs.description);
    timed.extend(values::timed_parts(&value_tables, &graph, &folds));
    let combined = !value_folds.is_empty();
    if combined {
        folds.extend(value_folds.iter().cloned());
        schema.folds.extend(value_folds);
    }
    let validation = validation.for_engine(&schema);
    for warning in &validation.warnings {
        asker.warn(warning.clone());
    }
    let validated = validation
        .query
        .as_ref()
        .ok_or_else(|| unresolved(&inputs.query.text, &validation.diagnostics))?;
    if validation.ranking.is_some() {
        return Err(not_yet("ranking_labels"));
    }
    let forecast_steps = validation.steps.as_ref().map_or(1, |v| v.count);
    let selected_ids = validated.entity_ids.clone();
    // Forecast labels evaluate the original target at successive anchors.
    // Only the orchestration marker changes; retain target conditions and IDs.
    let mut target_query = validated.clone();
    if validation.steps.is_some() {
        target_query.problem_type = None;
        target_query.num_forecasts = 1;
    }
    let plan = validation
        .plan
        .clone()
        .ok_or_else(|| internal("an accepted query has no plan"))?;
    let pushdown = frames.is_none()
        && asker.capabilities()?.grouped_relations
        && !super::values_drop_rows(asker, &graph, &value_tables);
    let parts = pushdown && asker.capabilities()?.grouped_parts;
    let grouped = values::add(&mut graph, &value_tables, pushdown, parts, frames.as_ref())?;
    // Each key of several columns' combinations read from a source, as
    // `one` registers them.
    if (combined || served) && frames.is_none() {
        let reader = crate::describe::text_reader(&inputs.facts)?;
        let utc = asker.capabilities()?.text_times == Some(TextTimes::ClientRules);
        let mut read = crate::folding::Folds::new(&folds, &inputs.description)
            .times_of(&inputs.description, &timed, reader, utc)
            .with_time_keys(&inputs.description, reader, utc);
        for pushed in values::pushed_folds(&value_tables, &grouped, &graph) {
            read = read.with_column(
                &pushed.source,
                &pushed.column,
                &pushed.parts,
                &pushed.exact,
                &pushed.types,
            );
        }
        for pushed in values::member_folds(&value_tables, &graph)? {
            read = read.with_column(
                &pushed.source,
                &pushed.column,
                &pushed.parts,
                &pushed.exact,
                &pushed.types,
            );
        }
        asker.fold(read);
    }
    let asked = asked(&target_query, &plan)?;
    let scoring = inputs
        .accuracy_coverage
        .as_ref()
        .filter(|_| !asked.every_windowed().is_empty())
        .map(|value| coverage::Coverage::for_accuracy(value, &graph))
        .transpose()?;
    if let Some(entity) = graph.table(&asked.entity_table) {
        asker.scores_entities_of(&entity.source);
    }
    for warning in super::routes::read_as_now(&asked, &plan) {
        asker.warn(warning);
    }
    super::lookups::validate(
        asker,
        inputs.frames.as_ref(),
        &graph,
        &inputs.description,
        &plan.references,
        &super::routed_links(&plan),
        &super::climbed(&asked.target),
    )
    .await?;
    super::relationships::warn_unlinked(
        asker,
        &inputs.description,
        inputs.frames.as_ref(),
        &super::routed_links(&plan),
        &reader,
    )
    .await?;
    let entity = graph
        .table(&asked.entity_table)
        .ok_or_else(|| internal("labels entity absent"))?;
    let key = entity
        .primary_key
        .as_deref()
        .filter(|key| *key == asked.entity_column)
        .ok_or_else(|| not_yet("entity_key"))?;
    let seed = match inputs.seed {
        Some(seed) => seed,
        None if inputs.unseeded => {
            Seed::from(u128::from(fresh_seed(&inputs.facts.now, u32::MAX as u64)))
        }
        None => Seed::from(DEFAULT_SEED),
    };
    if seed.is_negative() {
        return Err(invalid_option("random_seed", "seed must be nonnegative"));
    }
    let entropy = Entropy::from_hex(seed.magnitude_hex())
        .ok_or_else(|| invalid_option("random_seed", "invalid seed"))?;
    let seed_value = seed_scalar(&seed)?;
    if inputs.anchor_entity && asked.range.is_some() {
        return Err(invalid_option(
            "anchor_time",
            "entity anchors require a static target",
        ));
    }
    if inputs.anchor_entity && entity.time_column.is_none() {
        return Err(invalid_option(
            "anchor_time",
            "entity anchors require a time column",
        ));
    }
    let composite = if composite_parts.is_empty() {
        None
    } else {
        // A table of combinations holds none with a missing part.
        if validated.value_entity.is_none() {
            super::composite::validate(asker, entity, frames.as_ref(), &composite_parts).await?;
        }
        Some(super::identity::composite_type(
            entity,
            frames.as_ref(),
            &composite_parts,
        )?)
    };
    if size == 0 {
        let key_type = match (
            &composite,
            value_tables
                .iter()
                .find(|table| table.name == entity.name)
                .and_then(|table| table.columns.last()),
        ) {
            (Some(tuple), _) => tuple.to_arrow(),
            (None, Some(column)) => {
                match column_type(&graph, frames.as_ref(), &column.table, &column.column)? {
                    DataType::List(field) | DataType::LargeList(field) => field.data_type().clone(),
                    // A table of dates gives each as frames hold it.
                    DataType::Date32 => midnight_type(),
                    dtype => dtype,
                }
            }
            (None, None) => column_type(&graph, frames.as_ref(), &entity.name, key)?,
        };
        let output_type = target_type(&asked, &plan, &graph, frames.as_ref())?;
        return result(
            arrow_array::new_empty_array(&key_type),
            vec![],
            arrow_array::new_empty_array(&output_type),
        );
    }
    let mut times = Times::new(
        crate::describe::text_reader(&inputs.facts)?,
        if frames.is_some() {
            Some(TextTimes::ValueByValue)
        } else {
            asker.capabilities()?.text_times
        },
        &memo.memo,
    );
    times.frames = frames.clone();
    times.text_utc |= frames.is_some();
    times.name_routes(&graph);
    super::derived::register(asker, &graph, &times, &derived_times)?;
    super::derived::warn_unread(asker, &graph, &times, frames.is_none()).await?;
    super::filter_values::Checks::collect(validated)
        .validate(asker, frames.as_ref(), &graph, &plan)
        .await?;
    let values = if value_tables.is_empty() {
        None
    } else {
        let built = values::build(
            asker,
            frames.as_ref(),
            &graph,
            &times,
            &value_tables,
            &grouped,
        )
        .await?;
        if built.frames.is_some() {
            frames.clone_from(&built.frames);
            times.frames = frames.clone();
        }
        let mut counting = Vec::new();
        asked.target.windowed(&mut counting);
        let counted: Vec<String> = counting.iter().map(|w| w.table.clone()).collect();
        for table in &built.built {
            table.warn(asker, &graph, &counted);
        }
        Some(built)
    };
    let key_type = column_type(&graph, frames.as_ref(), &entity.name, key)?;
    let output_type = target_type(&asked, &plan, &graph, frames.as_ref())?;
    if frames.is_none() {
        sampling_capabilities(asker)?;
        if asker.capabilities()?.sample_rows {
            table_rows(&mut memo, std::slice::from_ref(entity)).await?;
        }
    }
    let mut windows = Vec::new();
    asked.target.windowed(&mut windows);
    let target_fetches = fetches(&graph, &asked.entity_table, &windows, &plan)?;
    let all_fetches = fetches(&graph, &asked.entity_table, &asked.every_windowed(), &plan)?;
    let bounded: Vec<&Table> = if target_fetches.is_empty() {
        graph
            .tables
            .iter()
            .filter(|t| t.time_column.is_some())
            .collect()
    } else {
        // Bounded by each table's own time: `ON` sets only the window.
        target_fetches
            .iter()
            .filter_map(|f| graph.table(&f.table.name))
            .collect()
    };
    let span = asked.range.map(|range| {
        (
            Offset::of(range.start.unwrap_or(0), range.unit),
            Offset::of(range.end, range.unit),
        )
    });
    let confirmed = scoring.as_ref().is_some_and(|c| c.known(&asked));
    let bounds = if inputs.anchor_entity || bounded.is_empty() || confirmed {
        None
    } else {
        let read = time_bounds(&mut memo, &times, &bounded).await?;
        Some(super::dated(asker, &times, &bounded, read).await?)
    };
    let explicit_anchor = inputs.anchor_time.is_some();
    let anchor = match inputs.anchor_time {
        Some(Scalar::Timestamp {
            unit: Unit::Ns,
            value,
            ..
        }) => value,
        Some(Scalar::Timestamp {
            unit: Unit::Us,
            value,
            ..
        }) => value
            .checked_mul(1000)
            .ok_or_else(|| sample::out_of_range("anchor_time"))?,
        Some(_) => {
            return Err(invalid_option(
                "anchor_time",
                "anchor_time must be a timestamp",
            ));
        }
        // Confirmed intervals set the upper bound, even if the last period was quiet.
        None if confirmed => i64::MAX,
        None => {
            // Far enough back that every window a label reads, nested ones
            // too, ends inside the data.
            let latest = bounds.as_ref().map_or(TIME_MIN, |b| b.max);
            match asked.reach {
                Some(end) => Offset {
                    count: end
                        .count
                        .checked_mul(
                            i64::try_from(forecast_steps)
                                .map_err(|_| sample::out_of_range("anchor_time"))?,
                        )
                        .ok_or_else(|| sample::out_of_range("anchor_time"))?,
                    unit: end.unit,
                }
                .negated()
                .add_to(latest, "anchor_time")?,
                None => latest,
            }
        }
    };
    let anchor = match scoring {
        Some(coverage) => coverage.scoring_anchor(asker, &asked, anchor, explicit_anchor)?,
        None => anchor,
    };
    // No history before the data starts: `materialize`'s reason for the
    // same anchor (`anchor_before_data`).
    if bounds.as_ref().is_some_and(|b| anchor < b.min) {
        return Err(
            invalid_option("anchor_time", "anchor precedes available data")
                .with_refusal_reason(Some(RefusalReason::NotEnoughHistory)),
        );
    }
    // An anchor after the data: `materialize`'s warning of the same anchor
    // (`anchor_after_data`).
    let after_data = bounds
        .as_ref()
        .filter(|b| i128::from(anchor) > i128::from(b.max) + DAY_NS);
    if let Some(b) = after_data {
        warn_times(
            asker,
            Sentence::AnchorAfterData,
            "the anchor time is after the data",
            [("anchor", anchor), ("latest", b.max)],
        );
    }
    let mut columns = BTreeSet::from([key.to_owned()]);
    if let Some(time) = &entity.time_column {
        columns.insert(time.clone());
    }
    if let Some(end) = &entity.end_time_column {
        columns.insert(end.clone());
    }
    asked.target.entity_columns(&mut columns);
    for shape in &asked.choosing {
        shape.entity_columns(&mut columns);
    }
    // The columns of other tables the target and the entity filter read on
    // the entity's row, each read along its reference's path for the rows
    // drawn, from the entity's column the path starts from.
    let entity_reads = super::extensions(&graph, &plan, &mut columns)?;
    let columns = entity.ordered(&columns);
    let explicit = if validation.steps.is_some() {
        selected_ids
            .as_ref()
            .map(|node| first_id(node, &key_type))
            .transpose()?
    } else {
        None
    };
    let explicit_forecast = explicit.is_some();
    // A table of groups, whoever built it, is drawn here, as frames draw
    // it: every source then draws the same groups.
    let groups = values.as_ref().and_then(|v| v.of(&entity.name));
    let sampled = if let Some(frame) = &frames {
        match &explicit {
            Some(keys) => frame.lookup(entity, keys, &columns)?,
            None => frame.entities(entity, &columns, trials, &seed)?,
        }
    } else if let (Some(groups), None) = (groups, &explicit) {
        groups.permuted(&columns, trials, &seed)?
    } else if let Some(keys) = explicit {
        let seeds = key_set(asker, sample::seeds(keys, vec![])?)?;
        let request = sample::by_pkey(entity, columns, seeds, false)?;
        times.read(
            asker,
            entity,
            one_batch(&ask(&asker.with_undated(), request).await?)?,
        )?
    } else {
        let mut filters = vec![Filter::NotNull { column: key.into() }];
        if let Some(time) = &entity.time_column {
            filters.push(Filter::NotNull {
                column: time.clone(),
            });
        }
        times.read(
            asker,
            entity,
            one_batch(
                &ask(
                    &asker.with_undated(),
                    DataRequest::SampleEntities {
                        inference: false,
                        table: entity.source.clone(),
                        key: vec![key.into()],
                        n: trials as u64,
                        seed: seed_value,
                        columns,
                        filters,
                        key_dtype: asker
                            .samples_by_key_dtype()
                            .then(|| entity.column(key).map(|c| c.dtype))
                            .flatten(),
                        rows: if asker.capabilities()?.sample_rows {
                            rows_of(&memo.memo, &entity.name)
                        } else {
                            None
                        },
                    },
                )
                .await?,
            )?,
        )?
    };
    let sampled = super::extended(asker, &times, &entity_reads, sampled).await?;
    // A forecast's entity the query names, found nowhere, is a value not in
    // the data, as `materialize` refuses it (`not_in_table`).
    if sampled.num_rows() == 0 {
        return Err(invalid_option("query", "no eligible entity exists")
            .with_refusal_reason(explicit_forecast.then_some(RefusalReason::UnknownValue)));
    }
    let mut seen = BTreeSet::new();
    let keys = crate::subgraph::key_values(entity, key, named(&sampled, key)?)?;
    let kept: Vec<usize> = (0..keys.len())
        .filter(|i| keys[*i].is_some() && seen.insert(keys[*i].clone()))
        .collect();
    let entity_key = take(named(&sampled, key)?, &kept)?;
    // A key folded from one column (`date-keys.md`) is given back as that
    // column's own values.
    let shown_key = if let Some(dtype) = &composite {
        sdm_request::temporal_ids::tuple_column(&entity_key, dtype)?
    } else {
        // A table of dates gives each date as frames hold it, the
        // timestamp of its midnight, whatever the source holds it as.
        if entity_key.data_type() == &DataType::Date32
            && value_tables.iter().any(|t| t.name == entity.name)
        {
            arrow_cast::cast(&entity_key, &midnight_type())
                .map_err(|_| internal("a date could not be read as its midnight"))?
        } else {
            super::identity::visible(&entity_key, entity, frames.as_ref(), key)?
        }
    };
    // A value of a column's values exists once its first member row does.
    let values_entity = values.as_ref().and_then(|v| v.of(&entity.name));
    let entity_time = match (&entity.time_column, values_entity) {
        (Some(time), _) => {
            let values = times_ns(named(&sampled, time)?, time)?;
            Some(kept.iter().map(|i| values[*i]).collect::<Vec<_>>())
        }
        (None, Some(built)) => values::Firsts::new(built, &graph, anchor).of(&entity_key)?,
        (None, None) => None,
    };
    let entity_end = entity
        .end_time_column
        .as_ref()
        .map(|end| {
            let values = times_ns(named(&sampled, end)?, end)?;
            Ok::<_, CoreError>(kept.iter().map(|&i| values[i]).collect::<Vec<_>>())
        })
        .transpose()?;
    let validity = sample::Validity {
        start: entity_time.as_deref(),
        end: entity_end.as_deref(),
    };
    let mut rng = default_rng(&entropy);
    let mut examples = if explicit_forecast {
        sample::Examples {
            index: (0..kept.len()).collect(),
            anchors: vec![anchor; kept.len()],
        }
    } else if inputs.anchor_entity {
        sample::entity_examples(
            &mut rng,
            kept.len(),
            entity_time.as_deref().unwrap_or_default(),
            sample::MISSING_ANCHOR,
        )
    } else {
        sample::static_examples_with_validity(&mut rng, kept.len(), validity, anchor)?
    };
    // No entity at the anchor asked: no history then, as `materialize`
    // says it (`no_entity_at_anchor`).
    if examples.index.is_empty() {
        return Err(
            invalid_option("anchor_time", "no entity is eligible at the anchor")
                .with_refusal_reason(
                    (!inputs.anchor_entity).then_some(RefusalReason::NotEnoughHistory),
                ),
        );
    }
    if validation.steps.is_some() {
        let selected = examples.index[0];
        let (start, end) = span.ok_or_else(|| internal("forecast has no window"))?;
        let step = Offset {
            count: end.count - start.count,
            unit: end.unit,
        };
        examples.index.clear();
        examples.anchors.clear();
        let mut at = anchor;
        let produced_steps = forecast_steps.min(trials as u64);
        for step_index in 0..produced_steps {
            examples.index.push(selected);
            examples.anchors.push(at);
            if step_index + 1 < produced_steps {
                at = step.add_to(at, "anchor_time")?;
            }
        }
    }
    examples.index.truncate(trials);
    examples.anchors.truncate(trials);
    // A window ending after the data, at an anchor not after it: its
    // labels count only the data up to the latest time. A forecast's last
    // step ends last.
    if let (Some(b), Some(reach), Some(&last), None) = (
        &bounds,
        asked.reach,
        examples.anchors.iter().max(),
        after_data,
    ) {
        let end = reach.add_to(last, "anchor_time")?;
        if end > b.max {
            warn_times(
                asker,
                Sentence::LabelWindowAfterData,
                "the labels' window ends after the data",
                [("anchor", anchor), ("end", end), ("latest", b.max)],
            );
        }
    }
    let entity_rows: Vec<usize> = examples.index.iter().map(|i| kept[*i]).collect();
    let labelling = Labelling {
        graph: &graph,
        plan: &plan,
        asker,
        times: &times,
        sampled: &sampled,
        entity_rows: &entity_rows,
        entity_key: &entity_key,
        examples: &examples,
    };
    let fetched = labelling
        .read(&all_fetches, &asked.every_windowed())
        .await?;
    super::keep_far_checked(&mut memo, &times);
    let labelled = label_examples(
        &asked,
        &labelling,
        fetched,
        &examples,
        &nan_rows(&entity_key),
    )?;
    let positions: Vec<usize> = (0..labelled.mask.len())
        .filter(|i| labelled.mask[*i])
        .take(size)
        .collect();
    let key_positions: Vec<usize> = positions.iter().map(|i| examples.index[*i]).collect();
    let target = target_array(labelled.labels.truncated(positions.len()), &output_type)?;
    times.warn_far_counted(asker).await;
    result(
        take(&shown_key, &key_positions)?,
        positions.iter().map(|i| examples.anchors[*i]).collect(),
        target,
    )
}

fn first_id(node: &PqlNode, dtype: &DataType) -> Result<ArrayRef, CoreError> {
    let value = match &node.kind {
        NodeKind::Condition { value, .. } => value.as_ref(),
        _ => node,
    };
    let value = match &value.kind {
        NodeKind::Constant {
            literal: PqlLiteral::Array { items },
        } => items
            .first()
            .ok_or_else(|| invalid_option("query", "forecast entity list is empty"))?,
        _ => value,
    };
    let values: ArrayRef = match &value.kind {
        NodeKind::Constant {
            literal: PqlLiteral::Int { value },
        } => Arc::new(StringArray::from(vec![value.as_str()])),
        NodeKind::Constant {
            literal: PqlLiteral::Float { text },
        } => Arc::new(StringArray::from(vec![text.as_str()])),
        NodeKind::Constant {
            literal: PqlLiteral::String { value },
        } => Arc::new(StringArray::from(vec![value.as_str()])),
        NodeKind::Constant {
            literal: PqlLiteral::Bool { value },
        } => Arc::new(BooleanArray::from(vec![*value])),
        _ => {
            return Err(invalid_option(
                "query",
                "unsupported forecast entity literal",
            ));
        }
    };
    keys::cast(&values, dtype)
}

fn column_type(
    graph: &Graph,
    frames: Option<&frames::FrameGraph>,
    table: &str,
    column: &str,
) -> Result<DataType, CoreError> {
    match frames {
        Some(frames) => frames.column_type(table, column),
        None => Ok(graph
            .table(table)
            .and_then(|table| table.column(column))
            .ok_or_else(|| internal("label column absent"))?
            .received
            .to_arrow()),
    }
}

fn target_type(
    asked: &Asked,
    plan: &Plan,
    graph: &Graph,
    frames: Option<&frames::FrameGraph>,
) -> Result<DataType, CoreError> {
    Ok(match &asked.target {
        Shape::Links(window) => {
            let column = window
                .column
                .as_ref()
                .ok_or_else(|| internal("link target column absent"))?;
            let dtype = column_type(graph, frames, &window.table, column)?;
            DataType::List(Arc::new(ArrowField::new("item", dtype, false)))
        }
        Shape::Condition { .. } | Shape::Both { .. } | Shape::Not(_) => DataType::Boolean,
        Shape::Column(column) => {
            // A static target read along a reference is the column of the
            // table it reaches ([`super::held_by`]).
            let (table, column) = super::held_by(plan, &asked.entity_table, column)?;
            let dtype = column_type(graph, frames, &table, &column)?;
            if dtype == DataType::Null {
                return Err(sdm_schema::inputs::invalid(format!(
                    "Target {table}.{column} has no known type. Describe the table again with typed values."
                )));
            }
            // Ask the actual target conversion about an empty column. This also
            // refuses unsupported target storage without sampling any rows.
            let array = arrow_array::new_empty_array(&dtype);
            let labelled = if asked.task == Task::Multiclass {
                class_column(&array, &[])?
            } else {
                labels::label(&labels::Target::Column(static_column(&array, &[])?))?
            };
            target_array(PreparedLabels::Scalar(labelled.labels), &DataType::Null)?
                .data_type()
                .clone()
        }
        _ => DataType::Float32,
    })
}

fn target_array(labels: PreparedLabels, dtype: &DataType) -> Result<ArrayRef, CoreError> {
    let array: ArrayRef = match labels {
        PreparedLabels::Scalar(labels::Labels::Float(v)) => Arc::new(Float32Array::from(v)),
        PreparedLabels::Scalar(labels::Labels::Float64(v)) => Arc::new(Float64Array::from(v)),
        PreparedLabels::Scalar(labels::Labels::Int(v)) => Arc::new(Int64Array::from(v)),
        PreparedLabels::Scalar(labels::Labels::Bool(v)) => Arc::new(BooleanArray::from(v)),
        PreparedLabels::Scalar(labels::Labels::Text(v)) => Arc::new(StringArray::from(v)),
        PreparedLabels::Links(groups) => {
            use sdm_engine::frame_labels::LinkValue;
            let DataType::List(field) = dtype else {
                return Err(internal("link target type"));
            };
            let mut offsets = vec![0_i32];
            let mut values = Vec::new();
            for group in groups {
                values.extend(group);
                offsets.push(
                    i32::try_from(values.len())
                        .map_err(|_| invalid_option("size", "too many link values"))?,
                );
            }
            let flat: ArrayRef = match values.first() {
                None => arrow_array::new_empty_array(field.data_type()),
                Some(LinkValue::Int(_)) => Arc::new(Int64Array::from(
                    values
                        .iter()
                        .map(|v| {
                            if let LinkValue::Int(v) = v {
                                *v
                            } else {
                                unreachable!()
                            }
                        })
                        .collect::<Vec<_>>(),
                )),
                Some(LinkValue::UInt(_)) => Arc::new(UInt64Array::from(
                    values
                        .iter()
                        .map(|v| {
                            if let LinkValue::UInt(v) = v {
                                *v
                            } else {
                                unreachable!()
                            }
                        })
                        .collect::<Vec<_>>(),
                )),
                Some(LinkValue::Float(_)) => Arc::new(Float64Array::from(
                    values
                        .iter()
                        .map(|v| {
                            if let LinkValue::Float(v) = v {
                                *v
                            } else {
                                unreachable!()
                            }
                        })
                        .collect::<Vec<_>>(),
                )),
                Some(LinkValue::Bool(_)) => Arc::new(BooleanArray::from(
                    values
                        .iter()
                        .map(|v| {
                            if let LinkValue::Bool(v) = v {
                                *v
                            } else {
                                unreachable!()
                            }
                        })
                        .collect::<Vec<_>>(),
                )),
                Some(LinkValue::Text(_)) => Arc::new(StringArray::from(
                    values
                        .iter()
                        .map(|v| {
                            if let LinkValue::Text(v) = v {
                                v.as_str()
                            } else {
                                unreachable!()
                            }
                        })
                        .collect::<Vec<_>>(),
                )),
                Some(LinkValue::Decimal(_, scale)) => {
                    let DataType::Decimal128(precision, _) = field.data_type() else {
                        return Err(internal("decimal link storage"));
                    };
                    Arc::new(
                        arrow_array::Decimal128Array::from(
                            values
                                .iter()
                                .map(|v| {
                                    if let LinkValue::Decimal(v, _) = v {
                                        *v
                                    } else {
                                        unreachable!()
                                    }
                                })
                                .collect::<Vec<_>>(),
                        )
                        .with_precision_and_scale(*precision, *scale)
                        .map_err(|_| internal("decimal link precision"))?,
                    )
                }
            };
            let flat = arrow_cast::cast(&flat, field.data_type())
                .map_err(|_| internal("link label type changed"))?;
            Arc::new(
                ListArray::try_new(
                    Arc::clone(field),
                    OffsetBuffer::new(ScalarBuffer::from(offsets)),
                    flat,
                    None,
                )
                .map_err(|_| internal("link label offsets"))?,
            )
        }
    };
    Ok(array)
}

fn result(keys: ArrayRef, anchors: Vec<i64>, target: ArrayRef) -> Result<ArrowData, CoreError> {
    let batch = RecordBatch::try_from_iter([
        ("ENTITY", keys),
        (
            "ANCHOR_TIMESTAMP",
            Arc::new(TimestampNanosecondArray::from(anchors)) as ArrayRef,
        ),
        ("TARGET", target),
    ])
    .map_err(|_| internal("label columns do not align"))?;
    Ok(ArrowData::new(batch.schema(), vec![batch]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_target_storage_is_refused_for_empty_and_populated_columns() {
        let dtype = DataType::Timestamp(ArrowUnit::Nanosecond, None);
        assert!(static_column(&arrow_array::new_empty_array(&dtype), &[]).is_err());
        let populated: ArrayRef = Arc::new(TimestampNanosecondArray::from(vec![0]));
        assert!(static_column(&populated, &[0]).is_err());
    }

    #[test]
    fn integer_ground_truth_does_not_round_through_float() {
        let exact = 16_777_217;
        let output = target_array(
            PreparedLabels::Scalar(labels::Labels::Int(vec![exact])),
            &DataType::Int64,
        )
        .unwrap();
        assert_eq!(output.as_primitive::<Int64Type>().value(0), exact);
    }

    #[test]
    fn link_labels_keep_identifier_values_and_empty_lists() {
        use sdm_engine::frame_labels::LinkValue;
        let dtype = DataType::List(Arc::new(ArrowField::new("item", DataType::Int64, false)));
        let output = target_array(
            PreparedLabels::Links(vec![vec![LinkValue::Int(7), LinkValue::Int(12)], vec![]]),
            &dtype,
        )
        .unwrap();
        let lists = output.as_list::<i32>();
        assert_eq!(lists.value_offsets(), &[0, 2, 2]);
        assert_eq!(
            lists.values().as_primitive::<Int64Type>().values().as_ref(),
            &[7, 12]
        );
        assert_eq!(lists.null_count(), 0);
    }

    #[test]
    fn empty_output_keeps_three_typed_columns() {
        let output = result(
            arrow_array::new_empty_array(&DataType::Utf8),
            vec![],
            arrow_array::new_empty_array(&DataType::Boolean),
        )
        .unwrap();
        assert_eq!(
            output
                .schema
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>(),
            ["ENTITY", "ANCHOR_TIMESTAMP", "TARGET"]
        );
        assert_eq!(output.schema.field(0).data_type(), &DataType::Utf8);
        assert_eq!(
            output.schema.field(1).data_type(),
            &DataType::Timestamp(ArrowUnit::Nanosecond, None)
        );
        assert_eq!(output.schema.field(2).data_type(), &DataType::Boolean);
    }
}
