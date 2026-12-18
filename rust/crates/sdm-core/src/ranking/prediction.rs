// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded candidate inference, retaining scores instead of request payloads.

use sdm_contract::ops::{CandidatePrediction, OperationResult, Predicted};
use sdm_contract::{CoreError, CoreWarning, Detail, Scalar, Sentence};
use sdm_request::ranking;
use sdm_wire::json::Value;

use crate::materialize::{Call, Gathered, Inputs, PartRowLimit};
use crate::run::{ArrowData, Asker, Attachment};

pub(crate) fn invalid_prediction(reason: &str) -> CoreError {
    CoreError::new(Sentence::CandidatePredictionInvalid, reason)
        .with_field("reason", Detail::text(reason))
}

fn threshold(settings: &CandidatePrediction) -> Result<Option<f64>, CoreError> {
    match settings.threshold {
        None => Ok(None),
        Some(Scalar::Float64(value)) if value.is_finite() && (0.0..=1.0).contains(&value) => {
            Ok(Some(value))
        }
        _ => Err(invalid_prediction(
            "threshold must be a finite number between 0 and 1.",
        )),
    }
}

pub(crate) fn check_prediction(
    settings: &CandidatePrediction,
    inputs: &Inputs,
) -> Result<(), CoreError> {
    threshold(settings)?;
    if settings.model != "kumo-relational" {
        return Err(invalid_prediction(
            "Candidate prediction requires the kumo-relational model.",
        ));
    }
    if !(1..=5000).contains(&settings.max_candidates)
        || !(1..=86_400_000).contains(&settings.time_limit_ms)
    {
        return Err(invalid_prediction(
            "max_candidates must be between 1 and 5000 and time_limit must be positive.",
        ));
    }
    if super::given(inputs, "top_k").is_some() && settings.threshold.is_some() {
        return Err(invalid_prediction(
            "A threshold selects labels independently. Do not combine it with top_k.",
        ));
    }
    if inputs.candidates.is_none() {
        return Err(invalid_prediction(
            "Supply the candidate values to score with candidates.",
        ));
    }
    Ok(())
}

pub(super) async fn run(
    asker: Asker,
    mut inputs: Inputs,
    questions: Vec<(u32, String, String)>,
    values: Option<Value>,
    row_limit: Option<PartRowLimit>,
    top_k: Option<u32>,
) -> Result<OperationResult, CoreError> {
    let settings = inputs.candidate_prediction.take().unwrap();
    inputs.candidates = None;
    let selection = threshold(&settings)?;
    let count = questions.len();
    let entities: usize = inputs.indices.as_ref().map_or(0, |data| {
        data.batches.iter().map(|batch| batch.num_rows()).sum()
    });
    if entities.saturating_mul(count) > 1_000_000 {
        return Err(invalid_prediction(
            "Candidate prediction supports at most 1000000 entity-candidate scores per run. Split the entity indices into smaller requests.",
        ));
    }
    let started = asker.current_elapsed();
    let deadline = |calls: usize| {
        if asker.current_elapsed().saturating_sub(started)
            >= std::time::Duration::from_millis(settings.time_limit_ms)
        {
            Err(CoreError::new(
                Sentence::CandidatePredictionTimeout,
                "candidate prediction exceeded its time budget",
            )
            .with_field("calls", super::count(calls)))
        } else {
            Ok(())
        }
    };
    asker.warn(
        CoreWarning::new(
            Sentence::CandidatePredictionCalls,
            "one model call per scorable candidate",
        )
        .with_field("calls", super::count(count)),
    );
    let mut rows: Vec<ranking::Row> = Vec::new();
    let mut positions = std::collections::BTreeMap::new();
    let mut header = None;
    let mut calls = 0;
    let mut cold = Vec::new();
    let handed = inputs
        .memo
        .take()
        .unwrap_or_else(|| sdm_contract::ops::SamplerMemo {
            source: inputs.source.clone(),
            ..Default::default()
        });
    for (index, (position, named, question)) in questions.into_iter().enumerate() {
        let tag = |error: CoreError| {
            error
                .with_field(
                    "ranking_candidate",
                    Detail::Scalar(Scalar::UInt32(position)),
                )
                .with_field("ranking_parts", super::count(count))
                .with_field("parts_answered", super::count(calls))
                .in_part(Sentence::PartRankingCandidate)
        };
        deadline(calls)?;
        let mut candidate = inputs.next_part();
        candidate.query.text = question.clone();
        candidate.candidates = None;
        candidate.candidate_prediction = None;
        candidate.memo = None;
        candidate.values.clone_from(&values);
        let gathered = crate::materialize::one(&asker, candidate, row_limit).await;
        asker.keep(handed.clone());
        let gathered = gathered.map_err(tag)?;
        deadline(calls)?;
        let Gathered::Request(payloads, _, report, _) = gathered else {
            return Err(crate::run::internal(
                "candidate prediction did not gather a request",
            ));
        };
        if index == 0 {
            crate::materialize::warn_prediction(&asker, &inputs.facts.now, &[report]);
        }
        let [(payload, _)]: [Call; 1] = payloads
            .try_into()
            .map_err(|_| crate::run::internal("candidate prediction gathered multiple calls"))?;
        let requested = crate::predict::payload(&payload)?;
        let inference_asked = match super::given(&inputs, "inference_config") {
            Some(Value::Object(entries)) => entries.iter().map(|(name, _)| name.clone()).collect(),
            _ => Vec::new(),
        };
        let request_id = format!("{}-{position}", settings.request_id);
        let asked = crate::predict::Inputs {
            supports_sessions: false,
            payload: Vec::new(),
            query: question,
            model: settings.model.clone(),
            request_id: request_id.clone(),
            outputs: super::RANKING_PARTS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            default_outputs: false,
            inference_asked,
            forecast: None,
            ranking: None,
            batches: None,
            endpoint: settings.model_endpoint.clone(),
        };
        // Reuse the ordinary preflight so unsupported options fail before inference.
        let checked = sdm_request::predict::preflight(
            &[requested],
            &asked.outputs,
            &asked.query,
            &asked.model,
        );
        if let Err(error) = checked {
            if matches!(
                error.fields.get("classes_in_context"),
                Some(Detail::Scalar(Scalar::UInt64(1)))
            ) {
                cold.push(position);
                continue;
            }
            return Err(tag(error));
        }
        let call = crate::predict::LaterCall {
            payload,
            request_id,
        };
        let (answer, _, _) = crate::predict::one(&asker, &asked, vec![call], None)
            .await
            .map_err(tag)?;
        deadline(calls + 1)?;
        let first = header.is_none();
        if first {
            header = Some((
                answer.model.clone(),
                answer.request_id.clone(),
                answer.text_ids,
            ));
        }
        let scored = ranking::rank(&[(position, named, answer)], None).map_err(tag)?;
        let key = |row: &ranking::Row| (row.row_index, format!("{:?}", row.id));
        if !first
            && (scored.len() != rows.len()
                || scored.iter().any(|row| !positions.contains_key(&key(row))))
        {
            return Err(tag(CoreError::new(
                Sentence::CandidateScoresInvalid,
                "candidate scoring entities differ",
            )));
        }
        for row in scored {
            if row
                .ranked
                .iter()
                .any(|(_, _, score)| !score.is_finite() || !(0.0..=1.0).contains(score))
            {
                return Err(tag(CoreError::new(
                    Sentence::CandidateScoresInvalid,
                    "invalid probability",
                )));
            }
            if first {
                positions.insert(key(&row), rows.len());
                rows.push(row);
            } else {
                let at = positions[&key(&row)];
                rows[at].ranked.extend(row.ranked);
            }
        }
        calls += 1;
    }
    if calls == 0 {
        return Err(CoreError::new(
            if cold.len() == 1 {
                Sentence::RankingUnscoredOne
            } else {
                Sentence::RankingUnscoredSeveral
            },
            "no candidate has both context classes and no model calls were made",
        )
        .with_field("model", Detail::text(&settings.model))
        .with_field(
            "candidates",
            Detail::List(cold.iter().map(|v| Scalar::UInt32(*v)).collect()),
        )
        .with_field("classes_in_context", super::count(1)));
    }
    if !cold.is_empty() {
        asker.warn(
            CoreWarning::new(
                if cold.len() == 1 {
                    Sentence::CandidatesUnscoredOne
                } else {
                    Sentence::CandidatesUnscoredSeveral
                },
                "candidates without both classes remain unknown",
            )
            .with_field(
                "candidates",
                Detail::List(cold.iter().map(|v| Scalar::UInt32(*v)).collect()),
            ),
        );
    }
    ranking::sort(&mut rows, if selection.is_some() { None } else { top_k });
    let (model, request_id, text_ids) = header.unwrap();
    let laid = ranking::selected_table(&rows, text_ids, selection)?;
    deadline(calls)?;
    let result = asker.attach(Attachment::Arrow(ArrowData::new(laid.schema(), vec![laid])))?;
    let metadata = serde_json::to_vec(&serde_json::json!({
        "sdm_candidate_prediction": 1,
        "candidate_count": count, "model_calls": calls, "complete": cold.is_empty(),
    }))
    .map_err(|_| crate::run::internal("candidate metadata cannot serialize"))?;
    Ok(OperationResult::Predict(Predicted {
        result,
        model,
        request_id,
        metadata: asker.attach(Attachment::Bytes(metadata))?,
        outputs: super::RANKING_OUTPUTS
            .iter()
            .map(|s| (*s).to_owned())
            .collect(),
        unscored_candidates: cold,
    }))
}
