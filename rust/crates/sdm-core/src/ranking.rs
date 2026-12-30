// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A ranking (`RANK TOP k`), asked as one binary question per candidate and
//! answered as one ranking, as the reference's client decomposes it
//! (`decompose.parts_of`, `PredictiveQuery._in_parts`,
//! `SDMClient._answer_in_parts`), the questions written and the answers put
//! back together by [`sdm_request::ranking`].
//!
//! `materialize` refuses, in the client's order, what the client refuses
//! of a ranking before it gathers anything: a prediction statistic, a
//! ranking over no aggregation, no candidates, none
//! left once each is kept once, more than 200 distinct candidates, a window
//! with no start, a candidate that cannot be written into its
//! question, and a `top_k` that is not a positive number of candidates; then gathers each question in turn, as the client gathers each
//! part with a materializer of its own, a refusal naming the candidate it
//! happened in (`ranking_candidate`, its position among those given, and
//! `ranking_parts`).
//!
//! `predict` refuses outputs a ranking does not give, checks every question
//! before any is sent, leaving out a candidate whose context holds one
//! answer only (named by a notice, `CANDIDATES_UNSCORED`, or refused when
//! no candidate is left), asks each question left as the client asks a
//! classification, and puts the answers back together as one ranking.

mod prediction;
pub(crate) use prediction::{check_prediction, invalid_prediction};

use sdm_contract::ops::{
    Materialized, OperationResult, QueryFacts, Ranking, RankingPart, RequestState, SamplerMemo,
};
use sdm_contract::{CoreError, Detail, Scalar, Sentence};
use sdm_request::ranking::{self, Candidate};
use sdm_wire::json::Value;

use crate::materialize::{
    Call, Calls, Gathered, Inputs, PartKind, REQUEST_STATE_VERSION, attach_request, one,
};
use crate::pql::RankingPlan;
use crate::run::Asker;

/// A refusal of the call, `INVALID_REQUEST`, naming the field and the
/// rule.
fn refused(sentence: Sentence, message: &str, field: &str) -> CoreError {
    CoreError::new(sentence, message).with_field("field", Detail::text(field))
}

fn count(n: usize) -> Detail {
    Detail::Scalar(Scalar::UInt64(u64::try_from(n).unwrap_or(u64::MAX)))
}

/// The refusal of candidates on a question that ranks nothing
/// (`parts_of`), before anything of it is gathered.
pub(crate) fn candidates_on_no_ranking() -> CoreError {
    refused(
        Sentence::CandidatesNotRanked,
        "candidates are the rows a ranking is over, and this question ranks nothing",
        "candidates",
    )
}

/// A member of the call's option values, as the host gave it.
fn given<'a>(inputs: &'a Inputs, name: &str) -> Option<&'a Value> {
    inputs.values.as_ref().and_then(|values| values.get(name))
}

/// A ranking gathered: each distinct candidate's question, in the order
/// the candidates were given, each gathered as the client's `_in_parts`
/// gathers a part.
pub(crate) async fn materialize(
    asker: Asker,
    mut inputs: Inputs,
    plan: RankingPlan,
    facts: Option<QueryFacts>,
) -> Result<OperationResult, CoreError> {
    // `parts_of`: a statistic is a regression's, and each part is a
    // classification; and a ranking's own past is no feature of one
    // candidate's question (Q4, owner, 2 Dec).
    for option in ["prediction_statistic", "lag_timesteps"] {
        if given(&inputs, option).is_some() {
            return Err(refused(
                Sentence::RankingStatistic,
                "the option does not apply to a ranking, which is ordered by how likely each \
                 candidate is",
                option,
            ));
        }
    }
    // `_per_candidate`, in its order.
    let Some(ranked) = plan.ranked else {
        return Err(refused(
            Sentence::RankingColumn,
            "a ranking is asked one candidate at a time, about what an entity reaches in a \
             window, and this one ranks a column instead",
            "query",
        ));
    };
    let Some(given_candidates) = &inputs.candidates else {
        return Err(refused(
            Sentence::CandidatesMissing,
            "a ranking is over candidates, which have to be named",
            "candidates",
        )
        .with_field("column", Detail::text(&ranked.column)));
    };
    let candidates: Vec<Candidate> = given_candidates.iter().map(ranking::read).collect();
    // A candidate the host could not look up by value, refused before any
    // is kept once, where the reference's `dict.fromkeys` fails on it.
    if let Some(position) = candidates
        .iter()
        .position(|c| matches!(c, Candidate::Unreadable))
    {
        return Err(ranking::unreadable(
            u32::try_from(position).unwrap_or(u32::MAX),
        ));
    }
    let kept = ranking::distinct(&candidates);
    if kept.is_empty() {
        return Err(refused(
            Sentence::CandidatesEmpty,
            "candidates is empty, so there is nothing to rank",
            "candidates",
        ));
    }
    // One full materialization and model call per distinct candidate. Refuse
    // before constructing any candidate question or reading its source data.
    let candidate_limit = inputs
        .candidate_prediction
        .as_ref()
        .map_or(200, |p| p.max_candidates as usize);
    if kept.len() > candidate_limit {
        return Err(refused(
            Sentence::CandidatesLimit,
            "the number of distinct ranking candidates exceeds the supported limit",
            "candidates",
        )
        .with_field("count", count(kept.len()))
        .with_field("limit", count(candidate_limit)));
    }
    // How the column ranked travels (`_how_the_column_travels`), which
    // decides how each candidate is written.
    let dtype = inputs
        .description
        .tables
        .iter()
        .find(|t| t.name == ranked.table)
        .and_then(|t| t.columns.iter().find(|c| c.name == ranked.column))
        .map(|c| c.dtype.wire_name());
    if ranked.window.as_ref().is_none_or(|w| w.start.is_none()) {
        return Err(sdm_engine::not_yet("open_window"));
    }
    let mut questions = Vec::with_capacity(kept.len());
    for (position, candidate) in &kept {
        let literal = ranking::literal(candidate, *position, dtype, crate::pql::float_text)?;
        let question = ranked
            .question(&literal, crate::pql::quote_name)
            .ok_or_else(|| sdm_engine::not_yet("open_window"))?;
        let named = ranking::json_text(candidate, crate::pql::float_text)
            .ok_or_else(|| crate::run::internal("a candidate written has no JSON text"))?;
        questions.push((*position, named, question));
    }
    // `_candidates_to_rank`: the call's `top_k`, else the query's.
    let top_k = match given(&inputs, "top_k") {
        Some(value) => Some(sdm_request::options::ranked_top_k(value)?),
        None => plan
            .top_k
            .as_deref()
            .map(|digits| digits.parse::<u32>().unwrap_or(u32::MAX)),
    };
    // `_in_parts`, before anything is gathered, as the client refuses them
    // (`main`'s 1fc5a686): the batch size asked for; and a question over
    // more entities than one call scores, since a part is one call and a
    // candidate is reported unscored for the whole ranking, so one cold
    // batch would drop it from every row
    // (`refuse_a_part_that_would_take_several_calls`).
    let parts = u64::try_from(kept.len()).unwrap_or(u64::MAX);
    let after_intersection = PartKind::Ranking.row_limit(&inputs, parts, plan.has_entity_list)?;
    // Each question gathered with the call's values but `top_k`, which is
    // the whole ranking's, each by a materializer of its own, so with no
    // memo of another's reads; the materializer's own memo is left as it
    // was handed, as the client's per-part materializers leave it.
    let values = inputs.values.clone().map(|mut values| {
        values.remove("top_k");
        values
    });
    let handed = inputs.memo.clone().unwrap_or_else(|| SamplerMemo {
        source: inputs.source.clone(),
        ..SamplerMemo::default()
    });
    if inputs.candidate_prediction.is_some() {
        return prediction::run(
            asker,
            inputs,
            questions,
            values,
            after_intersection,
            top_k,
            facts,
        )
        .await;
    }
    let mut selected = None;
    let mut gathered = Vec::with_capacity(questions.len());
    // A ranking's anchor is its first question's.
    let mut first_anchor = None;
    for (at, (position, named, question)) in questions.into_iter().enumerate() {
        let mut asked = inputs.next_part();
        // Each candidate's text writes the path and the `ON`.
        asked.query.text = if crate::pql::explained_query(&inputs.query.text).is_some() {
            format!("EXPLAIN {question}")
        } else {
            question
        };
        asked.memo = None;
        asked.candidates = None;
        asked.values.clone_from(&values);
        let tagged = |e: CoreError| {
            e.with_field(
                "ranking_candidate",
                Detail::Scalar(Scalar::UInt32(position)),
            )
            .with_field("ranking_parts", Detail::Scalar(Scalar::UInt64(parts)))
            .in_part(Sentence::PartRankingCandidate)
        };
        let calls = Calls::Parts {
            parts,
            first: at == 0,
        };
        let done = one(&asker, asked, after_intersection, calls).await;
        asker.keep(handed.clone());
        match done.map_err(tagged)? {
            Gathered::Done(result) => return Ok(result),
            // A question scores no more rows than one call (refused above),
            // so it is gathered as one call.
            Gathered::Request(calls, query, report, anchor, ids) => {
                if gathered.is_empty() {
                    first_anchor = anchor;
                    selected = ids;
                }
                match <[Call; 1]>::try_from(calls) {
                    Ok([(payload, _)]) => gathered.push((position, named, payload, query, report)),
                    Err(_) => {
                        return Err(crate::run::internal(
                            "a ranking's question gathered as several calls",
                        ));
                    }
                }
            }
        }
    }
    // The candidates no entity of their context reaches in the window:
    // a question with no positive example, which `predict` leaves out.
    let mut without = Vec::new();
    for (_, named, payload, _, _) in &gathered {
        let positives = sdm_request::predict::context_positives(&crate::predict::payload(payload)?);
        if positives == Some(0) {
            without.push(Scalar::Utf8(named.clone()));
        }
    }
    if !without.is_empty() {
        asker.warn(
            sdm_contract::CoreWarning::new(
                if without.len() > 1 {
                    Sentence::CandidatesWithoutPositivesSeveral
                } else {
                    Sentence::CandidatesWithoutPositivesOne
                },
                "candidates have no positive example in their context",
            )
            .with_field("candidates", Detail::List(without)),
        );
    }
    let mut attached = Vec::with_capacity(gathered.len());
    let mut context = Vec::with_capacity(gathered.len());
    for (position, named, payload, query, report) in gathered {
        context.push(report);
        let (payload, query) = attach_request(&asker, payload, &query)?;
        attached.push(RankingPart {
            candidate: position,
            value: named,
            payload,
            query,
            request_id: None,
        });
    }
    let first = attached.remove(0);
    Ok(OperationResult::Materialize(Materialized {
        selected: crate::materialize::attach_selected(&asker, selected)?,
        examples: None,
        state: RequestState {
            version: REQUEST_STATE_VERSION,
            payload: first.payload,
            query: first.query,
            forecast: None,
            batches: None,
            ranking: Some(Ranking {
                top_k,
                candidate: first.candidate,
                value: first.value,
                parts: attached,
            }),
        },
        query: crate::materialize::anchored(facts, first_anchor),
        context,
    }))
}

/// The outputs a ranking gives back, and what each question is asked for:
/// how sure each answer was is what orders the candidates.
const RANKING_OUTPUTS: [&str; 2] = ["prediction", "rankings"];
const RANKING_PARTS: [&str; 2] = ["prediction", "probabilities"];

/// A ranking's question as `predict` asks it: the candidate, by its
/// position among those given and as the result names it, and the
/// question's payload, query and the id its call carries.
pub(crate) type Question = (u32, String, Vec<u8>, String, String);

/// A ranking predicted (`_answer_in_parts` for a ranking): `questions` in
/// the order asked, the first the state's own.
pub(crate) async fn predict(
    asker: Asker,
    inputs: crate::predict::Inputs,
    questions: Vec<Question>,
    top_k: Option<u32>,
) -> Result<OperationResult, CoreError> {
    use sdm_request::predict::{body, preflight, prepare};

    // `_refuse_outputs_a_ranking_cannot_give`.
    if !inputs.default_outputs {
        if inputs.outputs.is_empty() {
            return Err(refused(
                Sentence::RankingOutputsNone,
                "outputs must name at least one field",
                "outputs",
            ));
        }
        let unknown: Vec<&String> = inputs
            .outputs
            .iter()
            .filter(|name| !RANKING_OUTPUTS.contains(&name.as_str()))
            .collect();
        if !unknown.is_empty() {
            return Err(refused(
                if unknown.len() > 1 {
                    Sentence::RankingOutputsUnknown
                } else {
                    Sentence::RankingOutputUnknown
                },
                "a ranking gives back its prediction and rankings, and an output named is \
                 neither",
                "outputs",
            )
            .with_field(
                "unsupported",
                Detail::List(unknown.iter().map(|n| Scalar::Utf8((*n).clone())).collect()),
            ));
        }
    }
    let parts = u64::try_from(questions.len()).unwrap_or(u64::MAX);
    let tagged = |position: u32| {
        move |e: CoreError| {
            e.with_field(
                "ranking_candidate",
                Detail::Scalar(Scalar::UInt32(position)),
            )
            .with_field("ranking_parts", Detail::Scalar(Scalar::UInt64(parts)))
            .in_part(Sentence::PartRankingCandidate)
        }
    };
    let asked: Vec<String> = RANKING_PARTS.iter().map(|f| (*f).to_owned()).collect();
    // `_candidates_no_context_teaches`: every question checked as the
    // client prepares and plans it before any is sent; one whose context
    // holds one answer only is left out, and any other refusal ends the
    // ranking, said of its candidate.
    let mut cold = Vec::new();
    for (position, _, payload, query, request_id) in &questions {
        let checked = (|| -> Result<(), CoreError> {
            let payload = crate::predict::payload(payload)?;
            let payloads = [payload];
            let outputs = prepare(&payloads, &inputs.model, &asked, false)?;
            preflight(&payloads, &outputs, query, &inputs.model)?;
            body(
                &payloads[0],
                &inputs.model,
                request_id,
                &outputs,
                &inputs.inference_asked,
            )?;
            Ok(())
        })();
        if let Err(error) = checked {
            let one_class = matches!(
                error.fields.get("classes_in_context"),
                Some(Detail::Scalar(Scalar::UInt64(1)))
            );
            if !one_class {
                return Err(tagged(*position)(error));
            }
            cold.push(*position);
        }
    }
    let positions = |at: &[u32]| Detail::List(at.iter().map(|p| Scalar::UInt32(*p)).collect());
    let several = cold.len() > 1;
    if cold.len() == questions.len() {
        return Err(CoreError::new(
            if several {
                Sentence::RankingUnscoredSeveral
            } else {
                Sentence::RankingUnscoredOne
            },
            "the context gathered for every candidate holds one answer only, so there is \
             nothing to rank and nothing was sent",
        )
        .with_field("model", Detail::text(&inputs.model))
        .with_field("candidates", positions(&cold))
        .with_field("classes_in_context", count(1)));
    }
    if !cold.is_empty() {
        asker.warn(
            sdm_contract::CoreWarning::new(
                if several {
                    Sentence::CandidatesUnscoredSeveral
                } else {
                    Sentence::CandidatesUnscoredOne
                },
                "candidates are left out of the ranking, unscored",
            )
            .with_field("candidates", positions(&cold)),
        );
    }
    asker.warn(
        sdm_contract::CoreWarning::new(
            Sentence::RankingCalls,
            "the ranking uses one model call per scored candidate",
        )
        .with_field("calls", count(questions.len() - cold.len())),
    );
    // Each question left asked as a classification, in order, a refusal
    // said of its candidate, with how many were answered before it.
    let mut answers = Vec::with_capacity(questions.len() - cold.len());
    for (position, named, payload, query, request_id) in questions {
        if cold.contains(&position) {
            continue;
        }
        let asked_part = crate::predict::Inputs {
            payload,
            query,
            request_id,
            outputs: asked.clone(),
            default_outputs: false,
            forecast: None,
            batches: None,
            ranking: None,
            ..inputs.clone()
        };
        let call = crate::predict::LaterCall {
            payload: asked_part.payload.clone(),
            request_id: asked_part.request_id.clone(),
        };
        let answered = answers.len();
        let (part, _, _) = crate::predict::one(&asker, &asked_part, vec![call], None)
            .await
            .map_err(|e| {
                let e = tagged(position)(e);
                if answered == 0 {
                    e
                } else {
                    e.with_field("parts_answered", count(answered))
                }
            })?;
        answers.push((position, named, part));
    }
    let rows = ranking::rank(&answers, top_k)?;
    let (_, _, first) = &answers[0];
    let laid = ranking::table(&rows, first.text_ids)?;
    let result = asker.attach(crate::run::Attachment::Arrow(crate::run::ArrowData::new(
        laid.schema(),
        vec![laid],
    )))?;
    // The ranking's result names no metadata, as the client's does not.
    let metadata = asker.attach(crate::run::Attachment::Bytes(b"{}".to_vec()))?;
    let outputs = if inputs.default_outputs {
        RANKING_OUTPUTS.iter().map(|f| (*f).to_owned()).collect()
    } else {
        inputs.outputs.clone()
    };
    Ok(OperationResult::Predict(sdm_contract::ops::Predicted {
        result,
        model: first.model.clone(),
        request_id: first.request_id.clone(),
        metadata,
        outputs,
        unscored_candidates: cold,
    }))
}
