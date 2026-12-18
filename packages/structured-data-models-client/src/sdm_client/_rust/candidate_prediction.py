# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate inference I/O. Rust owns rewriting, budgets and selection."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from numbers import Integral, Real
from typing import Any

from sdm_client._rust import errors, results
from sdm_client._rust.predict import _ranked, _table, endpoint_sender, sender
from sdm_client.adapters.relational import _request_id
from sdm_client.decompose import _decimal_as_typed, said_as_parts_are
from sdm_client.errors import StructuredDataError
from sdm_client.models import spec_for
from sdm_client.query import PredictiveQuery


def _finite(value: Real) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def predict(
    client: Any,
    query: Any,
    indices: Any,
    candidates: Any,
    model: Any,
    threshold: Any,
    max_candidates: Any,
    time_limit: Any,
    context_indices: Any,
    num_context_samples: Any,
    options: dict[str, Any],
) -> Any:
    if not isinstance(query, PredictiveQuery):
        raise StructuredDataError(
            'query must be a PredictiveQuery', code='INVALID_REQUEST'
        )
    if (
        not isinstance(max_candidates, Integral)
        or isinstance(max_candidates, bool)
        or not 1 <= int(max_candidates) <= 5000
    ):
        raise StructuredDataError(
            'max_candidates must be an integer between 1 and 5000',
            code='INVALID_REQUEST',
        )
    if (
        not isinstance(time_limit, Real)
        or isinstance(time_limit, bool)
        or not _finite(time_limit)
        or not 0 < float(time_limit) <= 86400
    ):
        raise StructuredDataError(
            'time_limit must be a positive number of seconds, at most 86400',
            code='INVALID_REQUEST',
        )
    if threshold is not None and (
        not isinstance(threshold, Real)
        or isinstance(threshold, bool)
        or not _finite(threshold)
        or not 0 <= float(threshold) <= 1
    ):
        raise StructuredDataError(
            'threshold must be a finite number between 0 and 1',
            code='INVALID_REQUEST',
        )
    if candidates is None or isinstance(candidates, (str, bytes, Mapping)):
        raise StructuredDataError(
            'candidates must be a sequence of values', code='INVALID_REQUEST'
        )
    model_id = spec_for(model).model_id
    if model_id != 'kumo-relational':
        raise StructuredDataError(
            'Candidate prediction requires the kumo-relational model',
            code='INVALID_REQUEST',
        )
    query._validate_materialize_args(
        relational=True,
        model_id=model_id,
        len_schema=len(query.schema),
        relationships=len(query.schema.relationships),
        indices=indices,
        predict=None,
        num_context_samples=num_context_samples,
        options=options,
        bounded_by_the_core=True,
    )
    from sdm_client.inference import InferenceConfig

    if isinstance(options.get('inference_config'), InferenceConfig):
        options = {
            **options,
            'inference_config': options['inference_config'].to_dict(),
        }
    try:
        given = list(candidates)
    except TypeError as error:
        raise StructuredDataError(
            'candidates must be a sequence of values', code='INVALID_REQUEST'
        ) from error
    materializer = query._relational_materializer
    settings = {
        'model': model_id,
        'request_id': _request_id(),
        'max_candidates': int(max_candidates),
        'time_limit_ms': max(1, math.ceil(float(time_limit) * 1000)),
        'threshold': None
        if threshold is None
        else {'t': 'f64', 'v': repr(float(threshold))},
        'model_endpoint': getattr(client._transport, 'model_endpoint', None),
    }
    lock: AbstractContextManager[Any]
    if query.schema.source is None:
        from sdm_client._rust.frame_materialize import gather_run

        lock = materializer._core_frame_lock
    else:
        from sdm_client._rust.materialize import gather_run

        lock = nullcontext()

    def candidate(fields: dict[str, Any]) -> Any:
        return given[fields['candidate']]

    with (
        lock,
        errors.holding(
            query=lambda fields: query.text,
            candidate=candidate,
            candidates=lambda fields: [
                given[at] for at in fields['candidates']
            ],
            part_candidate=lambda fields: given[fields['ranking_candidate']],
            candidate_type=lambda fields: type(candidate(fields)).__name__,
            written=lambda fields: _decimal_as_typed(
                candidate(fields), fields.get('dtype')
            ),
        ),
    ):
        try:
            finished = gather_run(
                materializer,
                results.CoreQuery(
                    query.text,
                    None,
                    None,
                    via=query.via,
                    window_on=query.window_on,
                ),
                indices,
                num_context_samples,
                options,
                given,
                context_indices,
                candidate_prediction=settings,
                model_endpoints=endpoint_sender(
                    client, sender(client, model_id)
                ),
            )
        except StructuredDataError as error:
            said_as_parts_are(error, given)
            raise

    answered = results.expect(finished.result, results.Predicted)
    return _ranked(
        answered,
        _table(finished.take(answered.result)),
        json.loads(finished.take(answered.metadata)),
        dict(enumerate(given)),
    )
