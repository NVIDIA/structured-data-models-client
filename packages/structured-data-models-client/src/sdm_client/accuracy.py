# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""How well a model answers a query's past.

Rows whose answer is known are held back: a seeded random sample, all at one
anchor. Their answers are hidden from the model, as for any prediction, the
model predicts them, and the predictions are compared with the answers.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from sdm_client.errors import StructuredDataError

if TYPE_CHECKING:
    from sdm_client.client import SDMClient
    from sdm_client.models import Model
    from sdm_client.query import PredictiveQuery
    from sdm_client.validation import QueryExpression

#: The score of a yes/no or class prediction.
SHARE_CORRECT = 'share correct'
#: The score of a number.
MEAN_ABSOLUTE_ERROR = 'mean absolute error'


@dataclasses.dataclass(frozen=True)
class AccuracyReport:
    r"""How well a model predicted held-back rows of a query's past.

    Attributes:
        score: The share of rows predicted right for a yes/no or class
            prediction; the mean absolute error for a number.
        metric: ``'share correct'`` or ``'mean absolute error'``.
        held_back: How many rows were held back and predicted.
        anchor_time: The past date the rows were taken at, for a query with
            a time window; ``None`` for one without.
        model_calls: How many calls the model answered.
        rows: One row per held-back entity: ``id``, ``actual`` and
            ``predicted``.
    """

    score: float
    metric: str
    held_back: int
    anchor_time: pd.Timestamp | None
    model_calls: int
    rows: pd.DataFrame


class _HeldBack:
    r"""One report's steps: draw rows with a known answer, gather and
    predict them with their answers hidden, and compare."""

    def __init__(
        self,
        query: PredictiveQuery,
        client: SDMClient,
        model: str | Model,
        options: Mapping[str, Any],
    ) -> None:
        self._query = query
        self._client = client
        self._model = model
        self._options = dict(options)

    def report(
        self,
        held_back: int,
        random_seed: int,
        anchor_time: pd.Timestamp | str | None,
    ) -> AccuracyReport:
        r"""Hold back ``held_back`` rows drawn with ``random_seed`` at
        ``anchor_time``, predict them, and score the predictions."""
        if (
            isinstance(held_back, bool)
            or not isinstance(held_back, int)
            or held_back < 1
        ):
            raise StructuredDataError(
                f'held_back is {held_back!r}; it must be a whole number of '
                'rows, at least 1',
                code='INVALID_REQUEST',
            )
        from sdm_client._rust.labels import extract

        windowed = self._windowed()
        coverage = self._options.get('data_coverage') if windowed else None
        drawn = extract(
            self._query._relational_materializer,
            self._query.text,
            held_back,
            anchor_time,
            random_seed,
            accuracy_coverage={} if windowed and coverage is None else coverage,
        )
        if drawn.empty:
            raise StructuredDataError(
                'no row of this query has a known answer, so none can be '
                'held back',
                code='INVALID_REQUEST',
            )
        anchor = pd.Timestamp(drawn.ANCHOR_TIMESTAMP.iloc[0])
        try:
            request: Any = self._query.materialize(
                indices=list(drawn.ENTITY),
                model=self._model,
                **({'anchor_time': anchor} if windowed else {}),
                **self._options,
            )
        except StructuredDataError as error:
            if windowed or error._sentence not in _NO_CONTEXT:
                raise
            raise _too_many(held_back, len(drawn)) from error
        result = self._client.predict(request, model=self._model)
        predicted = {item.id: item.prediction for item in result.items}
        rows = pd.DataFrame(
            {
                'id': list(drawn.ENTITY),
                'actual': list(drawn.TARGET),
                'predicted': [predicted.get(entity) for entity in drawn.ENTITY],
            }
        )
        metric, score = self._scored(request.task.kind, rows)
        return AccuracyReport(
            score=score,
            metric=metric,
            held_back=len(rows),
            anchor_time=anchor if windowed else None,
            # A gathered request is one call per envelope; one built from
            # frames, the Tabular route's, is one call.
            model_calls=len(request.payloads or ()) or 1,
            rows=rows,
        )

    def _windowed(self) -> bool:
        r"""Whether the query counts a window; a forecast or a ranking is
        refused here, before any source is read. A query the core refuses
        is left to the draw, which refuses it in its own words."""
        from sdm_client._rust import s0
        from sdm_client._rust.spec import held_schema

        accepted, _, _, facts, _, _ = s0.validate(
            self._query.text,
            held_schema(self._query.schema),
            'RELATIONAL',
            preview=True,
        )
        if not accepted or facts is None:
            return False
        if facts.problem_type == 'rank':
            raise StructuredDataError(
                'accuracy_report does not score a ranking: it compares one '
                'known answer per held-back row, and a ranking has no such '
                'answer to compare',
                code='UNSUPPORTED_REQUEST',
                reason='unsupported_theme',
            )
        if facts.problem_type == 'forecast' or facts.num_forecasts > 1:
            raise StructuredDataError(
                'accuracy_report does not score a forecast: it compares one '
                'known answer per held-back row at one past date, and a '
                'forecast answers several periods',
                code='UNSUPPORTED_REQUEST',
                reason='unsupported_theme',
            )

        def has_window(expr: QueryExpression | None) -> bool:
            return expr is not None and (
                expr.window is not None
                or has_window(expr.condition)
                or any(map(has_window, expr.arguments))
            )

        entity = facts.preview.entity if facts.preview else None
        return facts.windowed or (
            entity is not None and has_window(entity.condition)
        )

    @staticmethod
    def _scored(kind: str, rows: pd.DataFrame) -> tuple[str, float]:
        r"""The metric and score of ``rows``: the mean absolute error of a
        regression, else the share of rows whose prediction names the
        answer's class."""
        if kind == 'regression':
            error = (
                pd.to_numeric(rows.predicted) - pd.to_numeric(rows.actual)
            ).abs()
            return MEAN_ABSOLUTE_ERROR, float(error.mean(skipna=False))
        right = [
            _class(predicted) == _class(actual)
            for predicted, actual in zip(
                rows.predicted, rows.actual, strict=True
            )
        ]
        return SHARE_CORRECT, sum(right) / len(right)


#: The core's sentences for a request left with no context row.
_NO_CONTEXT = ('no_context_rows', 'direct_empty')


def _too_many(held_back: int, drawn: int) -> StructuredDataError:
    r"""The refusal of a ``held_back`` that leaves the model no row with a
    known answer to learn from. ``drawn`` short of ``held_back`` is every
    such row, so their number is known."""
    known = (
        f'; {drawn} rows have a known answer, so hold back fewer than {drawn}'
        if drawn < held_back
        else ''
    )
    return StructuredDataError(
        f'holding back {held_back} rows leaves no row with a known answer for '
        f'the model to learn from: pass a smaller held_back{known}',
        code='INVALID_REQUEST',
        details={
            'field': 'held_back',
            'held_back': held_back,
            'known': drawn if drawn < held_back else None,
        },
    )


def _class(value: Any) -> str:
    r"""The class ``value`` names, as a request writes its classes: a yes
    or no as ``'true'`` or ``'false'``, any other value as its text."""
    if isinstance(value, (bool, np.bool_)):
        return 'true' if value else 'false'
    if isinstance(value, str) and value.lower() in ('true', 'false'):
        return value.lower()
    if isinstance(value, np.integer):
        return str(int(value))
    return str(value)
