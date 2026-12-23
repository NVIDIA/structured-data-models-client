# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Predict next month's paid sales in dollars and items per promotion."""

import pandas as pd
from sdm_client import KumoRelational, PredictiveQuery, StructuredDataError

MEASURES = {'Sales': ('amount', 'USD'), 'Units': ('units', 'items')}


def promotion_forecast(
    client, schema, promotion_ids, *, last_closed_month, data_coverage=None
):
    """Return one row per promotion and measure, with a reason for missing values."""
    ids = pd.Index(promotion_ids)
    if ids.empty or ids.hasnans or not ids.is_unique:
        raise ValueError('Supply distinct, non-missing promotion IDs.')
    anchor = pd.to_datetime(last_closed_month, utc=True)
    if (
        not isinstance(anchor, pd.Timestamp)
        or not anchor.is_month_start
        or anchor != anchor.normalize()
    ):
        raise ValueError(
            'Use the first day of the last complete month at midnight UTC.'
        )
    month = anchor + pd.offsets.MonthBegin()

    requests, errors = {}, {}
    for measure, (column, _) in MEASURES.items():
        text = (
            f"PREDICT SUM(Sales.{column} WHERE Sales.status = 'Paid', 0, 1, months) "
            'FOR EACH Promotions.id'
        )
        try:
            request = PredictiveQuery(text, schema).materialize(
                indices=ids.tolist(),
                anchor_time=anchor,
                data_coverage=data_coverage,
            )
        except StructuredDataError as error:
            errors[measure] = str(error)
            continue
        (window,) = request.prediction_windows
        if (window.start_exclusive, window.end_inclusive) != (anchor, month):
            raise ValueError(
                'Both measures must predict the same calendar month.'
            )
        requests[measure] = request

    scores = {}
    for measure, request in requests.items():
        try:
            result = client.predict(request, model=KumoRelational())
        except StructuredDataError as error:
            errors[measure] = str(error)
            continue
        for item in result.items:
            scores[measure, item.id] = item.prediction

    rows = []
    for key in ids:
        for measure, (_, unit) in MEASURES.items():
            value = scores.get((measure, key))
            reason = None
            if pd.isna(value):
                detail = errors.get(
                    measure, 'No prediction for this promotion.'
                )
                reason = f'{measure} unavailable. {detail}'
            rows.append((key, month, measure, unit, value, reason))
    return pd.DataFrame(
        rows,
        columns=[
            'promotion_id',
            'month',
            'measure',
            'unit',
            'prediction',
            'error',
        ],
    )
