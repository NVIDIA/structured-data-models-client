# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare chat models on the same synthetic questions and data sources."""

import argparse
import json
import math
import os
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import pandas as pd
import text2pql as bench
from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Schema,
    StructuredDataError,
)

SOURCES = ('frames', 'duckdb', 'custom', 'partner')


def trials():
    index = 0
    for suite, datasets in (
        ('standard', bench.suites()),
        ('guardrails', bench.guardrails()),
        ('holdout', bench.holdout()),
    ):
        for i, (data, options, allowed, cases) in enumerate(datasets):
            if suite == 'holdout':
                cases = [cases[i % len(cases)]]
            for case in cases:
                for mode in ('agent', 'repair') if case.broken else ('agent',):
                    source = SOURCES[index % len(SOURCES)]
                    yield (
                        (source, case.name, mode),
                        suite,
                        data,
                        options,
                        allowed,
                        case,
                    )
                    index += 1


def verdict(row):
    if row['status'] == 'transport_error':
        return 'transport_error'
    if row['expected'] != 'ready':
        if row['query'] or row['status'] == 'ready':
            return 'unexpected_query'
        return 'pass' if row['correct'] else 'wrong_stop'
    if row['status'] != 'ready':
        return 'missed_answer'
    if not row['correct']:
        return 'query_mismatch'
    if not set(row['required_lookups']).issubset(row['lookups']) or (
        bench.canonical(row['query']) != bench.canonical(row['reference'])
    ):
        return 'review'
    return 'pass'


def inputs(case):
    return dict(
        question=case.question,
        context=case.context,
        reference=case.expected,
        expected_via=list(case.via),
        expected_clock=case.clock,
    )


def summary(rows, expected):
    ids = {(r['source'], r['case'], r['mode']) for r in rows}
    if len(rows) != len(ids) or ids != expected.keys():
        raise ValueError('Comparison has incomplete or duplicate trials')
    for row in rows:
        fields = expected[row['source'], row['case'], row['mode']]
        if any(row[key] != value for key, value in fields.items()):
            raise ValueError(f'Question or reference changed for {row["case"]}')
    counts = Counter(verdict(r) for r in rows)
    return {
        'model': rows[0]['model'],
        'trials': len(rows),
        'pass': counts['pass'],
        'unexpected_query': counts['unexpected_query'],
        **counts,
        'median_seconds': round(median(r['seconds'] for r in rows), 2),
        'review_cases': [
            f'{r["mode"]}/{r["case"]}' for r in rows if verdict(r) != 'pass'
        ],
    }


def measure(case, schema, mode, allowed):
    start = time.monotonic()
    try:
        return bench.score(case, schema, mode, allowed)
    except StructuredDataError as exc:
        if exc.code != 'TRANSPORT_ERROR':
            raise
        return dict(
            case=case.name,
            mode=mode,
            expected='ready'
            if case.expected.startswith('PREDICT')
            else case.expected,
            status='transport_error',
            correct=False,
            query=None,
            seconds=round(time.monotonic() - start, 3),
        )


def run(model, scratch):
    for (source, _, mode), suite, data, options, allowed, case in trials():
        with bench.opened(source, data, scratch) as db:
            schema = (
                Schema.from_data(data, **options)
                if db is None
                else Schema.from_source(db, **options)
            )
            if model is None:
                if case.expected.startswith('PREDICT'):
                    ref = PredictiveQuery(
                        case.expected,
                        schema,
                        via=case.via,
                        window_on=case.clock,
                    )
                    bench.agent.validate(ref, group_by=case.groups)
                    if ref.labels(50).empty:
                        raise ValueError(f'No reference labels for {case.name}')
                continue
            row = measure(case, schema, mode, allowed)
            row.update(model=model, suite=suite, source=source, **inputs(case))
            print(json.dumps(row), flush=True)


def journey(schema, client, case):
    question = 'Predict the total sales amount to women per promotion.'
    initial = bench.SDMClient.text2pql(
        question, schema, context=case.context, value_columns=case.lookups
    )
    if (
        initial.status != 'clarify'
        or not initial.message
        or initial.query is not None
    ):
        return 'first_turn', initial.status
    result = bench.SDMClient.text2pql(
        question + '\nUse the next 30 days.',
        schema,
        context=case.context,
        value_columns=case.lookups,
    )
    if result.status != 'ready':
        return 'reply', result.status
    query = result.query
    if (
        set(result.lookups) != set(case.lookups)
        or bench.canonical(query.text) != bench.canonical(case.expected)
        or not bench.matches_history(
            query, PredictiveQuery(case.expected, schema)
        )
    ):
        return 'query', 'review'
    ids = ['promo3', 'promo0', 'promo1']
    model = KumoRelational()
    request = query.materialize(
        indices=ids,
        model=model,
        num_context_samples=60,
        anchor_time=pd.Timestamp('2025-12-28'),
        context_anchor_time=pd.Timestamp('2025-06-01'),
    )
    items = client.predict(request, model=model).items
    if [item.id for item in items] != ids or not all(
        math.isfinite(float(item.prediction)) for item in items
    ):
        return 'prediction', 'mismatch'
    return 'prediction', 'pass'


def conversations(model, scratch):
    data, options, _, cases = next(bench.suites())
    case = next(c for c in cases if c.name == 'women')
    with bench.SDMClient(
        os.environ['SDM_RELATIONAL_URL'], timeout=120
    ) as client:
        for source in ('duckdb', 'custom', 'partner'):
            with bench.opened(source, data, scratch) as db:
                schema = Schema.from_source(db, **options)
                for context in (
                    None,
                    "We record women as 'Female' in customers.gender.",
                ):
                    try:
                        stage, outcome = journey(
                            schema, client, replace(case, context=context)
                        )
                    except StructuredDataError as exc:
                        stage, outcome = 'sdk', exc.code
                    print(
                        json.dumps(
                            dict(
                                model=model,
                                source=source,
                                context=context,
                                stage=stage,
                                outcome=outcome,
                            )
                        ),
                        flush=True,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        '--journey',
        nargs='+',
        help='Live chat models for a separate clarification and prediction test',
    )
    action.add_argument('--models', nargs='+', help='Live chat model IDs')
    action.add_argument(
        '--check', action='store_true', help='Check references offline'
    )
    action.add_argument(
        '--summarize', type=Path, nargs='+', help='Compare saved JSONL files'
    )
    args = parser.parse_args()
    if args.summarize:
        expected = {key: inputs(case) for key, *_, case in trials()}
        results = defaultdict(list)
        for path in args.summarize:
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    results[row['model']].append(row)
        if not results:
            parser.error('No trials to compare')
        summaries = [summary(rows, expected) for rows in results.values()]
        for result in summaries:
            print(json.dumps(result))
        return
    models = args.models or args.journey
    if args.journey and not os.getenv('SDM_RELATIONAL_URL'):
        parser.error('Set SDM_RELATIONAL_URL for live prediction')
    if models and len(set(models)) != len(models):
        parser.error('Specify each model once')
    with tempfile.TemporaryDirectory() as directory:
        if args.check:
            run(None, Path(directory))
            return
        for model in models:
            with patch.dict(os.environ, SDM_LLM_MODEL=model):
                if args.journey:
                    conversations(model, Path(directory))
                else:
                    run(model, Path(directory))


if __name__ == '__main__':
    main()
