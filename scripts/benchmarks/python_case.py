#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public Python benchmark child. Import/provenance probes run in separate processes."""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import time
from pathlib import Path

ENTRY_EPOCH = time.time()


def probe():
    import sdm_client

    versions = {
        dist.metadata['Name']: dist.version
        for dist in importlib.metadata.distributions()
    }
    packages = {}
    for name in (
        'sdm_client',
        'sdm_api',
        'sdm_connectors',
        'predictive_query',
        'sdm_relational_engine',
    ):
        spec = importlib.util.find_spec(name)
        if spec and spec.origin:
            packages[name] = str(Path(spec.origin).parent)
    spec = importlib.util.find_spec('sdm_client._native')
    native = (
        hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
        if spec
        else None
    )
    return {
        'versions': versions,
        'dependency_sha256': hashlib.sha256(
            json.dumps(versions, sort_keys=True).encode()
        ).hexdigest(),
        'packages': packages,
        'native_sha256': native,
        'python': platform.python_version(),
        'client_file': sdm_client.__file__,
        'legacy_extensions': {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for package in packages.values()
            for path in Path(package).rglob('*.so')
        },
    }


def gradient_capable(client):
    """The public view export survives instance-only result attributes."""
    view = getattr(client, 'GradientExplanations', None)
    return view is not None and callable(getattr(view, 'to_pandas', None))


def run(args):
    imported = time.perf_counter()
    import pandas as pd
    import sdm_client
    from sdm_client import (
        KumoRelational,
        KumoTabular,
        PredictionResult,
        PredictiveQuery,
        Relationship,
        Request,
        Schema,
        SDMClient,
    )

    import_seconds = time.perf_counter() - imported
    fixed = os.environ['SDM_BENCH_FIXED'] == '1'
    model = (
        KumoTabular()
        if args.workload == 'tabular-session'
        else KumoRelational()
    )
    outputs = (
        ['prediction', 'explanation'] if args.gradients else ['prediction']
    )
    if args.gradients and not gradient_capable(sdm_client):
        print(
            json.dumps(
                {
                    'entry_epoch_seconds': ENTRY_EPOCH,
                    'status': 'unsupported',
                    'reason': 'This pinned client has no gradient result API',
                    'import_seconds': import_seconds,
                }
            )
        )
        return
    setup = time.perf_counter()
    users = pd.DataFrame(
        {
            'id': range(args.rows),
            **{
                f'x{column}': [
                    float((row + column) % 97) for row in range(args.rows)
                ]
                for column in range(args.width)
            },
            'y': [float(row % 31) for row in range(args.rows)],
        }
    )
    score_start = (
        args.rows
        if args.workload == 'tabular-session'
        else args.rows - args.scores
    )
    scoring = pd.DataFrame(
        {
            'id': range(score_start, score_start + args.scores),
            **{
                f'x{column}': [
                    float((row + column) % 97)
                    for row in range(score_start, score_start + args.scores)
                ]
                for column in range(args.width)
            },
        }
    )
    events = (
        None
        if args.workload == 'tabular-session'
        else pd.DataFrame(
            {
                'event_id': range(args.rows * args.degree),
                'id': [
                    row // args.degree for row in range(args.rows * args.degree)
                ],
                'value': [
                    float(row % 13) for row in range(args.rows * args.degree)
                ],
            }
        )
    )
    source = connection = None
    if args.workload == 'relational-sqlite':
        import adbc_driver_sqlite.dbapi
        import pyarrow as pa
        from sdm_client import SQLiteSource

        connection = adbc_driver_sqlite.dbapi.connect()
        with connection.cursor() as cursor:
            for name, frame in [('users', users), ('events', events)]:
                cursor.adbc_ingest(
                    name,
                    pa.Table.from_pandas(frame, preserve_index=False),
                    mode='create',
                )
        connection.commit()
        source = SQLiteSource(connection)
    client = SDMClient(url=os.environ['SDM_BENCH_URL'])
    setup_seconds = time.perf_counter() - setup
    results = []
    try:
        for iteration in range(1 + args.warmups + args.loops):
            values = {}

            def timed(name, call, values=values):
                start = time.perf_counter()
                result = call()
                values[name] = time.perf_counter() - start
                return result

            if args.workload == 'tabular-session':
                request = timed(
                    'request_prepare',
                    lambda: Request(
                        users, scoring, target='y', task='regression'
                    ),
                )
                fitted = timed(
                    'fit_http',
                    lambda request=request: client.fit(
                        request, model=model, outputs=outputs
                    ),
                )
                try:
                    result = timed(
                        'score_http_decode',
                        lambda fitted=fitted, request=request: fitted.predict(
                            request
                        ),
                    )
                finally:
                    timed('session_close_http', fitted.close)
            else:

                def schema_for_inputs():
                    schema = (
                        Schema.from_source(
                            source,
                            {'users': 'users', 'events': 'events'},
                            primary_keys={'users': 'id', 'events': 'event_id'},
                        )
                        if source
                        else Schema.from_data(
                            {'users': users, 'events': events},
                            primary_keys={'users': 'id', 'events': 'event_id'},
                        )
                    )
                    schema.relationships = [
                        Relationship('events', 'id', 'users', 'id')
                    ]
                    schema['users']['y'].stype = 'numerical'
                    for column in range(args.width):
                        schema['users'][f'x{column}'].stype = 'numerical'
                    return schema

                schema = timed('schema', schema_for_inputs)
                query = timed(
                    'pql',
                    lambda schema=schema: PredictiveQuery(
                        'PREDICT users.y FOR EACH users.id', schema
                    ),
                )
                request = timed(
                    'materialize_sample_encode',
                    lambda query=query: query.materialize(
                        model=model,
                        indices=list(range(args.rows - args.scores, args.rows)),
                        num_context_samples=min(args.rows - args.scores, 32),
                        random_seed=7,
                        num_neighbors=[args.degree],
                        num_hops=1,
                    ),
                )
                result = timed(
                    'predict_http_decode',
                    lambda request=request: client.predict(
                        request, model=model, outputs=outputs
                    ),
                )
            frame = timed('result_view', result.to_pandas)
            if len(frame) != args.scores or (
                fixed and not (frame['prediction'] == 1.0).all()
            ):
                raise AssertionError(
                    'fixed response row/value contract differs'
                )
            gradient_cells = 0
            if args.gradients:
                explanations = timed(
                    'gradient_view',
                    lambda result=result: (
                        result.explanations.gradients.to_pandas()
                    ),
                )
                gradient_cells = len(explanations)
                if (
                    not gradient_cells
                    or len(result.explanations.gradients) != args.scores
                    or (fixed and not (explanations['gradient'] == 0.25).all())
                ):
                    raise AssertionError('gradient response contract differs')
            if args.gradients:
                values['result_merge'] = None
            else:
                merged = timed(
                    'result_merge',
                    lambda result=result: PredictionResult.merge(
                        [result, result]
                    ),
                )
                if len(merged) != 2 * args.scores:
                    raise AssertionError('merge row count differs')
            results.append(
                {
                    'phase': 'cold-first'
                    if iteration == 0
                    else 'warmup'
                    if iteration <= args.warmups
                    else 'warm',
                    'seconds': values,
                    'gradient_cells': gradient_cells,
                }
            )
    finally:
        start = time.perf_counter()
        client.close()
        close_seconds = time.perf_counter() - start
        if connection:
            connection.close()
    highwater = None
    if platform.system() == 'Linux':
        import resource

        highwater = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    print(
        json.dumps(
            {
                'entry_epoch_seconds': ENTRY_EPOCH,
                'status': 'passed',
                'import_seconds': import_seconds,
                'setup_seconds': setup_seconds,
                'client_close_seconds': close_seconds,
                'iterations': results,
                'unavailable_phases': {
                    'result_merge': 'Duplicate-result gradient merging is outside the shared public scope of the pinned clients'
                }
                if args.gradients
                else {},
                'inputs': vars(args),
                'input_rows': {
                    'users': args.rows,
                    'scores': args.scores,
                    'events': 0
                    if args.workload == 'tabular-session'
                    else args.rows * args.degree,
                },
                'process_highwater_rss_bytes': highwater,
                'native_load': 'included in import or first public native operation; not separately observable',
                'sql_query_count': None if source else 0,
                'native_call_count': None,
                'counter_note': 'No production instrumentation; SQL/native counts unavailable for source execution',
                'gc': 'runtime default, no forced collection',
                'trace': 'disabled',
            }
        )
    )


def peak_rss_bytes():
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == 'Darwin' else peak * 1024


def scale(args):
    """One label read of a cost-at-scale shape (`tests/scale_shapes.py`)
    over the DuckDB file `args.data`, timed, with each label's digest and,
    with `--check`, its agreement with the direct DuckDB computation."""
    import struct
    import sys
    import warnings
    from contextlib import ExitStack
    from unittest.mock import patch

    import duckdb
    import pandas as pd
    from sdm_client import (
        DuckDBSource,
        KumoRelational,
        PredictiveQuery,
        Relationship,
        Schema,
    )

    sys.path.insert(0, str(Path(args.tests)))
    import scale_shapes

    held = scale_shapes.SHAPES[args.shape]
    connection = duckdb.connect(args.data, read_only=True)
    if args.threads:
        # One thread reads the rows in one order on every run, so a float
        # sum, added in the order the rows arrive, is the same bit for bit.
        connection.execute(f'SET threads = {args.threads}')
    reads = returned = totals = 0
    if args.custom:
        # A source of one's own that answers only describe and scan, over
        # the same tables held in memory; loading them is not timed.
        from generated_sources import InMemorySource
        from sdm_client.provider import Fallback

        class ScanOnly(InMemorySource):
            # The tests' 10,000,000-row fallback ceiling, raised past
            # these tables, so the client answers the rest from scans.
            def capabilities(self):
                return dataclasses.replace(
                    super().capabilities(),
                    fallback=Fallback(max_rows=2**40, max_bytes=2**40),
                )

            def answer(self, request, expected):
                nonlocal reads, returned
                result = super().answer(request, expected)
                if request.name == 'scan':
                    reads += 1
                    returned += result.num_rows
                return result

        source = ScanOnly(
            {
                name: connection.execute(
                    f'SELECT * FROM "{name}"'
                ).to_arrow_table()
                for name in held['tables']
            }
        )
    else:
        source = DuckDBSource(connection)
    with ExitStack() as hooks, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if not args.custom:
            from sdm_client._rust.sql_kit import KitRun

            execute = KitRun._run

            def measured(kit, plan, request, binds):
                nonlocal reads, returned, totals
                result = execute(kit, plan, request, binds)
                reads += 1
                returned += result.num_rows
                totals += json.loads(request)['request'] == 'path_totals'
                return result

            hooks.enter_context(patch.object(KitRun, '_run', measured))
            if args.steps:
                declared = KitRun._cores_capabilities

                def steps(kit):
                    # Override the public flag when wire capabilities merge.
                    return {**declared(kit), 'join_paths': False}

                hooks.enter_context(
                    patch.object(KitRun, '_cores_capabilities', steps)
                )
        started = time.perf_counter()
        schema = Schema.from_source(
            source,
            primary_keys=held['keys'],
            time_columns={'facts': 'ts'},
            relationships=[Relationship(*link) for link in held['links']],
        )
        reads = returned = totals = 0
        described = time.perf_counter()
        request = PredictiveQuery(
            scale_shapes.query(args.shape, args.target, args.open), schema
        ).materialize(
            indices=[held['predict']],
            model=KumoRelational(),
            anchor_time=pd.Timestamp(args.predict_at),
            num_context_samples=args.context,
        )
        finished = time.perf_counter()
        peak = peak_rss_bytes()
    if args.steps and totals:
        raise RuntimeError('The step-by-step run used source totals')
    table = request.payloads[0]['context']['instance_table']
    rows = pd.DataFrame(table['rows'], columns=table['columns'])
    anchors = pd.to_datetime(rows['__kumo_anchor_time'])
    if anchors.dt.tz is not None:
        anchors = anchors.dt.tz_localize(None)
    got = pd.DataFrame(
        {
            'entity': rows['__kumo_entity_ref_0'],
            'anchor': anchors,
            'label': rows['TARGET'].astype(float),
        }
    )
    digest = hashlib.sha256()
    for entity, anchor, label in got.itertuples(index=False):
        digest.update(f'{entity}|{anchor.value}|'.encode())
        digest.update(struct.pack('<f', label))
    disagreeing = None
    if args.check:
        exact = scale_shapes.TARGETS[args.target][1]
        want = scale_shapes.oracle(connection, args.shape, args.target, got)
        disagreeing = sum(
            not scale_shapes.agrees(label, value, magnitude, exact)
            for label, (value, magnitude) in zip(
                got['label'], want, strict=True
            )
        )
    print(
        json.dumps(
            {
                'entry_epoch_seconds': ENTRY_EPOCH,
                'status': 'passed',
                'shape': args.shape,
                'target': args.target,
                'open': args.open,
                'describe_seconds': described - started,
                'materialize_seconds': finished - described,
                'examples': len(got),
                'labels_sha256': digest.hexdigest(),
                'disagreeing': disagreeing,
                'materialize_reads': reads,
                'path_totals_reads': totals,
                'materialize_rows_returned': returned,
                'process_highwater_rss_bytes': peak,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--workload', default='tabular-session')
    # relational-duckdb-scale only.
    parser.add_argument('--data')
    parser.add_argument('--tests')
    parser.add_argument('--shape')
    parser.add_argument('--target')
    parser.add_argument('--open', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--predict-at', default='2024-01-01')
    parser.add_argument('--context', type=int, default=None)
    parser.add_argument('--threads', type=int, default=None)
    parser.add_argument('--steps', action='store_true')
    parser.add_argument('--custom', action='store_true')
    for name, default in [
        ('rows', 1000),
        ('scores', 10),
        ('width', 4),
        ('degree', 4),
        ('warmups', 3),
        ('loops', 8),
        ('gradients', 0),
    ]:
        parser.add_argument('--' + name, type=int, default=default)
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe()))
    elif args.workload == 'relational-duckdb-scale':
        scale(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
