# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Undated model inputs need every nearest parent clock before sampling."""

from __future__ import annotations

import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from customer_journeys import PartialPartnerSource
from generated_sources import PartnerLikeSource, arrow, opened

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema

ANCHOR = pd.Timestamp('2024-06-01')


def world() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    data = {
        'products': pd.DataFrame({'product_id': range(40), 'score': range(40)}),
        'orders': pd.DataFrame(
            {
                'order_id': range(4),
                'placed': pd.to_datetime(
                    ['2024-07-01', '2024-05-01', None, '2024-04-01']
                ),
            }
        ),
        'items': pd.DataFrame(
            [
                (p * 5 + k, p, o, k)
                for p in range(40)
                for k, o in enumerate([0, 1, 2, 99, 3])
            ],
            columns=['item_id', 'product_id', 'order_id', 'marker'],
        ),
    }
    given = {
        'primary_keys': {
            'products': 'product_id',
            'orders': 'order_id',
            'items': 'item_id',
        },
        'time_columns': {'orders': 'placed'},
        'relationships': [
            Relationship('items', 'product_id', 'products', 'product_id'),
            Relationship('items', 'order_id', 'orders', 'order_id'),
        ],
    }
    return data, given


def materialize(
    source: str,
    tmp_path: Path,
    *,
    data: Any = None,
    given: Any = None,
    **options: Any,
) -> Any:
    if data is None:
        data, given = world()
    ctx = (
        nullcontext(
            (
                PartialPartnerSource
                if source == 'partial'
                else PartnerLikeSource
            )({name: arrow(frame) for name, frame in data.items()})
        )
        if source in ('partner', 'partial')
        else opened(source, data, tmp_path)
    )
    with ctx as db:
        schema = (
            Schema.from_data(
                data,
                **{
                    key: value
                    for key, value in given.items()
                    if key != 'check_keys'
                },
            )
            if db is None
            else Schema.from_source(db, **given)
        )
        query = options.pop(
            'query', 'PREDICT products.score FOR EACH products.product_id'
        )
        return PredictiveQuery(query, schema).materialize(
            **{
                'model': KumoRelational(),
                'indices': [0, 1],
                'anchor_time': ANCHOR,
                'num_context_samples': 8,
                'random_seed': 7,
                'num_hops': 2,
                'num_neighbors': [2, 2],
                **options,
            }
        )


def item_rows(request: Any, half: str) -> pd.DataFrame:
    part = request.payloads[0][half]
    table = part['related_tables']['items']
    return pd.DataFrame(table['rows'], columns=table['columns'])


@pytest.mark.parametrize(
    'source',
    ['frames', 'duckdb', 'sqlite', 'custom', 'partner', 'partial', 'postgres'],
)
def test_parent_availability_is_applied_before_the_neighbor_limit(
    source: str, tmp_path: Path
) -> None:
    request = materialize(
        source, tmp_path, exclude_cols_dict={'orders': ['placed']}
    )
    for half in ('context', 'predict'):
        rows = item_rows(request, half)
        assert len(rows) > 0
        assert set(rows['marker']) == {1, 4}
        assert (
            rows.groupby('instance_id')['marker']
            .apply(lambda values: sorted(values))
            .tolist()
            == [[1, 4]] * rows['instance_id'].nunique()
        )
        assert (
            'placed'
            not in request.payloads[0][half]['related_tables']['orders'][
                'columns'
            ]
        )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_each_example_uses_its_own_cutoff(source: str, tmp_path: Path) -> None:
    data, given = world()
    data['products']['created'] = pd.to_datetime(
        ['2024-05-15', '2024-04-15'] * 20
    )
    given['time_columns']['products'] = 'created'
    request = materialize(
        source,
        tmp_path,
        data=data,
        given=given,
        anchor_time='entity',
        num_neighbors=[5, 5],
    )
    for half in ('context', 'predict'):
        part = request.payloads[0][half]
        instances = pd.DataFrame(
            part['instance_table']['rows'],
            columns=part['instance_table']['columns'],
        )
        rows = item_rows(request, half)
        anchors = dict(
            zip(
                instances['instance_id'],
                pd.to_datetime(instances['__kumo_anchor_time'], utc=True),
                strict=True,
            )
        )
        for instance, markers in rows.groupby('instance_id')['marker']:
            expected = {1, 4} if anchors[instance].month == 5 else {4}
            assert set(markers) == expected
    prediction = request.payloads[0]['predict']['instance_table']
    assert (
        len(
            set(
                pd.DataFrame(prediction['rows'], columns=prediction['columns'])[
                    '__kumo_anchor_time'
                ]
            )
        )
        == 2
    )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_all_nearest_clocks_follow_chains_and_stop_at_cycles(
    source: str, tmp_path: Path
) -> None:
    data, given = world()
    data['items']['bridge_id'] = data['items']['marker']
    data['bridges'] = pd.DataFrame(
        {
            'bridge_id': range(5),
            'release_id': range(5),
            'back_item_id': range(5),
        }
    )
    data['releases'] = pd.DataFrame(
        {
            'release_id': range(5),
            'released': pd.to_datetime(
                [
                    '2024-04-01',
                    '2024-07-01',
                    '2024-04-01',
                    '2024-04-01',
                    '2024-04-01',
                ]
            ),
        }
    )
    # A clock beyond the already timed order is not an availability clock.
    data['orders']['supplier_id'] = 0
    data['suppliers'] = pd.DataFrame(
        {'supplier_id': [0], 'opened': pd.to_datetime(['2025-01-01'])}
    )
    given['primary_keys'].update(
        bridges='bridge_id', releases='release_id', suppliers='supplier_id'
    )
    given['time_columns'].update(releases='released', suppliers='opened')
    given['relationships'].extend(
        [
            Relationship('items', 'bridge_id', 'bridges', 'bridge_id'),
            Relationship('bridges', 'release_id', 'releases', 'release_id'),
            Relationship('bridges', 'back_item_id', 'items', 'item_id'),
            Relationship('orders', 'supplier_id', 'suppliers', 'supplier_id'),
        ]
    )
    request = materialize(
        source, tmp_path, data=data, given=given, num_hops=1, num_neighbors=[1]
    )
    for half in ('context', 'predict'):
        rows = item_rows(request, half)
        assert set(rows['marker']) == {4}
        assert rows.groupby('instance_id').size().eq(1).all()


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_parent_availability_follows_composite_keys(
    source: str, tmp_path: Path
) -> None:
    data, given = world()
    data['orders']['region'] = 'home'
    data['items']['region'] = 'home'
    shadow = data['orders'].copy()
    shadow['region'] = 'away'
    shadow['placed'] = pd.Timestamp('2025-01-01')
    data['orders'] = pd.concat([data['orders'], shadow], ignore_index=True)
    given['primary_keys']['orders'] = ['order_id', 'region']
    # Composite relationships are inferred by their named key components.
    given.pop('relationships')
    request = materialize(source, tmp_path, data=data, given=given)
    for half in ('context', 'predict'):
        assert set(item_rows(request, half)['marker']) == {1, 4}


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_unknown_availability_is_explained_without_inventing_a_clock(
    source: str, tmp_path: Path
) -> None:
    data, given = world()
    given['time_columns']['orders'] = None
    with pytest.warns(
        UserWarning, match='Historical availability is unknown'
    ) as caught:
        request = materialize(
            source,
            tmp_path,
            data=data,
            given=given,
            num_hops=1,
            num_neighbors=[5],
        )
    notices = [
        str(item.message)
        for item in caught
        if 'Historical availability is unknown' in str(item.message)
    ]
    assert len(notices) == 1
    assert 'items' in notices[0]
    assert set(item_rows(request, 'predict')['marker']) == {0, 1, 2, 3, 4}


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_ambiguous_parent_clocks_are_refused(
    source: str, tmp_path: Path
) -> None:
    from sdm_client.errors import StructuredDataError

    data, given = world()
    given['check_keys'] = False
    duplicate = data['orders'].iloc[[1]].copy()
    duplicate['placed'] = pd.Timestamp('2025-01-01')
    padding = pd.DataFrame(
        {'order_id': range(100, 200), 'placed': pd.Timestamp('2024-04-01')}
    )
    data['orders'] = pd.concat(
        [data['orders'], duplicate, padding], ignore_index=True
    )
    with pytest.raises(
        StructuredDataError, match='(?i)(unique|repeated|duplicate)'
    ):
        materialize(source, tmp_path, data=data, given=given)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_an_unavailable_requested_entity_is_refused_without_dropping_its_identity(
    source: str, tmp_path: Path
) -> None:
    from sdm_client.errors import StructuredDataError

    with pytest.raises(
        StructuredDataError, match='(?i)(entity|availability|cutoff)'
    ):
        materialize(
            source,
            tmp_path,
            query='PREDICT items.marker FOR EACH items.item_id',
            indices=[0],
            context_indices=[6, 9],
            num_hops=1,
            num_neighbors=[0],
        )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_parent_availability_filters_context_before_selecting_its_size(
    source: str, tmp_path: Path
) -> None:
    request = materialize(
        source,
        tmp_path,
        query='PREDICT items.marker FOR EACH items.item_id',
        indices=[1],
        context_indices=list(range(5, 55)),
        num_hops=1,
        num_neighbors=[0],
    )
    context = request.context.instance_table
    assert request.context_rows == 8
    assert {int(key) % 5 for key in context['__kumo_entity_ref_0']} <= {1, 4}
    assert request.predict_rows == 1


def test_opaque_neighbor_bounds_do_not_silently_underfill_after_availability_filtering(
    tmp_path: Path,
) -> None:
    from sdm_client.errors import StructuredDataError

    with pytest.raises(StructuredDataError, match='numeric num_neighbors'):
        materialize('duckdb', tmp_path, num_hops=1, num_neighbors=['1 + 1'])


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('historical', [False, True])
def test_unknown_root_availability_warns_once_only_with_a_historical_cutoff(
    source: str, historical: bool, tmp_path: Path
) -> None:
    data, _ = world()
    data = {'products': data['products']}
    given = {
        'primary_keys': {'products': 'product_id'},
        'time_columns': {'products': None},
        'relationships': [],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = materialize(
            source,
            tmp_path,
            data=data,
            given=given,
            anchor_time=ANCHOR if historical else None,
            num_hops=1,
            num_neighbors=[0],
            rows_per_call=1,
        )
    notices = [
        str(item.message)
        for item in caught
        if 'Historical availability is unknown' in str(item.message)
    ]
    assert len(request.payloads) == 2
    assert len(notices) == int(historical)
    if notices:
        assert 'products' in notices[0]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_a_target_foreign_key_keeps_its_clock_control_without_exposing_the_answer(
    source: str, tmp_path: Path
) -> None:
    from sdm_client.errors import StructuredDataError

    options = dict(
        query='PREDICT items.order_id FOR EACH items.item_id',
        context_indices=[6, 9],
        num_hops=1,
        num_neighbors=[5],
    )
    with pytest.raises(
        StructuredDataError, match='(?i)(entity|availability|cutoff)'
    ):
        materialize(source, tmp_path, indices=[0], **options)
    request = materialize(source, tmp_path, indices=[1], **options)
    for half in ('context', 'predict'):
        related = request.payloads[0][half]['related_tables']
        assert 'order_id' not in related['items']['columns']
        assert 'orders' not in related
        assert 'marker' in related['items']['columns']
