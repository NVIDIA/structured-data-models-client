# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public PQL selection, model bytes and result regression contracts."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest
from tabular_pql_fixtures import (
    INDEX_FAMILIES,
    INDEX_SAMPLE_COUNTS,
    LABEL_FAMILIES,
    indexed_frame,
    label_frame,
)

from sdm_client import KumoTabular, PredictiveQuery, SDMClient


def expected_case(group: str, family: str, entrypoint: str) -> dict[str, Any]:
    """Independent pandas oracle for the public sampling/order contract.

    The fixtures contain valid targets and score only the last entity.
    A supplied prediction frame keeps all other rows in source order.
    Limited context uses seed 42, then stable index ordering and represented
    numeric values rather than platform-specific NumPy promotion. No client helper computes this.
    Prediction values and output columns are fixed, not candidate recordings.
    This checks same-runtime ordering and errors, not historical cross-runtime
    acceptance; those receipts remain preserved separately.
    """
    data = (label_frame if group == 'labels' else indexed_frame)(family)
    context = data.iloc[:-1]
    context_ids = None
    try:
        if entrypoint == 'indices':
            context = context.sample(
                n=INDEX_SAMPLE_COUNTS.get(family, 40), random_state=42
            )
            if family.startswith('numpy_'):
                # Compare represented values, not NumPy scalar promotion rules.
                def numeric_key(value):
                    if pd.isna(value):
                        return (1, 0)
                    return (
                        0,
                        value.item()
                        if isinstance(value, np.generic)
                        else value,
                    )

                positions = sorted(
                    range(len(context)),
                    key=lambda i: numeric_key(context.index[i]),
                )
                # DataFrame.iloc can overflow while comparing huge numeric
                # indexes on pandas 2.3; the oracle needs only row IDs.
                context_ids = context['id'].to_numpy()[positions].tolist()
            else:
                context = context.sort_index(kind='stable')
    except (TypeError, ValueError, OverflowError) as error:
        return {'error': {'type': type(error).__name__, 'message': str(error)}}
    return {
        'context_ids': (
            context['id'].tolist() if context_ids is None else context_ids
        ),
        'prediction': {
            'columns': ['row_index', 'id', 'prediction'],
            'rows': [{'row_index': 0, 'id': len(data) - 1, 'prediction': 0.0}],
        },
    }


@pytest.mark.parametrize('family', LABEL_FAMILIES)
@pytest.mark.parametrize('entrypoint', ['indices', 'predict'])
def test_exact_label_materialization_and_prediction(
    family: str,
    entrypoint: str,
) -> None:
    reference = expected_case('labels', family, entrypoint)
    data = label_frame(family)
    arguments = (
        {'indices': [80], 'num_context_samples': 40}
        if entrypoint == 'indices'
        else {'predict': data.iloc[[80]].drop(columns=['target'])}
    )
    if 'error' in reference:
        error_type = {
            'TypeError': TypeError,
            'OverflowError': OverflowError,
            'ValueError': ValueError,
        }[reference['error']['type']]
        with pytest.raises(error_type) as caught:
            query(data).materialize(
                **arguments,
                task='regression',
            )
        said = str(caught.value)
        expected = reference['error']['message']
        if family in ('decimal_text', 'datetime_integer'):
            assert 'not supported between instances' in said
        elif family == 'date_datetime_mismatch':
            assert sorted(said.split()) == sorted(expected.split())
        else:
            assert said == expected
        return
    request = query(data).materialize(
        **arguments,
        task='regression',
    )
    assert (
        request.context.instance_table['id'].tolist()
        == reference['context_ids']
    )
    endpoint = Endpoint(1)
    client = SDMClient.__new__(SDMClient)
    client._start(endpoint)
    try:
        result = client.predict(request, model=KumoTabular())
        assert [
            row[0]
            for row in endpoint.calls[0]['context']['instance_table']['rows']
        ] == reference['context_ids']
        assert (
            result.to_pandas().columns.tolist()
            == reference['prediction']['columns']
        )
        assert (
            result.to_pandas().to_dict(orient='records')
            == reference['prediction']['rows']
        )
    finally:
        client.close()


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'id': range(11),
            'feature': [i * 0.5 for i in range(11)],
            'target': [100.0 + i for i in range(11)],
        },
        index=list(range(110, 99, -1)),
    )


def query(data: pd.DataFrame) -> PredictiveQuery:
    return PredictiveQuery(
        'PREDICT data.target FOR EACH data.id', {'data': data}
    )


class Endpoint:
    url = 'http://localhost'

    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.calls: list[dict[str, Any]] = []

    def predict(self, body: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(body)
        return {
            'model': 'kumo-tabular',
            'id': 'pql-answer',
            'predictions': [
                {'row_index': i, 'prediction': float(i)}
                for i in range(self.rows)
            ],
            'metadata': {},
        }

    def predict_body(self, body: bytes) -> bytes:
        return json.dumps(self.predict(json.loads(body))).encode()

    def close(self) -> None:
        pass


def test_sampled_context_reaches_model_in_sorted_draw_order() -> None:
    request = query(frame()).materialize(
        indices=[10], num_context_samples=3, task='regression'
    )
    # RandomState42 chooses candidate offsets8,1,5. Descending source index
    # labels then order those sampled rows8,5,1, not source order1,5,8.
    assert request.context.instance_table['id'].tolist() == [8, 5, 1]
    endpoint = Endpoint(1)
    client = SDMClient.__new__(SDMClient)
    client._start(endpoint)
    result = client.predict(request, model=KumoTabular())
    assert [
        row[0] for row in endpoint.calls[0]['context']['instance_table']['rows']
    ] == [8, 5, 1]
    assert len(result.to_pandas()) == 1


def test_unreduced_context_retains_candidate_order() -> None:
    request = query(frame()).materialize(
        indices=[10], num_context_samples=10, task='regression'
    )
    assert request.context.instance_table['id'].tolist() == list(range(10))
    assert request.context.instance_table.index.tolist() == list(
        range(110, 100, -1)
    )


def test_repeated_keys_expand_every_matching_position() -> None:
    data = frame()
    asked = query(data)
    data.loc[109, 'id'] = 0
    request = asked.materialize(
        indices=[0, 10, 0], num_context_samples=10, task='regression'
    )
    assert request.predict.instance_table['id'].tolist() == [0, 0, 10, 0, 0]
    assert request.context.instance_table['id'].tolist() == list(range(2, 10))


def test_supplied_frame_excludes_matching_keys_and_unknown_targets() -> None:
    data = frame()
    data.loc[107, 'target'] = float('nan')
    scoring = data.iloc[[10, 0]].drop(columns=['target'])
    request = query(data).materialize(predict=scoring, task='regression')
    assert request.predict.instance_table is scoring
    assert request.context.instance_table['id'].tolist() == [
        1,
        2,
        4,
        5,
        6,
        7,
        8,
        9,
    ]


@pytest.mark.parametrize(
    'backed, ids',
    [
        ('string[pyarrow]', [1, 2**64]),
        ('int64[pyarrow]', ['1', 'new']),
        ('int64[pyarrow]', ['1', '2']),
    ],
    ids=['past-int64', 'another-type', 'a-cast-would-match'],
)
def test_a_key_backed_by_arrow_excludes_what_the_same_key_in_numpy_does(
    backed: str, ids: list[Any]
) -> None:
    data = frame()
    if backed.startswith('string'):
        data['id'] = data['id'].astype(str).astype(object)
    scoring = pd.DataFrame({'id': pd.Series(ids, dtype=object), 'feature': 0.5})
    plain, arrow = (
        query(rows).materialize(predict=scoring, task='regression')
        for rows in (data, data.astype({'id': backed}))
    )
    assert (
        arrow.context.instance_table['id'].tolist()
        == plain.context.instance_table['id'].tolist()
    )


def test_missing_key_diagnostic_keeps_repetitions() -> None:
    with pytest.raises(
        Exception, match='2 of the 3 indices are not in data.id:'
    ) as error:
        query(frame()).materialize(indices=[99, 1, 99], num_context_samples=3)
    assert '[99, 99]' in str(error.value)


@pytest.mark.parametrize('family', INDEX_FAMILIES)
@pytest.mark.parametrize('entrypoint', ['indices', 'predict'])
def test_index_family_matches_pandas_context_order(
    family: str, entrypoint: str
) -> None:
    expected = expected_case('indices', family, entrypoint)
    data = indexed_frame(family)
    asked = query(data)
    arguments = (
        {
            'indices': [len(data) - 1],
            'num_context_samples': INDEX_SAMPLE_COUNTS.get(family, 40),
        }
        if entrypoint == 'indices'
        else {'predict': data.iloc[[-1]].drop(columns=['target'])}
    )
    if 'error' in expected:
        error_type = {
            'TypeError': TypeError,
            'ValueError': ValueError,
            'OverflowError': OverflowError,
        }[expected['error']['type']]
        with pytest.raises(error_type) as error:
            asked.materialize(**arguments, task='regression')
        assert type(error.value).__name__ == expected['error']['type']
        assert str(error.value) == expected['error']['message']
        return
    request = asked.materialize(**arguments, task='regression')
    assert (
        request.context.instance_table['id'].tolist() == expected['context_ids']
    )
    endpoint = Endpoint(1)
    client = SDMClient.__new__(SDMClient)
    client._start(endpoint)
    result = client.predict(request, model=KumoTabular())
    assert [
        row[0] for row in endpoint.calls[0]['context']['instance_table']['rows']
    ] == expected['context_ids']
    assert (
        result.to_pandas().columns.tolist() == expected['prediction']['columns']
    )
    assert (
        result.to_pandas().to_dict(orient='records')
        == expected['prediction']['rows']
    )
    client.close()


def test_index_take_hook_precedes_target_validity() -> None:
    import numpy as np

    data = frame()
    asked = query(data)
    fired = []

    class TakingIndex(pd.Index):
        def take(self, *args: Any, **kwargs: Any) -> pd.Index:
            if not fired:
                fired.append(True)
                data.loc[109, 'target'] = float('nan')
            return super().take(*args, **kwargs)

    data.index = TakingIndex._simple_new(np.asarray(data.index))
    request = asked.materialize(
        indices=[10], num_context_samples=10, task='regression'
    )
    assert fired
    assert request.context.instance_table['id'].tolist() == [
        0,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
    ]


def test_attrs_copy_effect_is_not_moved_after_target_filter() -> None:
    data = frame()
    scoring = data.iloc[[10]].drop(columns=['target'])
    asked = query(data)
    # A public write refreshes columns cached during schema construction on
    # older pandas, so the first attribute copy occurs on the entity read.
    data['target'] = data['target']
    fired = []

    class OnCopy:
        def __deepcopy__(self, memo: Any) -> Any:
            if not fired:
                fired.append(True)
                data.loc[109, 'target'] = float('nan')
            return self

    data.attrs['owner'] = OnCopy()
    request = asked.materialize(predict=scoring, task='regression')
    assert fired
    assert request.context.instance_table['id'].tolist() == [
        0,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
    ]


@pytest.mark.parametrize(
    'family',
    [
        'unique_integer',
        'masked_nulls',
        'monotonic_ties',
        'date_unique',
        'arrow_ties',
        'multi',
    ],
)
def test_profile_independent_orders_do_not_read_numpy_producer(
    family: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sdm_client._rust import tabular_index

    def unexpected_profile() -> str:
        pytest.fail('this sampled order must not depend on a NumPy producer')

    monkeypatch.setattr(tabular_index, '_profile', unexpected_profile)
    indexes = {
        'unique_integer': pd.Index(range(110, 99, -1)),
        'masked_nulls': pd.Index(
            [None if i % 2 else float(i) for i in range(11)]
        ),
        'monotonic_ties': pd.Index([7] * 11),
        'date_unique': pd.Index(
            [date(2020, 1, 11 - i) for i in range(11)], dtype=object
        ),
        'arrow_ties': pd.Index(
            pd.array([i % 2 for i in range(11)], dtype='int64[pyarrow]')
        ),
        'multi': pd.MultiIndex.from_tuples([(i % 2, i % 3) for i in range(11)]),
    }
    data = frame()
    data.index = indexes[family]
    expected = (
        data.iloc[:-1]
        .sample(n=3, random_state=42)
        .sort_index(kind='stable')['id']
        .tolist()
    )
    request = query(data).materialize(
        indices=[10],
        num_context_samples=3,
        task='regression',
    )
    assert request.context.instance_table['id'].tolist() == expected
    endpoint = Endpoint(1)
    client = SDMClient.__new__(SDMClient)
    client._start(endpoint)
    try:
        answer = client.predict(request, model=KumoTabular())
        assert [
            row[0]
            for row in endpoint.calls[0]['context']['instance_table']['rows']
        ] == expected
        assert len(answer.to_pandas()) == 1
    finally:
        client.close()


def test_tied_sort_binds_retained_facts_without_native_rereads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sdm_client._rust import tabular_index, tabular_materialize

    observations = []
    orders = []
    original_facts = tabular_index._facts
    original_call = tabular_materialize._call

    def facts(
        index: pd.Index, profile: str, decimal_context: Any
    ) -> dict[str, Any]:
        observations.append(index)
        return original_facts(index, profile, decimal_context)

    def call(operation: str, arguments: dict[str, Any]) -> Any:
        if operation == 'order_sampled_tabular_rows':
            orders.append(arguments['index'])
        return original_call(operation, arguments)

    monkeypatch.setattr(tabular_index, '_facts', facts)
    monkeypatch.setattr(tabular_materialize, '_call', call)
    request = query(indexed_frame('signed_duplicates')).materialize(
        indices=[80],
        num_context_samples=40,
        task='regression',
    )
    expected = expected_case('indices', 'signed_duplicates', 'indices')[
        'context_ids'
    ]
    assert request.context.instance_table['id'].tolist() == expected
    assert len(observations) == 1
    assert len(orders) == 1
    assert orders[0]['profile'] == 'stable'


def test_sampled_present_nan_is_reconstructed_instead_of_shallow_copied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = frame().iloc[:4].copy()
    data.index = pd.Index(
        pd.arrays.FloatingArray(np.full(4, np.nan), np.zeros(4, dtype=bool))
    )
    sampled = []
    original_take = pd.DataFrame.take

    def take(
        self: pd.DataFrame, indices: Any, axis: int = 0, **kwargs: Any
    ) -> pd.DataFrame:
        result = original_take(self, indices, axis=axis, **kwargs)
        if axis == 0 and len(self) == 3 and len(indices) == 1:
            sampled.append(result)
        return result

    monkeypatch.setattr(pd.DataFrame, 'take', take)
    request = query(data).materialize(
        indices=[3],
        num_context_samples=1,
        task='regression',
    )
    assert len(sampled) == 1
    context = request.context.instance_table
    assert context.index is not sampled[0].index
    assert not np.shares_memory(
        context['id'].to_numpy(), sampled[0]['id'].to_numpy()
    )


def test_supplied_frame_refuses_context_cap() -> None:
    from sdm_client.errors import StructuredDataError

    data = indexed_frame('range')
    with pytest.raises(StructuredDataError) as caught:
        query(data).materialize(
            predict=data.iloc[[80]].drop(columns=['target']),
            num_context_samples=40,
            task='regression',
        )
    assert caught.value.code == 'INVALID_REQUEST'
    assert str(caught.value) == (
        '[INVALID_REQUEST] num_context_samples cannot be used with '
        'predict=<frame>: the schema table is the context. To choose the '
        'context, build the schema from the rows you want'
    )


def test_legacy_dispatch_does_not_reuse_modern_avx2_or_avx512_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from sdm_client._rust import tabular_index

    native = SimpleNamespace(
        __file__='producer.so',
        __cpu_features__={
            'AVX2': True,
            'AVX512_SKX': False,
            'X86_V3': True,
            'X86_V4': True,
        },
    )
    monkeypatch.setattr(
        tabular_index.importlib, 'import_module', lambda name: native
    )
    monkeypatch.setattr(
        tabular_index, '_producer', lambda path: 'avx512_skx_or_scalar'
    )
    assert tabular_index._profile() == 'scalar'
    native.__cpu_features__['AVX512_SKX'] = True
    assert tabular_index._profile() == 'avx512_gnu14_network64'


@pytest.mark.parametrize(
    'family,suffix',
    [('avx2_skx', ''), ('avx2_skx_unconditional', '_unconditional')],
)
def test_older_dispatch_reads_its_effective_groups(
    monkeypatch: pytest.MonkeyPatch, family: str, suffix: str
) -> None:
    from types import SimpleNamespace

    from sdm_client._rust import tabular_index

    features = {
        'X86_V3': True,
        'X86_V4': True,
        'AVX2': False,
        'AVX512_SKX': False,
    }
    native = SimpleNamespace(__file__='producer.so', __cpu_features__=features)
    monkeypatch.setattr(
        tabular_index.importlib, 'import_module', lambda name: native
    )
    monkeypatch.setattr(tabular_index, '_producer', lambda path: family)
    assert tabular_index._profile() == 'scalar'
    features['AVX2'] = True
    assert tabular_index._profile() == 'avx2_gnu14' + suffix
    features['AVX512_SKX'] = True
    assert tabular_index._profile() == 'avx512_gnu14' + suffix


def test_required_promotion_mode_is_observed_on_each_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from sdm_client._rust import NativeBoundaryError, tabular_index

    monkeypatch.setattr(
        tabular_index.importlib,
        'import_module',
        lambda name: SimpleNamespace(__file__='producer.so'),
    )
    monkeypatch.setattr(
        tabular_index,
        '_producer_families',
        lambda path: ('avx2_skx_unconditional', 'weak_scalars', 'weak'),
    )
    state = ['weak']
    monkeypatch.setattr(
        np, '_get_promotion_state', lambda: state[0], raising=False
    )
    assert tabular_index._comparison_semantics() == 'weak_scalars'
    state[0] = 'legacy'
    assert (
        tabular_index._comparison_semantics()
        == 'legacy_exact_unbounded_integers'
    )
    state[0] = 'weak_and_warn'
    assert tabular_index._comparison_semantics() == 'weak_scalars'
    assert state[0] == 'weak_and_warn'
    state[0] = 'unrepresented'
    with pytest.raises(NativeBoundaryError, match='promotion mode'):
        tabular_index._comparison_semantics()
    state[0] = 'weak'
    assert tabular_index._comparison_semantics() == 'weak_scalars'


def test_temporal_observation_does_not_invoke_custom_timezone_methods() -> None:
    from datetime import datetime, timedelta, tzinfo

    from sdm_client._rust import NativeBoundaryError
    from sdm_client._rust.tabular_temporal import observe

    calls: list[str] = []

    class CustomZone(tzinfo):
        def utcoffset(self, dt):
            calls.append('utcoffset')
            return timedelta(0)

        def dst(self, dt):
            calls.append('dst')
            return timedelta(0)

    owner = datetime(2020, 1, 1, tzinfo=CustomZone())
    with pytest.raises(NativeBoundaryError, match='timezone owner'):
        observe([owner], [False])
    assert calls == []


def test_temporal_facts_do_not_admit_numeric_companions() -> None:
    from sdm_client._rust import NativeBoundaryError
    from sdm_client._rust.tabular_temporal import observe

    with pytest.raises(NativeBoundaryError, match='mixed temporal'):
        observe([pd.Timestamp('2020-01-01'), np.float32(1)], [False, False])
