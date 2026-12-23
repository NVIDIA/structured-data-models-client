# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One prediction per combination of several columns of one table.

`FOR EACH customers.(city, segment)` makes each combination of a city and a
segment that some customer holds an entity. Its ID is a tuple of its values
in the order the query writes the columns, given and returned so. A row
missing a part is in no group. A combination no row holds is refused with
the reason `unknown_value`. `max_groups` counts combinations.

The customers and transactions are those of `test_per_value_entities.py`.
Each label is counted by hand.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest
from generated_sources import InMemorySource, _holds, arrow
from test_composite_entities import answer
from test_linked_dates import described
from test_max_groups import statements
from test_per_value_entities import (
    ANCHOR,
    KEYS,
    LINK,
    TIMES,
    customers,
    labels_of,
    materialize,
    related,
    transactions,
    value_table,
)

from sdm_client import (
    KumoRelational,
    PredictionResult,
    PredictiveQuery,
    Request,
    Schema,
    SDMClient,
)
from sdm_client import provider as p
from sdm_client.errors import StructuredDataError

SOURCES = ['frames', 'duckdb', 'partial']
SUM = 'PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.'
CITY_SEGMENT = SUM + '(city, segment)'
SEGMENT_CITY = SUM + '(segment, city)'
ORDERS = pytest.mark.parametrize(
    'query', [CITY_SEGMENT, SEGMENT_CITY], ids=['city_segment', 'segment_city']
)

#: Each combination's label at ANCHOR, counted by hand. Customer c holds
#: transactions c, c + 13, c + 26 and c + 39, up to 39. Transaction t is of
#: amount t + 1. It falls in the 30 days after ANCHOR where t % 6 is 1, 2
#: or 3. Every customer joined by March 26, inside the window, and counts.
#: Customers 3 and 10 hold no city: customer 3's amount 4 is in no label.
AT_ANCHOR = {
    ('Paris', 'retail'): 112.0,  # customer 0: 14 + 27 + 40; 8: 9 + 22
    ('Paris', 'corporate'): 19.0,  # customer 2: 3 + 16
    ('paris', 'corporate'): 63.0,  # customer 7: 8 + 21 + 34
    ('Lyon', 'corporate'): 77.0,  # customer 1: 2 + 15 + 28; 5: 32
    ('Nice', 'corporate'): 0.0,  # customer 4: none in the window
    ('Nice', 'retail'): 10.0,  # customer 9: 10
    ('Nice ', 'retail'): 65.0,  # customer 12: 26 + 39
    ('', 'retail'): 53.0,  # customer 6: 20 + 33
    ('Rome', 'corporate'): 38.0,  # customer 11: 38
}

#: Each (segment, born) combination's label at ANCHOR, counted as
#: `AT_ANCHOR` is. Customers 2, 5, 6, 8 and 11 hold no birth date. The one
#: retail customer born 1985-06-15, customer 10, joined on March 11, after
#: ANCHOR, so that combination is no example there.
BORN_AT_ANCHOR = {
    # Customers 0, 3, 9 and 12: 81 + 4 + 10 + 65.
    ('retail', pd.Timestamp('1990-01-01')): 160.0,
    # Customers 1, 4 and 7: 45 + 0 + 63.
    ('corporate', pd.Timestamp('1985-06-15')): 108.0,
}

#: Three combinations of two cities and two segments.
THREE = [('Paris', 'retail'), ('Paris', 'corporate'), ('Nice', 'retail')]


class Shop:
    """The customers and their transactions on one source, held open until
    the test ends."""

    def __init__(self, source: str, scratch: Path, held: ExitStack) -> None:
        self.source = source
        self._scratch = scratch
        self._held = held

    def schema(self, people: pd.DataFrame | None = None) -> Schema:
        """The schema over `people`, or over the fixture's customers."""
        data = {
            'customers': customers() if people is None else people,
            'transactions': transactions(),
        }
        options = {
            'relationships': [LINK],
            'primary_keys': KEYS,
            'time_columns': TIMES,
        }
        return self._held.enter_context(
            described(self.source, data, options, self._scratch)
        )


@pytest.fixture(params=SOURCES)
def shop(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Shop]:
    """The shop as frames, in DuckDB, and in a custom source that reads
    most requests by scans."""
    with ExitStack() as held:
        yield Shop(request.param, tmp_path, held)


def written(query: str, pair: tuple[str, str]) -> tuple[str, str]:
    """A (city, segment) pair as `query` writes a combination."""
    return pair if query == CITY_SEGMENT else (pair[1], pair[0])


def labels_at_anchor(query: str, held: Schema) -> dict[Any, float]:
    """Each entity's label at ANCHOR, by its ID."""
    got = PredictiveQuery(query, held).labels(100, anchor_time=ANCHOR)
    assert len(set(got.ENTITY)) == len(got), got
    return dict(zip(got.ENTITY, got.TARGET, strict=True))


def context_labels(request: Request) -> list[tuple[Any, float]]:
    """The context's labels at ANCHOR, each by its combination's values,
    read from the table of combinations the request carries."""
    name, key = value_table(request)
    table = related(request, 'context', name)
    values = table.drop(columns=['instance_id', key])
    named = dict(
        zip(table[key], values.itertuples(index=False, name=None), strict=True)
    )
    labels = labels_of(request)
    labels = labels[labels.anchor == ANCHOR]
    return sorted(
        (named[entity], label)
        for entity, label in zip(labels.entity, labels.label, strict=True)
    )


def predicted(request: Request, requests_mock: Any) -> PredictionResult:
    """`request` scored by a mocked endpoint that answers each row with its
    position (`test_composite_entities.answer`)."""
    requests_mock.post('http://localhost/v1/predictions', json=answer)
    with SDMClient('http://localhost', max_retries=0) as client:
        return client.predict(request, model=KumoRelational())


@ORDERS
def test_each_combination_is_labelled_by_its_own_customers(
    shop: Shop, query: str
) -> None:
    """Each combination some customer holds is an entity, labelled by its
    own customers' transactions. Its ID is a tuple in the order the query
    writes the columns. Paris's retail and corporate customers are two
    entities.

    Assumptions:
    - Each combination has a customer who joined by ANCHOR.
    - The labels are counted by hand (`AT_ANCHOR`).
    """
    got = labels_at_anchor(query, shop.schema())

    assert got == {
        written(query, pair): label for pair, label in AT_ANCHOR.items()
    }
    assert all(type(entity) is tuple for entity in got)


def test_a_group_filter_checks_each_original_column(shop: Shop) -> None:
    schema = shop.schema()
    query = CITY_SEGMENT + (
        " WHERE customers.city = 'Paris' AND customers.segment = 'retail'"
    )
    assert labels_at_anchor(query, schema) == {('Paris', 'retail'): 112.0}
    with pytest.raises(StructuredDataError, match=r'customers\.segment') as exc:
        labels_at_anchor(query.replace("'retail'", "'RETAIL'"), schema)
    assert exc.value.reason == 'unknown_value'
    assert exc.value.details['suggestions'] == ['retail']


def test_the_context_holds_each_combination_s_label(shop: Shop) -> None:
    """The context a materialized request sends holds each combination's
    hand-counted label at ANCHOR, once.

    Assumptions:
    - The table of combinations holds `instance_id`, the reference, then
      each column's value in the written order.
    - The default context is large enough to hold every combination.
    """
    request, _ = materialize(CITY_SEGMENT, shop.schema(), [('Paris', 'retail')])

    assert context_labels(request) == sorted(AT_ANCHOR.items())


def test_a_comma_list_samples_the_same_rows_as_a_tuple(shop: Shop) -> None:
    """The two spellings of the same group must send the same model inputs."""
    schema = shop.schema()
    named, _ = materialize(SUM + 'city, customers.segment', schema, THREE)
    paired, _ = materialize(CITY_SEGMENT, schema, THREE)
    assert named.payloads is not None and named.payloads == paired.payloads


@ORDERS
def test_predictions_come_back_under_the_tuples_asked(
    shop: Shop, query: str, requests_mock: Any
) -> None:
    """Combinations asked as tuples in the written order are scored. Each
    prediction comes back under the tuple asked: in the items, in the frame
    in the order asked, and after a merge.

    Assumptions:
    - The endpoint is mocked. It answers the n-th row asked with n, last
      row first.
    """
    pairs = [('Paris', 'retail'), ('Nice', 'corporate'), ('', 'retail')]
    asked = [written(query, pair) for pair in pairs]
    request, _ = materialize(query, shop.schema(), asked)

    result = predicted(request, requests_mock)

    for part in (result, PredictionResult.merge([result])):
        assert {item.id: item.prediction for item in part.items} == dict(
            zip(asked, (0.0, 1.0, 2.0), strict=True)
        )
        assert part.to_pandas().id.tolist() == asked


def test_a_timestamp_part_is_asked_and_answered_in_its_tuple(
    shop: Shop, requests_mock: Any
) -> None:
    """`FOR EACH customers.(segment, born)`: each combination's label is
    the hand count, and a combination asked with a pandas Timestamp part
    comes back under it.

    Assumptions:
    - `born` is a timestamp column. A customer without one is in no group.
    - The labels are counted by hand (`BORN_AT_ANCHOR`).
    - The endpoint is mocked as in
      `test_predictions_come_back_under_the_tuples_asked`.
    """
    query = SUM + '(segment, born)'
    held = shop.schema()
    asked = list(BORN_AT_ANCHOR)

    assert labels_at_anchor(query, held) == BORN_AT_ANCHOR
    request, _ = materialize(query, held, asked)
    result = predicted(request, requests_mock)

    assert {item.id: item.prediction for item in result.items} == dict(
        zip(asked, (0.0, 1.0), strict=True)
    )
    assert all(type(item.id[1]) is pd.Timestamp for item in result.items)


@pytest.mark.parametrize('source', [*SOURCES, 'sqlite'])
def test_a_time_part_is_a_pandas_timestamp_on_every_source(
    source: str, tmp_path: Path
) -> None:
    """`labels` names each combination of `customers.(segment, born)` by a
    tuple whose time part is a pandas Timestamp, on every source, with the
    hand count.

    Assumptions:
    - `born` is a timestamp column; SQLite holds it as text.
    - The labels are counted by hand (`BORN_AT_ANCHOR`).
    """
    with ExitStack() as held:
        schema = Shop(source, tmp_path, held).schema()
        got = labels_at_anchor(SUM + '(segment, born)', schema)
    assert got == BORN_AT_ANCHOR
    assert all(type(entity[1]) is pd.Timestamp for entity in got), got


def test_max_groups_counts_combinations(shop: Shop) -> None:
    """Three combinations of two cities and two segments are three groups.
    At `max_groups` 3 the request is answered, and says so once.

    Assumptions:
    - Each of the three combinations is held. One model call by default.
    """
    request, said = materialize(
        CITY_SEGMENT, shop.schema(), THREE, max_groups=3
    )

    assert len(request.payloads) == 1
    assert statements(said) == [
        '[GROUP_CALLS] You are predicting for each value of '
        'customers.(city, segment). This request predicts for 3 of these '
        'groups in one model call; the limit is 3.'
    ]


def test_one_combination_past_max_groups_is_refused(shop: Shop) -> None:
    """At `max_groups` 2 the same three combinations are refused as too
    many combinations. The refusal counts three groups.

    Assumptions:
    - The combinations of `test_max_groups_counts_combinations`.
    """
    with pytest.raises(StructuredDataError) as refused:
        materialize(CITY_SEGMENT, shop.schema(), THREE, max_groups=2)

    error = refused.value
    assert error.reason == 'too_many_combinations'
    assert {
        name: error.details[name]
        for name in ('column', 'groups', 'calls', 'limit')
    } == {
        'column': 'customers.(city, segment)',
        'groups': 3,
        'calls': 1,
        'limit': 2,
    }
    assert str(error) == (
        '[INVALID_REQUEST] You are predicting for each value of '
        'customers.(city, segment). This request would predict for 3 of '
        'these groups in one model call, more than the limit of 2, so it was '
        'refused before any model call. Raise the limit with '
        'materialize(..., max_groups=3), or pass fewer indices.'
    )


@pytest.mark.parametrize('field', ['indices', 'context_indices'])
def test_a_combination_no_row_holds_is_refused_as_an_unknown_value(
    shop: Shop, field: str
) -> None:
    """`('Lyon', 'retail')` is refused as an unknown value, though Lyon and
    retail are each held: no customer holds both.

    Assumptions:
    - Lyon's two customers are corporate.
    - Asked among the context's indices, Paris retail is the one predicted.
    """
    absent = [('Lyon', 'retail')]
    options = {'context_indices': absent} if field == 'context_indices' else {}
    indices = absent if field == 'indices' else [('Paris', 'retail')]

    with pytest.raises(StructuredDataError) as refused:
        materialize(CITY_SEGMENT, shop.schema(), indices, **options)

    error = refused.value
    assert error.code == 'INVALID_REQUEST'
    assert error.reason == 'unknown_value'
    assert error.details['column'] == 'customers.(city, segment)'
    assert error.details['field'] == field
    assert str(error) == (
        '[INVALID_REQUEST] The values \'("Lyon", "retail")\' are not values '
        'of customers.(city, segment): no row holds them. Replace or remove '
        f'these values from {field}.'
    )


def test_a_row_missing_a_part_is_in_no_group(shop: Shop) -> None:
    """A customer missing its city or its segment is in no combination, and
    its transactions reach no label. A warning counts these customers.

    Assumptions:
    - Customers 3 and 10 hold no city. Customer 8, of Paris, is given no
      segment.
    - The labels are `AT_ANCHOR`'s but Paris retail's, which is customer
      0's alone: 14 + 27 + 40.
    """
    people = customers()
    people.loc[8, 'segment'] = None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = labels_at_anchor(CITY_SEGMENT, shop.schema(people))

    assert got == {**AT_ANCHOR, ('Paris', 'retail'): 81.0}
    assert (
        "[VALUE_ENTITY] 3 row(s) of 'customers' hold null in "
        'customers.(city, segment), so they belong to no value of it and '
        'reach no entity.'
    ) in [str(w.message) for w in caught]


def test_a_combination_missing_a_part_is_refused(shop: Shop) -> None:
    """A combination asked without its city names no group and is refused.

    Assumptions:
    - Customers 3 and 10, both retail, hold no city.
    """
    with pytest.raises(StructuredDataError) as refused:
        materialize(CITY_SEGMENT, shop.schema(), [(None, 'retail')])

    assert refused.value.code == 'INVALID_REQUEST'


# --- a source that builds the table of combinations itself --------------------


class GroupingSource(InMemorySource):
    """The customers and transactions in memory, as a source of the
    caller's own that is not SQL: it declares grouped relations, and where
    `parts`, also groupings of several columns, which it then builds itself
    from Arrow rows. Every request it is sent is kept."""

    def __init__(self, *, parts: bool) -> None:
        data = {'customers': customers(), 'transactions': transactions()}
        super().__init__({n: arrow(f) for n, f in data.items()})
        self.parts = parts
        self.requests: list[Any] = []

    def capabilities(self) -> p.Capabilities:
        declared = super().capabilities()
        return dataclasses.replace(
            declared, grouped_relations=True, grouped_parts=self.parts
        )

    def answer(self, request: Any, expected: Any) -> Any:
        self.requests.append(request)
        if isinstance(request, p.Scan) and request.table.group is not None:
            table = self.grouped(request.table.group)
            for condition in request.filters:
                table = table.filter(_holds(table, condition))
            return table.select(list(request.columns))
        return super().answer(request, expected)

    def grouped(self, group: p.Grouped) -> pa.Table:
        """Each combination of the parts' values a side's row holds, with
        the member rows holding it and the earliest of their times. A row
        missing any part is in no group."""
        width = len(group.parts)
        found: dict[tuple[Any, ...], list[Any]] = {}
        types: list[pa.DataType] = []
        time_type = None
        for side in group.sides:
            rows = self.tables[side.table.table]
            types = [rows.schema.field(c).type for c in side.columns[:width]]
            timed = side.columns[width] if len(side.columns) > width else None
            if timed is not None:
                time_type = rows.schema.field(timed).type
            for row in rows.to_pylist():
                key = tuple(row[c] for c in side.columns[:width])
                if any(value is None for value in key):
                    continue
                times = found.setdefault(key, [])
                if side.members:
                    times.append(None if timed is None else row[timed])
        ordered = sorted(found, key=lambda key: [str(v).encode() for v in key])
        arrays = [
            pa.array([key[at] for key in ordered], type=types[at])
            for at in range(width)
        ]
        arrays.append(
            pa.array([len(found[key]) for key in ordered], pa.int64())
        )
        if len(group.columns) > width + 1:
            arrays.append(
                pa.array(
                    [
                        min(
                            (t for t in found[key] if t is not None),
                            default=None,
                        )
                        for key in ordered
                    ],
                    type=time_type,
                )
            )
        return pa.Table.from_arrays(arrays, names=list(group.columns))


def grouped_scans(source: GroupingSource) -> list[p.Grouped]:
    """The tables of groups `source` was asked for."""
    return [
        r.table.group
        for r in source.requests
        if isinstance(r, p.Scan) and r.table.group is not None
    ]


def source_schema(source: GroupingSource) -> Schema:
    """The schema of the customers and transactions over `source`."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(
            source,
            relationships=[LINK],
            primary_keys=KEYS,
            time_columns=TIMES,
        )


def frames_labels() -> dict[Any, float]:
    """Each combination's label at ANCHOR, from the frames in memory."""
    with ExitStack() as held:
        return labels_at_anchor(
            CITY_SEGMENT, Shop('frames', Path(), held).schema()
        )


def test_a_source_building_the_table_of_combinations_gives_the_hand_counts():
    """A source declaring grouped relations of several columns is asked
    for the table of (city, segment) combinations, builds it from its rows,
    and gives the labels counted by hand and the frames give.

    Assumptions:
    - Each part is text, ordered by its bytes. The customers' time column,
      `joined`, gives each combination's first time.
    - The labels are counted by hand (`AT_ANCHOR`).
    """
    source = GroupingSource(parts=True)
    got = labels_at_anchor(CITY_SEGMENT, source_schema(source))
    assert got == AT_ANCHOR
    assert got == frames_labels()
    groups = grouped_scans(source)
    assert groups, source.requests
    for group in groups:
        assert group.columns == (
            'city',
            'segment',
            '__kumo_rows',
            '__kumo_first',
        )
        assert [(s.columns, s.members) for s in group.sides] == [
            (('city', 'segment', 'joined'), True)
        ]
        assert group.parts == (p.GroupedPart(binary_order=True),) * 2


def test_a_source_without_grouped_parts_is_never_sent_parts():
    """A source declaring grouped relations but not those of several
    columns is never asked for the table of combinations; the core builds
    it, and the labels are the same.

    Assumptions:
    - The labels are counted by hand (`AT_ANCHOR`).
    """
    source = GroupingSource(parts=False)
    got = labels_at_anchor(CITY_SEGMENT, source_schema(source))
    assert got == AT_ANCHOR
    assert [group for group in grouped_scans(source) if group.parts] == []


def test_duckdb_is_asked_for_the_table_of_combinations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The built-in DuckDB source builds the table of combinations in its
    own SQL: its request log holds the grouped request with both parts,
    and the labels are the ones counted by hand.

    Assumptions:
    - The kit answers the core's own relations through
      `KitRun._answer_wire`, which this test records.
    - The labels are counted by hand (`AT_ANCHOR`).
    """
    from sdm_client._rust.sql_kit import KitRun

    log: list[Any] = []
    answer_wire = KitRun._answer_wire

    def record(self: Any, wire: Any, keys: Any) -> Any:
        log.append(wire)
        return answer_wire(self, wire, keys)

    monkeypatch.setattr(KitRun, '_answer_wire', record)
    with ExitStack() as held:
        got = labels_at_anchor(
            CITY_SEGMENT, Shop('duckdb', tmp_path, held).schema()
        )
    assert got == AT_ANCHOR
    assert [
        len(wire['table']['group']['parts'])
        for wire in log
        if wire.get('request') == 'scan'
        and 'parts' in wire['table'].get('group', {})
    ] == [2]


def test_replaying_a_target_rooted_group_preserves_its_entities(shop: Shop):
    schema = shop.schema()
    text = (
        SUM.removesuffix('customers.') + '(customers.city, customers.segment)'
    )
    request, _ = materialize(text, schema, THREE)
    assert request.query is not None
    replay, _ = materialize(request.query, schema, THREE)
    assert replay.payloads == request.payloads
    assert labels_at_anchor(request.query, schema) == labels_at_anchor(
        text, schema
    )
