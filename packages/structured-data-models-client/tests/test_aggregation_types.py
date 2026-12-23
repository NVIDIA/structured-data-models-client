# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which columns an aggregation takes (`aggregation-types.md`). A count
takes any column. `MIN` and `MAX` take a number, also one declared an ID,
with a warning. They take a time inside a condition, and no category
anywhere. A ranking takes any column. One table of cases, each label
checked against pandas on every source."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import pyarrow as pa
import pytest
from composite_backends import Link, World
from customer_journeys import (
    ANCHOR as CUSTOMER_ANCHOR,
)
from customer_journeys import (
    SOURCES as CUSTOMER_SOURCES,
)
from customer_journeys import (
    assert_past_only,
    described,
    frame,
    materialized,
    purchases,
)
from test_composite_keys_adversarial import (
    ANCHOR,
    GIVEN,
    Opened,
    ask,
    on,
    opened,
)

from sdm_client import PredictiveQuery, StructuredDataError
from sdm_client._rust import codec, results
from sdm_client._rust.run import run
from sdm_client._rust.spec import held_schema

DAY = pd.Timedelta(days=1)


@pytest.mark.parametrize('source', CUSTOMER_SOURCES)
def test_text_count_and_date_extrema_match_explicit_values(source, tmp_path):
    data = purchases()
    sales = data['Sales']
    sales['Note'] = [None, '', 'x', 'y'] * (len(sales) // 4) + [None, '']
    sales['PromisedAt'] = CUSTOMER_ANCHOR + pd.to_timedelta(
        sales.CustomerKey.fillna(-1) - 12, unit='D'
    )
    sales.loc[sales.CustomerKey == 3, 'PromisedAt'] = pd.NaT
    data['Sales'] = sales[
        ~((sales.CustomerKey == 0) & (sales.PurchasedAt > CUSTOMER_ANCHOR))
    ]
    with described(source, data, tmp_path) as schema:
        for target in [
            'COUNT(Sales.Note, 0, 30, days)',
            'COUNT(Sales.* WHERE Sales.Note IS NOT NULL, 0, 30, days)',
        ]:
            labels = PredictiveQuery(
                f'PREDICT {target} FOR EACH Customers.CustomerKey', schema
            ).labels(100, anchor_time=CUSTOMER_ANCHOR)
            assert labels.set_index('ENTITY').TARGET.to_dict() == {
                customer: 0 if customer == 0 else 3 for customer in range(24)
            }
        for condition, expected in [
            (
                'MIN(Sales.PromisedAt, -INF, 0, days) < 2024-03-01',
                set(range(12)) - {3},
            ),
            (
                'MAX(Sales.PromisedAt, -INF, 0, days) > 2024-03-01',
                set(range(13, 24)),
            ),
        ]:
            labels = PredictiveQuery(
                'PREDICT COUNT(Sales.*, 0, 30, days) '
                f'FOR EACH Customers.CustomerKey WHERE {condition}',
                schema,
            ).labels(100, anchor_time=CUSTOMER_ANCHOR)
            assert labels.set_index('ENTITY').TARGET.to_dict() == {
                customer: 0 if customer == 0 else 4 for customer in expected
            }


@pytest.mark.parametrize('source', CUSTOMER_SOURCES)
@pytest.mark.parametrize(
    'aggregation, expected',
    [('FIRST', {0: 101, 3: 202}), ('LAST', {0: 303, 3: 202})],
)
def test_product_ids_pick_time_then_id_and_skip_missing_labels(
    aggregation, expected, source, tmp_path
):
    tables = purchases()
    tables.pop('CustomerDetails')
    tables['Customers'] = tables['Customers'].head(4)
    sales = tables['Sales']
    past = sales[
        (sales.CustomerKey < 4) & (sales.PurchasedAt < CUSTOMER_ANCHOR)
    ]
    # The middle product is larger than either edge. Tied edges choose the
    # smaller ID for FIRST and larger for LAST, independent of source order.
    future = pd.DataFrame(
        [
            (0, 303, 1),
            (0, 101, 1),
            (0, 909, 10),
            (0, 101, 30),
            (0, 303, 30),
            (1, None, 1),
            (1, None, 30),
            (2, 101, 60),
            (3, None, 1),
            (3, 202, 10),
            (3, None, 30),
        ],
        columns=['CustomerKey', 'ProductKey', 'day'],
    )
    future['PurchasedAt'] = CUSTOMER_ANCHOR + pd.to_timedelta(
        future.pop('day'), unit='D'
    )
    future['Amount'] = 1.0
    future['SaleKey'] = range(10000, 10000 + len(future))
    tables['Sales'] = pd.concat([past, future], ignore_index=True).astype(
        {'CustomerKey': 'Int64', 'ProductKey': 'Int64'}
    )
    tables['Products'] = pd.DataFrame({'ProductKey': [101, 202, 303, 909]})
    query = f'PREDICT {aggregation}(Sales.ProductKey, 0, 30, days) FOR EACH Customers.CustomerKey'
    with described(source, tables, tmp_path) as schema:
        labels = PredictiveQuery(query, schema).labels(
            100, anchor_time=CUSTOMER_ANCHOR
        )
        assert dict(zip(labels.ENTITY, labels.TARGET, strict=True)) == expected
        request = materialized(query, schema, [1, 2])
    assert request.task.kind == 'multiclass_classification'
    for payload in request.payloads:
        assert (
            payload['schema']['instance_table']['columns']['TARGET']['stype']
            == 'categorical'
        )
        assert frame(payload['predict']['instance_table'])[
            '__kumo_entity_ref_0'
        ].tolist() == [1, 2]
    assert_past_only(request)


#: Sales after the anchor, `(customer, value, day)`. Customer 0 has two
#: values at day 1 and two at day 30, and one larger than all of them
#: between; customer 1 has no value, customer 2 buys after the window and
#: customer 3 has one value.
NUMBER_TIES = [
    (0, 10.0, 1),
    (0, 9.5, 1),
    (0, 100.0, 10),
    (0, -1.0, 30),
    (0, 2.0, 30),
    (1, None, 1),
    (1, None, 30),
    (2, 5.0, 60),
    (3, None, 1),
    (3, 7.0, 10),
    (3, None, 30),
]
#: The same shape in text. Character order puts every capital letter
#: before every small one, so it differs from alphabetical order here.
CATEGORY_TIES = [
    (0, 'banana', 1),
    (0, 'Cherry', 1),
    (0, 'zzz', 10),
    (0, 'apple', 30),
    (0, 'Banana', 30),
    (1, None, 1),
    (1, None, 30),
    (2, 'web', 60),
    (3, None, 1),
    (3, 'web', 10),
    (3, None, 30),
]


def with_ties(
    column: str, rows: list[tuple[Any, Any, int]], order: str
) -> dict[str, pd.DataFrame]:
    """The shop's first four customers with their past sales, and `rows`
    as sales of `column` after the anchor, given in `order`: as written,
    reversed, or shuffled."""
    tables = purchases()
    tables.pop('CustomerDetails')
    tables['Customers'] = tables['Customers'].head(4)
    sales = tables['Sales']
    past = sales[
        (sales.CustomerKey < 4) & (sales.PurchasedAt < CUSTOMER_ANCHOR)
    ].copy()
    future = pd.DataFrame(rows, columns=['CustomerKey', column, 'day'])
    if order == 'reversed':
        future = future.iloc[::-1]
    elif order == 'shuffled':
        future = future.sample(frac=1, random_state=7)
    future['PurchasedAt'] = CUSTOMER_ANCHOR + pd.to_timedelta(
        future.pop('day'), unit='D'
    )
    future['ProductKey'] = 101
    if column != 'Amount':
        future['Amount'] = 1.0
        past[column] = 'web'
    future['SaleKey'] = range(10000, 10000 + len(future))
    tables['Sales'] = pd.concat([past, future], ignore_index=True).astype(
        {'CustomerKey': 'Int64', 'ProductKey': 'Int64'}
    )
    return tables


def tied_labels(
    aggregation: str,
    column: str,
    rows: list[tuple[Any, Any, int]],
    order: str,
    source: str,
    scratch: Path,
) -> dict[Any, Any]:
    """Each customer's `aggregation` of `column` over the 30 days after the
    anchor, on `source`."""
    with described(source, with_ties(column, rows, order), scratch) as schema:
        labels = PredictiveQuery(
            f'PREDICT {aggregation}(Sales.{column}, 0, 30, days) '
            'FOR EACH Customers.CustomerKey',
            schema,
        ).labels(100, anchor_time=CUSTOMER_ANCHOR)
    return dict(zip(labels.ENTITY, labels.TARGET, strict=True))


@pytest.mark.parametrize('source', CUSTOMER_SOURCES)
@pytest.mark.parametrize('order', ['given', 'reversed', 'shuffled'])
@pytest.mark.parametrize(
    'aggregation, expected',
    [('FIRST', {0: 9.5, 3: 7.0}), ('LAST', {0: 2.0, 3: 7.0})],
)
def test_number_ties_pick_the_least_first_and_the_greatest_last(
    aggregation, expected, order, source, tmp_path
):
    """Of numbers at the same time, `FIRST` takes the least and `LAST` the
    greatest, by value, whatever order the rows come in.

    Assumptions:
    - Customer 0 has 10.0 and 9.5 at day 1, 100.0 at day 10, and -1.0
      and 2.0 at day 30; customer 3 has 7.0 at day 10.
    - A customer with no value in the window has no label.
    """
    assert (
        tied_labels(aggregation, 'Amount', NUMBER_TIES, order, source, tmp_path)
        == expected
    )


@pytest.mark.parametrize('source', CUSTOMER_SOURCES)
@pytest.mark.parametrize('order', ['given', 'reversed', 'shuffled'])
@pytest.mark.parametrize(
    'aggregation, expected',
    [('FIRST', {0: 'Cherry', 3: 'web'}), ('LAST', {0: 'apple', 3: 'web'})],
)
def test_category_ties_pick_by_character_order(
    aggregation, expected, order, source, tmp_path
):
    """Of categories at the same time, `FIRST` takes the least and `LAST`
    the greatest in character order (by code point, so `'Cherry'` comes
    before `'banana'` and `'Banana'` before `'apple'`), whatever order the
    rows come in.

    Assumptions:
    - Customer 0 has 'banana' and 'Cherry' at day 1, 'zzz' at day 10, and
      'apple' and 'Banana' at day 30; customer 3 has 'web' at day 10.
    - The column is read as a category.
    """
    assert (
        tied_labels(
            aggregation, 'Channel', CATEGORY_TIES, order, source, tmp_path
        )
        == expected
    )


def world() -> World:
    """Four customers with orders every 9 days around the anchor; text with
    mixed case, so byte order ('B' < 'a') and a collation differ."""
    rows = []
    for i in range(48):
        rows.append(
            {
                'oid': i,
                'cid': i % 4,
                't': ANCHOR + (i * 3 - 70) * DAY + pd.Timedelta(hours=5),
                'cat': ['a', 'B', 'c'][(i // 4) % 3],
                'note': None if i % 5 == 0 else f'n{i % 3}',
                'code': 100 + (i * 7) % 11,
                'ship': ANCHOR + (i * 3 - 66) * DAY,
            }
        )
    orders = pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ('oid', pa.int64()),
                ('cid', pa.int64()),
                ('t', pa.timestamp('us')),
                ('cat', pa.string()),
                ('note', pa.string()),
                ('code', pa.int64()),
                ('ship', pa.timestamp('us')),
            ]
        ),
    )
    customers = pa.table({'cid': pa.array(range(4), pa.int64())})
    return World(
        {'customers': customers, 'orders': orders},
        {'customers': ('cid',), 'orders': ('oid',)},
        [Link('orders', ('cid',), 'customers', ('cid',))],
        {'orders': 't'},
    )


def present(values: pd.Series) -> int:
    return int(values.notna().sum())


class Core:
    """What the core says of queries over an opened world's schema."""

    def __init__(self, got: Opened) -> None:
        self.schema = got.schema

    def refused(self, query: str) -> tuple[str, str]:
        """The code and words of the refusal of `query`. Labels carry the
        code; a materialized request's refusal does not."""
        with pytest.raises(StructuredDataError) as refused:
            PredictiveQuery(query, self.schema).labels(4, anchor_time=ANCHOR)
        return str(refused.value.details['reason']), str(refused.value)

    def warnings(self, query: str) -> list[str]:
        """The codes of the warnings validating `query` gives. The client
        does not show them."""
        validated = results.expect(
            run(
                {
                    'op': 'validate_query',
                    'query': 1,
                    'schema': 2,
                    'profile': {'name': 'RELATIONAL', 'model': None},
                },
                {
                    1: codec.attachment(codec.question(query)),
                    2: codec.attachment(held_schema(self.schema)),
                },
            ).result,
            results.Validated,
        )
        return [
            d.code for d in validated.diagnostics if d.severity == 'warning'
        ]


#: The refusal of `MIN` or `MAX` of a category, wherever it is written.
UNSUPPORTED = (
    'PQL_MODEL_UNSUPPORTED_AGGREGATION_COLUMN',
    'Aggregations of categorical columns are not supported in the '
    'foundation model queries.',
)


class Case(NamedTuple):
    """An aggregation as the target, answered or refused on every source."""

    name: str
    target: str
    #: A column of `orders` and the semantic type declared of it.
    stype: tuple[str, str] | None
    #: The task, or None where the query is refused.
    task: str | None
    #: A column, and the fold of its rows in the window: the oracle.
    oracle: Any = None
    #: The code and words of the refusal, where checked.
    refusal: tuple[str, str] | None = None
    #: The code of a warning the core gives.
    warning: str | None = None


CASES = [
    Case(
        'count of text',
        'COUNT(orders.note, 0, 30, days)',
        None,
        'regression',
        ('note', present),
    ),
    Case(
        'max of category',
        'MAX(orders.cat, 0, 30, days)',
        ('cat', 'categorical'),
        None,
        refusal=UNSUPPORTED,
    ),
    Case(
        'min of category',
        'MIN(orders.cat, 0, 30, days)',
        ('cat', 'categorical'),
        None,
        refusal=UNSUPPORTED,
    ),
    # A number's extreme is a number, though the number is declared an ID.
    Case(
        'max of an ID number',
        'MAX(orders.code, 0, 30, days)',
        ('code', 'ID'),
        'regression',
        ('code', pd.Series.max),
        warning='PQL_TYPE_AGGREGATION_WANTS_NUMERIC_TEXT_OR_TIME',
    ),
    Case(
        'min of a time is not predicted',
        'MIN(orders.ship, 0, 30, days)',
        None,
        None,
    ),
]


@on(GIVEN)
@pytest.mark.parametrize('case', CASES, ids=[c.name for c in CASES])
def test_each_aggregation_type(
    case: Case, route: tuple[str, str], tmp_path: Path
) -> None:
    """Each case is refused, or answered with its task and the labels
    pandas computes. Where a case names a refusal or a warning, the core
    gives it.

    Assumptions:
    - `orders.cat` holds text; `orders.code` holds integers.
    """
    query = f'PREDICT {case.target} FOR EACH customers.cid'
    with opened(world(), route, tmp_path) as got:
        if case.stype is not None:
            got.schema['orders'][case.stype[0]].stype = case.stype[1]
        answer = ask(got, query, indices=[0, 1])
        if case.task is None:
            assert answer.error is not None
            if case.refusal is not None:
                code, said = Core(got).refused(query)
                assert code == case.refusal[0], said
                assert case.refusal[1] in said, said
            return
        assert answer.error is None, answer.error
        if case.warning is not None:
            assert case.warning in Core(got).warnings(query)
        for payload in answer.request.payloads:
            assert payload['task']['kind'] == case.task
        orders = got.oracle('SELECT * FROM orders')
        column, fold = case.oracle
        for _, row in answer.labels().iterrows():
            rows = orders[
                (orders['cid'] == row['entity'])
                & (orders['t'] > row['anchor'])
                & (orders['t'] <= row['anchor'] + 30 * DAY)
            ]
            assert row['label'] == fold(rows[column]), (row, rows)


@on(GIVEN)
def test_min_and_max_inside_a_condition_take_no_category(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """In an entity filter nothing is predicted: a `COUNT` of text and
    `MIN` of a time each choose the examples. `MAX` of a category is
    refused there, as it is as the target.

    Assumptions:
    - `orders.cat` holds text, read as a category.
    """
    each = 'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid WHERE '
    with opened(world(), route, tmp_path) as got:
        for where in (
            'COUNT(orders.note, -INF, 0, days) > 3',
            'MIN(orders.ship, -INF, 0, days) < 2024-01-01',
        ):
            answer = ask(got, each + where, indices=[0, 1])
            assert answer.error is None, (where, answer.error)
        code, said = Core(got).refused(
            each + "MAX(orders.cat, -INF, 0, days) = 'c'"
        )
    assert code == UNSUPPORTED[0], said
    assert UNSUPPORTED[1] in said, said


@on(GIVEN)
def test_a_ranking_of_a_column_that_is_not_a_key(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """Asked one candidate at a time, a ranking of categories has an
    answer, as one of keys has."""
    with opened(world(), route, tmp_path) as got:
        got.schema['orders']['cat'].stype = 'categorical'
        answer = ask(
            got,
            'PREDICT LIST_DISTINCT(orders.cat, 0, 30, days) RANK TOP 2 '
            'FOR EACH customers.cid',
            indices=[0, 1],
            candidates=['a', 'B', 'c'],
        )
        assert answer.error is None, answer.error
