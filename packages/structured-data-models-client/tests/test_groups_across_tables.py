# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One prediction per group across tables: sales by gender and promotion.

`FOR EACH (customers.gender, promotions.promotion_id)` predicts for each
combination of a gender and a promotion. A sale reaches each part along
declared links. Each combination some sale reaches is one entity. Its ID
is a tuple of its values, in the order the query writes the parts. One
part alone is its plain value. A sale missing a value on a path is in no
group. A combination no sale reaches is refused with the reason
`unknown_value`. `max_groups` counts combinations.

The shop is the core's (`sdm-testkit/tests/support/sales.rs`). Its dated
form adds the day each sale was paid, the day each promotion started and
the returns. Each label is counted by hand.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import warnings
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from generated_sources import InMemorySource, _holds, arrow
from test_groups_of_several_columns import predicted
from test_linked_dates import described
from test_max_groups import statements
from test_per_value_entities import ANCHOR, labels_of, materialize, related

from sdm_client import (
    PredictionResult,
    PredictiveQuery,
    Relationship,
    Request,
    Schema,
)
from sdm_client import provider as p
from sdm_client._rust import s0
from sdm_client._rust.errors import render
from sdm_client._rust.spec import held_schema
from sdm_client.errors import StructuredDataError

SOURCES = ['frames', 'duckdb', 'partial']

#: Customers, as `(customer_id, gender)`.
CUSTOMERS = [(1, 'F'), (2, 'M'), (3, 'F')]
#: Promotions, as `(promotion_id, name)`.
PROMOTIONS = [(1, 'spring'), (2, 'summer')]
#: Sales, as `(sale_id, customer_id, promotion_id, amount, days from
#: ANCHOR)`: sale 1 on 2023-11-22, 2 on 2024-02-10, 3 on 2024-02-20, 4 on
#: 2024-02-25 with no promotion, 5 on 2024-03-11.
SALES = [
    (1, 1, 1, 10.0, -100),
    (2, 2, 2, 20.0, -20),
    (3, 3, 1, 40.0, -10),
    (4, 1, None, 80.0, -5),
    (5, 3, 1, 160.0, 10),
]
#: The bridge of the promotions each sale had, as `(link_id, sale_id,
#: promotion_id)`: sale 1 had both, sale 3 promotion 1 twice and
#: promotion 2, sale 4 none.
SALE_PROMOTIONS = [
    (1, 1, 1),
    (2, 1, 2),
    (3, 2, 2),
    (4, 3, 1),
    (5, 3, 2),
    (6, 3, 1),
    (7, 5, 1),
]
#: Where the shop is dated: the day each sale was paid, in the order of
#: `SALES`, as days from ANCHOR. Each is two days after the sale, but sale
#: 2, sold on 2024-02-10 and paid on 2024-03-06, after ANCHOR.
PAID = [-98, 5, -8, -3, 12]
#: Where the shop is dated: the day each promotion started, with the first
#: sale, before every anchor.
STARTS = [-100, -100]
#: Where the shop is dated: returns, as `(return_id, sale_id, days from
#: ANCHOR)`. Sale 3 is returned on 2024-03-26, sale 5 on 2024-03-21.
RETURNS = [(1, 3, 25), (2, 5, 20)]

SPEND = 'PREDICT SUM(sales.amount, 0, 30, days) FOR EACH '
GROUP = '(customers.gender, promotions.promotion_id)'
BY_GROUP = SPEND + GROUP
SWAPPED = SPEND + '(promotions.promotion_id, customers.gender)'
GENDER_PATH = 'sales.customer_id -> customers.customer_id -> customers.gender'
BY_GENDER = SPEND + GENDER_PATH
BRIDGE_PATH = (
    'sales.sale_id -> sale_promotions.sale_id -> sale_promotions.promotion_id'
)
BY_BRIDGE = SPEND + f'(customers.gender, {BRIDGE_PATH})'
#: The bridged group as the core names it.
BRIDGE_GROUP = '(customers.gender, sale_promotions.promotion_id)'
WRITTEN = pytest.mark.parametrize(
    'query', [BY_GROUP, SWAPPED], ids=['gender_promotion', 'promotion_gender']
)

JANUARY_31 = pd.Timestamp('2024-01-31')

#: Each group's label at ANCHOR, counted by hand: its sales in the 30 days
#: after it. Sale 5 (160) is female customer 3's, with promotion 1. Male
#: customer 2's one sale, with promotion 2, is before ANCHOR.
AT_ANCHOR = {('F', 1): 160.0, ('M', 2): 0.0}

#: The context's labels, `(group, date, label)`, from ANCHOR back by 30
#: days. Mirrors the core's `each_group_is_labelled_by_the_sales_it_reaches`
#: and recounted by hand. (F, 1) holds sales 1 (10, 2023-11-22), 3 (40,
#: 2024-02-20) and 5 (160, 2024-03-11): 40 in the 30 days after 2024-01-31,
#: 160 after ANCHOR. Sale 4 (80, 2024-02-25) has no promotion and adds to
#: no label. (M, 2) holds sale 2 (20, 2024-02-10) alone. Of these dates it
#: is an example at ANCHOR only, labelled 0.
CONTEXT = [
    (('F', 1), pd.Timestamp('2023-12-02'), 0.0),
    (('F', 1), pd.Timestamp('2024-01-01'), 0.0),
    (('F', 1), JANUARY_31, 40.0),
    (('F', 1), ANCHOR, 160.0),
    (('M', 2), ANCHOR, 0.0),
]

#: Three groups the bridge reaches: two genders, two promotions.
THREE = [('F', 1), ('F', 2), ('M', 2)]


def customers() -> pd.DataFrame:
    return pd.DataFrame(CUSTOMERS, columns=['customer_id', 'gender'])


def sales() -> pd.DataFrame:
    frame = pd.DataFrame(
        SALES,
        columns=['sale_id', 'customer_id', 'promotion_id', 'amount', 'day'],
    )
    frame['promotion_id'] = frame.promotion_id.astype('Int64')
    frame['sold_at'] = ANCHOR + pd.to_timedelta(frame.pop('day'), unit='D')
    return frame


def days(offsets: Any) -> pd.DatetimeIndex:
    """`offsets`, days from ANCHOR, as timestamps."""
    return ANCHOR + pd.to_timedelta(list(offsets), unit='D')


def tables(bridge: bool, dated: bool = False) -> dict[str, pd.DataFrame]:
    """The shop's tables, the bridge among them where asked. Where dated,
    sales hold the day each was paid (`PAID`), promotions the day each
    started (`STARTS`), and the returns (`RETURNS`) are a table."""
    data = {
        'customers': customers(),
        'promotions': pd.DataFrame(
            PROMOTIONS, columns=['promotion_id', 'name']
        ),
        'sales': sales(),
    }
    if bridge:
        data['sale_promotions'] = pd.DataFrame(
            SALE_PROMOTIONS, columns=['link_id', 'sale_id', 'promotion_id']
        )
    if dated:
        data['sales']['paid_at'] = days(PAID)
        data['promotions']['starts'] = days(STARTS)
        returns = pd.DataFrame(RETURNS, columns=['return_id', 'sale_id', 'day'])
        returns['returned_at'] = days(returns.pop('day'))
        data['returns'] = returns
    return data


def options(bridge: bool, dated: bool = False) -> dict[str, Any]:
    """The shop's keys, links and dates, the bridge's where asked. Where
    dated, a sale's dates are the day sold, then the day paid."""
    keys = {
        'customers': 'customer_id',
        'promotions': 'promotion_id',
        'sales': 'sale_id',
    }
    links = [
        Relationship('sales', 'customer_id', 'customers', 'customer_id'),
        Relationship('sales', 'promotion_id', 'promotions', 'promotion_id'),
    ]
    times: dict[str, str | list[str]] = {'sales': 'sold_at'}
    if bridge:
        keys['sale_promotions'] = 'link_id'
        links += [
            Relationship('sale_promotions', 'sale_id', 'sales', 'sale_id'),
            Relationship(
                'sale_promotions', 'promotion_id', 'promotions', 'promotion_id'
            ),
        ]
    if dated:
        keys['returns'] = 'return_id'
        links.append(Relationship('returns', 'sale_id', 'sales', 'sale_id'))
        times = {
            'sales': ['sold_at', 'paid_at'],
            'promotions': 'starts',
            'returns': 'returned_at',
        }
    return {
        'relationships': links,
        'primary_keys': keys,
        'time_columns': times,
    }


class Shop:
    """The shop on one source, held open until the test ends."""

    def __init__(self, source: str, scratch: Path, held: ExitStack) -> None:
        self.source = source
        self._scratch = scratch
        self._held = held

    def schema(
        self,
        *,
        bridge: bool = False,
        people: pd.DataFrame | None = None,
        dated: bool = False,
    ) -> Schema:
        """The schema over the shop: with the bridge where asked, with
        `people` as its customers where given, and dated where asked."""
        data = tables(bridge, dated)
        if people is not None:
            data['customers'] = people
        return self._held.enter_context(
            described(self.source, data, options(bridge, dated), self._scratch)
        )


@pytest.fixture(params=SOURCES)
def shop(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Shop]:
    """The shop as frames, in DuckDB, and in a custom source that reads
    most requests by scans."""
    with ExitStack() as held:
        yield Shop(request.param, tmp_path, held)


def written(query: str, group: tuple[Any, ...]) -> tuple[Any, ...]:
    """A (gender, promotion) pair as `query` writes its parts."""
    return group if query == BY_GROUP else group[::-1]


def labels_at(
    query: str, held: Schema, at: pd.Timestamp = ANCHOR
) -> dict[Any, float]:
    """Each entity's label at `at`, by its ID."""
    got = PredictiveQuery(query, held).labels(100, anchor_time=at)
    assert len(set(got.ENTITY)) == len(got), got
    return dict(zip(got.ENTITY, got.TARGET, strict=True))


def context_labels(request: Request) -> list[tuple[Any, pd.Timestamp, float]]:
    """The context's labels as `(group, date, label)`, sorted. Each group
    is read as its parts' values from the table of groups the request
    carries."""
    tables = request.payloads[0]['schema']['related_tables']
    names = [name for name in tables if name.startswith('__kumo_groups_')]
    assert len(names) == 1, list(tables)
    key = next(k for k in tables[names[0]]['primary_key'] if k != 'instance_id')
    rows = related(request, 'context', names[0])
    parts = rows.drop(columns=['instance_id', key])
    named = dict(
        zip(rows[key], parts.itertuples(index=False, name=None), strict=True)
    )
    labels = labels_of(request)
    return sorted(
        (named[entity], anchor, label)
        for entity, anchor, label in zip(
            labels.entity, labels.anchor, labels.label, strict=True
        )
    )


def refusal(query: str, held: Schema) -> StructuredDataError:
    """The refusal of `query`'s labels. Labels carry the core's code; a
    materialized request's refusal does not."""
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(query, held).labels(10, anchor_time=ANCHOR)
    return refused.value


@WRITTEN
def test_each_group_some_sale_reaches_is_an_entity(
    shop: Shop, query: str
) -> None:
    """Each combination of a gender and a promotion some sale reaches is an
    entity, labelled by its own sales. Its ID is a tuple in the order the
    query writes the parts, each part typed as its column. (F, 2) and
    (M, 1) are no entity, though each of their values is held.

    Assumptions:
    - Each group's first sale is by ANCHOR.
    - The labels are counted by hand (`AT_ANCHOR`).
    """
    got = labels_at(query, shop.schema())

    assert got == {
        written(query, group): label for group, label in AT_ANCHOR.items()
    }
    assert {tuple(type(part) for part in entity) for entity in got} == {
        written(query, (str, int))
    }


def test_the_context_holds_each_group_s_label_at_each_date(shop: Shop) -> None:
    """The context a materialized request sends holds each group's
    hand-counted label at each date it is an example.

    Assumptions:
    - The context's dates step back from ANCHOR by 30 days; the first
      sale, 100 days before ANCHOR, ends them at 2023-12-02.
    - The table of groups holds `instance_id`, the key, then each part's
      value in the written order.
    - The labels mirror the core's
      `each_group_is_labelled_by_the_sales_it_reaches`, recounted by hand
      (`CONTEXT`).
    """
    request, _ = materialize(BY_GROUP, shop.schema(), [('F', 1)])

    assert context_labels(request) == CONTEXT


@WRITTEN
def test_predictions_come_back_under_the_tuples_asked(
    shop: Shop, query: str, requests_mock: Any
) -> None:
    """Groups asked as tuples in the written order are scored. Each
    prediction comes back under the tuple asked, each part typed as its
    column: in the items, in the frame in the order asked, and after a
    merge.

    Assumptions:
    - The endpoint is mocked. It answers the n-th row asked with n, last
      row first (`test_composite_entities.answer`).
    """
    asked = [written(query, group) for group in [('M', 2), ('F', 1)]]
    request, _ = materialize(query, shop.schema(), asked)

    result = predicted(request, requests_mock)

    for part in (result, PredictionResult.merge([result])):
        assert {item.id: item.prediction for item in part.items} == dict(
            zip(asked, (0.0, 1.0), strict=True)
        )
        assert part.to_pandas().id.tolist() == asked
        assert {tuple(type(v) for v in item.id) for item in part.items} == {
            written(query, (str, int))
        }


@pytest.mark.parametrize(
    'query, composite, entity',
    [(BY_GROUP, True, GROUP), (BY_GENDER, False, GENDER_PATH)],
    ids=['two_parts', 'one_part'],
)
def test_the_query_s_facts_name_the_summed_table_and_the_group(
    shop: Shop, query: str, composite: bool, entity: str
) -> None:
    """The core's facts of a group across tables. Its entity table is the
    summed table, `sales`. It is a composite entity where it has several
    parts. What a result says of it names the group as written.

    Assumptions:
    - The query is validated for the relational model.
    """
    accepted, _, _, facts, _, _ = s0.validate(
        query, held_schema(shop.schema()), 'RELATIONAL'
    )

    assert accepted
    assert facts is not None and facts.result_query is not None
    assert facts.entity_table == 'sales'
    assert facts.composite_entity is composite
    assert facts.result_query['entity'] == entity


def test_a_result_names_the_summed_table_and_the_group(
    shop: Shop, requests_mock: Any
) -> None:
    """A request for groups across tables names the summed table, `sales`,
    as its entity table. Its result says the group as the query writes it.

    Assumptions:
    - The endpoint is mocked as in
      `test_predictions_come_back_under_the_tuples_asked`.
    """
    request, _ = materialize(BY_GROUP, shop.schema(), [('F', 1)])

    result = predicted(request, requests_mock)

    assert request.entity_table == 'sales'
    assert result.metadata['query']['entity'] == GROUP


def test_one_part_is_a_group_of_its_plain_values(
    shop: Shop, requests_mock: Any
) -> None:
    """One part written with its path makes each gender a group. Its ID is
    the gender itself, in labels and in predictions. A sale with no
    promotion counts for its customer's gender.

    Assumptions:
    - Mirrors the core's
      `one_part_written_with_its_path_is_a_group_of_its_values`. Recounted
      by hand: in the 30 days after 2024-01-31 the female customers' sales
      are 3 (40) and 4 (80); M's one sale, on 2024-02-10, is after it.
    - The endpoint is mocked as in
      `test_predictions_come_back_under_the_tuples_asked`.
    """
    held = shop.schema()

    got = labels_at(BY_GENDER, held, JANUARY_31)
    request, _ = materialize(BY_GENDER, held, ['M', 'F'])
    result = predicted(request, requests_mock)

    assert got == {'F': 120.0}
    assert all(type(gender) is str for gender in got)
    assert {item.id: item.prediction for item in result.items} == {
        'M': 0.0,
        'F': 1.0,
    }
    assert all(type(item.id) is str for item in result.items)


def test_a_sale_with_no_promotion_is_in_no_group(shop: Shop) -> None:
    """Sale 4 names no promotion, so it adds to no group's label, and a
    warning counts it.

    Assumptions:
    - Sale 4 (80, 2024-02-25) is female customer 1's.
    - Counted by hand: in the 30 days after 2024-01-31, sale 3 (40) is
      the one sale of (F, 1); with sale 4 it would be 120. (M, 2)'s first
      sale is after 2024-01-31.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = labels_at(BY_GROUP, shop.schema(), JANUARY_31)

    assert got == {('F', 1): 40.0}
    assert '[UNLINKED_ROWS] ' + render(
        'unlinked_rows_missing_one',
        {'source': 'sales.promotion_id', 'missing': 1},
    ) in [str(w.message) for w in caught]


def test_a_sale_of_a_customer_with_no_gender_is_in_no_group(
    shop: Shop,
) -> None:
    """Customer 2 is given no gender, so its one sale is in no group and
    (M, 2) is no entity. A warning counts the customer.

    Assumptions:
    - Sale 2 is customer 2's alone, and the one sale of (M, 2).
    - The labels are `AT_ANCHOR`'s without (M, 2).
    """
    people = customers()
    people.loc[people.customer_id == 2, 'gender'] = None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = labels_at(BY_GROUP, shop.schema(people=people))

    assert got == {('F', 1): 160.0}
    assert '[VALUE_ENTITY] ' + render(
        'values_nulls_left_out',
        {'rows': 1, 'table': 'customers', 'column': 'customers.gender'},
    ) in [str(w.message) for w in caught]


def test_a_sale_reaching_two_groups_counts_once_in_each(shop: Shop) -> None:
    """Through the bridge, a sale counts once in each group it reaches.
    Sale 3 reaches (F, 1) by two bridge rows and (F, 2) by one. It adds 40
    to each.

    Assumptions:
    - The promotion part is written as its path through the bridge.
    - Mirrors the core's `a_sale_counts_once_for_each_group_it_reaches`.
      Recounted by hand: in the 30 days after 2024-01-31, sale 3 (40) is
      the one female customer's sale with a promotion; it had promotion 1
      twice and promotion 2. (M, 2)'s first sale is after 2024-01-31.
    """
    got = labels_at(BY_BRIDGE, shop.schema(bridge=True), JANUARY_31)

    assert got == {('F', 1): 40.0, ('F', 2): 40.0}


#: The promotion part written to the key its last link leads to: one hop
#: from the sale, and through the bridge past its column.
KEY_ENDED = 'sales.promotion_id -> promotions.promotion_id'
BRIDGE_KEY_ENDED = f'{BRIDGE_PATH} -> promotions.promotion_id'


@pytest.mark.parametrize(
    ('ended', 'named', 'bridge', 'at', 'expected'),
    [
        (KEY_ENDED, 'promotions.promotion_id', False, ANCHOR, AT_ANCHOR),
        (
            BRIDGE_KEY_ENDED,
            BRIDGE_PATH,
            True,
            JANUARY_31,
            {('F', 1): 40.0, ('F', 2): 40.0},
        ),
    ],
    ids=['one-hop', 'through-the-bridge'],
)
def test_a_part_may_end_at_the_key_its_last_link_leads_to(
    shop: Shop,
    ended: str,
    named: str,
    bridge: bool,
    at: pd.Timestamp,
    expected: dict[Any, float],
) -> None:
    """A part written to the key its last link leads to is the group its
    shorter spelling names: the same labels, under the same tuples.

    Assumptions:
    - Without the bridge one route leads from a sale to its promotion, so
      `promotions.promotion_id` alone is the short spelling. Through the
      bridge, the shorter spelling stops at the bridge's column.
    - The labels are counted by hand: `AT_ANCHOR`, and through the bridge
      as in `test_a_sale_reaching_two_groups_counts_once_in_each`.
    """
    held = shop.schema(bridge=bridge)

    got = labels_at(SPEND + f'(customers.gender, {ended})', held, at)

    assert got == labels_at(SPEND + f'(customers.gender, {named})', held, at)
    assert got == expected


def test_a_group_is_an_example_from_its_first_sale_on(shop: Shop) -> None:
    """A group is an example at a date only from its first sale on. (M, 2),
    whose one sale is on 2024-02-10, is none the day before and one that
    day.

    Assumptions:
    - Sale 2 is sold at 2024-02-10 00:00. (F, 1)'s first sale is on
      2023-11-22.
    """
    held = shop.schema()

    before = labels_at(BY_GROUP, held, pd.Timestamp('2024-02-09'))
    on = labels_at(BY_GROUP, held, pd.Timestamp('2024-02-10'))

    assert set(before) == {('F', 1)}
    assert set(on) == {('F', 1), ('M', 2)}


def test_max_groups_counts_combinations(shop: Shop) -> None:
    """Three combinations of two genders and two promotions are three
    groups. At `max_groups` 3 the request is answered, and says so once.

    Assumptions:
    - The bridge reaches each of the three (`THREE`). One model call by
      default.
    """
    request, said = materialize(
        BY_BRIDGE, shop.schema(bridge=True), THREE, max_groups=3
    )

    assert len(request.payloads) == 1
    assert statements(said) == [
        '[GROUP_CALLS] '
        + render(
            'group_calls_one',
            {'column': BRIDGE_GROUP, 'groups': 3, 'limit': 3},
        )
    ]


def test_one_combination_past_max_groups_is_refused(shop: Shop) -> None:
    """At `max_groups` 2 the same three combinations are refused as too
    many combinations. The refusal counts three groups.

    Assumptions:
    - The combinations of `test_max_groups_counts_combinations`.
    """
    with pytest.raises(StructuredDataError) as refused:
        materialize(BY_BRIDGE, shop.schema(bridge=True), THREE, max_groups=2)

    error = refused.value
    assert error.reason == 'too_many_combinations'
    assert {
        name: error.details[name]
        for name in ('column', 'groups', 'calls', 'limit')
    } == {'column': BRIDGE_GROUP, 'groups': 3, 'calls': 1, 'limit': 2}
    assert str(error) == '[INVALID_REQUEST] ' + render(
        'too_many_groups_one',
        {'column': BRIDGE_GROUP, 'groups': 3, 'limit': 2},
    )


@pytest.mark.parametrize('field', ['indices', 'context_indices'])
def test_a_combination_no_sale_reaches_is_refused_as_an_unknown_value(
    shop: Shop, field: str
) -> None:
    """(F, 2) is refused as an unknown value, though F and promotion 2 are
    each held: no female customer's sale had promotion 2.

    Assumptions:
    - Promotion 2's one sale, sale 2, is male customer 2's.
    - Asked among the context's indices, (F, 1) is the one predicted.
    """
    absent = [('F', 2)]
    given = {'context_indices': absent} if field == 'context_indices' else {}
    indices = absent if field == 'indices' else [('F', 1)]

    with pytest.raises(StructuredDataError) as refused:
        materialize(BY_GROUP, shop.schema(), indices, **given)

    error = refused.value
    assert (error.code, error.reason) == ('INVALID_REQUEST', 'unknown_value')
    assert (error.details['column'], error.details['field']) == (GROUP, field)
    assert str(error) == '[INVALID_REQUEST] ' + render(
        'values_absent',
        {'shown': ['("F", 2)'], 'more': '', 'column': GROUP, 'field': field},
    )


@pytest.mark.parametrize('hops, cut', [(4, False), (5, True)])
def test_the_two_hops_to_a_group_s_sales_are_said_where_they_cut_the_walk(
    shop: Shop, hops: int, cut: bool
) -> None:
    """The walk from a group takes two hops more than `num_hops`, and at
    most six. Where that cuts the hops asked, the run says so once.
    Otherwise it says nothing of hops.

    Assumptions:
    - The most hops a walk takes is six: 4 + 2 fits, 5 + 2 does not.
    """
    _, said = materialize(BY_GROUP, shop.schema(), [('F', 1)], num_hops=hops)

    taken = '[VALUE_ENTITY] ' + render(
        'group_hops_taken', {'column': GROUP, 'table': 'sales', 'hops': 6}
    )
    assert [text for text in said if 'hop' in text] == ([taken] if cut else [])


@pytest.mark.parametrize(
    'given, read',
    [([8, 7, 6, 5], None), ([8, 7, 6, 5, 4], [8, 8, 8, 7, 6, 5])],
    ids=['four', 'five'],
)
def test_num_neighbors_past_six_hops_is_read_shorter_and_says_so(
    shop: Shop, given: list[int], read: list[int] | None
) -> None:
    """`num_neighbors` gains its first entry twice in front, for the two
    hops from a group to its sales. Past six hops, entries at its end are
    dropped, and the run says how it was read.

    Assumptions:
    - The most hops a walk takes is six.
    - Read by hand: five entries gain 8 twice, then drop 4.
    """
    _, said = materialize(
        BY_GROUP, shop.schema(), [('F', 1)], num_neighbors=given
    )

    dropped = []
    if read is not None:
        fields = {
            'column': GROUP,
            'table': 'sales',
            'given': [str(n) for n in given],
            'read': [str(n) for n in read],
            'hops': 6,
        }
        dropped.append(
            '[VALUE_ENTITY] ' + render('group_neighbors_dropped', fields)
        )
    assert [text for text in said if 'num_neighbors' in text] == dropped


def test_paths_that_start_at_different_tables_are_refused_with_the_code(
    shop: Shop,
) -> None:
    """A group whose paths start at different tables is refused with the
    core's code, `PQL_SCHEMA_GROUP_PATHS_START`, and its diagnostic.

    Assumptions:
    - The gender path starts at `sales`; the promotion name's at the
      bridge.
    - The diagnostic is the core's (`validate_parts`), its location the
      column the path starts at.
    """
    apart = (
        'sale_promotions.promotion_id -> promotions.promotion_id -> '
        'promotions.name'
    )
    query = f'{SPEND}{GENDER_PATH}, {apart}'
    said = (
        f"row 1, column {query.index(apart)}: The path of '{apart}' starts "
        f"at table sale_promotions, and the path of '{GENDER_PATH}' at "
        'table sales. Every path of a group starts at the table its '
        'aggregations count: start this one at a column of table sales.'
    )

    error = refusal(query, shop.schema(bridge=True))

    assert error.details['reason'] == 'PQL_SCHEMA_GROUP_PATHS_START'
    assert str(error) == '[INVALID_REQUEST] ' + render(
        'unresolved', {'query': query, 'reasons': [said]}
    )


@pytest.mark.parametrize(
    'query, counted',
    [
        (
            f'PREDICT COUNT(customers.*, 0, 30, days) FOR EACH {GENDER_PATH}',
            'COUNT(customers.*, 0, 30, days)',
        ),
        (
            f'{BY_GROUP} WHERE COUNT(customers.*, -30, 0, days) > 0',
            'COUNT(customers.*, -30, 0, days)',
        ),
    ],
    ids=['target', 'entity_filter'],
)
def test_an_aggregation_of_another_table_is_refused_with_the_code(
    shop: Shop, query: str, counted: str
) -> None:
    """An aggregation of another table than the summed one, in the target
    or in the entity filter, is refused with the core's code,
    `PQL_TARGET_GROUP_OTHER_TABLE`, and its diagnostic.

    Assumptions:
    - The group counts `sales`: its path starts there, or the target sums
      it.
    - The diagnostic is the core's (`validate_parts`), its location the
      column the aggregation starts at.
    """
    said = (
        f"row 1, column {query.index(counted)}: '{counted}' counts table "
        "customers, and the group's paths start at table sales. Every "
        'aggregation of a group counts the rows its paths start from: '
        'aggregate table sales.'
    )

    error = refusal(query, shop.schema())

    assert error.details['reason'] == 'PQL_TARGET_GROUP_OTHER_TABLE'
    assert str(error) == '[INVALID_REQUEST] ' + render(
        'unresolved', {'query': query, 'reasons': [said]}
    )


# --- a forecast, and a window on a later date ----------------------------------

#: A month after ANCHOR: asked then, the context holds the labels at ANCHOR.
A_MONTH_LATER = pd.Timestamp('2024-03-31')
#: Both groups some sale reaches.
BOTH = [('F', 1), ('M', 2)]
#: The customer's question as a forecast of three steps.
FORECAST = (
    'PREDICT SUM(sales.amount, 0, 30, days) FORECAST 3 TIMEFRAMES FOR EACH '
    + GROUP
)
#: The customer's question on the dated shop, its window counting a sale
#: by the day it was paid, or by the day it was sold.
ON_PAID = (
    'PREDICT SUM(sales.amount, 0, 30, days ON sales.paid_at) FOR EACH ' + GROUP
)
ON_SOLD = (
    'PREDICT SUM(sales.amount, 0, 30, days ON sales.sold_at) FOR EACH ' + GROUP
)


def asked_a_month_later(query: str, held: Schema) -> Request:
    """`query` materialized for both groups at A_MONTH_LATER."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return PredictiveQuery(query, held).materialize(
            indices=BOTH, anchor_time=A_MONTH_LATER
        )


def test_each_step_of_a_forecast_labels_each_group_by_its_own_window(
    shop: Shop,
) -> None:
    """A forecast of three steps labels each group at each step by its
    sales in that step's window. Each step's query moves the window by 30
    days.

    Assumptions:
    - Asked at 2024-03-31. A step's past dates step back by 30 days from
      2024-03-31 less the step's window end, down to the first sale on
      2023-11-22: step 1 (days 0 to 30) at ANCHOR, 2024-01-31, 2024-01-01
      and 2023-12-02; step 2 (30 to 60) at the last three; step 3 (60 to
      90) at the last two.
    - A group is a past example only from its first sale: (M, 2) from
      2024-02-10, so in step 1 at ANCHOR only.
    - Mirrors the core's
      `each_step_of_a_forecast_labels_each_group_by_its_own_window`.
      Counted by hand from (F, 1)'s sales 3 (40, 2024-02-20) and 5 (160,
      2024-03-11). Step 1 is `CONTEXT`.
    """
    request = asked_a_month_later(FORECAST, shop.schema())

    steps = [
        (part.payloads[0]['metadata']['source_query'], context_labels(part))
        for part in request.parts
    ]

    def step(window: str) -> str:
        return (
            f'PREDICT SUM(sales.amount, {window}, days) FOR EACH '
            'customers.gender, promotions.promotion_id'
        )

    assert steps == [
        (step('0, 30'), CONTEXT),
        (
            step('30, 60'),
            [
                (('F', 1), pd.Timestamp('2023-12-02'), 0.0),
                (('F', 1), pd.Timestamp('2024-01-01'), 40.0),
                (('F', 1), JANUARY_31, 160.0),
            ],
        ),
        (
            step('60, 90'),
            [
                (('F', 1), pd.Timestamp('2023-12-02'), 40.0),
                (('F', 1), pd.Timestamp('2024-01-01'), 160.0),
            ],
        ),
    ]


def test_on_a_later_date_of_the_summed_table_counts_the_labels_by_it(
    shop: Shop,
) -> None:
    """`ON` naming the sales' later date counts each label by the day paid.
    The examples stay the same groups at the same dates as `ON` the day
    sold gives. (M, 2)'s sale 2, sold on 2024-02-10 and paid on 2024-03-06,
    labels its example at ANCHOR.

    Assumptions:
    - The dated shop, asked at 2024-03-31. Each sale is paid two days after
      it was sold, but sale 2. A sale has two dates, so the window writes
      the one it counts by.
    - Mirrors the core's
      `on_a_later_date_of_the_summed_table_counts_the_labels_by_it`.
      Counted by hand by the day paid: (F, 1) 0, 0, 40 (sale 3, paid
      2024-02-22) and 160 (sale 5, paid 2024-03-13); (M, 2) 20 at ANCHOR.
    """
    held = shop.schema(dated=True)

    by_paid = context_labels(asked_a_month_later(ON_PAID, held))
    by_sold = context_labels(asked_a_month_later(ON_SOLD, held))

    assert by_paid == [
        (('F', 1), pd.Timestamp('2023-12-02'), 0.0),
        (('F', 1), pd.Timestamp('2024-01-01'), 0.0),
        (('F', 1), JANUARY_31, 40.0),
        (('F', 1), ANCHOR, 160.0),
        (('M', 2), ANCHOR, 20.0),
    ]
    assert [row[:2] for row in by_paid] == [row[:2] for row in by_sold]


# --- a source that builds the membership rows itself --------------------------


#: Each label the shop gives, by whether the bridge is asked: the groups
#: at ANCHOR (`AT_ANCHOR`), and through the bridge at 2024-01-31, as
#: `test_a_sale_reaching_two_groups_counts_once_in_each` counts them.
BY_ROUTE = {
    False: (BY_GROUP, ANCHOR, AT_ANCHOR),
    True: (BY_BRIDGE, JANUARY_31, {('F', 1): 40.0, ('F', 2): 40.0}),
}
BRIDGED = pytest.mark.parametrize(
    'bridge', [False, True], ids=['promotion', 'bridge']
)


class MembershipSource(InMemorySource):
    """The shop in memory, as a source of the caller's own: where it
    declares `group_memberships`, it builds a group across tables'
    membership rows itself. Every request it is sent is kept."""

    def __init__(self, bridge: bool, *, memberships: bool) -> None:
        super().__init__({n: arrow(f) for n, f in tables(bridge).items()})
        self.memberships = memberships
        self.requests: list[Any] = []

    def capabilities(self) -> p.Capabilities:
        declared = super().capabilities()
        return dataclasses.replace(declared, group_memberships=self.memberships)

    def answer(self, request: Any, expected: Any) -> Any:
        self.requests.append(request)
        if isinstance(request, p.Scan) and request.table.membership:
            table = self.members(request.table.membership)
            for condition in request.filters:
                table = table.filter(_holds(table, condition))
            table = table.select(list(request.columns))
            if request.limit is not None:
                table = table.slice(0, request.limit)
            return table
        return super().answer(request, expected)

    def members(self, rows: p.Membership) -> pa.Table:
        """Each summed row and combination its parts' paths reach, once:
        its key, each part's value and its time."""
        summed = self.tables[rows.summed.table]
        types = [summed.schema.field(rows.key).type]
        for part in rows.parts:
            last = (
                self.tables[part.steps[-1].table.table]
                if part.steps
                else summed
            )
            types.append(last.schema.field(part.column).type)
        if rows.time is not None:
            types.append(summed.schema.field(rows.time).type)
        found = set()
        for row in summed.to_pylist():
            if row[rows.key] is None:
                continue
            combinations: list[tuple[Any, ...]] = [()]
            for part in rows.parts:
                reached = [row]
                for step in part.steps:
                    held = self.tables[step.table.table].to_pylist()
                    reached = [
                        target
                        for at in reached
                        for target in held
                        if at[step.from_] is not None
                        and target[step.to] == at[step.from_]
                    ]
                values = [r[part.column] for r in reached]
                combinations = [
                    (*c, v)
                    for c in combinations
                    for v in values
                    if v is not None
                ]
            timed = (row[rows.time],) if rows.time is not None else ()
            found.update((row[rows.key], *c, *timed) for c in combinations)
        ordered = sorted(found, key=repr)
        return pa.Table.from_arrays(
            [
                pa.array([r[at] for r in ordered], type=kind)
                for at, kind in enumerate(types)
            ],
            names=list(rows.columns),
        )


def membership_scans(source: MembershipSource) -> list[p.Membership]:
    """The membership rows `source` was asked for."""
    return [
        r.table.membership
        for r in source.requests
        if isinstance(r, p.Scan) and r.table.membership is not None
    ]


@BRIDGED
def test_a_source_building_the_membership_rows_gives_the_shop_s_labels(
    bridge: bool,
) -> None:
    """A source declaring `group_memberships` is asked once for the
    membership rows, which it builds itself, and the labels are the ones
    counted by hand. The rows are each sale's key, gender, promotion and
    date, the gender read through the customer.

    Assumptions:
    - The source builds each sale's combinations along the steps sent.
    - The labels are counted by hand (`BY_ROUTE`).
    """
    query, at, labels = BY_ROUTE[bridge]
    source = MembershipSource(bridge, memberships=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got = labels_at(
            query, Schema.from_source(source, **options(bridge)), at
        )
    assert got == labels
    (rows,) = membership_scans(source)
    assert (rows.summed.parts, rows.key, rows.time) == (
        ('sales',),
        'sale_id',
        'sold_at',
    )
    assert [part.column for part in rows.parts] == ['gender', 'promotion_id']
    assert rows.parts[0].steps == (
        p.MembershipStep(
            'customer_id', p.Relation(('customers',)), 'customer_id'
        ),
    )


@BRIDGED
def test_a_source_not_declaring_memberships_gives_the_labels_by_the_fallback(
    bridge: bool,
) -> None:
    """A source that does not declare `group_memberships` is never asked
    for membership rows; the core builds them from its reads, and the
    labels are the same.

    Assumptions:
    - The labels are counted by hand (`BY_ROUTE`).
    """
    query, at, labels = BY_ROUTE[bridge]
    source = MembershipSource(bridge, memberships=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got = labels_at(
            query, Schema.from_source(source, **options(bridge)), at
        )
    assert got == labels
    assert membership_scans(source) == []


def test_duckdb_is_asked_for_the_membership_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The built-in DuckDB source answers a group across tables in full in
    its own SQL: its request log holds one grouped scan of the membership
    rows, for the table of groups, and otherwise reads them only by seeds.
    The labels are the ones counted by hand.

    Assumptions:
    - The source's kit answers the core's own relations through
      `KitRun._answer_wire`, which this test records.
    - The labels are counted by hand (`AT_ANCHOR`).
    """
    from sdm_client._rust.sql_kit import KitRun

    log: list[Any] = []
    answer = KitRun._answer_wire

    def record(self: Any, wire: Any, keys: Any) -> Any:
        log.append(wire)
        return answer(self, wire, keys)

    monkeypatch.setattr(KitRun, '_answer_wire', record)
    with ExitStack() as held:
        got = labels_at(BY_GROUP, Shop('duckdb', tmp_path, held).schema())
    assert got == AT_ANCHOR
    assert [
        side['table']['membership']['parts'][0]['column']
        for wire in log
        if wire.get('request') == 'scan' and 'group' in wire['table']
        for side in wire['table']['group']['sides']
        if 'membership' in side['table']
    ] == ['gender']
    assert [
        wire['request'] for wire in log if 'membership' in wire['table']
    ] == ['neighbors']


# --- a source of the caller's own that answers a group in full ---------------

#: Each bridge row with the channel it came by, as `(link_id, sale_id,
#: promotion_id, channel)`: sale 1 had promotion 1 on the web and 2 on the
#: app; sale 2 had 2 on the web; sale 3 had 1 on the app, 2 on the web and
#: 1 on the web; sale 5 had 1 on the app.
CHANNELS = [
    (1, 1, 1, 'web'),
    (2, 1, 2, 'app'),
    (3, 2, 2, 'web'),
    (4, 3, 1, 'app'),
    (5, 3, 2, 'web'),
    (6, 3, 1, 'web'),
    (7, 5, 1, 'app'),
]
#: Each promotion a sale had and the channel of the same bridge row.
PAIRED = (
    f'{SPEND}({BRIDGE_PATH}, sales.sale_id -> sale_promotions.sale_id -> '
    'sale_promotions.channel)'
)
#: The pairs' context labels at ANCHOR, counted by hand. (1, web) and
#: (2, app) are sale 1's pairs, examples from 2023-11-22 on; (1, web) holds
#: sale 3's web row, 40 in the 30 days after 2024-01-31. (2, web) and
#: (1, app) first appear on 2024-02-10 and 2024-02-20, after every date.
PAIRED_CONTEXT = [
    ((1, 'web'), pd.Timestamp('2023-12-02'), 0.0),
    ((1, 'web'), pd.Timestamp('2024-01-01'), 0.0),
    ((1, 'web'), JANUARY_31, 40.0),
    ((2, 'app'), pd.Timestamp('2023-12-02'), 0.0),
    ((2, 'app'), pd.Timestamp('2024-01-01'), 0.0),
    ((2, 'app'), JANUARY_31, 0.0),
]


def paired_tables() -> dict[str, pd.DataFrame]:
    """The bridge shop, each bridge row with its channel (`CHANNELS`)."""
    data = tables(True)
    data['sale_promotions'] = pd.DataFrame(
        CHANNELS, columns=['link_id', 'sale_id', 'promotion_id', 'channel']
    )
    return data


class FullSource(InMemorySource):
    """Tables in memory, as a source of the caller's own that is not SQL
    and answers a group across tables in full. It declares
    `group_memberships`, `group_member_reads`, `grouped_relations` and
    `grouped_parts`; builds the membership rows and the table of groups
    from its own rows; and answers each read of them as of a table:
    `scan`, `neighbors`, `lookup`, `count_rows`, `sample_entities` and
    `time_bounds`. Where `nulls`, it also declares the `is_null`, `any_of`
    and `all_of` filters. Where `paths`, it also declares
    `group_member_paths` and `derived_times`: a key or a link of several
    columns, matched in order, and a time read through links. Every request
    it is sent is kept."""

    def __init__(
        self,
        data: dict[str, pd.DataFrame],
        *,
        nulls: bool = True,
        paths: bool = False,
    ) -> None:
        super().__init__({n: arrow(f) for n, f in data.items()})
        self.nulls = nulls
        self.paths = paths
        self.requests: list[Any] = []

    def capabilities(self) -> p.Capabilities:
        kinds = (p.FilterKind.IS_NULL, p.FilterKind.ANY_OF, p.FilterKind.ALL_OF)
        return dataclasses.replace(
            super().capabilities(),
            optional=frozenset(
                {
                    p.OptionalRequest.NEIGHBORS,
                    p.OptionalRequest.LOOKUP,
                    p.OptionalRequest.COUNT_ROWS,
                    p.OptionalRequest.SAMPLE_ENTITIES,
                    p.OptionalRequest.TIME_BOUNDS,
                }
            ),
            filters=frozenset(kinds if self.nulls else ()),
            group_memberships=True,
            group_member_reads=True,
            grouped_relations=True,
            grouped_parts=True,
            group_member_paths=self.paths,
            derived_times=self.paths,
        )

    def answer(self, request: Any, expected: Any) -> Any:
        self.requests.append(request)
        if isinstance(request, p.Scan):
            rows = self.kept(self.rows(request.table), request.filters)
            rows = rows.select(list(request.columns))
            return (
                rows if request.limit is None else rows.slice(0, request.limit)
            )
        if isinstance(request, p.CountRows):
            counted = self.kept(self.rows(request.table), request.filters)
            name = 'count' if expected is None else expected.field(0).name
            return pa.table({name: pa.array([counted.num_rows], pa.int64())})
        if isinstance(request, p.Neighbors):
            return self.neighbors(request)
        if isinstance(request, p.Lookup):
            return self.lookup(request)
        if isinstance(request, p.SampleEntities):
            return self.sample(request)
        if isinstance(request, p.TimeBounds):
            return self.bounds(request)
        return super().answer(request, expected)

    def rows(self, relation: p.Relation) -> pa.Table:
        """The rows of `relation`: a group's membership rows, a table of
        groups, or a table's own, with the time it derives where it
        derives one."""
        if relation.membership is not None:
            return self.members(relation.membership)
        if relation.group is not None:
            return self.grouped(relation.group)
        rows = self.tables[relation.table]
        if relation.derived_time is not None:
            rows = self.dated(rows, relation.derived_time)
        return rows

    def dated(self, rows: pa.Table, time: p.DerivedTimeColumn) -> pa.Table:
        """`rows` with `time.column` added: the time `time.read` holds on the
        row each row's links lead to, none where a link is empty or names
        no row."""
        assert time.reading is p.TimeReading.TIME, time.reading
        reached: list[dict[str, Any] | None] = rows.to_pylist()
        last = rows
        for step in time.steps:
            last = self.tables[step.table.table]
            first: dict[Any, dict[str, Any]] = {}
            for row in last.to_pylist():
                first.setdefault(row[step.key], row)
            reached = [
                None if row is None else first.get(row[step.link])
                for row in reached
            ]
        values = [None if row is None else row[time.read] for row in reached]
        kind = last.schema.field(time.read).type
        return rows.append_column(time.column, pa.array(values, type=kind))

    def kept(self, rows: pa.Table, filters: Any) -> pa.Table:
        """The rows meeting every one of `filters`."""
        for condition in filters:
            rows = rows.filter(self.meets(rows, condition))
        return rows

    def meets(self, rows: pa.Table, condition: Any) -> Any:
        """Which of `rows` meet `condition`."""
        if isinstance(condition, p.IsNull):
            return pc.is_null(rows[condition.column])
        if isinstance(condition, (p.AnyOf, p.AllOf)):
            either = isinstance(condition, p.AnyOf)
            met = pa.array([not either] * rows.num_rows)
            for each in condition.filters:
                one = self.meets(rows, each)
                met = pc.or_(met, one) if either else pc.and_(met, one)
            return met
        if isinstance(condition, p.KeyIn) and len(condition.columns) > 1:
            keys = condition.keys.reader.read_all()
            held = set(zip(*keys.to_pydict().values(), strict=True))
            values = zip(
                *(rows[c].to_pylist() for c in condition.columns), strict=True
            )
            return pa.array([row in held for row in values])
        return _holds(rows, condition)

    def members(self, rows: p.Membership) -> pa.Table:
        """One row per summed row's key, each combination of the parts'
        values its paths reach, and its date: parts whose next step is the
        same are read on the same rows of it. A row missing its key, any
        part or its date makes none."""
        summed = self.rows(rows.summed)
        parts = [
            (at, tuple(part.steps), part.column)
            for at, part in enumerate(rows.parts)
        ]
        found = set()
        for row in summed.to_pylist():
            keyed = tuple(row[column] for column in rows.key_columns)
            dated = (row[rows.time],) if rows.time is not None else ()
            if None in keyed or None in dated:
                continue
            for values in self.reached(row, parts):
                ordered = tuple(values[at] for at, _, _ in parts)
                if None not in ordered:
                    found.add((*keyed, *ordered, *dated))
        types = [summed.schema.field(c).type for c in rows.key_columns]
        for _, steps, column in parts:
            last = self.tables[steps[-1].table.table] if steps else summed
            types.append(last.schema.field(column).type)
        if rows.time is not None:
            types.append(summed.schema.field(rows.time).type)
        listed = sorted(found, key=repr)
        return pa.Table.from_arrays(
            [
                pa.array([r[at] for r in listed], type=kind)
                for at, kind in enumerate(types)
            ],
            names=list(rows.columns),
        )

    def reached(
        self, row: dict[str, Any], parts: list[tuple[int, tuple, str]]
    ) -> list[dict[int, Any]]:
        """Each combination of `parts`' values `row` reaches, by part:
        parts whose next step is the same read the same rows of it, by an
        inner join; parts of different next steps combine every value with
        every value."""
        here: dict[int, Any] = {}
        onward: dict[
            tuple[tuple[str, ...], str, tuple[str, ...]],
            list[tuple[int, tuple, str]],
        ] = {}
        for at, steps, column in parts:
            if not steps:
                here[at] = row[column]
                continue
            step = steps[0]
            onward.setdefault(
                (step.from_columns, step.table.table, step.to_columns), []
            ).append((at, steps[1:], column))
        combinations = [here]
        for (from_, table, to), rest in onward.items():
            linked = tuple(row[column] for column in from_)
            if None in linked:
                return []
            branch = [
                found
                for target in self.tables[table].to_pylist()
                if tuple(target[column] for column in to) == linked
                for found in self.reached(target, rest)
            ]
            combinations = [
                {**done, **found} for done in combinations for found in branch
            ]
        return combinations

    def grouped(self, group: p.Grouped) -> pa.Table:
        """Each combination of the parts' values a side's row holds, with
        the member rows holding it (up to `cutoff`) and the earliest of
        their times; `-0.0` is `0.0`, and a row missing a part is in no
        group."""
        width = list(group.columns).index('__kumo_rows')
        found: dict[tuple[Any, ...], list[Any]] = {}
        types: list[pa.DataType] = []
        timed_type = None
        for side in group.sides:
            rows = self.rows(side.table)
            types = [rows.schema.field(c).type for c in side.columns[:width]]
            timed = side.columns[width] if len(side.columns) > width else None
            if timed is not None:
                timed_type = rows.schema.field(timed).type
            for row in rows.to_pylist():
                values = tuple(
                    0.0 if isinstance(v, float) and v == 0 else v
                    for v in (row[c] for c in side.columns[:width])
                )
                if None in values:
                    continue
                times = found.setdefault(values, [])
                at = None if timed is None else row[timed]
                late = (
                    group.cutoff is not None
                    and at is not None
                    and pd.Timestamp(at).value > group.cutoff
                )
                if side.members and not late:
                    times.append(at)
        listed = list(found)
        arrays = [
            pa.array([values[at] for values in listed], type=types[at])
            for at in range(width)
        ]
        arrays.append(pa.array([len(found[v]) for v in listed], pa.int64()))
        if len(group.columns) > width + 1:
            arrays.append(
                pa.array(
                    [
                        min(
                            (t for t in found[v] if t is not None), default=None
                        )
                        for v in listed
                    ],
                    type=timed_type,
                )
            )
        return pa.Table.from_arrays(arrays, names=list(group.columns))

    def neighbors(self, request: p.Neighbors) -> pa.Table:
        """Each seed's rows within its window, after the seed's batch
        position; with `per_seed`, the first so many in `order`."""
        rows = self.rows(request.table)
        seeds = request.seeds.reader.read_all()
        found = []
        for seed, mine in self.seeded(rows, request.key, seeds):
            mine = [r for r in mine if within(r, seed, request.window)]
            if request.per_seed is not None:
                mine = ordered(mine, request.order)[
                    : most(request.per_seed, mine)
                ]
            found += [(seed[p.SEED_BATCH], row) for row in mine]
        found.sort(key=lambda each: each[0])
        return pa.Table.from_arrays(
            [
                pa.array(
                    [batch for batch, _ in found],
                    seeds.schema.field(p.SEED_BATCH).type,
                ),
                *(
                    pa.array(
                        [row[c] for _, row in found], rows.schema.field(c).type
                    )
                    for c in request.columns
                ),
            ],
            names=[p.BATCH_COLUMN, *request.columns],
        )

    def lookup(self, request: p.Lookup) -> pa.Table:
        """One row per seed whose key the rows hold: its batch position,
        how many rows hold it, and the first such row's columns."""
        rows = self.rows(request.table)
        seeds = request.seeds.reader.read_all()
        found = [
            (seed[p.SEED_BATCH], len(mine), mine[0])
            for seed, mine in self.seeded(rows, request.key, seeds)
            if mine
        ]
        found.sort(key=lambda each: each[0])
        return pa.Table.from_arrays(
            [
                pa.array(
                    [batch for batch, _, _ in found],
                    seeds.schema.field(p.SEED_BATCH).type,
                ),
                pa.array([count for _, count, _ in found], pa.int64()),
                *(
                    pa.array(
                        [row[c] for _, _, row in found],
                        rows.schema.field(c).type,
                    )
                    for c in request.columns
                ),
            ],
            names=[p.BATCH_COLUMN, p.MATCHES_COLUMN, *request.columns],
        )

    def seeded(
        self, rows: pa.Table, key: tuple[str, ...], seeds: pa.Table
    ) -> Iterator[tuple[dict[str, Any], list[dict[str, Any]]]]:
        """Each seed, with the rows holding its key."""
        held: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for row in rows.to_pylist():
            values = tuple(row[c] for c in key)
            if None not in values:
                held.setdefault(values, []).append(row)
        named = (
            [p.SEED_KEY]
            if len(key) == 1
            else [f'{p.SEED_KEY}_{at}' for at in range(1, len(key) + 1)]
        )
        for seed in seeds.to_pylist():
            yield seed, held.get(tuple(seed[n] for n in named), [])

    def sample(self, request: p.SampleEntities) -> pa.Table:
        """`n` entities of the rows meeting the filters, the same for the
        same seed: each entity's first row, ordered by a digest of its key
        and the seed."""
        rows = self.kept(self.rows(request.table), request.filters)
        first: dict[tuple[Any, ...], dict[str, Any]] = {}
        for row in rows.to_pylist():
            values = tuple(row[c] for c in request.key)
            if None not in values:
                first.setdefault(values, row)
        drawn = sorted(
            first,
            key=lambda values: hashlib.sha256(
                repr((values, request.seed.value)).encode()
            ).digest(),
        )[: request.n]
        return pa.Table.from_arrays(
            [
                pa.array(
                    [first[values][c] for values in drawn],
                    rows.schema.field(c).type,
                )
                for c in request.columns
            ],
            names=list(request.columns),
        )

    def bounds(self, request: p.TimeBounds) -> pa.Table:
        """Each column's position, smallest and largest time."""
        columns = [self.rows(c.table)[c.column] for c in request.columns]
        kind = columns[0].type
        found = [pc.min_max(column).as_py() for column in columns]
        return pa.table(
            {
                'table_index': pa.array(range(len(found)), type=pa.int32()),
                'min_date': pa.array([f['min'] for f in found], type=kind),
                'max_date': pa.array([f['max'] for f in found], type=kind),
            }
        )


def within(row: dict[str, Any], seed: dict[str, Any], window: Any) -> bool:
    """Whether `row` is in `seed`'s `window`: a row or a seed bound with no
    time keeps none."""
    if window is None:
        return True
    at = row[window.column]
    if at is None:
        return False
    for bound, after in ((window.lower, True), (window.upper, False)):
        if bound is None:
            continue
        edge = seed[bound.seed_column]
        if edge is None:
            return False
        at_, edge_ = pd.Timestamp(at), pd.Timestamp(edge)
        if at_ == edge_:
            if not bound.inclusive:
                return False
        elif (at_ > edge_) != after:
            return False
    return True


def ordered(rows: list[dict[str, Any]], order: Any) -> list[dict[str, Any]]:
    """`rows` in `order`, its first term first, each term's nulls where it
    says."""
    for term in reversed(order):
        present = [r for r in rows if r[term.column] is not None]
        missing = [r for r in rows if r[term.column] is None]
        present.sort(
            key=lambda r, c=term.column: sortable(r[c]),
            reverse=term.descending,
        )
        rows = present + missing if term.nulls_last else missing + present
    return rows


def sortable(value: Any) -> Any:
    """`value` as its order compares it: a time as an instant, text by its
    bytes."""
    if isinstance(value, (dt.date, dt.datetime)):
        return pd.Timestamp(value)
    if isinstance(value, str):
        return value.encode()
    return value


def most(limit: Any, rows: list[Any]) -> int:
    """How many rows of a seed `limit` keeps."""
    if isinstance(limit, p.Count):
        return limit.count
    if isinstance(limit, p.AllBut):
        return max(0, len(rows) - abs(int(limit.value)))
    raise NotImplementedError(type(limit).__name__)


def reads_members(request: Any) -> bool:
    """Whether `request` reads a membership relation, or a grouping of
    one."""
    table = getattr(request, 'table', None)
    if not isinstance(table, p.Relation):
        return False
    if table.membership is not None:
        return True
    return table.group is not None and any(
        side.table.membership is not None for side in table.group.sides
    )


def counts_nulls(condition: Any) -> bool:
    """Whether `condition` is an `is_null` filter, or holds one."""
    if isinstance(condition, p.IsNull):
        return True
    if isinstance(condition, (p.AnyOf, p.AllOf)):
        return any(counts_nulls(each) for each in condition.filters)
    return False


def full_schema(source: FullSource, bridge: bool) -> Schema:
    """The schema of the shop over `source`, the bridge's where asked."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(source, **options(bridge))


@BRIDGED
def test_a_source_answering_a_group_in_full_gives_the_shop_s_labels(
    bridge: bool,
) -> None:
    """A source declaring the full set for a group across tables answers
    it itself, and gives the labels counted by hand, which frames give.

    Assumptions:
    - The source builds the membership rows and the table of groups from
      its own tables, and answers every read of them (`FullSource`).
    - The labels are counted by hand (`BY_ROUTE`).
    """
    query, at, labels = BY_ROUTE[bridge]

    got = labels_at(query, full_schema(FullSource(tables(bridge)), bridge), at)

    assert got == labels


def test_a_source_answering_a_group_in_full_gives_the_shop_s_context() -> None:
    """The context a source answering in full gives holds each group's
    hand-counted label at each date, as frames' does.

    Assumptions:
    - The context's dates step back from ANCHOR by 30 days (`CONTEXT`).
    """
    held = full_schema(FullSource(tables(False)), False)

    request, _ = materialize(BY_GROUP, held, [('F', 1)])

    assert context_labels(request) == CONTEXT


def test_the_membership_rows_are_read_only_by_seeds_on_the_full_route() -> None:
    """A source answering a group in full is sent one grouped scan of the
    membership rows, for the table of groups, and otherwise reads them
    only by seeds, in `neighbors` and `lookup`: never a scan of them all.
    A part's rows holding no value are counted with `is_null`.

    Assumptions:
    - The base shop's labels at ANCHOR.
    - The source declares the `is_null` filter.
    """
    source = FullSource(tables(False))

    labels_at(BY_GROUP, full_schema(source, False))

    reads = [r for r in source.requests if reads_members(r)]
    scans = [r for r in reads if isinstance(r, p.Scan)]
    seeded = [r for r in reads if isinstance(r, (p.Neighbors, p.Lookup))]
    assert [r.table.group is not None for r in scans] == [True]
    assert seeded
    assert all(r.table.membership is not None for r in seeded)
    assert any(
        isinstance(r, p.CountRows) and any(map(counts_nulls, r.filters))
        for r in source.requests
    )


def test_a_source_not_declaring_is_null_is_sent_no_count_of_nulls() -> None:
    """A source that does not declare the `is_null` filter is never sent a
    `count_rows` with it, and still gives the labels counted by hand.

    Assumptions:
    - The source of the full route, declaring no value filter.
    - The labels are counted by hand (`AT_ANCHOR`).
    """
    source = FullSource(tables(False), nulls=False)

    got = labels_at(BY_GROUP, full_schema(source, False))

    assert got == AT_ANCHOR
    assert not [
        r
        for r in source.requests
        if isinstance(r, p.CountRows) and any(map(counts_nulls, r.filters))
    ]


@pytest.mark.parametrize('route', ['frames', 'full'])
def test_each_promotion_is_paired_with_the_channel_of_its_own_bridge_row(
    route: str, tmp_path: Path
) -> None:
    """Two parts read along one bridge are paired by its rows: a sale with
    bridge rows (1, web) and (2, app) is in those two groups, never in
    (1, app) or (2, web). Frames and a source answering in full give the
    hand counts.

    Assumptions:
    - Both parts are written along the bridge (`PAIRED`).
    - Asked at ANCHOR for (1, web); the labels are counted by hand
      (`PAIRED_CONTEXT`).
    """
    with ExitStack() as held:
        schema = (
            held.enter_context(
                described('frames', paired_tables(), options(True), tmp_path)
            )
            if route == 'frames'
            else full_schema(FullSource(paired_tables()), True)
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            request = PredictiveQuery(PAIRED, schema).materialize(
                indices=[(1, 'web')], anchor_time=ANCHOR
            )

    assert context_labels(request) == PAIRED_CONTEXT
