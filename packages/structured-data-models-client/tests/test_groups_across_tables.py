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
import warnings
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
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
    """The built-in DuckDB source builds the membership rows in its own
    SQL: its request log holds the membership scan, and the labels are the
    ones counted by hand.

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
        wire['table']['membership']['parts'][0]['column']
        for wire in log
        if wire.get('request') == 'scan' and 'membership' in wire['table']
    ] == ['gender']
