# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One prediction per distinct value of an ordinary column.

`FOR EACH customers.city`, where `city` is neither the key of `customers` nor
a link, makes the entity the distinct non-null values of the column: one
prediction per city. Each city's members are the customers holding it, and
a target reached through them, such as the amount of their transactions, is
added up per city. The graph the model sees gains a table of the values, which
holds each value as its key and once more as a feature typed as the column,
and a link from each member to its value.

The column's semantic type must be an ID, a category or a time. A column
read as another, such as numerical, is refused until declared one of these.
A date column's groups are its dates' midnights, on DuckDB, SQLite and the
sources read by the in-memory fallback as on frames.

A `WHERE` on another customer column is refused; written inside the
aggregation, it picks which members count. One on the value or on an
aggregate filters which values are predicted. A link that
points at a column that is neither its table's key nor declared unique
(issue 5) is refused when the schema is built.

Each label is checked against a direct computation in pandas, at every anchor
the context holds. The same fixture as `PerValueEntitiesTest.java`; the
design is `docs/development/designs/per-value-entities.md`.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest
from customer_journeys import (
    SOURCES as CUSTOMER_SOURCES,
)
from customer_journeys import (
    SUM as CUSTOMER_SUM,
)
from customer_journeys import (
    assert_past_only,
    described,
    frame,
    materialized,
    purchases,
)

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

ANCHOR = pd.Timestamp('2024-03-01')
WINDOW = pd.Timedelta(days=30)
# Relative to ANCHOR. 5, 15 and 25 fall in its window; none sits on an edge
# of the window at ANCHOR or at the anchors a month and two months earlier.
OFFSETS = [-20, 5, 15, 25, 40, 60]
TRANSACTIONS = 40

# One row per customer. Two have no city; '' is a value of its own; 'paris'
# and 'Nice ' differ from 'Paris' and 'Nice' only by case or a space.
CITIES = [
    'Paris',
    'Lyon',
    'Paris',
    None,
    'Nice',
    'Lyon',
    '',
    'paris',
    'Paris',
    'Nice',
    None,
    'Rome',
    'Nice ',
]
CORPORATE = {1, 2, 4, 5, 7, 11}
# Days from ANCHOR. Three customers join inside the window at ANCHOR; every
# city has a member before ANCHOR.
JOINED = [-100, -90, -80, 5, -70, 15, -60, -50, 25, -40, 10, -10, -20]
SCORES = [1.5, -0.0, 0.0, 2.5, 1.5, None, 0.0, 2.5, -0.0, 1.5, 0.0, None, 2.5]
_BORN = [pd.Timestamp('1990-01-01'), pd.Timestamp('1985-06-15'), None]
BORN = [_BORN[i % 3] if i != 6 else None for i in range(len(CITIES))]
TAGS = [
    ['vip', 'new'],
    ['new'],
    [],
    None,
    ['vip'],
    ['old', 'vip'],
    ['new'],
    None,
    ['old'],
    ['vip', 'old'],
    ['new'],
    [],
    ['vip'],
]
CUSTOMERS = len(CITIES)
STATUSES = ['paid', 'refunded', 'open']


def _days(n: int) -> pd.Timestamp:
    return ANCHOR + pd.Timedelta(days=n)


def customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'cid': range(CUSTOMERS),
            'city': pd.array(CITIES, dtype='string'),
            'segment': [
                'corporate' if i in CORPORATE else 'retail'
                for i in range(CUSTOMERS)
            ],
            'joined': [_days(n) for n in JOINED],
            'score': pd.array(SCORES, dtype='Float64'),
            'born': pd.to_datetime(BORN),
            'vip': [i % 3 == 0 for i in range(CUSTOMERS)],
        }
    )


def with_cohorts() -> pd.DataFrame:
    """The customers, each with `cohort`, the first day of the month it
    joined, held as a date."""
    frame = customers()
    frame['cohort'] = [day.replace(day=1).date() for day in frame.joined]
    return frame


def transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'tid': range(TRANSACTIONS),
            'cid': [i % CUSTOMERS for i in range(TRANSACTIONS)],
            'amount': [i + 1.0 for i in range(TRANSACTIONS)],
            'at': [
                _days(OFFSETS[i % len(OFFSETS)]) for i in range(TRANSACTIONS)
            ],
            'status': [STATUSES[i % 3] for i in range(TRANSACTIONS)],
        }
    )


LINK = Relationship('transactions', 'cid', 'customers', 'cid')
KEYS = {'customers': 'cid', 'transactions': 'tid'}
TIMES = {'customers': 'joined', 'transactions': 'at'}


def schema(**tables: pd.DataFrame) -> Schema:
    frames = {'customers': customers(), 'transactions': transactions()}
    frames.update(tables)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            frames, relationships=[LINK], primary_keys=KEYS, time_columns=TIMES
        )


def materialize(
    query: str, described: Schema, indices: list[Any], **options: Any
) -> tuple[Any, list[str]]:
    """The request, and every warning materializing it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(query, described).materialize(
            indices=indices,
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
            **options,
        )
    return request, [str(w.message) for w in caught]


def instances(request, part: str = 'context') -> pd.DataFrame:
    table = request.payloads[0][part]['instance_table']
    return pd.DataFrame(table['rows'], columns=table['columns'])


def labels_of(request) -> pd.DataFrame:
    """The context's labels, one row for each value at each anchor."""
    frame = instances(request)
    return pd.DataFrame(
        {
            'entity': frame['__kumo_entity_ref_0'],
            'anchor': pd.to_datetime(
                frame['__kumo_anchor_time']
            ).dt.tz_localize(None),
            'label': frame['TARGET'].astype(float),
        }
    )


def related(request, part: str, table: str) -> pd.DataFrame:
    rows = request.payloads[0][part]['related_tables'][table]
    return pd.DataFrame(rows['rows'], columns=rows['columns'])


def value_table(request) -> tuple[str, str]:
    """The one table of values the request carries, and its value column."""
    tables = request.payloads[0]['schema']['related_tables']
    names = [name for name in tables if name.startswith('__kumo_values_')]
    assert len(names) == 1, list(tables)
    keys = [k for k in tables[names[0]]['primary_key'] if k != 'instance_id']
    assert len(keys) == 1, tables[names[0]]
    return names[0], keys[0]


def members(where: str | None = None) -> pd.DataFrame:
    """The customers that count: all of them, or the one segment."""
    frame = customers()
    return frame if where is None else frame[frame.segment == where]


def in_window(times: pd.Series, anchor: pd.Timestamp) -> pd.Series:
    return (times > anchor) & (times <= anchor + WINDOW)


def expected(
    labels: pd.DataFrame,
    column: str = 'city',
    *,
    target: str = 'SUM',
    who: pd.DataFrame | None = None,
) -> list[float]:
    """The label each context row should carry, computed directly: SUM adds
    up the amount of the transactions of the value's members, COUNT counts
    the members that join in the window."""
    who = members() if who is None else who
    rows = transactions()
    answers = []
    for value, anchor in zip(labels.entity, labels.anchor, strict=True):
        holding = who[who[column].notna() & (who[column] == value)]
        if target == 'COUNT':
            answers.append(float(in_window(holding.joined, anchor).sum()))
            continue
        holding = holding[holding.joined <= anchor + WINDOW]
        hits = rows[rows.cid.isin(holding.cid) & in_window(rows['at'], anchor)]
        answers.append(float(hits.amount.sum()))
    return answers


def values_at(
    anchor: pd.Timestamp, column: str = 'city', who: pd.DataFrame | None = None
) -> list[Any]:
    """The distinct non-null values held by a member that joined by
    `anchor`, sorted."""
    who = members() if who is None else who
    present = who[who[column].notna() & (who.joined <= anchor)]
    return sorted(set(present[column].tolist()))


def at_anchor(labels: pd.DataFrame) -> list[Any]:
    return sorted(labels[labels.anchor == ANCHOR].entity.tolist())


def mentioning(caught: list[str], *words: str) -> list[str]:
    return [text for text in caught if all(word in text for word in words)]


SUM_PER_CITY = 'PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH '
COUNT_PER_CITY = 'PREDICT COUNT(customers.*, 0, 30, days) FOR EACH '
CITY = 'customers.city'
ALL_CITIES = sorted({c for c in CITIES if c is not None})


@pytest.mark.parametrize('source', CUSTOMER_SOURCES)
def test_sales_alone_preserves_repeated_purchases_per_customer(
    source, tmp_path
):
    """Each value of `Sales.CustomerKey` adds up its sales, repeated
    purchases included.

    Assumptions:
    - `Sales` alone is given, so `CustomerKey` links nothing.
    - `CustomerKey` is declared categorical, as the sources other than
      frames infer it. Frames infer it numerical, which `FOR EACH` refuses.
    """
    tables = {'Sales': purchases()['Sales']}
    asked = list(reversed(range(24)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with described(source, tables, tmp_path) as schema:
            schema['Sales']['CustomerKey'].stype = 'categorical'
            request = materialized(
                CUSTOMER_SUM + 'Sales.CustomerKey', schema, asked
            )
            query = PredictiveQuery(CUSTOMER_SUM + 'Sales.CustomerKey', schema)
            observed = query.labels(1000, anchor_time=ANCHOR)
            assert dict(zip(observed.ENTITY, observed.TARGET, strict=True)) == {
                customer: 13.0 * (customer + 1) for customer in range(24)
            }
            empty = query.labels(0, anchor_time=ANCHOR)
            assert empty.empty and empty.dtypes.equals(observed.dtypes)
    assert any(
        'Sales.CustomerKey' in str(w.message) and 'null' in str(w.message)
        for w in caught
    )
    payload = request.payloads[0]
    predicted = frame(payload['predict']['instance_table'])
    assert predicted['__kumo_entity_ref_0'].tolist() == asked
    context = frame(payload['context']['instance_table'])
    assert not context.duplicated(
        ['__kumo_entity_ref_0', '__kumo_anchor_time']
    ).any()
    assert context['__kumo_entity_ref_0'].notna().all()
    # 2 + 3 + 3 + 5: the two day-10 purchases both contribute.
    assert context.TARGET.tolist() == [
        13.0 * (int(c) + 1) for c in context['__kumo_entity_ref_0']
    ]
    assert_past_only(request)


# --- one prediction per distinct value ---------------------------------------


def test_one_prediction_per_distinct_city():
    request, _ = materialize(SUM_PER_CITY + CITY, schema(), ALL_CITIES)
    predicted = instances(request, 'predict')['__kumo_entity_ref_0']
    assert predicted.tolist() == ALL_CITIES
    labels = labels_of(request)
    assert at_anchor(labels) == ALL_CITIES == values_at(ANCHOR)
    # The graph links each customer to its city.
    name, _ = value_table(request)
    links = {
        (link.get('source_table'), tuple(link['source_columns']))
        for link in request.payloads[0]['schema']['relationships']
        if link['target_table'] == name
    }
    assert ('customers', ('city',)) in links, links


def test_a_target_on_the_members_is_counted_per_city():
    """COUNT(customers.*) counts the customers of each city that join in the
    window."""
    request, _ = materialize(COUNT_PER_CITY + CITY, schema(), ['Paris'])
    labels = labels_of(request)
    want = expected(labels, target='COUNT')
    assert labels.label.tolist() == want
    assert any(want), 'nothing was counted'


def test_a_target_through_the_members_is_added_up_per_city():
    """transactions -> customers -> city: each city adds up the amounts of
    its customers' transactions in the window, whenever they joined."""
    request, _ = materialize(SUM_PER_CITY + CITY, schema(), ['Paris'])
    labels = labels_of(request)
    want = expected(labels)
    assert labels.label.tolist() == want
    assert any(want), 'nothing was reached'


# --- the table of groups ------------------------------------------------------


@pytest.mark.parametrize(
    'column, asked, stype',
    [
        ('city', ALL_CITIES, 'categorical'),
        ('cohort', [pd.Timestamp('2024-01-01')], 'timestamp'),
    ],
    ids=['city', 'cohort'],
)
def test_the_table_of_groups_holds_its_key_and_the_value_typed_as_its_column(
    column, asked, stype
):
    """The table of groups the model sees holds each value twice: as its
    key, and as `__kumo_group_<column>`, a feature of the column's type.
    No feature counts its members.

    Assumptions:
    - Every related table also carries `instance_id`, its instance.
    - A value is asked, so both parts hold the table.
    - `city` is text, read as a category; `cohort` holds dates, read as
      timestamps.
    """
    request, _ = materialize(
        f'{SUM_PER_CITY}customers.{column}',
        schema(customers=with_cohorts()),
        asked,
    )
    name, key = value_table(request)
    feature = f'__kumo_group_{column}'
    declared = request.payloads[0]['schema']['related_tables'][name]['columns']
    assert declared[feature]['stype'] == stype, declared
    assert declared[feature]['dtype'] == declared[key]['dtype'], declared
    for part in ('context', 'predict'):
        rows = related(request, part, name)
        assert len(rows), part
        assert rows.columns.tolist() == ['instance_id', key, feature], part
        assert rows[feature].tolist() == rows[key].tolist(), part


# --- nulls, empty strings and near matches ------------------------------------


def test_nulls_form_no_value_and_belong_to_no_city():
    request, caught = materialize(SUM_PER_CITY + CITY, schema(), ['Paris'])
    labels = labels_of(request)
    assert None not in set(labels.entity)
    assert '' in set(labels.entity), 'the empty string is a value'
    frame, rows = customers(), transactions()
    homeless = frame[frame.city.isna()].cid
    window = in_window(rows['at'], ANCHOR)
    assert rows[rows.cid.isin(homeless) & window].amount.sum() > 0, (
        'the fixture lost its homeless rows in the window'
    )
    owned = rows[~rows.cid.isin(homeless) & window].amount.sum()
    assert labels[labels.anchor == ANCHOR].label.sum() == owned
    # The warning counts the rows left out.
    assert mentioning(caught, CITY, 'null'), caught


def test_case_variants_stay_distinct_and_a_warning_names_them():
    request, caught = materialize(SUM_PER_CITY + CITY, schema(), ['Paris'])
    labels = labels_of(request)
    assert {'Paris', 'paris', 'Nice', 'Nice '} <= set(labels.entity)
    assert labels.label.tolist() == expected(labels)
    paris = labels[(labels.entity == 'Paris') & (labels.anchor == ANCHOR)]
    lower = labels[(labels.entity == 'paris') & (labels.anchor == ANCHOR)]
    assert paris.label.tolist() != lower.label.tolist()
    assert mentioning(caught, CITY, 'Paris', 'paris', 'Nice'), caught


def test_the_case_variants_are_named_in_one_order_whatever_the_rows_order():
    # The customers in reverse order: 'paris' is met before 'Paris'. The
    # warning names each group's values by their text's order, so a
    # source returning its rows in another order on another run, as a
    # database reading on several threads does, says the same.
    reversed_customers = customers().iloc[::-1].reset_index(drop=True)
    _, caught = materialize(
        SUM_PER_CITY + CITY, schema(customers=reversed_customers), ['Paris']
    )
    near = mentioning(caught, 'differ only by case')
    assert near, caught
    assert "'Nice', 'Nice ', 'Paris' and 'paris'" in near[0], near


# --- WHERE ------------------------------------------------------------------

AT_LEAST_ONE = 'COUNT(transactions.*, -INF, 0, days) > 0'
# The retail condition inside the sum: only retail customers' amounts count.
RETAIL_INSIDE = (
    'PREDICT SUM(transactions.amount WHERE customers.segment="retail", '
    f'0, 30, days) FOR EACH {CITY}'
)


def count_of(segment: str) -> str:
    """The count a refusal of `customers.segment="<segment>"` says to
    write: some customer of the city is in `segment` by the anchor."""
    return (
        f'COUNT(customers.* WHERE customers.segment = "{segment}", -INF, 0) > 0'
    )


@pytest.mark.parametrize(
    'condition, segment',
    [
        ('customers.segment="retail"', 'retail'),
        (f'customers.segment="corporate" OR {AT_LEAST_ONE}', 'corporate'),
    ],
    ids=['alone', 'beside-an-aggregate'],
)
def test_a_condition_on_another_customer_column_is_refused_with_its_count(
    condition, segment
):
    """A `WHERE` on another customer column, alone or beside an aggregate
    under OR, is refused. The refusal names the count to write instead.

    Assumptions:
    - Customers are dated by `joined`, so a count can be written.
    - Labels carry the reason; a materialized request's refusal does not.
    """
    query = f'{SUM_PER_CITY}{CITY} WHERE {condition}'
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(query, schema()).labels(10, anchor_time=ANCHOR)
    said = str(refused.value)
    reason = refused.value.details['reason']
    assert reason == 'PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER', said
    assert said.endswith(
        'To select entities that have matching events, '
        f"use '{count_of(segment)}'."
    ), said


def test_a_condition_inside_the_sum_counts_only_the_members_that_hold_it():
    """With the retail condition inside the sum, each city adds up only its
    retail customers' amounts. Every city is predicted; Lyon, which has no
    retail customer, gets 0.

    Assumptions:
    - Lyon's customers, 1 and 5, are corporate.
    - The labels are computed in pandas from the retail customers alone.
    """
    request, _ = materialize(RETAIL_INSIDE, schema(), ['Paris'])
    labels = labels_of(request)
    assert at_anchor(labels) == values_at(ANCHOR)
    lyon = labels[(labels.entity == 'Lyon') & (labels.anchor == ANCHOR)]
    assert lyon.label.tolist() == [0.0], 'Lyon has no retail customer'
    want = expected(labels, who=members('retail'))
    assert labels.label.tolist() == want
    assert want != expected(labels), 'the condition changes no label'


def test_the_count_a_refusal_names_keeps_the_cities_with_a_retail_customer():
    """The count the refusal of `customers.segment="retail"` names keeps a
    city with a retail customer by the anchor; Lyon, with none, is not
    predicted. Every customer of a kept city counts.

    Assumptions:
    - Customers are dated by `joined`, the time the count reads.
    - The labels are computed in pandas from every customer.
    """
    request, _ = materialize(
        f'{SUM_PER_CITY}{CITY} WHERE {count_of("retail")}',
        schema(),
        ['Paris'],
    )
    labels = labels_of(request)
    kept = values_at(ANCHOR, who=members('retail'))
    assert kept != values_at(ANCHOR), 'the count keeps every city'
    assert at_anchor(labels) == kept
    assert 'Lyon' not in set(labels.entity), 'Lyon has no retail customer'
    assert labels.label.tolist() == expected(labels)


def test_a_filter_on_the_value_filters_values():
    request, _ = materialize(
        f'{SUM_PER_CITY}{CITY} WHERE customers.city IN ("Paris", "Nice")',
        schema(),
        ['Paris'],
    )
    labels = labels_of(request)
    assert set(labels.entity) == {'Paris', 'Nice'}
    # Every member of each kept city still counts.
    assert labels.label.tolist() == expected(labels)


def with_a_transaction_by(anchor: pd.Timestamp) -> list[str]:
    """The values at `anchor` some customer of which has a transaction by
    it, whenever that customer joined."""
    frame, rows = customers(), transactions()
    active = rows[rows['at'] <= anchor].cid
    present = frame[frame.cid.isin(active) & frame.city.notna()]
    return sorted(set(present.city) & set(values_at(anchor)))


def test_a_filter_on_an_aggregate_filters_values():
    """`COUNT(transactions.*, -INF, 0) > 0` keeps a city with a transaction
    by the anchor, and every customer of a kept city counts.

    Assumptions:
    - A middle table's time plays no part: Lyon is kept by customer 5's
      transaction of February 10, though customer 5 joined on March 16,
      after the March 1 anchor.
    """
    request, _ = materialize(
        f'{SUM_PER_CITY}{CITY} WHERE {AT_LEAST_ONE}', schema(), ['Paris']
    )
    labels = labels_of(request)
    kept = with_a_transaction_by(ANCHOR)
    assert 'Lyon' in kept
    assert 0 < len(kept) < len(values_at(ANCHOR)), 'the filter keeps all'
    assert at_anchor(labels) == kept
    assert labels.label.tolist() == expected(labels)


def test_a_mixed_condition_written_with_its_count_keeps_what_some_member_holds():
    """`segment = "corporate" OR COUNT(...) > 0`, written with the count its
    refusal names, keeps a city when some customer of it is corporate by
    the anchor or it has a transaction. Every customer of a kept city
    counts.

    Assumptions:
    - Customers are dated by `joined`, the time the count reads.
    - The labels are computed in pandas from every customer.
    """
    request, _ = materialize(
        f'{SUM_PER_CITY}{CITY} WHERE {count_of("corporate")} OR {AT_LEAST_ONE}',
        schema(),
        ['Paris'],
    )
    labels = labels_of(request)
    frame = customers()
    corporate = frame[(frame.segment == 'corporate') & (frame.joined <= ANCHOR)]
    kept = sorted(
        set(with_a_transaction_by(ANCHOR)) | set(corporate.city.dropna())
    )
    assert kept != with_a_transaction_by(ANCHOR), 'the fixture cannot tell'
    assert at_anchor(labels) == kept
    assert labels.label.tolist() == expected(labels)


# --- columns of other types ------------------------------------------------


def normal(column: str, value: Any) -> Any:
    if column == 'born':
        stamp = pd.Timestamp(value)
        return stamp.tz_localize(None) if stamp.tzinfo else stamp
    if column == 'vip':
        return bool(value)
    return float(value)


def assert_no_groups(
    query: str, described: Schema, column: str, stype: str
) -> None:
    """`query`, for each value of `column`, is refused: the refusal names
    `column` and its semantic type `stype`, and says to declare its
    semantic type. Labels carry the code; a materialized request's refusal
    does not."""
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(query, described).labels(10, anchor_time=ANCHOR)
    said = str(refused.value)
    reason = refused.value.details['reason']
    assert reason == 'PQL_SCHEMA_GROUP_COLUMN_TYPE', said
    assert f'but {column} is {stype}.' in said, said
    assert (
        'Declare its semantic type as one of these where its values name '
        'groups.'
    ) in said, said


def test_a_column_of_numbers_is_refused_until_declared_to_name_groups():
    """`FOR EACH customers.score` is refused while the score is read as
    numerical, saying to declare its semantic type.

    Assumptions:
    - `score` holds floats, inferred numerical.
    """
    assert_no_groups(
        f'{SUM_PER_CITY}customers.score',
        schema(),
        'customers.score',
        'numerical',
    )


@pytest.mark.parametrize(
    'column, declared',
    [('score', 'categorical'), ('born', None), ('vip', None)],
    ids=['score', 'born', 'vip'],
)
def test_a_float_timestamp_or_boolean_column_is_a_value_entity(
    column, declared
):
    """Each value of a float, a timestamp or a boolean column is an entity,
    and adds up its members' amounts.

    Assumptions:
    - The float `score` is declared categorical: it is otherwise read as
      numerical, which `FOR EACH` refuses.
    - The timestamp and the boolean keep their inferred types.
    """
    described = schema()
    if declared is not None:
        described['customers'][column].stype = declared
    request, _ = materialize(
        f'{SUM_PER_CITY}customers.{column}',
        described,
        customers()[column].tolist()[:1],
    )
    labels = labels_of(request)
    labels['entity'] = [normal(column, v) for v in labels.entity]
    assert at_anchor(labels) == values_at(ANCHOR, column)
    want = expected(labels, column)
    assert labels.label.tolist() == want
    assert any(want), 'nothing was reached'


def test_minus_zero_and_zero_are_one_value():
    """-0.0 and 0.0 of `score` are one value, written 0.0.

    Assumptions:
    - `score` is declared categorical, so its values name groups.
    """
    described = schema()
    described['customers']['score'].stype = 'categorical'
    request, _ = materialize(f'{SUM_PER_CITY}customers.score', described, [0.0])
    labels = labels_of(request)
    zeros = labels[(labels.anchor == ANCHOR) & (labels.entity == 0.0)]
    assert len(zeros) == 1, labels
    assert str(zeros.entity.iloc[0]) == '0.0'
    assert at_anchor(labels) == [0.0, 1.5, 2.5]


# --- a column whose value changes over time -----------------------------------


def test_a_column_that_can_change_is_read_as_it_is_now_and_warns():
    """A value column is read as it is now, and the run says so; it advises
    a column of another table only where the query counts that table.

    Assumptions:
    - The status count counts transactions alone; the city sum counts
      transactions.
    """
    request, caught = materialize(
        'PREDICT COUNT(transactions.*, 0, 30, days) '
        'FOR EACH transactions.status',
        schema(),
        ['paid'],
    )
    labels = labels_of(request)
    rows = transactions()
    # A status is an entity from its first transaction on, as a city is
    # from its first customer's joining.
    assert at_anchor(labels) == sorted(set(rows[rows['at'] <= ANCHOR].status))
    want = [
        float((in_window(rows['at'], anchor) & (rows.status == value)).sum())
        for value, anchor in zip(labels.entity, labels.anchor, strict=True)
    ]
    assert labels.label.tolist() == want
    assert any(want)
    assert mentioning(caught, 'transactions.status', 'is read as it is now'), (
        caught
    )
    # The query counts only the table holding the status, so no other
    # table's column is advised.
    assert not mentioning(caught, 'transactions.status', 'use a column of'), (
        caught
    )
    _, said = materialize(SUM_PER_CITY + CITY, schema(), ['Paris'])
    assert mentioning(said, CITY, 'is read as it is now'), said
    # It counts transactions, whose own column keeps each row's value.
    assert mentioning(said, CITY, "use a column of 'transactions'"), said


# --- explicit indices that name no value ------------------------------------


def test_indices_naming_absent_values_are_refused_with_the_near_match():
    with pytest.raises(StructuredDataError) as raised:
        materialize(SUM_PER_CITY + CITY, schema(), ['PARIS', 'Atlantis'])
    message = str(raised.value)
    assert raised.value.code == 'INVALID_REQUEST', message
    for word in ('PARIS', 'Atlantis', "'Paris'", "'paris'"):
        assert word in message, message


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('field', ['indices', 'context_indices'])
def test_missing_city_ids_report_original_column_and_values(
    source, field, tmp_path
):
    from test_linked_dates import described as describe_tables

    data = {'customers': customers(), 'transactions': transactions()}
    data['customers'].loc[0, 'city'] = ' 99 '
    options = dict(relationships=[LINK], primary_keys=KEYS, time_columns=TIMES)
    with describe_tables(source, data, options, tmp_path) as held:
        missing = [99] if field == 'indices' else [None, None]
        with pytest.raises(StructuredDataError) as raised:
            materialize(
                SUM_PER_CITY + CITY,
                held,
                **{'indices': ['Paris'], field: missing},
            )
        assert raised.value.code == 'INVALID_REQUEST'
        details = raised.value.details
        assert details['field'] == field and details['keys'] == missing
        assert (details['table'], details['column']) == ('customers', CITY)
        assert 'remove' in str(raised.value).lower()
        if field == 'indices':
            assert details['near'] == ["' 99 '"]


# --- a link to a column that is not unique (issue 5) ---------------------------


def stores() -> pd.DataFrame:
    """Stores 0 and 2 share a region; 3's region has no targets; 4 has
    none."""
    return pd.DataFrame(
        {
            'sid': range(5),
            'region': pd.array(
                ['north', 'south', 'north', 'east', None], dtype='string'
            ),
        }
    )


def targets() -> pd.DataFrame:
    """Many rows per region; 'west' belongs to no store."""
    regions = ['north', 'south', 'west']
    return pd.DataFrame(
        {
            'gid': range(20),
            'region': [regions[i % 3] for i in range(20)],
            'amount': [i + 1.0 for i in range(20)],
            'at': [_days(OFFSETS[i % len(OFFSETS)]) for i in range(20)],
        }
    )


TO_REGION = Relationship('stores', 'region', 'targets', 'region')


def region_schema() -> Schema:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            {'stores': stores(), 'targets': targets()},
            relationships=[TO_REGION],
            primary_keys={'stores': 'sid', 'targets': 'gid'},
            time_columns={'targets': 'at'},
        )


def test_a_link_to_a_repeated_column_is_refused():
    """`stores.region -> targets.region` points at a column that is neither
    the key of `targets` nor declared unique: the schema is refused when it
    is built.

    Assumptions:
    - `targets.region` repeats.
    """
    with pytest.raises(StructuredDataError) as refused:
        region_schema()
    assert refused.value.details['reason'] == 'not_the_key'


def test_the_refusal_names_the_link_the_key_and_the_remedy():
    """The refusal names the link, the key of `targets`, and declaring the
    column unique.

    Assumptions:
    - `targets` is keyed by `gid`.
    """
    with pytest.raises(StructuredDataError) as refused:
        region_schema()
    said = str(refused.value)
    assert 'stores.region -> targets.region' in said, said
    assert "'gid'" in said and "Declare 'region' unique" in said, said


# --- the same values read from a database -------------------------------------


def _arrow(frame: pd.DataFrame) -> pa.Table:
    return pa.Table.from_pandas(frame, preserve_index=False)


def duckdb_schema(
    with_tags: bool = False, frame: pd.DataFrame | None = None
) -> Schema:
    """The customers, `frame` if given, and their transactions in DuckDB."""
    import duckdb

    from sdm_client import DuckDBSource

    connection = duckdb.connect()
    frame = customers() if frame is None else frame
    if with_tags:
        frame['tags'] = pd.Series(TAGS, dtype=object)
    for name, table in (('customers', frame), ('transactions', transactions())):
        # Registered as Arrow: DuckDB cannot read pandas 3's strings in place.
        connection.register('frame', _arrow(table))
        connection.execute(f'CREATE TABLE {name} AS SELECT * FROM frame')
        connection.unregister('frame')
    # Keep grouped-pushdown coverage on an explicitly wall-time column,
    # independent of pandas' default timestamp precision.
    connection.execute(
        'ALTER TABLE customers ALTER COLUMN joined TYPE TIMESTAMP_NS'
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(
            DuckDBSource(connection),
            primary_keys=KEYS,
            time_columns=TIMES,
            relationships=[LINK],
            check_keys=False,
        )


def sqlite_schema(path: Path) -> Schema:
    dbapi = pytest.importorskip('adbc_driver_sqlite.dbapi')
    from sdm_client import SQLiteSource

    connection = dbapi.connect(str(path))
    with connection.cursor() as cursor:
        cursor.adbc_ingest('customers', _arrow(customers()), mode='create')
        cursor.adbc_ingest(
            'transactions', _arrow(transactions()), mode='create'
        )
    connection.commit()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(
            SQLiteSource(connection),
            primary_keys=KEYS,
            time_columns=TIMES,
            relationships=[LINK],
            check_keys=False,
        )


def sorted_rows(labels: pd.DataFrame) -> list[tuple[Any, pd.Timestamp, float]]:
    return sorted(labels.itertuples(index=False, name=None))


@pytest.mark.parametrize('query', [SUM_PER_CITY + CITY, RETAIL_INSIDE])
def test_a_database_source_gives_the_labels_frames_give(query):
    """DuckDB gives the labels frames give, each as computed in pandas.

    Assumptions:
    - The query with a `WHERE` in its sum counts only retail customers.
    """
    pytest.importorskip('duckdb')
    request, _ = materialize(query, duckdb_schema(), ['Paris'])
    labels = labels_of(request)
    who = members('retail') if 'WHERE' in query else None
    assert labels.label.tolist() == expected(labels, who=who)
    frames, _ = materialize(query, schema(), ['Paris'])
    assert sorted_rows(labels) == sorted_rows(labels_of(frames))


# Each cohort's label at ANCHOR, counted by hand. Transactions 1-3, 7-9,
# 13-15, 19-21, 25-27, 31-33 and 37-39 fall in the window (days 5, 15 and
# 25); each amounts to its number plus one, for customer number % 13.
# By customer: 0: 14 + 27 + 40; 1: 2 + 15 + 28; 2: 3 + 16; 4: none;
# 6: 20 + 33; 7: 8 + 21 + 34; 9: 10; 11: 38; 12: 26 + 39.
COHORT_LABELS = [
    (pd.Timestamp('2023-11-01'), 81.0),  # customer 0
    (pd.Timestamp('2023-12-01'), 64.0),  # customers 1, 2, 4: 45 + 19 + 0
    (pd.Timestamp('2024-01-01'), 126.0),  # customers 6, 7, 9: 53 + 63 + 10
    (pd.Timestamp('2024-02-01'), 103.0),  # customers 11, 12: 38 + 65
]


def test_a_date_column_gives_the_same_groups_and_labels_on_duckdb_as_on_frames():
    """Each date of a DATE column is one group, its ID the date's midnight.
    DuckDB gives the groups and labels frames give.

    Assumptions:
    - DuckDB holds `cohort` as DATE; frames hold it as Python dates.
    - The 2024-03-01 cohort's customers all join after the anchor, so it
      is no example at it.
    - The labels are counted by hand (`COHORT_LABELS`).
    """
    query = f'{SUM_PER_CITY}customers.cohort'
    asked = [pd.Timestamp('2024-01-01')]
    found = []
    for held in (
        schema(customers=with_cohorts()),
        duckdb_schema(frame=with_cohorts()),
    ):
        labels = labels_of(materialize(query, held, asked)[0])
        groups = pd.to_datetime(labels.entity, utc=True).dt.tz_localize(None)
        rows = zip(groups, labels.anchor, labels.label, strict=True)
        assert sorted(rows) == [
            (day, ANCHOR, label) for day, label in COHORT_LABELS
        ]
        found.append(sorted_rows(labels))
    assert found[0] == found[1]


def test_grouped_timestamps_keep_their_utc_instant_on_pushdown():
    # The two local 1:30 times during the daylight saving transition.
    data = customers()
    times = pd.date_range(
        '2023-11-05 08:30:00.123456', periods=2, freq='h', tz='UTC'
    )
    data['cohort'] = times.tz_convert('America/Los_Angeles').take(
        data.index % 2
    )
    ids = list(times.tz_localize(None))
    for graph in (schema(customers=data), duckdb_schema(frame=data)):
        request, _ = materialize(
            f'{SUM_PER_CITY}customers.cohort WHERE customers.cohort > 2023-11-05',
            graph,
            ids[::-1],
            context_indices=ids,
        )
        assert sorted_rows(labels_of(request)) == [
            ('2023-11-05T08:30:00.123456Z', ANCHOR, 249.0),
            ('2023-11-05T09:30:00.123456Z', ANCHOR, 192.0),
        ]


def test_group_ids_finer_than_microseconds_stay_distinct():
    data = customers()
    times = pd.to_datetime([-2, -1, 0], unit='ns')
    data['cohort'] = times.take(data.index % len(times))
    graph = schema(customers=data)

    def batch(ids):
        return materialize(
            f'{SUM_PER_CITY}customers.cohort',
            graph,
            ids,
            context_indices=[times[2]],
        )[0]

    # Fitting with an aligned ID must give the same schema as scoring finer IDs.
    aligned = batch([times[2]])
    request = batch([times[1], times[0]])
    assert aligned.payloads[0]['schema'] == request.payloads[0]['schema']
    expected_ids = [
        '1969-12-31T23:59:59.999999999Z',
        '1969-12-31T23:59:59.999999998Z',
    ]
    assert (
        instances(request, 'predict')['__kumo_entity_ref_0'].tolist()
        == expected_ids
    )
    name, key = value_table(request)
    groups = related(request, 'predict', name)
    assert groups[key].tolist() == expected_ids
    # Only the identifier needs the extra precision. The feature stays a timestamp.
    assert (
        groups['__kumo_group_cohort'].tolist()
        == ['1969-12-31T23:59:59.999999Z'] * 2
    )


#: Sources the core reads by its in-memory fallback.
FALLBACK_SOURCES = ['custom', 'partner', 'partial']


@pytest.mark.parametrize(
    'source', ['frames', 'duckdb', 'sqlite', *FALLBACK_SOURCES]
)
def test_a_date_group_s_labels_name_each_date_by_its_midnight(source, tmp_path):
    """`labels` names each group of a DATE column by the timestamp of its
    midnight, on DuckDB, SQLite and the sources read by the in-memory
    fallback as on frames, each with the hand count.

    Assumptions:
    - DuckDB holds `cohort` as DATE, SQLite as text, frames as dates, and
      the custom, partner and partial sources as Arrow dates.
    - The labels are counted by hand (`COHORT_LABELS`).
    """
    from test_linked_dates import described

    data = {'customers': with_cohorts(), 'transactions': transactions()}
    options = {
        'relationships': [LINK],
        'primary_keys': KEYS,
        'time_columns': TIMES,
    }
    with described(source, data, options, tmp_path) as held:
        labels = PredictiveQuery(
            f'{SUM_PER_CITY}customers.cohort', held
        ).labels(30, anchor_time=ANCHOR)
    assert all(type(day) is pd.Timestamp for day in labels.ENTITY), labels
    assert sorted(zip(labels.ENTITY, labels.TARGET, strict=True)) == (
        COHORT_LABELS
    )


@pytest.mark.parametrize('source', FALLBACK_SOURCES)
def test_a_date_group_is_materialized_on_a_fallback_source_as_on_frames(
    source, tmp_path
):
    """A materialized request names each group of a DATE column by its
    midnight on a source read by the in-memory fallback: its context holds
    the groups and labels frames give, each with the hand count.

    Assumptions:
    - The custom, partner and partial sources hold `cohort` as Arrow dates.
    - The 2024-03-01 cohort's customers all join after the anchor, so it
      is no example at it.
    - The labels are counted by hand (`COHORT_LABELS`).
    """
    from test_linked_dates import described

    data = {'customers': with_cohorts(), 'transactions': transactions()}
    options = {
        'relationships': [LINK],
        'primary_keys': KEYS,
        'time_columns': TIMES,
    }
    query = f'{SUM_PER_CITY}customers.cohort'
    asked = [pd.Timestamp('2024-01-01')]
    with described(source, data, options, tmp_path) as held:
        labels = labels_of(materialize(query, held, asked)[0])
        selected, _ = materialize(query, held, asked, context_indices=asked)
    assert labels_of(selected).label.tolist() == [126.0]
    groups = pd.to_datetime(labels.entity, utc=True).dt.tz_localize(None)

    assert sorted(zip(groups, labels.anchor, labels.label, strict=True)) == [
        (day, ANCHOR, label) for day, label in COHORT_LABELS
    ]
    on_frames, _ = materialize(query, schema(customers=with_cohorts()), asked)
    assert sorted_rows(labels) == sorted_rows(labels_of(on_frames))


def test_a_list_column_is_refused_saying_why_and_what_to_do():
    """A column holding a list is left out of the schema (owner, 1 Dec), so
    `FOR EACH` on it is refused. The refusal says why it is absent and how
    to use its elements, not that the column does not exist."""
    pytest.importorskip('duckdb')
    with pytest.raises(StructuredDataError) as raised:
        materialize(
            f'{SUM_PER_CITY}customers.tags',
            duckdb_schema(with_tags=True),
            ['vip'],
        )
    message = str(raised.value)
    assert raised.value.code == 'INVALID_REQUEST', message
    assert 'holds a list' in message, message
    assert 'one row per element' in message, message
    assert 'does not exist' not in message, message


def test_tables_left_out_are_told_apart_as_the_schema_links_them():
    """The notice of the tables a request leaves out walks the graph the
    request is built over, where the table of values is linked to its
    members. Stores and regions, linked through transactions, are said to
    be reached by no row, never to be unlinked; only notes, which nothing
    links, is unlinked. No notice names the table of values internally."""
    stores = pd.DataFrame({'sid': range(4), 'rid': [0, 1, 0, 1]})
    regions = pd.DataFrame({'rid': range(2), 'name': ['north', 'south']})
    notes = pd.DataFrame({'nid': range(3), 'text': ['a', 'b', 'c']})
    rows = transactions().assign(sid=[i % 4 for i in range(TRANSACTIONS)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        described = Schema.from_data(
            {
                'customers': customers(),
                'transactions': rows,
                'stores': stores,
                'regions': regions,
                'notes': notes,
            },
            relationships=[
                LINK,
                Relationship('transactions', 'sid', 'stores', 'sid'),
                Relationship('stores', 'rid', 'regions', 'rid'),
            ],
            primary_keys={
                **KEYS,
                'stores': 'sid',
                'regions': 'rid',
                'notes': 'nid',
            },
            time_columns=TIMES,
        )
    _, caught = materialize(
        SUM_PER_CITY + CITY, described, ['Paris'], num_hops=1
    )
    assert not mentioning(caught, '__kumo_'), caught
    unlinked = mentioning(caught, 'no relationship connects')
    assert len(unlinked) == 1, caught
    assert 'notes' in unlinked[0], unlinked
    assert 'values of customers.city' in unlinked[0], unlinked
    assert 'stores' not in unlinked[0] and 'regions' not in unlinked[0], (
        unlinked
    )


def test_selected_groups_are_sampled_in_the_same_order_on_sources(tmp_path):
    from test_linked_dates import described

    data = {'customers': customers(), 'transactions': transactions()}
    graph = dict(relationships=[LINK], primary_keys=KEYS, time_columns=TIMES)
    ids = ['Rome', 'Paris', 'paris', 'Rome', 'Lyon', 'Nice', 'Nice ']
    with described('partial', data, graph, tmp_path) as source:
        for clause in (
            '',
            " WHERE customers.city IN ('Rome', 'Paris', 'paris', 'Lyon')",
        ):
            actual = context_draw(source, 4, ids, clause)
            assert actual == context_draw(schema(), 4, ids, clause)
            assert len({key for key, _ in actual}) == 4
            if clause:
                assert {key for key, _ in actual} == {
                    'Rome',
                    'Paris',
                    'paris',
                    'Lyon',
                }


def context_draw(
    described: Schema, seed: int, ids: list[str] | None = None, clause: str = ''
) -> list[tuple[Any, Any]]:
    request, _ = materialize(
        SUM_PER_CITY + CITY + clause,
        described,
        ['Paris'],
        context_indices=ids,
        num_context_samples=4,
        random_seed=seed,
    )
    frame = instances(request)
    return list(
        zip(
            frame['__kumo_entity_ref_0'],
            frame['__kumo_anchor_time'],
            strict=True,
        )
    )


@pytest.mark.parametrize('database', ['duckdb', 'sqlite'])
def test_the_same_seed_draws_the_same_values(database, tmp_path):
    def build(n: int) -> Schema:
        if database == 'duckdb':
            pytest.importorskip('duckdb')
            return duckdb_schema()
        return sqlite_schema(tmp_path / f'shop-{n}.sqlite')

    first = context_draw(build(0), 11)
    assert 0 < len(first) <= 4, first
    assert context_draw(build(1), 11) == first


@pytest.mark.parametrize('query', [SUM_PER_CITY + CITY, RETAIL_INSIDE])
def test_a_database_builds_the_values_itself_as_frames_do(query, monkeypatch):
    """DuckDB builds the table of values in SQL, which the engine reads and
    draws from itself, and gives the labels, the values of that table and
    the draw of values the frames give.

    Assumptions:
    - DuckDB's reads are recorded where the SQL kit answers them.
    - Only the key of the table of values is compared, not its typed copy.
    """
    pytest.importorskip('duckdb')
    from sdm_client._rust import sql_kit

    asked: list[str] = []
    answer = sql_kit.KitRun._answer_wire

    def counted(self, wire, keys):
        asked.append(wire['request'])
        return answer(self, wire, keys)

    monkeypatch.setattr(sql_kit.KitRun, '_answer_wire', counted)
    request, _ = materialize(query, duckdb_schema(), ['Paris', 'Nice'])
    frames, _ = materialize(query, schema(), ['Paris', 'Nice'])
    assert {'scan', 'lookup'} <= set(asked), asked
    assert sorted_rows(labels_of(request)) == sorted_rows(labels_of(frames))
    name, key = value_table(request)
    for part in ('context', 'predict'):
        values = [
            related(each, part, name)[[key]].values.tolist()
            for each in (request, frames)
        ]
        assert values[0] == values[1], part
    assert context_draw(duckdb_schema(), 11) == context_draw(schema(), 11)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('field', ['indices', 'context_indices'])
def test_missing_values_name_original_numeric_strings_and_bound_the_message(
    source,
    field,
    tmp_path,
):
    """Values asked for that no row holds are refused by their text as
    given, the first five named and the rest counted.

    Assumptions:
    - `score` is declared categorical, so its values name groups.
    """
    ids = ['0099.0', '0078.00', '064.0', '0123', '0909.0', '0811.0', '0701.00']
    options = {'context_indices': ids} if field == 'context_indices' else {}
    from test_linked_dates import described as describe_tables

    data = {'customers': customers(), 'transactions': transactions()}
    options_schema = dict(
        relationships=[LINK], primary_keys=KEYS, time_columns=TIMES
    )
    with describe_tables(source, data, options_schema, tmp_path) as held:
        held['customers']['score'].stype = 'categorical'
        with pytest.raises(StructuredDataError) as raised:
            materialize(
                SUM_PER_CITY + 'customers.score',
                held,
                ids if field == 'indices' else ['1.5'],
                rows_per_call=1,
                **options,
            )
    assert raised.value.code == 'INVALID_REQUEST'
    assert raised.value.details['keys'] == ids
    assert raised.value.details['field'] == field
    assert raised.value.details['table'] == 'customers'
    message = str(raised.value)
    assert all(key in message for key in ids[:5])
    assert all(key not in message for key in ids[5:])
    assert 'and 2 more' in message


def test_lag_lookup_preserves_original_missing_ids():
    with pytest.raises(StructuredDataError) as raised:
        materialize(
            SUM_PER_CITY + 'customers.cid',
            schema(),
            ['0099', '0001', '0078'],
            rows_per_call=1,
            lag_timesteps=1,
        )
    assert raised.value.code == 'INVALID_REQUEST'
    assert raised.value.details['keys'] == ['0099', '0078']
    assert raised.value.details['table'] == 'customers'
