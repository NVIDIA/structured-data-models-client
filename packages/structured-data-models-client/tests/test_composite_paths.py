# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paths over a link of several columns, its ends written `T.(a, b)`.

`Sales.(StoreKey, Month) -> Budget.(StoreKey, Month)` is one hop over the
link pairing both columns. It is written beside the entity, in the middle
of a route, in `ON`, in a filter and in a group's path, its columns in any
order. Every label is checked against plain pandas or counted by hand, on
frames and on DuckDB.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from generated_sources import opened

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

SOURCES = ['frames', 'duckdb']
ANCHOR = pd.Timestamp('2024-03-01')
DAY = pd.Timedelta(days=1)

KEYS = {
    'Stores': 'StoreKey',
    'Budget': ('StoreKey', 'Month'),
    'Customers': 'CustomerKey',
    'Sales': 'SaleKey',
}
LINKS = [
    Relationship('Budget', 'StoreKey', 'Stores', 'StoreKey'),
    Relationship('Sales', {'StoreKey': 'StoreKey', 'Month': 'Month'}, 'Budget'),
    Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey'),
]
#: Sales timed by their own day; `Opened` is a plain column.
SALES_DATED = {'Sales': 'At', 'Budget': None}
#: Budgets timed by their opening; sales untimed.
BUDGETS_DATED = {'Sales': None, 'Budget': 'Opened'}

# Days count from the anchor; a window is the 30 days after it.
#: Budgets: store, month, kind, day opened. Both stores hold months 1, 2.
BUDGETS = [
    ('S1', 1, 'promo', 5),
    ('S1', 2, 'plain', 40),
    ('S2', 1, 'plain', 10),
    ('S2', 2, 'promo', -30),
]
#: Sales: key, store, month, customer, amount, day.
SALES = [
    (1, 'S1', 1, 1, 5.0, 2),
    (2, 'S1', 2, 1, 7.0, 10),
    (3, 'S2', 1, 2, 3.0, 5),
    (4, 'S2', 2, 2, 4.0, 40),
    (5, 'S1', 2, 3, 1.0, -5),
    (6, 'S2', 1, 3, 2.0, 20),
    (7, 'S1', None, 1, 9.0, 3),  # names no month
    (8, 'S2', 9, 2, 6.0, 4),  # names a month no budget holds
    (9, 'S1', 1, 2, 11.0, 25),
    (10, 'S2', 2, 1, 13.0, 15),
    (11, 'S1', 1, 3, 17.0, -100),
    (12, 'S2', 2, 3, 19.0, -60),
    (13, 'S2', 2, 1, 8.0, 28),
]
#: The route from a store to its sales, through its budgets.
THROUGH_BUDGETS = (
    'Budget.StoreKey -> Budget.(StoreKey, Month) -> Sales.(StoreKey, Month)'
)
#: Sales summed for each store, no path written.
PER_STORE = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Stores.StoreKey'


class Shop:
    """Stores, their budgets keyed by store and month, customers and
    sales, timed as `times` says: the client's labels over them, and the
    labels plain pandas counts."""

    def __init__(self, times: dict[str, str | None]) -> None:
        self.times = times
        self.keys: dict[str, Any] = dict(KEYS)
        self.links = list(LINKS)
        budget = pd.DataFrame(
            BUDGETS, columns=['StoreKey', 'Month', 'Kind', 'Opened']
        )
        sales = pd.DataFrame(
            SALES,
            columns=[
                'SaleKey',
                'StoreKey',
                'Month',
                'CustomerKey',
                'Amount',
                'At',
            ],
        )
        self.tables = {
            'Stores': pd.DataFrame({'StoreKey': ['S1', 'S2', 'S3']}),
            'Budget': budget.assign(Opened=ANCHOR + budget['Opened'] * DAY),
            'Customers': pd.DataFrame({'CustomerKey': [1, 2, 3]}),
            'Sales': sales.assign(
                Month=sales['Month'].astype('Int64'),
                At=ANCHOR + sales['At'] * DAY,
            ),
        }

    def labels(self, query: str, source: str, scratch: Path) -> dict[Any, Any]:
        """`query`'s label of each entity at the anchor, on `source`."""
        with (
            opened(source, self.tables, scratch) as db,
            warnings.catch_warnings(),
        ):
            # Sales 7 and 8 name no budget and are warned of; no warning
            # is under test.
            warnings.simplefilter('ignore')
            options: dict[str, Any] = dict(
                primary_keys=self.keys,
                time_columns=self.times,
                relationships=self.links,
            )
            schema = (
                Schema.from_data(self.tables, **options)
                if db is None
                else Schema.from_source(db, **options)
            )
            got = PredictiveQuery(query, schema).labels(100, anchor_time=ANCHOR)
        return dict(zip(got['ENTITY'], got['TARGET'], strict=True))

    def refusal(
        self, query: str, source: str, scratch: Path
    ) -> StructuredDataError:
        """What `query`'s labels are refused with on `source`."""
        with pytest.raises(StructuredDataError) as refused:
            self.labels(query, source, scratch)
        return refused.value

    def linked_sales(self, dated: str) -> pd.DataFrame:
        """The sales whose `dated` falls in the window, each beside the one
        budget its store and month name; a sale naming none is left out."""
        rows = self.tables['Sales'].merge(
            self.tables['Budget'], on=['StoreKey', 'Month']
        )
        return rows[(rows[dated] > ANCHOR) & (rows[dated] <= ANCHOR + 30 * DAY)]

    def by_budget(self) -> dict[tuple[str, int], float]:
        """Each budget's sales, summed."""
        sold = self.linked_sales('At').groupby(['StoreKey', 'Month'])
        sums = sold['Amount'].sum()
        return {(s, m): float(sums.get((s, m), 0.0)) for s, m, *_ in BUDGETS}

    def by_store(self, aggregation: str, dated: str = 'At') -> dict[str, float]:
        """Each store's sales through its budgets, summed or counted."""
        sold = self.linked_sales(dated).groupby('StoreKey')['Amount']
        values = sold.sum() if aggregation == 'SUM' else sold.size()
        return {
            store: float(values.get(store, 0.0))
            for store in self.tables['Stores']['StoreKey']
        }

    def promo_by_customer(self) -> dict[int, float]:
        """Each customer's sales of a promo budget, summed."""
        sold = self.linked_sales('At')
        promo = sold[sold['Kind'] == 'promo']
        sums = promo.groupby('CustomerKey')['Amount'].sum()
        return {
            customer: float(sums.get(customer, 0.0))
            for customer in self.tables['Customers']['CustomerKey']
        }


class StaffedShop(Shop):
    """The shop with staff, each working at one store and making every
    other sale: a second route from a store to its sales, beside the one
    through its budgets."""

    def __init__(self, times: dict[str, str | None]) -> None:
        super().__init__(times)
        sales = self.tables['Sales']
        self.tables['Staff'] = pd.DataFrame(
            {'StaffKey': [1, 2], 'StoreKey': ['S2', 'S3']}
        )
        self.tables['Sales'] = sales.assign(
            StaffKey=[1 + i % 2 for i in range(len(sales))]
        )
        self.keys['Staff'] = 'StaffKey'
        self.links += [
            Relationship('Staff', 'StoreKey', 'Stores', 'StoreKey'),
            Relationship('Sales', 'StaffKey', 'Staff', 'StaffKey'),
        ]


def listed(refusal: StructuredDataError, item: str) -> list[str]:
    """The paths `refusal` says to write in place of `item`."""
    text = str(refusal)
    said = f"Write one of these in place of '{item}': "
    assert said in text, text
    return re.findall(r"'([^']+)'", text.split(said, 1)[1])


@pytest.mark.parametrize('source', SOURCES)
def test_a_hop_of_several_columns_labels_alike_written_or_not(
    source: str, tmp_path: Path
) -> None:
    """Each budget's sales in the window, summed, are its label with the
    hop `Sales.(StoreKey, Month)` written or left out.

    Assumptions:
    - Both stores hold months 1 and 2, so a hop over one column would
      give a budget another's sales.
    - Sales 7 and 8 name no budget.
    """
    shop = Shop(SALES_DATED)
    written = shop.labels(
        'PREDICT SUM(Sales.(StoreKey, Month) -> Sales.Amount, 0, 30, days) '
        'FOR EACH Budget.(StoreKey, Month)',
        source,
        tmp_path,
    )
    unwritten = shop.labels(
        'PREDICT SUM(Sales.Amount, 0, 30, days) '
        'FOR EACH Budget.(StoreKey, Month)',
        source,
        tmp_path,
    )
    assert written == unwritten
    assert written == shop.by_budget()


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'query',
    [
        'PREDICT SUM(Sales.(Month, StoreKey) -> Sales.Amount, 0, 30, days) '
        'FOR EACH Budget.(Month, StoreKey)',
        'PREDICT SUM(Budget.(Month, StoreKey) -> Sales.(Month, StoreKey) -> '
        'Sales.Amount, 0, 30, days) FOR EACH Budget.(StoreKey, Month)',
    ],
    ids=['entity-and-path', 'path-from-the-entity'],
)
def test_a_key_in_any_order_labels_in_its_declared_order(
    query: str, source: str, tmp_path: Path
) -> None:
    """A key written month first, in the entity or in a path item, labels
    each budget by its sales, summed, and its ID is (store, month), the
    key's declared order.

    Assumptions:
    - The key is declared `('StoreKey', 'Month')`; a store is text and a
      month a number, so an ID in the other order is another tuple.
    """
    shop = Shop(SALES_DATED)
    assert shop.labels(query, source, tmp_path) == shop.by_budget()


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'aggregation,counted', [('SUM', 'Sales.Amount'), ('COUNT', 'Sales.*')]
)
def test_a_hop_of_several_columns_in_the_middle_of_a_route(
    aggregation: str, counted: str, source: str, tmp_path: Path
) -> None:
    """A route from a store through its budgets, its second hop over both
    columns, labels each store by its budgets' sales, summed or counted.

    Assumptions:
    - No link joins sales and stores.
    - Sales 7 and 8 fall in the window, name a store and no budget: they
      count for no store.
    - Store S3 has no budget.
    """
    shop = Shop(SALES_DATED)
    got = shop.labels(
        f'PREDICT {aggregation}({THROUGH_BUDGETS} -> {counted}, 0, 30, days) '
        'FOR EACH Stores.StoreKey',
        source,
        tmp_path,
    )
    assert got == shop.by_store(aggregation)


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'on',
    [
        'Sales.(StoreKey, Month) -> Budget.(StoreKey, Month) -> Budget.Opened',
        'Budget.Opened',
    ],
    ids=['path-written', 'date-named'],
)
def test_on_dates_each_sale_through_a_link_of_several_columns(
    on: str, source: str, tmp_path: Path
) -> None:
    """A window over untimed sales, `ON` their budget's opening, counts
    each sale by the opening of the one budget its store and month name.

    Assumptions:
    - Budgets (S1, 1) and (S2, 1) open in the window, (S1, 2) after it
      and (S2, 2) before the anchor.
    - Sales 7 and 8 name no budget, so no date: they count for no store.
    """
    shop = Shop(BUDGETS_DATED)
    got = shop.labels(
        f'PREDICT COUNT({THROUGH_BUDGETS} -> Sales.*, 0, 30, days ON {on}) '
        'FOR EACH Stores.StoreKey',
        source,
        tmp_path,
    )
    assert got == shop.by_store('COUNT', dated='Opened')


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'kind',
    [
        'Sales.(StoreKey, Month) -> Budget.(StoreKey, Month) -> Budget.Kind',
        'Budget.Kind',
    ],
    ids=['path-written', 'column-named'],
)
def test_a_filter_reads_a_column_across_a_link_of_several_columns(
    kind: str, source: str, tmp_path: Path
) -> None:
    """A filter on the kind of a sale's budget, read on the one budget its
    store and month name, keeps each customer's promo sales.

    Assumptions:
    - Customers reach sales by a link of their own; only the filter reads
      budgets.
    - Sales 7 and 8 name no budget, so no kind: they are not kept.
    """
    shop = Shop(SALES_DATED)
    got = shop.labels(
        f"PREDICT SUM(Sales.Amount WHERE {kind} = 'promo', 0, 30, days) "
        'FOR EACH Customers.CustomerKey',
        source,
        tmp_path,
    )
    assert got == shop.promo_by_customer()


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'query,expected',
    [
        (
            'PREDICT SUM(Sales.(StoreKey, Month), 0, 30, days) '
            'FOR EACH Stores.StoreKey',
            "Expected '->' after a key of several columns",
        ),
        (
            'PREDICT SUM(Sales.(StoreKey) -> Sales.Amount, 0, 30, days) '
            'FOR EACH Stores.StoreKey',
            'Expected at least two key columns',
        ),
        (
            'PREDICT SUM(Sales.(StoreKey, StoreKey) -> Sales.Amount, 0, 30, '
            'days) FOR EACH Stores.StoreKey',
            'Expected a column the key does not already name',
        ),
    ],
    ids=['tuple-last', 'one-column', 'column-twice'],
)
def test_a_misshapen_key_is_a_syntax_error(
    query: str, expected: str, source: str, tmp_path: Path
) -> None:
    """A tuple as a path's last item, a tuple of one column, and a column
    twice in one tuple are each refused as a syntax error saying what it
    expected.

    Assumptions:
    - The shop's schema holds every column named.
    """
    refusal = Shop(SALES_DATED).refusal(query, source, tmp_path)
    assert refusal.code == 'INVALID_REQUEST'
    assert refusal.details['reason'] == 'PQL_PARSE_SYNTAX'
    assert expected in str(refusal)


@pytest.mark.parametrize('source', SOURCES)
def test_the_one_route_runs_with_no_path_written(
    source: str, tmp_path: Path
) -> None:
    """Sales summed for each store with no path written follow the one
    route, through budgets, and label each store as that route written
    does: by its budgets' sales.

    Assumptions:
    - No link joins sales and stores; one route runs through budgets.
    """
    shop = Shop(SALES_DATED)
    written = PER_STORE.replace(
        'Sales.Amount', f'{THROUGH_BUDGETS} -> Sales.Amount'
    )
    got = shop.labels(PER_STORE, source, tmp_path)
    assert got == shop.labels(written, source, tmp_path)
    assert got == shop.by_store('SUM')


@pytest.mark.parametrize('source', SOURCES)
def test_the_route_a_refusal_lists_runs_when_pasted(
    source: str, tmp_path: Path
) -> None:
    """Sales summed for each store with no path written are refused where
    two routes reach them; the refusal lists both, the route through
    budgets with the hop of several columns written as tuples, and that
    route pasted in place of the column labels each store by its budgets'
    sales.

    Assumptions:
    - No link joins sales and stores; one route runs through budgets, the
      other through the staff who made each sale.
    - No staff works at S1, so the route through staff gives S1 no sales.
    """
    shop = StaffedShop(SALES_DATED)
    refusal = shop.refusal(PER_STORE, source, tmp_path)
    assert refusal.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'
    routes = listed(refusal, 'Sales.Amount')
    through_budgets = f'{THROUGH_BUDGETS} -> Sales.Amount'
    assert sorted(routes) == sorted(
        [
            through_budgets,
            'Staff.StoreKey -> Staff.StaffKey -> Sales.StaffKey -> '
            'Sales.Amount',
        ]
    )
    pasted = PER_STORE.replace('Sales.Amount', through_budgets)
    assert shop.labels(pasted, source, tmp_path) == shop.by_store('SUM')


class RegionShop(Shop):
    """The shop with each store's region: S1 and S3 north, S2 south."""

    def __init__(self, times: dict[str, str | None]) -> None:
        super().__init__(times)
        stores = self.tables['Stores']
        self.tables['Stores'] = stores.assign(
            Region=['north', 'south', 'north']
        )


#: A group's path from a sale over the hop of both columns to its budget.
TO_BUDGET = 'Sales.(StoreKey, Month) -> Budget.(StoreKey, Month)'
#: Each group's label at the anchor, counted by hand from `SALES`: the sales
#: of days 1 to 30 that name a budget. Promo budgets hold sales 1, 9, 10 and
#: 13 (5 + 11 + 13 + 8), plain ones 2, 3 and 6 (7 + 3 + 2). S1's budgets
#: hold sales 1, 2 and 9 (5 + 7 + 11), S2's 3, 6, 10 and 13 (3 + 2 + 13 +
#: 8). Each group's first sale, 11, 12 or 5, is before the anchor.
BY_KIND = {'promo': 37.0, 'plain': 12.0}
BY_REGION = {'north': 23.0, 'south': 26.0}


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'group,expected',
    [
        (f'{TO_BUDGET} -> Budget.Kind', BY_KIND),
        (
            f'{TO_BUDGET} -> Budget.StoreKey -> Stores.StoreKey -> '
            'Stores.Region',
            BY_REGION,
        ),
    ],
    ids=['budget-kind', 'through-to-the-store'],
)
def test_a_group_s_path_crosses_a_link_of_several_columns(
    group: str, expected: dict[str, float], source: str, tmp_path: Path
) -> None:
    """A group whose path crosses the link of both columns labels each
    value by the sales of the one budget each sale names.

    Assumptions:
    - Both stores hold months 1 and 2, so a hop over one column would put
      a sale in both kinds' groups.
    - Sales 7 and 8 name no budget: they are in no group.
    """
    got = RegionShop(SALES_DATED).labels(
        f'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH {group}',
        source,
        tmp_path,
    )
    assert got == expected
