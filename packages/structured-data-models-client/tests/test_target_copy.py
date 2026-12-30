# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A column sent with the examples that copies the answer is said.

A column on each example's own row that equals the label on every
labelled example sent, where the labels hold two values or more, is said
under `TARGET_COPY`. The column is still sent. The catalog is the core's
(`sdm-testkit/tests/target_copy.rs`): products 0 to 29, of which 23 to 25
are scored, so the other 27 are the labelled examples sent.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest
from test_a_warning_is_given_once import OWN
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, SDMWarning

SOURCES = pytest.mark.parametrize('source', ['frames', 'duckdb'])
OPTIONS = {
    'primary_keys': {'Products': 'ProductKey'},
    'time_columns': {'Products': None},
    'relationships': [],
}
CODE = '[TARGET_COPY]'


def catalog(*left_out: str) -> dict[str, pd.DataFrame]:
    """Product `i` priced `10 + i`, `PriceCopy` the same as a whole number
    and `Almost` too but for product 0's, 999; of kind `a`, `b` or `c` by
    `i % 3`, `KindCopy` the same; `Flat` 5.0 on each, `FlatCopy` the same.
    The columns `left_out` names are left out."""
    products = pd.DataFrame(
        {
            'ProductKey': range(30),
            'Price': [10.0 + i for i in range(30)],
            'PriceCopy': [10 + i for i in range(30)],
            'Almost': [999 if i == 0 else 10 + i for i in range(30)],
            'Kind': [['a', 'b', 'c'][i % 3] for i in range(30)],
            'KindCopy': [['a', 'b', 'c'][i % 3] for i in range(30)],
            'Flat': [5.0] * 30,
            'FlatCopy': [5.0] * 30,
        }
    )
    return {'Products': products.drop(columns=list(left_out))}


def copies(
    source: str, scratch: Path, target: str, *left_out: str
) -> list[warnings.WarningMessage]:
    """The `TARGET_COPY` warnings of predicting `target` for products 23,
    24 and 25, among this client's own."""
    with described(source, catalog(*left_out), OPTIONS, scratch) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            PredictiveQuery(
                f'PREDICT Products.{target} FOR EACH Products.ProductKey',
                schema,
            ).materialize(indices=[23, 24, 25], model=KumoRelational())
    return [
        w
        for w in caught
        if issubclass(w.category, OWN) and str(w.message).startswith(CODE)
    ]


@SOURCES
@pytest.mark.parametrize(
    ('target', 'copy'),
    [('Price', 'PriceCopy'), ('Kind', 'KindCopy')],
    ids=['number', 'text'],
)
def test_a_column_equal_to_the_answer_on_every_example_is_said(
    target: str, copy: str, source: str, tmp_path: Path
) -> None:
    """A column equal to the label on every labelled example sent is said,
    as this client's own warning, naming the column and the examples.

    Assumptions:
    - The 27 products not scored are the labelled examples sent; their
      labels hold several values.
    - `PriceCopy` is a whole number equal to each price; `KindCopy` the
      same text as each kind.
    """
    said = copies(source, tmp_path, target)

    assert [w.category for w in said] == [SDMWarning]
    assert str(said[0].message) == (
        f'{CODE} Products.{copy} equals the answer on all 27 labelled '
        'examples sent, so it may be a copy of the answer. The model is '
        'still shown this column.'
    )


@SOURCES
def test_a_column_equal_to_the_answer_but_on_one_example_is_not_said(
    source: str, tmp_path: Path
) -> None:
    """A column that differs from the label on one labelled example is not
    said.

    Assumptions:
    - `Almost` equals each price but product 0's, 999 for 10; `PriceCopy`
      is left out.
    """
    assert copies(source, tmp_path, 'Price', 'PriceCopy') == []


@SOURCES
def test_a_copy_of_a_constant_answer_is_not_said(
    source: str, tmp_path: Path
) -> None:
    """A column equal to a label that is the same on every example is not
    said: a constant label leaves nothing to copy.

    Assumptions:
    - `Flat` is 5.0 on every product; `FlatCopy` the same.
    """
    assert copies(source, tmp_path, 'Flat') == []
