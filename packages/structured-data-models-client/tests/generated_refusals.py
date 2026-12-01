# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The refusal register: every refusal a generated case may end in.

Each entry is keyed on the refusal's sentence (`StructuredDataError.
_sentence`, the stable identifier of one refusal), with a predicate over
the case saying when it applies, why no answer exists, the remedy the
refusal gives, and the date the owner approved it. A refusal not here, or
whose predicate does not hold, fails the run; adding an entry is the
owner's decision (`docs/development/designs/generated-coverage.md`, 4).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Refusal:
    sentence: str
    applies: Callable[[Any], bool]
    why: str
    remedy: str
    #: Words the refusal must hold: what it means and what to write.
    says: tuple[str, ...]
    approved: str | None


REGISTER: list[Refusal] = [
    Refusal(
        sentence='unresolved',
        applies=lambda case: (
            case.question.start is not None and case.question.start < 0
        ),
        why='A target window that starts before the prediction time reads rows '
        'already in the data, which the model is also given as input: there is '
        'nothing to predict.',
        remedy='A window starting at 0 or later to forecast; the same window in '
        'WHERE to choose entities by recent activity.',
        says=(
            'looks back from the prediction time',
            'such as 0, 30, days',
            'put it in WHERE instead',
        ),
        approved='2026-12-01',
    ),
]


def registered(sentence: str | None, case: Any) -> Refusal | None:
    for entry in REGISTER:
        if (
            entry.sentence == sentence
            and entry.approved
            and entry.applies(case)
        ):
            return entry
    return None


def expected_refusal(case: Any) -> Refusal | None:
    """The approved entry refusing `case`, if one applies: the client must
    then refuse it, in the entry's words."""
    for entry in REGISTER:
        if entry.approved and entry.applies(case):
            return entry
    return None
