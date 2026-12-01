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
    approved: str | None


#: Empty until the owner approves entries: every shape and question the
#: generator draws today has an answer.
REGISTER: list[Refusal] = []


def registered(sentence: str | None, case: Any) -> Refusal | None:
    for entry in REGISTER:
        if (
            entry.sentence == sentence
            and entry.approved
            and entry.applies(case)
        ):
            return entry
    return None
