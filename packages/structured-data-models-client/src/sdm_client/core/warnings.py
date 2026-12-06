# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Where a warning should say it came from, and what kind it is."""

from __future__ import annotations

import sys
import threading


class _NoticeState:
    """Present each configuration once, including concurrent source calls."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._lock = threading.Lock()

    def first(self, configuration: str) -> bool:
        with self._lock:
            if configuration in self._seen:
                return False
            self._seen.add(configuration)
            return True


class SDMWarning(UserWarning):
    r"""What this package says when it will answer, but not as asked.

    Every warning raised from here carries it. A caller who wants none of
    them, or wants all of them to stop the run, can say so once:

    .. code-block:: python

        warnings.filterwarnings('ignore', category=SDMWarning)
        warnings.filterwarnings('error', category=SDMWarning)

    It derives from `UserWarning`, which is what these were before it existed,
    so a filter written against that keeps catching them.
    """


_PACKAGE = __name__.split('.')[0]


def caller_stacklevel() -> int:
    r"""How far up to point a warning so it lands on the caller's line.

    A fixed number is right for one route into a warning and blames this
    package on every other. Inference reaches the same setter through
    `Schema.from_data`, and `PredictiveQuery` reaches `Schema.from_data`
    through itself, so the same message is two, three or four frames from the
    line the reader wants to see.

    Counting every frame that belongs to this package answers for all of them,
    and keeps answering when a route gains a layer.
    """
    depth = 1
    frame = sys._getframe(1)
    while frame is not None:
        module = frame.f_globals.get('__name__', '')
        if module != _PACKAGE and not module.startswith(f'{_PACKAGE}.'):
            break
        depth += 1
        frame = frame.f_back
    return depth
