# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt warehouse materialization arguments to the shared Rust core.

Python encodes the schema, entity keys and options, and supplies connector I/O
through providers. Rust validates the request, plans push-down sampling and
builds the model payload. This adapter returns that payload and its metadata
for the public Request object.
"""

from __future__ import annotations

import datetime
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sdm_client._rust import codec, errors, host_providers, results
from sdm_client._rust.results import CoreQuery, CoreRequest, QueryFacts
from sdm_client._rust.run import run
from sdm_client._rust.spec import held_schema
from sdm_client.context_report import ContextReport, PredictionWindow
from sdm_client.errors import StructuredDataError

if TYPE_CHECKING:
    import pandas as pd

    from sdm_client.materializers.relational import RelationalMaterializer

__all__ = ['CoreQuery', 'gather']

#: The options the contract carries in fields of their own (
#: the seed, the statistic and the inference options among the call's
#: values; contract v27, ``lag_timesteps`` among them, and from
#: the sampling options). The core is told the names of the rest
#:.
TAKEN = frozenset(
    {
        'anchor_time',
        'random_seed',
        'prediction_statistic',
        'inference_config',
        'top_k',
        'rows_per_call',
        'max_groups',
        'context_time_limit',
        'data_coverage',
        'context_step',
        'context_sampling',
        'lag_timesteps',
        'context_anchor_time',
        'exclude_cols_dict',
        'max_pq_iterations',
        'num_hops',
        'num_neighbors',
        'return_embeddings',
        'use_prediction_time',
    }
)

#: The options whose values the core reads, as the caller gave them, in the
#: call's values (``lag_timesteps`` the sampling options
# ): their types and bounds are the core's. ``context_anchor_time``
#: is written as the anchor time is (func:`_context_anchor`).
VALUED = frozenset(
    {
        'random_seed',
        'num_hops',
        'num_neighbors',
        'prediction_statistic',
        'inference_config',
        'top_k',
        'rows_per_call',
        'max_groups',
        'context_time_limit',
        'data_coverage',
        'context_step',
        'context_sampling',
        'lag_timesteps',
        'exclude_cols_dict',
        'max_pq_iterations',
        'return_embeddings',
        'use_prediction_time',
    }
)


def _seconds(value: Any) -> Any:
    """A ``timedelta`` as its seconds; any other value as given, for the
    core to take or refuse."""
    return (
        value.total_seconds()
        if isinstance(value, datetime.timedelta)
        else value
    )


def _anchor(value: Any, field: str = 'anchor_time') -> dict[str, Any] | None:
    r"""The anchor time as the contract's ``ts`` scalar, in nanoseconds; a
    zoned one as its UTC instant with its zone, which the core reads at its
    UTC wall clock, as the engine reads it. Other text than ``'entity'`` is
    read as ``pandas.Timestamp`` reads it. The literal ``'entity'`` is
    carried as ``anchor_entity``, beside it.
    """
    import pandas as pd

    if value is None or (isinstance(value, str) and value == 'entity'):
        return None
    given = value
    if isinstance(value, str):
        value = _read_anchor(value, field)
    if not isinstance(value, pd.Timestamp):
        raise StructuredDataError(
            f"'{field}' must be a pandas.Timestamp, a date as text or "
            f"the literal 'entity' (got {type(value).__name__})",
            code='INVALID_REQUEST',
        )
    zone = None if value.tzinfo is None else str(value.tzinfo)
    try:
        nanos = value.as_unit('ns').value
    except (ValueError, OverflowError) as error:
        raise StructuredDataError(
            f"'{field}' {given!r} is outside the supported range "
            f'({pd.Timestamp.min} to {pd.Timestamp.max})',
            code='INVALID_REQUEST',
        ) from error
    return codec.timestamp(int(nanos), 'ns', zone)


def _read_anchor(text: str, field: str) -> pd.Timestamp:
    r"""``text``, given as ``field``, as ``pandas.Timestamp`` reads it;
    refused, quoted, where it reads no date: an empty text or ``'NaT'``
    reads as no date."""
    import pandas as pd

    try:
        read = pd.Timestamp(text)
        dated = not pd.isna(read)
    except (ValueError, OverflowError):
        dated = False
    if not dated:
        raise StructuredDataError(
            f"'{field}' {text!r} is not a date; give a pandas.Timestamp, "
            "a date as text such as '2024-06-01', or the literal 'entity'",
            code='INVALID_REQUEST',
        )
    return read


def _context_anchor(options: dict[str, Any]) -> dict[str, Any]:
    r"""``context_anchor_time`` among the call's values, where the call names
    it: a ``pandas.Timestamp``, or other text than ``'entity'`` read as
    ``pandas.Timestamp`` reads it, as the anchor time is written; the
    literal ``'entity'`` and none as they are; and any other value as the
    text ``unreadable``, which the core refuses as the engine refuses it,
    where the engine refuses it."""
    import pandas as pd

    if 'context_anchor_time' not in options:
        return {}
    value = options['context_anchor_time']
    if value is None or (isinstance(value, str) and value == 'entity'):
        return {'context_anchor_time': value}
    if isinstance(value, (str, pd.Timestamp)):
        return {'context_anchor_time': _anchor(value, 'context_anchor_time')}
    return {'context_anchor_time': 'unreadable'}


def _indices(indices: Sequence[Any]) -> Any:
    r"""The entities to predict for as one Arrow column, of the type
    pyarrow infers from the values themselves (``pa.array``), retaining
    pandas timestamp nanoseconds; where it infers none, as when numbers
    and text are mixed or an integer is past
    int64, each value as its text (``_text``: ``str``, a boolean as
    ``true`` or ``false``, as Arrow writes one, and a float as the core
    writes a float entity), a missing one (``None``, ``pd.NA``,
    ``pd.NaT`` or a float NaN) null, and missing values alone a column of
    Arrow's null type. A float NaN pyarrow infers stays a NaN, which the
    core reads as missing, as it reads this null. The core casts the
    column to the key's type under its own rule table, and refuses an
    entity that does not cast; this host decides nothing of it."""
    import pyarrow as pa

    from sdm_client._rust.codec import id_not_a_tuple

    values = list(indices)
    for row in values:
        if isinstance(row, list):
            raise id_not_a_tuple(row, 'indices')
    if any(isinstance(row, tuple) for row in values):
        if not all(isinstance(row, tuple) for row in values):
            raise StructuredDataError(
                'indices mix scalar and tuple identities',
                code='INVALID_REQUEST',
            )
        width = len(values[0])
        if width < 2 or any(len(row) != width for row in values):
            raise StructuredDataError(
                'tuple indices must have a fixed width of at least two',
                code='INVALID_REQUEST',
            )
        if any(
            isinstance(part, (tuple, list)) for row in values for part in row
        ):
            raise StructuredDataError(
                'tuple components must be scalar', code='INVALID_REQUEST'
            )
        columns = [
            _index_column(part, tuple_part=True)
            for part in zip(*values, strict=True)
        ]
        return pa.table(
            {
                'indices': pa.StructArray.from_arrays(
                    columns, names=[str(i) for i in range(width)]
                )
            }
        )
    return pa.table({'indices': _index_column(values)})


def _index_column(values: Sequence[Any], *, tuple_part: bool = False) -> Any:
    from numbers import Integral

    import pandas as pd
    import pyarrow as pa

    try:
        column = pa.array(values)
        # Arrow infers Python datetime resolution for pandas Timestamp
        # lists. Read the original values again when that would lose nanos.
        if pa.types.is_timestamp(column.type) and any(
            isinstance(value, pd.Timestamp) and value.nanosecond
            for value in values
        ):
            column = pa.array(values, type=pa.timestamp('ns', column.type.tz))
    except (pa.ArrowException, OverflowError, TypeError, ValueError):
        if tuple_part and all(
            isinstance(value, Integral)
            and not isinstance(value, bool)
            and 0 <= int(value) < 2**64
            for value in values
        ):
            column = pa.array(values, type=pa.uint64())
        elif all(_missing(value) for value in values):
            column = pa.nulls(len(values))
        else:
            column = pa.array(
                [None if _missing(value) else _text(value) for value in values],
                pa.string(),
            )
    if pa.types.is_float64(column.type) or pa.types.is_string(column.type):
        check_mixed_ids('indices', values)
    return column


def check_mixed_ids(name: str, values: Sequence[Any]) -> None:
    """Do not widen a potentially rounded single into a plausible double or text."""
    import numpy as np

    for value in values:
        if isinstance(value, np.float32) and abs(float(value)) >= 2**24:
            raise StructuredDataError(
                f'Mixed values in {name} contain an ambiguous integer ID in float32. '
                'Supply original integers or use a single floating type.',
                code='INVALID_REQUEST',
            )


def _candidates(candidates: Sequence[Any]) -> list[Any]:
    r"""A ranking's candidates as the contract's given candidates,
    each as the caller gave it. Which candidates repeat is Python's: a
    candidate equal to one given before it, by
    Python's own ``==`` and ``hash`` as the reference's ``dict.fromkeys``
    keeps the first of each, is ``repeat``, which the core leaves out
    ; the core holds each other as given.
    One Python cannot hash, which ``dict.fromkeys`` fails on, is
    ``unreadable``, the contract's word for a value of the host's no
    contract type holds, which the core refuses by name.
    Each other is read as the Python value it holds (a NumPy value's
    ``.item``): a missing one (``None``, a NaN, ``pd.NA``, ``pd.NaT``)
    null; a boolean; an integer as an ``i64``, or past it as its digits; a
    finite decimal as its digits in fixed point, exactly
    (``format(value, 'f')``); a float as the double it is; text as itself;
    and any other value, a date, a timestamp or an infinite decimal among
    them, as the text the reference writes into its question (``str``),
    spelled, which the core holds equal to no other candidate. What each
    means as a candidate is the core's."""
    import contextlib
    from decimal import Decimal

    from sdm_client.wire.dtypes import _is_missing

    written: list[Any] = []
    # The candidates kept as dict.fromkeys keeps them, by Python's own ==
    # and hash: each later one equal to one given before it is a repeat
    # .
    kept: dict[Any, None] = {}
    # The kinds and texts of the typed candidates sent.
    spoken: set[tuple[str, str]] = set()
    for value in candidates:
        try:
            repeat = value in kept
        except TypeError:
            written.append(codec.UNREADABLE)
            continue
        if repeat:
            written.append('repeat')
            continue
        kept[value] = None
        if hasattr(value, 'item'):
            with contextlib.suppress(AttributeError, ValueError):
                value = value.item()
        if _is_missing(value):
            written.append({'value': {'t': 'null'}})
        elif isinstance(value, bool):
            written.append({'value': {'t': 'bool', 'v': value}})
        elif isinstance(value, int):
            written.append(
                {'value': codec.integer('i64', value)}
                if -(2**63) <= value < 2**63
                else {'integer': str(value)}
            )
        elif isinstance(value, Decimal) and value.is_finite():
            written.append({'decimal': format(value, 'f')})
        elif isinstance(value, float):
            written.append({'value': {'t': 'f64', 'v': repr(value)}})
        elif type(value) is str:
            written.append({'value': {'t': 'utf8', 'v': value}})
        elif isinstance(value, (datetime.date, datetime.time)):
            # A date, a time of day or a timestamp (pandas' among them), with
            # its kind; its text is the question's. The core holds two of
            # one kind and text one candidate, so one Python holds distinct
            # from an earlier one of the same kind and text (one wall time
            # in two zones) is sent spelled, which the core merges with
            # none.
            typed = (_kind(value), str(value))
            if typed in spoken:
                written.append({'spelled': typed[1]})
            else:
                spoken.add(typed)
                written.append({'typed': {'text': typed[1], 'type': typed[0]}})
        else:
            written.append({'spelled': str(value)})
    return written


def _kind(value: Any) -> str:
    r"""The kind of a date, a time of day or a timestamp, as the contract's
    typed candidate names it: ``datetime_zoned`` for a timestamp with a
    zone, ``datetime`` for one without (a ``pandas.Timestamp`` among
    them), ``date`` and ``time``."""
    if isinstance(value, datetime.datetime):
        return 'datetime' if value.utcoffset() is None else 'datetime_zoned'
    if isinstance(value, datetime.date):
        return 'date'
    return 'time'


def _text(value: Any) -> str:
    r"""A value as its text, a boolean as Arrow writes one and a float as
    the core writes a float entity (``sdm_engine::keys``'s ``float_text``,
     fix 4), which is the reference's text of it: pyarrow's cast of
    the float to text, at its own width (a NumPy ``float32`` as a 32-bit
    float; a NumPy ``float64`` is a ``float``), so the core reads back the
    number the host was given. That is the shortest digits that read back
    as it, written plainly from ``1e-6`` to below ``1e10`` and with an
    exponent outside (``1e16`` is ``1e+16``, ``1.5e-07`` is ``1.5e-7``,
    ``1.0`` is ``1``, an infinity ``inf``)."""
    import numpy as np

    if isinstance(value, (bool, np.bool_)):
        return 'true' if value else 'false'
    if isinstance(value, (float, np.float32, np.float16)):
        import pyarrow as pa

        return str(pa.array([value]).cast(pa.string())[0].as_py())
    return str(value)


def _missing(value: Any) -> bool:
    r"""Whether ``value`` is a missing value of Python, pandas or a float."""
    import pandas as pd

    return (
        value is None
        or value is pd.NA
        or value is pd.NaT
        or (isinstance(value, float) and math.isnan(value))
    )


@dataclass(frozen=True)
class MaterializedQuery:
    payloads: tuple[dict[str, Any], ...]
    facts: QueryFacts
    state: CoreRequest
    context: ContextReport
    prediction_windows: tuple[PredictionWindow, ...]
    selected: list[Any] | None


def gather(
    materializer: RelationalMaterializer,
    query: CoreQuery,
    indices: Sequence[Any] | None,
    num_context_samples: int | None,
    options: dict[str, Any],
    candidates: Sequence[Any] | None = None,
    context_indices: Sequence[Any] | None = None,
) -> MaterializedQuery:
    return unpack(
        gather_run(
            materializer,
            query,
            indices,
            num_context_samples,
            options,
            candidates,
            context_indices,
        )
    )


def gather_run(
    materializer: RelationalMaterializer,
    query: CoreQuery,
    indices: Sequence[Any] | None,
    num_context_samples: int | None,
    options: dict[str, Any],
    candidates: Sequence[Any] | None = None,
    context_indices: Sequence[Any] | None = None,
    *,
    candidate_prediction: dict[str, Any] | None = None,
    model_endpoints: Any = None,
) -> Any:
    r"""The payloads of the request, gathered on the core; what the core
    resolved of the query; and what the request keeps for predict on the
    core (class:`~sdm_client._rust.results.CoreRequest`), with the parts of
    a request the core gathered in parts.

    The schema is handed over as it stands, as plain data
    (func:`~sdm_client._rust.spec.held_schema`): the core reads
    from the source what it needs of a column that carries no facts.

    ``candidates``, a ranking's, are handed over as the caller named them,
    each as the contract's given candidate of its own type
    (func:`_candidates`): the core asks one question per distinct
    candidate and refuses them on any other question.

    A request of more entities than one call scores is gathered by the core
    as several calls (``main``'s 1fc5a686): its payloads are each
    call's, in order, and the state keeps how many rows each later call
    scores, however many entities there are.

    Raises:
        StructuredDataError: The core's refusal, as:mod:`.errors` maps it,
            ``UNSUPPORTED_REQUEST`` naming the rule for what it does not
            materialize yet; and the client's own checks of the call's
            types.
    """
    from sdm_client import decompose

    schema = materializer.schema
    anchor = options.get('anchor_time')
    source = schema.source
    if source is None:
        raise StructuredDataError(
            'materializing from tables in place needs a source-backed schema',
            code='UNSUPPORTED_REQUEST',
        )
    choice, provider = host_providers.chosen(source)
    operation = {
        'op': 'materialize',
        'provider': choice,
        'schema': 1,
        'query': 2,
        'anchor_time': _anchor(options.get('anchor_time')),
        # The seed given, as its field, beside the call's values, which name
        # a seed of another type or none (an unseeded sample) for the core.
        'seed': codec.seed(options.get('random_seed')),
        'anchor_entity': isinstance(anchor, str) and anchor == 'entity',
        # The call's values the core reads, the seed among them: a
        # seed given as None asks for an unseeded sample, a new one each
        # call, never the default; the core says whether it takes it.
        'values': 5,
        'options': sorted(set(options) - TAKEN),
        # How many parts the caller lets a question be asked as, which the
        # core holds a forecast's steps and a ranking's candidates to
        # ( fix 21); only the core knows which a query is.
        'most_parts': max(0, min(int(decompose.MOST_PARTS), 2**32 - 1)),
    }
    if candidate_prediction is not None:
        operation['candidate_prediction'] = candidate_prediction
    attachments = {
        1: codec.attachment(held_schema(schema)),
        2: codec.attachment(query.question()),
        # Values retain their types, including nonfinite numeric tokens in
        # this option attachment only; the core owns their admission.
        5: codec.attachment(
            named=True,
            option_values=True,
            value={
                'num_context_samples': num_context_samples,
                **{
                    name: _seconds(options[name])
                    if name == 'context_time_limit'
                    else options[name]
                    for name in sorted(set(options) & VALUED)
                },
                **_context_anchor(options),
            },
        ),
    }
    if candidates is not None:
        operation['candidates'] = 6
        attachments[6] = codec.attachment(_candidates(candidates))
    if indices is not None:
        operation['indices'] = 3
        attachments[3] = _indices(indices)
    if context_indices is not None:
        operation['context_indices'] = 7
        attachments[7] = _indices(context_indices)
    # The sampler state the core's last run on this materializer left,
    # handed back, so a run skips what the reference's sampler reads once
    # ; the run leaves its own in its place, done or failed.
    # A semantic model's, as the core's refusal of a table or column the
    # model no longer gives names it (plan B).
    with errors.holding(
        **errors.source_values(schema.source),
        inference_option=lambda fields: options['inference_config'][
            fields['key']
        ],
    ):
        finished = run(
            operation,
            attachments,
            provider=provider,
            state=materializer._core_sampler_state,
            model_endpoints=model_endpoints,
        )
    return finished


def unpack(
    finished: Any,
) -> MaterializedQuery:
    """Present an existing core materialization result, for either data
    source, with how its context was drawn."""
    gathered = results.expect(finished.result, results.Gathered)
    state = gathered.state
    if gathered.query is None:
        raise StructuredDataError(
            'the core gathered a query and said nothing of it',
            code='INTERNAL_ERROR',
        )
    payloads, retained = unpack_state(finished, state)
    report = (
        ContextReport('available', gathered.context)
        if gathered.context
        else ContextReport('unavailable')
    )
    selected = None
    if gathered.selected is not None:
        from sdm_client._rust.predict import _table

        selected = (
            _table(finished.take(gathered.selected)).column(0).to_pylist()
        )
    return MaterializedQuery(
        payloads,
        gathered.query,
        retained,
        report,
        gathered.prediction_windows,
        selected,
    )


def unpack_state(
    finished: Any, state: results.GatheredState
) -> tuple[tuple[dict[str, Any], ...], CoreRequest]:
    """Decode common request state for PQL and supplied-example materialization."""
    payload = json.loads(finished.take(state.payload))
    query = json.loads(finished.take(state.query))
    payloads = [payload]
    batches = None
    if state.batches is not None:
        # A request asked in several calls: each later call's
        # payload, in order, and the rows the core gathered it to score.
        for batch in state.batches:
            payloads.append(json.loads(finished.take(batch.payload)))
        batches = tuple(batch.rows for batch in state.batches)
    parts = None
    if state.ranking is not None:
        # A ranking, which the core asked as one binary question per
        # candidate: the first candidate's position, query and name
        # (the JSON text of its value, as the result names it), each later
        # one's position among the candidates given, name, payload and
        # query, and how many candidates a row keeps.
        parts = results.CoreParts(
            kind='ranking',
            query=query,
            position=state.ranking.candidate,
            name=state.ranking.value,
            top_k=state.ranking.top_k,
            later=tuple(
                results.CorePart(
                    position=part.candidate,
                    name=part.value,
                    payload=json.loads(finished.take(part.payload)),
                    query=json.loads(finished.take(part.query)),
                )
                for part in state.ranking.parts
            ),
        )
    elif state.forecast is not None:
        # A forecast, which the core asked as one regression per step (
        # fix 21): step 1's query, and each later step's number, payload
        # and query, from which the client keeps one request per step.
        parts = results.CoreParts(
            kind='forecast',
            query=query,
            position=1,
            name=None,
            top_k=None,
            later=tuple(
                results.CorePart(
                    position=step.step,
                    name=None,
                    payload=json.loads(finished.take(step.payload)),
                    query=json.loads(finished.take(step.query)),
                )
                for step in state.forecast
            ),
        )
    return (
        tuple(payloads),
        results.CoreRequest(
            version=state.version, batches=batches, parts=parts
        ),
    )
