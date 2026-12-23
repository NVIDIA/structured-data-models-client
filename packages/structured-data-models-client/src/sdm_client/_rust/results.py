# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""The core's results, as this host reads them (the structure
design's fix D and rule 10).

Every result a core run finishes with (the contract's ``OperationResult``)
is decoded once, by:func:`decode`, into the frozen dataclasses here; the
public objects are built from these, never from objects shaped like the
old engine's, and a result of a shape the contract does not hold is
refused by name (class:`~sdm_client._rust.codec.CodecError`), never read as
it is. What the host keeps for the core between calls is one typed value it
hands back whole: a column's:class:`SourceFacts`, and a request's
:class:`CoreRequest`.

Java has records with the same fields; both read the samples in
``rust/bindings/sdm-py/tests/messages.py``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, TypeVar

import pandas as pd

from sdm_client._rust.codec import CodecError
from sdm_client.context_report import ContextDraw, PredictionWindow
from sdm_client.errors import StructuredDataError
from sdm_client.sanitization import SanitizationReport, TableSanitizationReport
from sdm_client.validation import (
    QueryColumn,
    QueryEntity,
    QueryExpression,
    QueryValidationResult,
    QueryWindow,
)

__all__ = [
    'Batch',
    'CorePart',
    'CoreParts',
    'CoreQuery',
    'CoreRanking',
    'CoreRequest',
    'Described',
    'Diagnostic',
    'DirectValue',
    'RequestSplitData',
    'ResultItems',
    'DecodedDirectResponse',
    'NativeDirectResponse',
    'PreparedDirectCall',
    'Edited',
    'Gathered',
    'GatheredState',
    'Part',
    'Predicted',
    'QueryFacts',
    'Ranking',
    'SourceFacts',
    'Step',
    'Validated',
    'ViewNote',
    'decode',
    'expect',
]


def _fields(
    value: Any,
    where: str,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
) -> dict[str, Any]:
    r"""``value``, an object of exactly ``required`` and some of
    ``optional``; refused naming ``where`` otherwise."""
    if not isinstance(value, Mapping):
        raise CodecError(f'{where} is not an object')
    keys = set(value)
    if not set(required) <= keys or not keys <= set(required) | set(optional):
        raise CodecError(f'{where} does not hold the fields the contract does')
    return {key: value.get(key) for key in (*required, *optional)}


def _int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CodecError(f'{where} is not a count')
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise CodecError(f'{where} is not text')
    return value


def _flag(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise CodecError(f'{where} is not a boolean')
    return value


def _maybe(value: Any, read: Any, where: str) -> Any:
    return None if value is None else read(value, where)


def _list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise CodecError(f'{where} is not a list')
    return value


def _object(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CodecError(f'{where} is not an object')
    return value


# --- What the source said of a column ------------------------------------------


@dataclasses.dataclass(frozen=True)
class SourceFacts:
    r"""What the source said of one column (the contract's
    ``SourceFacts``), which ``Column._source`` keeps and the host hands back
    whole: the relation it was read from (the contract's ``Relation``, as
    JSON; the core reads afresh a column of a table pointed at another
    since), the data type the source's catalog and values give it, the type
    the provider handed over (the contract's ``ColumnType``, as JSON),
    whether it may hold no value, whether a key of it alone keeps it
    unique, a big integer's or temporal column's declared type, how its
    catalog declares it (the contract's ``CatalogDeclaration``, as JSON),
    and whether it is a column of exact numbers."""

    relation: Any
    dtype: str
    received: Any
    nullable: bool
    unique: bool
    declared_type: str | None = None
    catalog: Any = None
    exact_number: str | None = None

    @classmethod
    def from_contract(cls, value: Any) -> SourceFacts:
        r"""The facts as the contract writes them."""
        read = _fields(
            value,
            "a column's source facts",
            ('relation', 'dtype', 'received', 'nullable', 'unique'),
            ('declared_type', 'catalog', 'exact_number'),
        )
        return cls(
            relation=read['relation'],
            dtype=_text(read['dtype'], 'dtype'),
            received=read['received'],
            nullable=_flag(read['nullable'], 'nullable'),
            unique=_flag(read['unique'], 'unique'),
            declared_type=_maybe(read['declared_type'], _text, 'declared_type'),
            catalog=_maybe(read['catalog'], _object, 'catalog'),
            exact_number=_maybe(read['exact_number'], _text, 'exact_number'),
        )

    @classmethod
    def of_described(
        cls, column: Mapping[str, Any], relation: Any
    ) -> SourceFacts:
        r"""The facts of a column of the contract's ``SourceDescription``,
        of a table read from ``relation``."""
        return cls.from_contract(
            {
                'relation': relation,
                **{
                    key: column[key]
                    for key in (
                        'dtype',
                        'received',
                        'nullable',
                        'unique',
                        'declared_type',
                        'catalog',
                        'exact_number',
                    )
                    if key in column
                },
            }
        )

    def to_contract(self) -> dict[str, Any]:
        r"""The facts as the contract writes them, a field left out where
        none."""
        written: dict[str, Any] = {
            'relation': self.relation,
            'dtype': self.dtype,
            'received': self.received,
            'nullable': self.nullable,
            'unique': self.unique,
        }
        if self.declared_type is not None:
            written['declared_type'] = self.declared_type
        if self.catalog is not None:
            written['catalog'] = self.catalog
        if self.exact_number is not None:
            written['exact_number'] = self.exact_number
        return written


# --- validate_query --------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class QueryColumns:
    entity_table: str
    entity_name: str
    target_table: str
    target_name: str
    target_stype: str

    @classmethod
    def from_contract(cls, value: Any) -> QueryColumns:
        facts = _fields(
            value, 'query columns', ('entity', 'target', 'target_stype')
        )
        entity = _fields(facts['entity'], 'entity column', ('table', 'column'))
        target = _fields(facts['target'], 'target column', ('table', 'column'))
        return cls(
            _text(entity['table'], 'table'),
            _text(entity['column'], 'column'),
            _text(target['table'], 'table'),
            _text(target['column'], 'column'),
            _text(facts['target_stype'], 'target_stype'),
        )


@dataclasses.dataclass(frozen=True)
class QueryFacts:
    r"""What the core resolved of a query (the contract's ``QueryFacts``)."""

    entity_table: str
    problem_type: str | None
    windowed: bool
    num_forecasts: int
    text: str | None
    columns: QueryColumns | None = None
    composite_entity: bool = False
    preview: QueryValidationResult | None = None
    #: What a result says of the query (the contract's ``ResultQuery``),
    #: as a plain object: a result's ``metadata['query']``.
    result_query: Mapping[str, Any] | None = dataclasses.field(
        default=None, hash=False
    )

    @classmethod
    def from_contract(cls, value: Any) -> QueryFacts:
        read = _fields(
            value,
            "a query's facts",
            ('entity_table', 'windowed', 'num_forecasts', 'result_query'),
            ('problem_type', 'text', 'columns', 'composite_entity', 'preview'),
        )
        resolved = _result_query(read['result_query'])
        steps = _int(read['num_forecasts'], 'num_forecasts')
        return cls(
            composite_entity=False
            if read['composite_entity'] is None
            else _flag(read['composite_entity'], 'composite_entity'),
            entity_table=_text(read['entity_table'], 'entity_table'),
            problem_type=_maybe(read['problem_type'], _text, 'problem_type'),
            windowed=_flag(read['windowed'], 'windowed'),
            num_forecasts=steps,
            text=_maybe(read['text'], _text, 'text'),
            columns=None
            if read['columns'] is None
            else QueryColumns.from_contract(read['columns']),
            result_query=resolved,
            preview=None
            if read['preview'] is None
            else _preview(read['preview'], resolved['text'], steps),
        )


def _preview(value: Any, text: str, steps: int) -> QueryValidationResult:
    data = _fields(
        value,
        'query preview',
        (
            'columns',
            'expressions',
            'entity_filter',
            'entity_ids',
            'target',
            'assuming',
            'top_k',
        ),
    )
    nodes: list[QueryExpression] = []

    def column(raw: Any) -> QueryColumn:
        source = _fields(raw, 'query column', ('table', 'column'))
        return QueryColumn(
            _text(source['table'], 'table'), _text(source['column'], 'column')
        )

    def expression(index: Any) -> QueryExpression:
        if _int(index, 'expression index') >= len(nodes):
            raise CodecError('invalid query expression reference')
        return nodes[index]

    def optional(index: Any) -> QueryExpression | None:
        return None if index is None else expression(index)

    def offset(n: Any) -> int:
        if type(n) is not int:
            raise CodecError('invalid window offset')
        return n

    for item in _list(data['expressions'], 'expressions'):
        node = _fields(
            item,
            'expression',
            (
                'operation',
                'column',
                'time_column',
                'value',
                'window',
                'condition',
                'arguments',
            ),
        )
        window = None
        if node['window'] is not None:
            fields = _fields(node['window'], 'window', ('start', 'end', 'unit'))
            window = QueryWindow(
                None if fields['start'] is None else offset(fields['start']),
                offset(fields['end']),
                _text(fields['unit'], 'unit'),
            )
        nodes.append(
            QueryExpression(
                _text(node['operation'], 'operation'),
                None if node['column'] is None else column(node['column']),
                _maybe(node['value'], _text, 'literal'),
                window,
                optional(node['condition']),
                tuple(
                    expression(i) for i in _list(node['arguments'], 'arguments')
                ),
                None
                if node['time_column'] is None
                else column(node['time_column']),
            )
        )
    entity = QueryEntity(
        tuple(column(c) for c in _list(data['columns'], 'columns')),
        optional(data['entity_filter']),
        optional(data['entity_ids']),
    )
    return QueryValidationResult(
        True,
        (),
        entity,
        expression(data['target']),
        text,
        steps,
        _maybe(data['top_k'], _text, 'top_k'),
        optional(data['assuming']),
    )


def _result_query(value: Any) -> dict[str, Any]:
    r"""The contract's ``ResultQuery``, checked field by field."""
    read = _fields(
        value,
        'a result query',
        ('text', 'entity', 'filters', 'window', 'on'),
        ('anchor_time',),
    )
    for window in _list(read['window'], 'window'):
        _fields(window, 'a result window', ('start', 'end', 'unit'))
    return {
        'text': _text(read['text'], 'text'),
        'entity': _text(read['entity'], 'entity'),
        'filters': [
            _text(each, 'filter') for each in _list(read['filters'], 'filters')
        ],
        'window': [dict(each) for each in read['window']],
        'on': [_text(each, 'on') for each in _list(read['on'], 'on')],
        'anchor_time': _maybe(read['anchor_time'], _text, 'anchor_time'),
    }


@dataclasses.dataclass(frozen=True)
class Diagnostic:
    r"""One of the core's diagnostics of a query: its code, message and
    severity (``error`` or ``warning``)."""

    code: str
    message: str
    severity: str
    #: How to resolve the refusal in the caller's schema, as a note the
    #: core words (its ``sentence`` and ``fields``); none where it cannot.
    remedy: Mapping[str, Any] | None = None
    #: Why the query was refused, in one word a program acts on (the
    #: contract's ``RefusalReason``); none where none fits.
    refusal_reason: str | None = None


@dataclasses.dataclass(frozen=True)
class Validated:
    r"""``validate_query``'s result."""

    accepted: bool
    diagnostics: tuple[Diagnostic, ...]
    query: QueryFacts | None


def _validated(read: dict[str, Any]) -> Validated:
    diagnostics = []
    for each in _list(read['diagnostics'], 'diagnostics'):
        found = _fields(
            each,
            'a diagnostic',
            ('code', 'message', 'severity'),
            ('span', 'remedy', 'refusal_reason'),
        )
        remedy = found['remedy']
        if remedy is not None and not isinstance(remedy, Mapping):
            raise CodecError('remedy is not an object')
        diagnostics.append(
            Diagnostic(
                code=_text(found['code'], 'code'),
                message=_text(found['message'], 'message'),
                severity=_text(found['severity'], 'severity'),
                remedy=remedy,
                refusal_reason=_maybe(
                    found['refusal_reason'], _text, 'refusal_reason'
                ),
            )
        )
    return Validated(
        accepted=_flag(read['accepted'], 'accepted'),
        diagnostics=tuple(diagnostics),
        query=(
            None
            if read['query'] is None
            else QueryFacts.from_contract(read['query'])
        ),
    )


# --- describe_source and edit_schema -------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Described:
    r"""``describe_source``'s result: the attachment of the
    ``SourceDescription``, and a semantic model's conversion notes
    (contract v28), each a:class:`ViewNote`, in order; none for any
    other source."""

    description: int
    notes: tuple[ViewNote, ...] = ()


@dataclasses.dataclass(frozen=True)
class ViewNote:
    r"""A note of a semantic model's conversion (the contract's
    ``ViewNote``): its sentence and fields, the schema's table it is about
    (``None`` for one of the whole model) and the time column it says was
    taken, so the host shows it only while the schema still holds that."""

    sentence: str
    fields: dict[str, Any]
    table: str | None = None
    time_column: str | None = None


def _note(value: Any) -> ViewNote:
    read = _fields(
        value, 'a view note', ('sentence',), ('fields', 'table', 'time_column')
    )
    fields = read.get('fields', {})
    if not isinstance(fields, Mapping):
        raise CodecError("a view note's fields are not an object")
    return ViewNote(
        sentence=_text(read['sentence'], "a view note's sentence"),
        fields=dict(fields),
        table=_maybe(read.get('table'), _text, "a view note's table"),
        time_column=_maybe(
            read.get('time_column'), _text, "a view note's time column"
        ),
    )


def _described(read: dict[str, Any]) -> Described:
    return Described(
        description=_int(read['description'], 'description'),
        # Left out where there is none, which the reading gives as None.
        notes=tuple(
            _note(note) for note in _list(read.get('notes') or [], 'notes')
        ),
    )


@dataclasses.dataclass(frozen=True)
class Edited:
    r"""``edit_schema``'s result: the attachment of the schema with the
    edit made (a ``HeldSchema``), and the column whose meaning the caller
    chose, as ``(table, column)``."""

    schema: int
    declared: tuple[str, str] | None


def _edited(read: dict[str, Any]) -> Edited:
    declared = read['declared']
    if declared is not None:
        found = _fields(declared, 'the column declared', ('table', 'column'))
        declared = (
            _text(found['table'], 'table'),
            _text(found['column'], 'column'),
        )
    return Edited(schema=_int(read['schema'], 'schema'), declared=declared)


# --- materialize -----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Step:
    r"""A forecast's later step: its number, and the attachments of its
    payload and query."""

    step: int
    payload: int
    query: int


@dataclasses.dataclass(frozen=True)
class Batch:
    r"""A later call of a request asked in several: its payload's
    attachment, and the rows it scores."""

    payload: int
    rows: int


@dataclasses.dataclass(frozen=True)
class Part:
    r"""A ranking's later question: its candidate's position among those
    given and name (the JSON text of its value), and the attachments of its
    payload and query."""

    candidate: int
    value: str
    payload: int
    query: int


@dataclasses.dataclass(frozen=True)
class Ranking:
    r"""A ranking asked as one question per candidate: how many a row
    keeps, the first question's candidate and name, and the later ones."""

    top_k: int | None
    candidate: int
    value: str
    parts: tuple[Part, ...]


@dataclasses.dataclass(frozen=True)
class GatheredState:
    r"""The request state ``materialize`` wrote (the contract's
    ``RequestState``), its attachments by id."""

    version: int
    payload: int
    query: int
    forecast: tuple[Step, ...] | None
    batches: tuple[Batch, ...] | None
    ranking: Ranking | None


@dataclasses.dataclass(frozen=True)
class ExampleFacts:
    entity_table: str
    kind: str
    windowed: bool
    num_forecasts: int


@dataclasses.dataclass(frozen=True)
class Gathered:
    r"""``materialize``'s result: the request state, and what the core
    resolved of the query."""

    state: GatheredState
    query: QueryFacts | None
    selected: int | None = None
    examples: ExampleFacts | None = None
    context: tuple[ContextDraw, ...] = ()
    prediction_windows: tuple[PredictionWindow, ...] = ()


def _state(value: Any) -> GatheredState:
    read = _fields(
        value,
        'the request state',
        ('version', 'payload', 'query'),
        ('forecast', 'batches', 'ranking'),
    )
    forecast = None
    if read['forecast'] is not None:
        steps = []
        for each in _list(read['forecast'], 'forecast'):
            found = _fields(
                each, 'a step', ('step', 'payload', 'query'), ('request_id',)
            )
            steps.append(
                Step(
                    step=_int(found['step'], 'step'),
                    payload=_int(found['payload'], 'payload'),
                    query=_int(found['query'], 'query'),
                )
            )
        forecast = tuple(steps)
    batches = None
    if read['batches'] is not None:
        calls = []
        for each in _list(read['batches'], 'batches'):
            found = _fields(
                each, 'a call', ('payload', 'rows'), ('request_id',)
            )
            calls.append(
                Batch(
                    payload=_int(found['payload'], 'payload'),
                    rows=_int(found['rows'], 'rows'),
                )
            )
        batches = tuple(calls)
    ranking = None
    if read['ranking'] is not None:
        found = _fields(
            read['ranking'],
            'the ranking',
            ('candidate', 'value', 'parts'),
            ('top_k',),
        )
        parts = []
        for each in _list(found['parts'], 'parts'):
            part = _fields(
                each,
                "a ranking's question",
                ('candidate', 'value', 'payload', 'query'),
                ('request_id',),
            )
            parts.append(
                Part(
                    candidate=_int(part['candidate'], 'candidate'),
                    value=_text(part['value'], 'value'),
                    payload=_int(part['payload'], 'payload'),
                    query=_int(part['query'], 'query'),
                )
            )
        ranking = Ranking(
            top_k=_maybe(found['top_k'], _int, 'top_k'),
            candidate=_int(found['candidate'], 'candidate'),
            value=_text(found['value'], 'value'),
            parts=tuple(parts),
        )
    return GatheredState(
        version=_int(read['version'], 'version'),
        payload=_int(read['payload'], 'payload'),
        query=_int(read['query'], 'query'),
        forecast=forecast,
        batches=batches,
        ranking=ranking,
    )


# --- predict ---------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Predicted:
    r"""``predict``'s result: the attachments of the result and of the
    endpoint's metadata, the model and request id, the outputs, and the
    ranking's candidates no answer scored, by position."""

    result: int
    model: str
    request_id: str
    metadata: int
    outputs: tuple[str, ...]
    unscored_candidates: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class DirectValue:
    """A core-owned typed direct description, call or row value."""

    value: int


@dataclasses.dataclass(frozen=True)
class ResultItemSegment:
    """One projected Arrow segment with uniform field encodings."""

    table: int
    fields: tuple[tuple[str, str], ...]


@dataclasses.dataclass(frozen=True)
class ResultItems:
    """Segments in semantic answer order."""

    segments: tuple[ResultItemSegment, ...]


def _result_item_segment(read: dict[str, Any]) -> ResultItemSegment:
    fields = []
    names: set[str] = set()
    for value in _list(read['fields'], 'fields'):
        entry = _fields(value, 'result field', ('name', 'encoding'))
        name = _text(entry['name'], 'name')
        encoding = _text(entry['encoding'], 'encoding')
        if (
            not name
            or name in names
            or encoding
            not in {
                'native',
                'value',
                'mapping',
                'entity',
                'mappings',
                'candidate_list',
                'candidate_rankings',
            }
        ):
            raise CodecError('invalid or repeated result field descriptor')
        names.add(name)
        fields.append((name, encoding))
    return ResultItemSegment(_int(read['table'], 'table'), tuple(fields))


def _result_items(read: dict[str, Any]) -> ResultItems:
    return ResultItems(
        tuple(
            _result_item_segment(
                _fields(value, 'item segment', ('table', 'fields'))
            )
            for value in _list(read['segments'], 'segments')
        )
    )


@dataclasses.dataclass(frozen=True)
class RequestSplitData:
    """Arrow attachments for one inspected request half, in table order."""

    instance: int | None
    related: tuple[tuple[str, int | None], ...]


def _request_split(read: dict[str, Any]) -> RequestSplitData:
    related = []
    names: set[str] = set()
    for value in _list(read['related_tables'], 'related_tables'):
        entry = _fields(value, 'related table', ('name', 'data'))
        name = _text(entry['name'], 'name')
        if not name or name in names:
            raise CodecError('related table names are empty or repeated')
        names.add(name)
        related.append((name, _maybe(entry['data'], _int, 'data')))
    return RequestSplitData(
        _maybe(read['instance'], _int, 'instance'), tuple(related)
    )


@dataclasses.dataclass(frozen=True)
class PreparedDirectCall:
    """An unsent logical direct call with retained native inference options."""

    value: int


@dataclasses.dataclass(frozen=True)
class NativeDirectResponse:
    """The reply requires the host's retained native response owners."""


@dataclasses.dataclass(frozen=True)
class DecodedDirectResponse:
    """Decoded model data before reached native ID conversion."""

    value: int


def _predicted(read: dict[str, Any]) -> Predicted:
    return Predicted(
        result=_int(read['result'], 'result'),
        model=_text(read['model'], 'model'),
        request_id=_text(read['request_id'], 'request_id'),
        metadata=_int(read['metadata'], 'metadata'),
        outputs=tuple(
            _text(each, 'an output')
            for each in _list(read['outputs'], 'outputs')
        ),
        unscored_candidates=tuple(
            _int(each, 'a candidate')
            for each in _list(
                read['unscored_candidates'] or [], 'unscored_candidates'
            )
        ),
    )


@dataclasses.dataclass(frozen=True)
class PreparedFrameGraph:
    graph: int
    sanitization: SanitizationReport


def _prepared_frame_graph(read: Mapping[str, Any]) -> PreparedFrameGraph:
    tables = []
    fields = (
        'input_rows',
        'output_rows',
        'null_primary_key_rows',
        'duplicate_primary_key_rows',
        'null_time_rows',
    )
    for row in _list(read['sanitization'], 'sanitization'):
        if not isinstance(row, dict) or set(row) != {'table', *fields}:
            raise CodecError('invalid sanitization table record')
        counts = {field: _int(row[field], field) for field in fields}
        tables.append(
            TableSanitizationReport(_text(row['table'], 'table'), **counts)
        )
    return PreparedFrameGraph(
        _int(read['graph'], 'graph'),
        SanitizationReport('available', tuple(tables)),
    )


_CONTEXT_COUNTS = ('draws', 'rows_drawn', 'candidates', 'kept', 'asked')


def _prediction_window(value: Any) -> PredictionWindow:
    read = _fields(
        value,
        'a prediction window',
        (
            'anchor_ns',
            'start_exclusive_ns',
            'end_inclusive_ns',
            'inferred_from',
        ),
    )

    def timestamp(value: Any, where: str) -> pd.Timestamp:
        if type(value) is not int or not -(2**63) < value < 2**63:
            raise CodecError(f'{where} is not a timestamp')
        return pd.Timestamp(value, unit='ns', tz='UTC')

    return PredictionWindow(
        timestamp(read['anchor_ns'], 'prediction date'),
        _maybe(read['start_exclusive_ns'], timestamp, 'window start'),
        _maybe(read['end_inclusive_ns'], timestamp, 'window end'),
        _maybe(read['inferred_from'], _text, 'prediction time column'),
    )


def _gathered(result: dict[str, Any]) -> Gathered:
    parts = []
    windows = []
    value = result['context']
    if value is None:
        value = []
    for each in _list(value, 'context'):
        read = _fields(
            each,
            'a context draw',
            (*_CONTEXT_COUNTS, 'stopped', 'filtered_at_source'),
            ('prediction_window',),
        )
        if read['prediction_window'] is not None:
            windows.append(_prediction_window(read['prediction_window']))
        filtered = read['filtered_at_source']
        if type(filtered) is not bool:
            raise CodecError('invalid context draw filter flag')
        try:
            parts.append(
                ContextDraw(
                    **{
                        name: _int(read[name], name) for name in _CONTEXT_COUNTS
                    },
                    stopped=_text(read['stopped'], 'stopped'),  # type: ignore[arg-type]
                    filtered_at_source=filtered,
                )
            )
        except ValueError as invalid:
            raise CodecError(str(invalid)) from None
    if windows and len(windows) != len(parts):
        raise CodecError('incomplete prediction windows')
    return Gathered(
        selected=result['selected'],
        examples=None
        if result['examples'] is None
        else ExampleFacts(**result['examples']),
        state=_state(result['state']),
        query=None
        if result['query'] is None
        else QueryFacts.from_contract(result['query']),
        context=tuple(parts),
        prediction_windows=tuple(windows),
    )


_RESULTS: dict[str, tuple[tuple[str, ...], tuple[str, ...], Any]] = {
    'request_split': (('instance', 'related_tables'), (), _request_split),
    'result_items': (('segments',), (), _result_items),
    'prepared_frame_graph': (
        ('graph', 'sanitization'),
        (),
        _prepared_frame_graph,
    ),
    'validate_query': (('accepted', 'diagnostics'), ('query',), _validated),
    'describe_source': (('description',), ('notes',), _described),
    'edit_schema': (('schema',), ('declared',), _edited),
    'materialize': (
        ('state',),
        ('query', 'examples', 'context', 'selected'),
        _gathered,
    ),
    'direct_value': (
        ('value',),
        (),
        lambda read: DirectValue(_int(read['value'], 'value')),
    ),
    'prepared_direct_call': (
        ('value',),
        (),
        lambda read: PreparedDirectCall(_int(read['value'], 'value')),
    ),
    'native_direct_response': ((), (), lambda read: NativeDirectResponse()),
    'decoded_direct_response': (
        ('value',),
        (),
        lambda read: DecodedDirectResponse(_int(read['value'], 'value')),
    ),
    'predict': (
        ('result', 'model', 'request_id', 'metadata', 'outputs'),
        ('unscored_candidates',),
        _predicted,
    ),
}


def decode(
    result: Any,
) -> (
    Validated
    | Described
    | Edited
    | Gathered
    | Predicted
    | DirectValue
    | PreparedDirectCall
    | DecodedDirectResponse
    | NativeDirectResponse
    | RequestSplitData
    | ResultItems
):
    r"""The result a ``done`` step carries, decoded once.

    Raises:
        CodecError: A result of an operation this host does not know, or
            of another shape than the contract's.
    """
    if not isinstance(result, Mapping) or not isinstance(result.get('op'), str):
        raise CodecError('a result names no operation')
    known = _RESULTS.get(result['op'])
    if known is None:
        raise CodecError('a result of an operation this host does not know')
    required, optional, build = known
    read = _fields(
        {key: value for key, value in result.items() if key != 'op'},
        f'the result of {result["op"]}',
        required,
        optional,
    )
    built: (
        Validated
        | Described
        | Edited
        | Gathered
        | Predicted
        | DirectValue
        | PreparedDirectCall
        | DecodedDirectResponse
        | NativeDirectResponse
        | RequestSplitData
        | ResultItems
    ) = build(read)
    return built


_T = TypeVar(
    '_T',
    PreparedFrameGraph,
    Validated,
    Described,
    Edited,
    Gathered,
    Predicted,
    DirectValue,
    DecodedDirectResponse,
    NativeDirectResponse,
    PreparedDirectCall,
    RequestSplitData,
    ResultItems,
)


def expect(result: Any, kind: type[_T]) -> _T:
    r"""``result`` decoded (func:`decode`), the result of the operation
    ``kind`` is of; the core's answering another, or of another shape than
    the contract's, is its defect, ``INTERNAL_ERROR``."""
    try:
        decoded = decode(result)
    except CodecError as unread:
        raise StructuredDataError(
            f'the core answered a result this host does not read: {unread}',
            code='INTERNAL_ERROR',
        ) from None
    if not isinstance(decoded, kind):
        raise StructuredDataError(
            'the core answered another operation than the one started',
            code='INTERNAL_ERROR',
        )
    return decoded


# --- What a host keeps of the core's results -----------------------------------------


@dataclasses.dataclass(frozen=True)
class CoreRanking:
    r"""What ``Request._core`` keeps of a ranking the core gathered: how many
    candidates a row keeps, each question's candidate by its position among
    those given, and by its name in the result."""

    top_k: int | None
    positions: tuple[int, ...]
    values: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class CorePart:
    r"""A later part of a request the core gathered in parts: a forecast's
    step by its number, or a ranking's question by its candidate's position
    among those given and its name (the JSON text of its value); and its
    payload and query, as the core wrote them."""

    position: int
    name: str | None
    payload: Any
    query: Any


@dataclasses.dataclass(frozen=True)
class CoreParts:
    r"""A request the core gathered in parts, as one materialize answered
    it, which ``PredictiveQuery.materialize`` keeps as one request per part
    ( fix 21): ``ranking`` or ``forecast``; the first part's
    query, position and name; how many candidates a ranking's row keeps;
    and the later parts."""

    kind: str
    query: Any
    position: int
    name: str | None
    top_k: int | None
    later: tuple[CorePart, ...]


@dataclasses.dataclass(frozen=True)
class CoreRequest:
    r"""What a request materialized on the core keeps for predict on the
    core (``Request._core``), the one value it hands back whole: the
    request state's version; how many rows each later call of a request
    asked in several calls scores; a ranking's candidates; and, on the
    request one materialize answered before it is kept in parts, its parts
    (class:`CoreParts`)."""

    version: int
    batches: tuple[int, ...] | None = None
    ranking: CoreRanking | None = None
    parts: CoreParts | None = None


@dataclasses.dataclass(frozen=True)
class CoreQuery:
    r"""What the core route reads of a query it gathers, and nothing of the
    old validator's object: a query the core validated (S0 on the
    core, P2-MID2-1), from the core's own validation (``validate_query``'s
    ``query``, contract v28); or, on the old validator's route, one naming a
    column whose name holds a dot, a backtick or a line break, which the old
    validator refuses and the core holds apart from its table.

    ``text`` is what materialize sends and the request keeps as its query:
    the query as the core writes it back where the core validated it, as the
    reference's ``ValidatedPredictiveQuery.to_string`` writes it, else as
    the caller wrote it. ``num_forecasts`` is how many steps a forecast asks
    (1 for any other query), which a refusal of one step names; ``None``
    where the core did not validate it. ``refusal`` is the old validator's,
    said of a query the core does not resolve either; ``None`` where the old
    validator was not asked.
    """

    text: str
    num_forecasts: int | None
    refusal: StructuredDataError | None
    columns: QueryColumns | None = None
    composite_entity: bool = False
    #: What a result says of the query, as validated: its
    #: ``metadata['query']`` where materialize says no more.
    result_query: Mapping[str, Any] | None = dataclasses.field(
        default=None, hash=False
    )

    def to_string(self) -> str:
        r"""The query's text, which the request keeps as its query."""
        return self.text

    def question(self) -> Any:
        r"""The query as materialize sends it: its text."""
        from sdm_client._rust import codec

        return codec.question(self.text)
