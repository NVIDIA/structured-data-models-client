# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated coverage: every generated case answered as the oracle says,
or refused as the register allows, on the source the case names.

Cases come from `generated_cases.py` (a pairwise covering set over schema,
question and source settings); the expected answer from
`generated_oracle.py`; allowed refusals from `generated_refusals.py`; the
sources from `generated_sources.py`. An answer is judged whole: the same
task, exactly the entities asked about, and at every context anchor
exactly the entities the oracle labels, each label equal in value and
type. The design is `docs/development/designs/generated-coverage.md`.

`test_a_saved_case_is_the_generated_one` holds the case files under
`tests/data/generated_cases/` to what the generator and the oracle give
now; `GeneratedCasesTest.java` replays them on the Java client. Write them
again with `SDM_WRITE_GENERATED_CASES=1` (a file of a case no longer
generated is then named by `test_the_saved_cases_are_listed`, to delete).
Each case's files are named by a hash of its name (`stem`), which
`cases.txt` maps back to the name.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import generated_oracle as oracle
import pandas as pd
import pyarrow as pa
import pytest
from generated_cases import ANCHOR, Case, cases
from generated_refusals import entry
from generated_sources import arrow, opened, stored

from sdm_client import KumoRelational, PredictiveQuery, Schema
from sdm_client.errors import StructuredDataError

SAVED = Path(__file__).parent / 'data' / 'generated_cases'
PREDICT_AT = ANCHOR + pd.Timedelta(days=90)
CONTEXT_AT = ANCHOR


def as_stored(case: Case) -> Case:
    """`case` with its tables as its source holds them: the oracle's
    input."""
    grown = replace(
        case.grown,
        tables={
            name: stored(case.source, frame)
            for name, frame in case.grown.tables.items()
        },
    )
    return replace(case, grown=grown)


def _numbers(case: Case) -> bool:
    """The column read holds numbers, as its source holds it."""
    return case.question.dtype in ('int', 'float', 'decimal') or (
        case.question.dtype == 'bool' and case.source == 'sqlite'
    )


def _refusal(case: Case) -> str | None:
    """The rule the oracle refuses `case` by, or None where it answers."""
    try:
        oracle.answer(as_stored(case))
    except oracle.NoAnswer as no:
        return no.reason
    return None


@dataclass(frozen=True)
class Known:
    """A gap the generator found: which cases it marks and why. By default
    a case the oracle answers; `refused` names the oracle's rules under
    which it marks a case the oracle refuses too."""

    applies: Callable[[Case], bool]
    why: str
    refused: Callable[[str], bool] = lambda reason: False


#: What the generator found and is not fixed yet; the first entry that
#: applies marks the case. Strict: a case that starts passing fails the
#: run until its entry is removed, so the list never outlives the fix. A
#: plan item is owner-approved behaviour not built yet
#: (`generated-coverage.md`, Order 3).
KNOWN: list[Known] = [
    Known(
        lambda case: case.grown.topology.time == 'linked',
        'plan item: a time column read through a link '
        "(time_columns={'facts': 'date_id.date'}) is refused as no column",
        # The schema is refused before any rule of the query is read.
        refused=lambda reason: True,
    ),
    Known(
        lambda case: case.grown.topology.time == 'yyyymmdd',
        'plan item: a YYYYMMDD integer as the time column is refused as '
        'meaning_not_carried',
        refused=lambda reason: reason != 'meaning',
    ),
    Known(
        lambda case: case.question.target == 'COUNT_DISTINCT',
        'plan item: COUNT_DISTINCT is refused as not supported',
    ),
    Known(
        lambda case: case.question.target in ('FIRST', 'LAST'),
        'plan item: FIRST and LAST are refused as not supported',
    ),
    Known(
        lambda case: (
            case.source == 'custom'
            and case.grown.topology.key in ('text', 'uuid')
        ),
        "a source of the caller's own with text keys is refused: the core "
        'asks it for a key_counts with a fallback_text_order it never '
        'declared ("this is a defect")',
        refused=lambda reason: True,
    ),
    Known(
        lambda case: (
            case.source == 'custom' and case.grown.topology.entity == 'value'
        ),
        "a source of the caller's own is refused the values of a text column "
        'as entities: the core asks it for a neighbors with a '
        'fallback_text_order it never declared ("this is a defect")',
    ),
    Known(
        lambda case: (
            case.source == 'custom' and case.grown.topology.time == 'text'
        ),
        "a source of the caller's own holding its time as text, and "
        'declaring how it reads, is refused: "the in-memory fallback ... '
        'reads a time in columns of a time_bounds request only from a '
        'timestamp with no zone or a date"',
    ),
    Known(
        lambda case: (
            case.question.target == 'rank'
            and case.question.filter not in ('none', 'entity')
        ),
        'a ranking whose LIST_DISTINCT holds a filter is refused: "the rows '
        'to rank are chosen by a filter ... this cannot write"',
    ),
    Known(
        lambda case: (
            case.question.target in ('SUM', 'AVG', 'MIN', 'MAX')
            and _numbers(case)
            and (
                case.question.stype == 'categorical'
                or (
                    case.question.stype == 'ID'
                    and case.question.target in ('MIN', 'MAX')
                )
            )
        ),
        'an aggregation of numbers declared categorical (SUM, AVG, MIN, MAX) '
        'or an ID (MIN, MAX) is answered as a regression, not refused as the '
        'declaration says',
        refused=lambda reason: reason == 'aggregate',
    ),
    Known(
        lambda case: (
            case.question.target == 'static'
            and case.question.stype == 'numerical'
            and (
                case.question.dtype == 'int'
                or (case.question.dtype == 'bool' and case.source == 'sqlite')
            )
        ),
        'a static numerical target over integers is labelled with integers, '
        'not the float labels a regression has',
    ),
    Known(
        lambda case: (
            case.question.target == 'static'
            and case.question.dtype == 'bool'
            and case.source != 'sqlite'
        ),
        "a static class over booleans is labelled with the text 'True' and "
        "'False', not booleans",
    ),
    Known(
        lambda case: (
            case.question.filter == 'time'
            and (case.grown.topology.time == 'text' or case.source == 'sqlite')
        ),
        'a filter on a time column held as text is refused: "facts.at has '
        'type string but constant 2024-02-01 has type time"',
    ),
    Known(
        lambda case: case.question.filter == 'bool' and case.source == 'sqlite',
        'on SQLite, which holds a boolean as 0 or 1, a filter `= true` on it '
        'is refused: "facts.flag has type int but constant true has type '
        'bool"',
    ),
    Known(
        lambda case: (
            case.source == 'postgres'
            and (
                case.grown.topology.entity == 'value'
                or (
                    case.grown.topology.entity == 'composite'
                    and case.grown.topology.key != 'int'
                )
            )
        ),
        'on Postgres, the lookup of a value entity fails in the SQL the '
        'library writes (sqlstate 42601, a syntax error): PROVIDER_ERROR',
    ),
    Known(
        lambda case: (
            case.grown.topology.reach == 'down'
            and case.grown.topology.entity == 'key'
            and case.question.target in ('SUM', 'COUNT', 'binary', 'rank')
        ),
        'an entity whose own link up to the aggregated table dangles gets a '
        'label (0); one whose link is null gets none, as the design says '
        'both should',
    ),
]


def known(case: Case) -> str | None:
    reason = _refusal(case)
    for gap in KNOWN:
        if (reason is None or gap.refused(reason)) and gap.applies(case):
            return gap.why
    return None


def _param(case: Case) -> Any:
    why = known(case)
    marks = [pytest.mark.xfail(strict=True, reason=why)] if why else []
    return pytest.param(case, id=case.name, marks=marks)


CASES = [_param(case) for case in cases()]


@dataclass
class Outcome:
    request: Any
    error: StructuredDataError | None
    said: list[str]


def run(case: Case, scratch: Path, source: str | None = None) -> Outcome:
    grown = case.grown
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            with opened(source or case.source, grown.tables, scratch) as db:
                given: dict[str, Any] = {
                    'primary_keys': grown.keys,
                    'time_columns': grown.times,
                    'relationships': grown.links,
                }
                schema = (
                    Schema.from_data(grown.tables, **given)
                    if db is None
                    else Schema.from_source(db, **given)
                )
                for (table, column), stype in grown.stypes.items():
                    schema[table][column].stype = stype
                options: dict[str, Any] = {
                    'indices': grown.indices,
                    'model': KumoRelational(),
                    'anchor_time': PREDICT_AT,
                    'context_anchor_time': CONTEXT_AT,
                }
                if grown.candidates is not None:
                    options['candidates'] = grown.candidates
                request = PredictiveQuery(case.query, schema).materialize(
                    **options
                )
        except StructuredDataError as error:
            return Outcome(None, error, [str(w.message) for w in caught])
    return Outcome(request, None, [str(w.message) for w in caught])


def _key(value: Any) -> tuple[str, Any]:
    return (oracle._kind(value), value)


def _instances(payload: Any, half: str) -> pd.DataFrame:
    table = payload[half]['instance_table']
    return pd.DataFrame(table['rows'], columns=table['columns'])


def _at(text: str) -> pd.Timestamp:
    at = pd.Timestamp(text)
    return at.tz_localize(None) if at.tzinfo else at


def judge(case: Case, outcome: Outcome) -> list[str]:
    """Everything wrong with `outcome`, judged against the oracle."""
    looked = as_stored(case)
    try:
        expected: oracle.Answer | None = oracle.answer(looked)
        reason = None
    except oracle.NoAnswer as no:
        expected, reason = None, no
    problems = [
        f'leaks an internal name: {t}' for t in outcome.said if '__kumo_' in t
    ]
    if outcome.error is not None:
        text = str(outcome.error)
        if '__kumo_' in text:
            problems.append(f'the refusal leaks an internal name: {text}')
        if (
            expected is not None
            and getattr(outcome.error, '_sentence', None)
            == 'context_too_restrictive'
            and oracle.no_context(looked, expected, CONTEXT_AT)
        ):
            expected, reason = None, oracle.NoAnswer('no-context')
        if expected is not None:
            return [
                *problems,
                f'refused where the oracle answers ({expected.describe()}): {text}',
            ]
        assert reason is not None
        allowed = entry(reason.reason)
        if allowed is None:
            return [*problems, f'no register entry for {reason}: {text}']
        sentence = getattr(outcome.error, '_sentence', None)
        if sentence != allowed.sentence:
            problems.append(
                f'refused as {sentence!r}, the register says {allowed.sentence!r}: {text}'
            )
        missing = allowed.missing(text)
        if missing:
            problems.append(f'the refusal does not say {missing}: {text}')
        return problems
    if expected is None:
        return [*problems, f'answered where the oracle refuses: {reason}']
    request = outcome.request
    parts = request.parts or (request,)
    kinds = {part.task.kind for part in parts}
    want_kind = (
        'binary_classification' if expected.task == 'ranking' else expected.task
    )
    if kinds != {want_kind} or (expected.task == 'ranking') != bool(
        request.parts
    ):
        problems.append(
            f'task {sorted(kinds)}, the oracle says {expected.task}'
        )
    asked = sorted(map(_key, case.grown.indices), key=repr)
    for index, part in enumerate(parts):
        payloads = part.payloads or ()
        scored = [
            _key(e)
            for p in payloads
            for e in _instances(p, 'predict')['__kumo_entity_ref_0']
        ]
        if sorted(scored, key=repr) != asked:
            problems.append(f'scores {sorted(scored, key=repr)}, asked {asked}')
        rows = pd.concat(
            [_instances(p, 'context') for p in payloads], ignore_index=True
        )
        problems.extend(_context(looked, expected, rows, index))
    return problems


def _context(
    case: Case, expected: oracle.Answer, rows: pd.DataFrame, part: int
) -> list[str]:
    """The context examples of one part, against the oracle: at every
    anchor the client chose, exactly the entities the oracle labels, each
    once, with its label."""
    problems: list[str] = []
    if not len(rows):
        anchors: list[pd.Timestamp] = [CONTEXT_AT]
    else:
        anchors = sorted({_at(a) for a in rows['__kumo_anchor_time']})
    windowed = case.question.windowed
    last = oracle.times(case).max()
    for anchor in anchors:
        if windowed and (
            anchor > CONTEXT_AT
            or anchor + pd.Timedelta(days=case.question.end) > last
        ):
            problems.append(
                f'an anchor whose window reaches past the data: {anchor}'
            )
        want = oracle.labelled(case, expected, anchor)
        if expected.task == 'ranking':
            want = {e: v[part] for e, v in want.items()}
        want_keyed = {_key(e): v for e, v in want.items()}
        here = (
            rows[rows['__kumo_anchor_time'].map(_at) == anchor]
            if len(rows)
            else rows
        )
        got: dict[tuple[str, Any], Any] = {}
        for entity, label in zip(
            here.get('__kumo_entity_ref_0', []),
            here.get('TARGET', []),
            strict=True,
        ):
            if _key(entity) in got:
                problems.append(f'{entity!r} twice at {anchor.date()}')
            got[_key(entity)] = label
        missing = sorted(set(want_keyed) - set(got), key=repr)
        extra = sorted(set(got) - set(want_keyed), key=repr)
        if missing:
            problems.append(
                f'at {anchor.date()} missing {missing[:6]} of {len(want_keyed)}'
            )
        if extra:
            problems.append(f"at {anchor.date()} not the oracle's: {extra[:6]}")
        wrong = [
            (k[1], want_keyed[k], got[k])
            for k in sorted(set(got) & set(want_keyed), key=repr)
            if not oracle.same(want_keyed[k], got[k])
        ]
        if wrong:
            problems.append(
                f'at {anchor.date()} {len(wrong)} labels differ (entity, want, got): {wrong[:6]}'
            )
    return problems


@pytest.mark.parametrize('case', CASES)
def test_a_generated_case_is_answered_as_the_oracle_says(
    case: Case, tmp_path: Path
):
    outcome = run(case, tmp_path)
    problems = judge(case, outcome)
    route = ''
    try:
        route = oracle.answer(as_stored(case)).describe()
    except oracle.NoAnswer as no:
        route = str(no)
    assert not problems, (
        f'{case.query}\nsource: {case.source}\noracle: {route}\n'
        + '\n'.join(problems)
    )


# --- saved cases ---------------------------------------------------------------


def _typed(value: Any) -> Any:
    """A label or entity as JSON naming its type, so a reader keeps it."""
    if isinstance(value, oracle.OneOf):
        return {'one_of': [_typed(v) for v in sorted(value.values, key=repr)]}
    if isinstance(value, list):
        return [_typed(v) for v in value]
    if isinstance(value, Decimal):
        return {'type': 'decimal', 'value': str(value)}
    return {'type': oracle._kind(value), 'value': value}


def saved(case: Case, scratch: Path) -> dict[str, Any]:
    """The case as its file holds it: what to ask, and what the answer
    must be, read on frames."""
    grown = case.grown
    out: dict[str, Any] = {
        'name': case.name,
        'query': case.query,
        'settings': {k: str(v) for k, v in case.settings().items()},
        'tables': sorted(grown.tables),
        'keys': {
            t: k if isinstance(k, list) else [k] for t, k in grown.keys.items()
        },
        'times': grown.times,
        'links': [
            [r.source_table, r.source_column, r.target_table, r.target_column]
            for r in grown.links
        ],
        'stypes': [[t, c, s] for (t, c), s in grown.stypes.items()],
        'indices': [_typed(i) for i in grown.indices],
        'candidates': None
        if grown.candidates is None
        else [_typed(c) for c in grown.candidates],
        'anchor_time': str(PREDICT_AT.date()),
        'context_anchor_time': str(CONTEXT_AT.date()),
    }
    framed = replace(case, source='frames')
    why = known(framed)

    def refused(reason: str) -> dict[str, Any]:
        allowed = entry(reason)
        out['expected'] = {
            'refusal': reason,
            'code': 'INVALID_REQUEST',
            'says': list(allowed.says) if allowed else [],
            'one_of': list(allowed.one_of) if allowed else [],
        }
        if why:
            out['known'] = why
        return out

    try:
        expected = oracle.answer(framed)
    except oracle.NoAnswer as no:
        return refused(no.reason)
    outcome = run(framed, scratch, 'frames')
    if why or judge(framed, outcome):
        out['known'] = why or 'differs from the oracle on frames'
        out['expected'] = {'task': expected.task}
        return out
    if outcome.request is None:
        # Refused as the register allows where no example exists.
        return refused('no-context')
    parts = outcome.request.parts or (outcome.request,)
    labels = []
    for index, part in enumerate(parts):
        rows = pd.concat(
            [_instances(p, 'context') for p in part.payloads or ()],
            ignore_index=True,
        )
        anchors = (
            sorted({_at(a) for a in rows['__kumo_anchor_time']})
            if len(rows)
            else []
        )
        each = {}
        for anchor in anchors:
            want = oracle.labelled(framed, expected, anchor)
            if expected.task == 'ranking':
                want = {e: v[index] for e, v in want.items()}
            each[str(anchor.date())] = [
                [_typed(e), _typed(v)]
                for e, v in sorted(want.items(), key=repr)
            ]
        labels.append(each)
    out['expected'] = {'task': expected.task, 'labels': labels}
    return out


def tables_bytes(case: Case) -> tuple[bytes, dict[str, list[int]]]:
    """The case's tables as Arrow IPC streams one after another, and where
    each one starts and how long it is."""
    out = bytearray()
    spans = {}
    for name in sorted(case.grown.tables):
        table = arrow(case.grown.tables[name])
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        data = sink.getvalue().to_pybytes()
        spans[name] = [len(out), len(data)]
        out += data
    return bytes(out), spans


#: The cases saved: one seed's, whatever `SDM_GENERATED_SEEDS` asks.
SAVED_CASES = [pytest.param(case, id=case.name) for case in cases(range(1))]


def stem(name: str) -> str:
    """The file name of the case `name`: the first 16 hex digits of the
    SHA-256 of its name, short and stable."""
    return hashlib.sha256(name.encode()).hexdigest()[:16]


@pytest.mark.parametrize('case', SAVED_CASES)
def test_a_saved_case_is_the_generated_one(case: Case, tmp_path: Path):
    """Each case file is what the generator and the oracle give now, so
    Java replays the cases Python runs: `<stem>.json`, the case's name,
    what to ask and what the answer must be, and `<stem>.arrows`, its
    tables (`stem`: a case's name is too long for a file name on
    Windows)."""
    data, spans = tables_bytes(case)
    held = saved(case, tmp_path)
    held['spans'] = spans
    text = json.dumps(held, indent=1, sort_keys=True) + '\n'
    question, tables = (
        SAVED / f'{stem(case.name)}.json',
        SAVED / f'{stem(case.name)}.arrows',
    )
    if os.environ.get('SDM_WRITE_GENERATED_CASES'):
        SAVED.mkdir(parents=True, exist_ok=True)
        question.write_text(text)
        tables.write_bytes(data)
        return
    # The IPC bytes, and so the spans, differ between pyarrow versions;
    # the tables they hold do not.
    assert question.exists(), f'{question.name} is missing'
    on_file = json.loads(question.read_text())
    spans_on_file = on_file.pop('spans')
    held.pop('spans')
    assert on_file == json.loads(json.dumps(held)), (
        f'{question.name} differs from the generated case: write the cases '
        'again with SDM_WRITE_GENERATED_CASES=1'
    )
    assert sorted(spans_on_file) == sorted(case.grown.tables), tables.name
    stream = tables.read_bytes()
    for name, (start, length) in spans_on_file.items():
        read = _comparable(
            pa.ipc.open_stream(stream[start : start + length]).read_all()
        )
        want = _comparable(arrow(case.grown.tables[name]))
        assert read.schema.equals(want.schema), f'{tables.name}: {name}'
        assert read.equals(want), f'{tables.name}: {name}'


def _comparable(table: pa.Table) -> pa.Table:
    """`table` with the storage choices pandas versions differ on made
    alike: pandas 2 gives `string` and nanosecond times, pandas 3
    `large_string` and microsecond times, for the same values."""
    fields = []
    for field in table.schema:
        kind = field.type
        if pa.types.is_large_string(kind):
            kind = pa.string()
        elif pa.types.is_timestamp(kind):
            kind = pa.timestamp('us', kind.tz)
        fields.append(pa.field(field.name, kind, field.nullable))
    return table.cast(pa.schema(fields))


def test_the_saved_cases_are_listed():
    """`cases.txt` lists every saved case, `<stem> <name>` a line, and no
    file is left of a case no longer generated."""
    names = [stem(param.values[0].name) for param in SAVED_CASES]
    listed = SAVED / 'cases.txt'
    index = ''.join(
        f'{stem(param.values[0].name)} {param.values[0].name}\n'
        for param in SAVED_CASES
    )
    if os.environ.get('SDM_WRITE_GENERATED_CASES'):
        SAVED.mkdir(parents=True, exist_ok=True)
        listed.write_text(index)
    assert listed.read_text() == index
    held = {p.stem for p in SAVED.iterdir() if p.suffix in ('.json', '.arrows')}
    assert held == set(names), sorted(held ^ set(names))[:5]
