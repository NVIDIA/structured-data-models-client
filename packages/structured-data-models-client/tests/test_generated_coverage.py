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
import re
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from textwrap import indent
from typing import Any

import generated_oracle as oracle
import pandas as pd
import pyarrow as pa
import pytest
from generated_cases import ANCHOR, Case, cases
from generated_refusals import entry
from generated_sources import arrow, opened, stored

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

SAVED = Path(__file__).parent / 'data' / 'generated_cases'
#: The sentences no context example is refused with: none had a label,
#: with or without an entity filter, or the generic one.
NO_CONTEXT = ('context_too_restrictive', 'no_label', 'no_label_filtered')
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


def _refusal(case: Case) -> str | None:
    """The rule the oracle refuses `case` by, or None where it answers."""
    try:
        oracle.answer(as_stored(case), context_anchor=CONTEXT_AT)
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


#: A report of a link's rows that reach no parent: the child, its rows
#: with no value, and its rows matching no row of the parent. Each count
#: is said only where it is not 0; the parent only with the unmatched.
UNLINKED = re.compile(
    r'\[UNLINKED_ROWS\] (?P<child>.+?): '
    r'(?:(?P<missing>[\d,]+) rows? (?:has|have) no value)?(?: and )?'
    r'(?:(?P<unmatched>[\d,]+) rows? match(?:es)? no row of (?P<parent>.+?))?'
    r'\. (?:This row counts|These rows count) for no entity\.'
)


def _count(said: str | None) -> int:
    """A count as the report writes it, or 0 where it says none."""
    return int(said.replace(',', '')) if said else 0


#: What the generator found and is not fixed yet; the first entry that
#: applies marks the case. Strict: a case that starts passing fails the
#: run until its entry is removed, so the list never outlives the fix. A
#: plan item is owner-approved behaviour not built yet
#: (`generated-coverage.md`, Order 3).
KNOWN: list[Known] = []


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
        expected: oracle.Answer | None = oracle.answer(
            looked, context_anchor=CONTEXT_AT
        )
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
            and getattr(outcome.error, '_sentence', None) in NO_CONTEXT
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
        if sentence not in (
            allowed.sentence,
            *allowed.other_sentences,
        ) and not (allowed.reason == 'no-context' and sentence in NO_CONTEXT):
            problems.append(
                f'refused as {sentence!r}, the register says {allowed.sentence!r}: {text}'
            )
        missing = allowed.missing(text)
        if missing:
            problems.append(f'the refusal does not say {missing}: {text}')
        return problems
    if expected is None:
        return [*problems, f'answered where the oracle refuses: {reason}']
    reported = {}
    for said in outcome.said:
        for found in UNLINKED.finditer(said):
            reported[(found['child'], found['parent'])] = (
                _count(found['missing']),
                _count(found['unmatched']),
            )
    # The report names the parent only where some row matches none of it.
    want_reports = {
        (child, parent if unmatched else None): (missing, unmatched)
        for (child, parent), (missing, unmatched) in oracle.unlinked(
            looked, expected
        ).items()
    }
    if reported != want_reports:
        problems.append(f'reports {reported}, the oracle counts {want_reports}')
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
    """Each case is answered as the oracle says, its unlinked rows reported
    as the oracle counts them, or refused as the register allows.

    Assumptions:
    - The case runs on the source it names.
    """
    outcome = run(case, tmp_path)
    problems = judge(case, outcome)
    route = ''
    try:
        route = oracle.answer(
            as_stored(case), context_anchor=CONTEXT_AT
        ).describe()
    except oracle.NoAnswer as no:
        route = str(no)
    assert not problems, (
        f'{case.query}\nsource: {case.source}\noracle: {route}\n'
        + '\n'.join(problems)
    )


@pytest.mark.parametrize(
    'case',
    [
        param
        for param in CASES
        if param.values[0].name.endswith('-complete')
        or (
            param.values[0].source == 'custom'
            and param.values[0].question.target == 'SUM'
        )
    ],
)
def test_complete_and_incomplete_paths_on_a_partial_source(case, tmp_path):
    """Scan fallback with partial filter support, shuffled batches and
    extra source rows: the same independent expected labels/refusals.

    Assumptions:
    - The partner source declares `IN` and `COMPARE` and applies neither.
    """
    case = replace(case, source='partner')
    problems = judge(case, run(case, tmp_path))
    assert not problems, f'{case.query}: ' + '; '.join(problems)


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


def _saved_link(link: Relationship) -> list[Any]:
    """A link as its file holds it: `[source_table, source_column,
    target_table, target_column]`, or for a link of several columns
    `[source_table, {source: target, ...}, target_table]`."""
    if isinstance(link.source_column, Mapping):
        return [link.source_table, dict(link.source_column), link.target_table]
    return [
        link.source_table,
        link.source_column,
        link.target_table,
        link.target_column,
    ]


def _saved_input(case: Case) -> dict[str, Any]:
    grown = case.grown
    out: dict[str, Any] = {
        'name': case.name,
        'query': case.query,
        'settings': {k: str(v) for k, v in case.settings().items()},
        'tables': sorted(grown.tables),
        'keys': {
            t: list(k) if isinstance(k, tuple) else [k]
            for t, k in grown.keys.items()
        },
        'times': grown.times,
        'links': [_saved_link(r) for r in grown.links],
        'stypes': [[t, c, s] for (t, c), s in grown.stypes.items()],
        'indices': [_typed(i) for i in grown.indices],
        'candidates': None
        if grown.candidates is None
        else [_typed(c) for c in grown.candidates],
        'anchor_time': str(PREDICT_AT.date()),
        'context_anchor_time': str(CONTEXT_AT.date()),
    }
    return out


def saved(case: Case, scratch: Path) -> dict[str, Any]:
    """The case as its file holds it: what to ask, and what the answer
    must be, read on frames."""
    out = _saved_input(case)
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
        expected = oracle.answer(framed, context_anchor=CONTEXT_AT)
    except oracle.NoAnswer as no:
        return refused(no.reason)
    outcome = run(framed, scratch, 'frames')
    if why:
        out['known'] = why
        out['expected'] = {'task': expected.task}
        return out
    # Regeneration must not convert a new SDK regression into a saved case
    # Java silently skips. Only an explicit KNOWN entry permits that.
    problems = judge(framed, outcome)
    assert not problems, f'{case.name}: ' + '; '.join(problems)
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


def _unique_saved_cases(generated: Iterable[Case]) -> list[Case]:
    """Java replays frames and Sources itself, so source-only copies add no coverage."""
    seen = set()
    kept = []
    for case in sorted(generated, key=lambda c: (c.source != 'frames', c.name)):
        question = _saved_input(case)
        question.pop('name')
        question['settings'].pop('source')
        data, _ = tables_bytes(case)
        key = (json.dumps(question, sort_keys=True), data)
        if key not in seen:
            seen.add(key)
            kept.append(case)
    return kept


def _saved_text(held: dict[str, Any]) -> str:
    """Keep each typed entity/label pair on one line."""
    text = json.dumps(held, indent=1, sort_keys=True)
    padding = ' ' * 5
    for part in held.get('expected', {}).get('labels', []):
        for pairs in part.values():
            for pair in pairs:
                expanded = indent(
                    json.dumps(pair, indent=1, sort_keys=True), padding
                )
                text = text.replace(
                    expanded, padding + json.dumps(pair, sort_keys=True)
                )
    return text + '\n'


@pytest.mark.parametrize(
    'changed',
    [
        'query',
        'keys',
        'times',
        'links',
        'stypes',
        'indices',
        'candidates',
        'rows',
    ],
)
def test_saved_cases_keep_distinct_inputs(changed):
    original = replace(next(cases(range(1))), name='original')
    duplicate = replace(original, source='custom', name='duplicate')
    grown = original.grown
    if changed == 'query':
        variant = replace(
            original, question=replace(original.question, target='COUNT')
        )
    else:
        options = {
            'keys': {**grown.keys, 'facts': ('fid', 'flag')},
            'times': {},
            'links': grown.links[:-1],
            'stypes': {('facts', 'value'): 'categorical'},
            'indices': list(reversed(grown.indices)),
            'candidates': [1, 2],
        }
        if changed == 'rows':
            tables = {
                name: frame.copy() for name, frame in grown.tables.items()
            }
            tables['facts'].loc[0, 'value'] = 123.5
            changes = {'tables': tables}
        else:
            changes = {changed: options[changed]}
        variant = replace(original, grown=replace(grown, **changes))
    variant = replace(variant, name='changed')
    kept = _unique_saved_cases([duplicate, variant, original])
    assert {case.name for case in kept} == {'original', 'changed'}


SAVED_CASES = [
    pytest.param(case, id=case.name)
    for case in _unique_saved_cases(cases(range(1)))
]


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
    Windows).

    Assumptions:
    - The answer is read on frames, and judged as the generated case is.
    """
    data, spans = tables_bytes(case)
    held = saved(case, tmp_path)
    held['spans'] = spans
    question, tables = (
        SAVED / f'{stem(case.name)}.json',
        SAVED / f'{stem(case.name)}.arrows',
    )
    if os.environ.get('SDM_WRITE_GENERATED_CASES'):
        SAVED.mkdir(parents=True, exist_ok=True)
        if question.exists() and tables.exists():
            previous = json.loads(question.read_text())['spans']
            stream = tables.read_bytes()
            if _same_tables(case, stream, previous):
                # A pyarrow/pandas metadata change alone need not rewrite
                # unchanged tables or their byte offsets in every fixture.
                data, held['spans'] = stream, previous
        question.write_text(_saved_text(held))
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


def _same_tables(
    case: Case, stream: bytes, spans: dict[str, list[int]]
) -> bool:
    if sorted(spans) != sorted(case.grown.tables):
        return False
    for name, (start, length) in spans.items():
        read = _comparable(
            pa.ipc.open_stream(stream[start : start + length]).read_all()
        )
        want = _comparable(arrow(case.grown.tables[name]))
        if not read.schema.equals(want.schema) or not read.equals(want):
            return False
    return True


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
