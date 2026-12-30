# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a relational query without materializing or running a prediction."""

from __future__ import annotations

import codecs
import json
import os
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from importlib.resources import files
from typing import Any, Literal
from urllib.parse import urlsplit

import requests
from pydantic import BaseModel, TypeAdapter, ValidationError
from urllib3.exceptions import InvalidHeader
from urllib3.util.retry import Retry

from sdm_client._explore import explore
from sdm_client.core.transport import _timed_out
from sdm_client.errors import StructuredDataError
from sdm_client.query import PredictiveQuery
from sdm_client.schema import (
    Schema,
    _as_key_tuple,
    _columns_text,
    composite_links_of,
)
from sdm_client.validation import (
    QueryColumn,
    QueryExpression,
    QueryValidationResult,
)


def _load_prompts() -> dict[str, str]:
    text = (
        files('sdm_client')
        .joinpath('assets', 'text2pql.md')
        .read_text(encoding='utf-8')
    )
    sections = (part.split('\n', 1) for part in text.split('## ')[1:])
    return {key: '\n' + value.strip() + '\n' for key, value in sections}


_prompts = _load_prompts()
_SCREEN = _prompts['SCREEN']

_MEASURE = _prompts['MEASURE']

_RANK_TARGET = _prompts['RANK_TARGET']

_COUNT_UNIT = _prompts['COUNT_UNIT']

_EVENT_ROLE = _prompts['EVENT_ROLE']

_ROLES = _prompts['ROLES']

_ROLE_EVIDENCE = _prompts['ROLE_EVIDENCE']

_SERIES_OUTPUT = _prompts['SERIES_OUTPUT']

_DRAFT = _prompts['DRAFT']

_FILTER_SPELLING = _prompts['FILTER_SPELLING']

_TOOL = _FILTER_SPELLING + _prompts['TOOL']


def _skill() -> str:
    return (
        files('sdm_client')
        .joinpath('assets', 'sdm-relational.md')
        .read_text(encoding='utf-8')
    )


_Turns = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _Conversation:
    question: str
    context: str | None
    max_steps: int
    turns: _Turns


@dataclass(frozen=True)
class Text2PQLResult:
    """Only ready results contain a validated query. Token usage may be unavailable."""

    status: Literal['ready', 'clarify', 'unsupported', 'failed']
    message: str
    query: PredictiveQuery | None
    calls: int
    lookups: tuple[str, ...]
    rows_read: int
    validation_errors: int
    tokens: int | None
    _conversation: _Conversation | None = field(
        init=False, default=None, repr=False, compare=False
    )

    def clarify(self, user_answer: str, schema: Schema) -> Text2PQLResult:
        """Answer this result's clarification and return a fresh, checked result.

        The SDK keeps the conversation, business context and per-call step
        limit. It reads and validates against the schema supplied here.
        """
        prior = self._conversation
        if self.status != 'clarify' or prior is None:
            raise StructuredDataError(
                'Use clarify() on a clarification returned by Text2PQL.',
                code='INVALID_REQUEST',
            )
        if not isinstance(user_answer, str) or not user_answer.strip():
            raise StructuredDataError(
                'Provide a non-empty text answer.', code='INVALID_REQUEST'
            )
        return generate(
            prior.question,
            schema,
            context=prior.context,
            max_steps=prior.max_steps,
            turns=(*prior.turns, (self.message, user_answer)),
        )


class _Action(BaseModel, extra='forbid', strict=True):
    pass


_AGGREGATES = {
    'SUM',
    'AVG',
    'MIN',
    'MAX',
    'COUNT',
    'COUNT_DISTINCT',
    'LIST_DISTINCT',
    'FIRST',
    'LAST',
}


def _cites(text: str, phrase: str) -> bool:
    """Do not accept a short code embedded in an unrelated word."""
    if not phrase.strip():
        return False
    start = r'(?<!\w)' if phrase[0].isalnum() else ''
    end = r'(?!\w)' if phrase[-1].isalnum() else ''
    return re.search(start + re.escape(phrase) + end, text) is not None


_BUDGET_MESSAGE = (
    "I couldn't verify a prediction query within the call limit. "
    'Try specifying the metric, what to group by and the time period.'
)
_COUNT_QUESTION = 'Should I count rows or sum the values in the column?'
_PERIOD_QUESTION = 'What time period should the prediction cover?'
_CADENCE_QUESTION = (
    'Do you want one total or a separate prediction for each interval?'
)
_GROUP_QUESTION = 'Which column should define each prediction group?'
# A duration sets the horizon. A recurring frequency alone leaves it open.
_ONES = 'one two three four five six seven eight nine'.split()
_TEENS = 'ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
_TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()
_NUMBERS = {word: n for n, word in enumerate(_ONES + _TEENS, 1)}
_NUMBERS.update({word: 10 * n for n, word in enumerate(_TENS, 2)}, a=1, an=1)
_COUNT = rf'(?:\d+|(?:{"|".join(_TENS)})[ -](?:{"|".join(_ONES)})|{"|".join(_NUMBERS)})'
_PERIOD = re.compile(
    r'\b(?<!\d[.,])(?<!every )(?<!each )(?<!per )'
    r'(?:(?:for|over|in|during|within)\s+)?(?:the\s+)?'
    r'(?<!last )(?<!past )(?<!previous )(?:(?P<relative>fortnight)|'
    rf'(?:(?:next|coming|following|upcoming)(?:[ -]+(?P<count>{_COUNT}))?|(?P<size>{_COUNT}))[ -]*'
    r'(?P<unit>second|minute|hour|day|week|month|quarter|year)s?)\b',
    re.IGNORECASE,
)
_SHIFTED = re.compile(
    r'\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|quarters?|years?)\s+'
    r'(?:after|before|starting|from (?:next|this|the next)|and (?:a )?half)\b'
    r'|\bhalf (?:a |an )?(?:second|minute|hour|day|week|month|quarter|year)\b',
    re.IGNORECASE,
)
# Calendar months cannot be converted to a fixed number of days.
_SECONDS = {
    'second': 1,
    'minute': 60,
    'hour': 3600,
    'day': 86400,
    'week': 604800,
}
_MONTHS = {'month': 1, 'quarter': 3, 'year': 12}
_CADENCE = re.compile(
    r'\b(?:(?P<frequency>hourly|daily|weekly|monthly|quarterly|yearly)|'
    r'(?:per|every|each|by)\s+'
    rf'(?:(?:of (?:the )?next {_COUNT}|(?P<count>{_COUNT}))\s+)?'
    r'(?P<unit>second|minute|hour|day|week|month|quarter|year)s?)\b',
    re.IGNORECASE,
)


def _duration(count: int, unit: str) -> tuple[int, int]:
    return count * _MONTHS.get(unit, 0), count * _SECONDS.get(unit, 0)


def _number(count: str) -> int:
    if count.isdecimal():
        return int(count) if len(count) <= 9 else 0
    return sum(_NUMBERS[word] for word in re.split('[ -]', count))


def _interval(match: re.Match[str]) -> tuple[int, int]:
    fields = match.groupdict()
    if fields.get('relative'):
        return _duration(14, 'day')
    frequency = fields.get('frequency')
    if frequency:
        return _duration(
            1, 'day' if frequency == 'daily' else frequency.removesuffix('ly')
        )
    count = fields.get('count') or fields.get('size') or 'one'
    return _duration(_number(count), fields['unit'])


def _check_window(
    facts: QueryValidationResult, series: str | None, horizon: tuple[int, int]
) -> None:
    """Compare requested and validated durations, retaining calendar units."""
    window = _metric(facts).window
    if window is None:
        raise StructuredDataError(
            'A prediction window is required.', code='INVALID_REQUEST'
        )
    unit = window.unit.rstrip('s')
    width = window.end
    if (
        window.start != 0
        or width <= 0
        or _duration(width * (facts.forecast_steps or 1), unit) != horizon
    ):
        raise StructuredDataError(
            'Use the requested time period. Check the start, duration and number of steps.',
            code='INVALID_REQUEST',
        )
    if series:
        cadence = _CADENCE.search(series.casefold())
        if not cadence or _duration(width, unit) != _interval(cadence):
            raise StructuredDataError(
                'Each forecast step must match the requested frequency.',
                code='INVALID_REQUEST',
            )


def _has_cadence(question: str, groups: Sequence[str]) -> bool:
    """Frequency words in the name of a grouping field do not request a series."""
    # Keep identifiers intact. Splitting "weekly_reports" invents a cadence.
    text = re.sub(r'\b\w+\.\w+\b', ' ', _without_literals(question)).casefold()
    for group in groups:
        label = _words(group.partition('.')[2])
        if ' ' in label and _CADENCE.search(label):
            text = re.sub(
                rf'\b(?:per|by|each)\s+{re.escape(label)}(?!\w)',
                ' ',
                text,
            )
    return bool(_CADENCE.search(text))


_LITERAL = re.compile(
    r"""(?<!\w)'[^'\n]*'(?!\w)|"[^"\n]*"|“[^”\n]*”|(?<!\w)‘[^’\n]*’(?!\w)"""
)


def _without_literals(text: str) -> str:
    """Keep identifiers, but don't mistake quoted filter values for field names."""
    return _LITERAL.sub(' ', text)


def _period_source(task: dict[str, Any]) -> str:
    """The latest user-supplied duration supersedes earlier windows."""
    for turn in reversed(task.get('clarifications', ())):
        answer = _without_literals(turn['answer'])
        if _PERIOD.search(answer):
            return answer
    question = _without_literals(task['question'])
    if _PERIOD.search(question):
        return question
    return _without_literals(task.get('context', ''))


def _ranking_sizes(question: str) -> set[int]:
    """Exclude durations and prefer an explicit top k over other numbers."""
    text = _PERIOD.sub(' ', _without_literals(question).casefold())
    text = re.sub(r'(?<=\d),(?=\d{3}\b)', '', text)
    number = rf'\b(?<!\d\.){_COUNT}\b(?!\.\d|\s*%)'
    counts = re.findall(rf'\btop[ -]+({number})', text) or re.findall(
        number, text
    )
    return {_number(n) for n in counts if n not in ('a', 'an')}


def _words(value: str) -> str:
    """Allow spaces in place of underscores and camel case boundaries."""
    split = re.sub(r'([a-z])([A-Z])', r'\1 \2', value)
    return ' '.join(split.casefold().replace('_', ' ').split())


def _mentions_attribute(text: str, column: str, *, group: bool = False) -> bool:
    text = _without_literals(text)
    name = _words(column)
    if group:
        name = re.sub(r' (id|key)$', '', name)
    return _cites(text.casefold(), column.casefold()) or _cites(
        _words(text), name
    )


def _clarification(task: dict[str, Any], prompt: str) -> str:
    for turn in reversed(task.get('clarifications', ())):
        if turn['prompt'] == prompt:
            return turn['answer'].strip().rstrip('.?!').casefold()
    return ''


class _Plan(_Action):
    action: Literal['plan']
    target: str
    aggregate: str | None
    group_by: list[str]
    filters: dict[str, str]
    series: str | None = None
    top_k: int | None = None
    comparison: str | None = None

    def check(
        self,
        schema: Schema,
        columns: set[str],
        question: str,
    ) -> None:
        if (
            not self.group_by
            or any(
                c.count('.') != 1
                for c in (*self.group_by, *self.filters, self.target)
            )
            or not set(self.group_by) <= columns
            or not self.filters.keys() <= columns
            or len(set(self.group_by)) != len(self.group_by)
        ):
            raise ValueError('Invalid grouping or filters')
        for name in {g.partition('.')[0] for g in self.group_by}:
            keys = _as_key_tuple(schema[name].primary_key)
            parts = [f'{name}.{k}' for k in keys]
            if (
                len(keys) > 1
                and set(parts) == set(self.group_by)
                and self.group_by != parts
            ):
                raise ValueError(
                    'Keep the complete composite primary key in declared order.'
                )
        if self.aggregate:
            self._check_population(schema, question)
        if self.series is not None and (
            not self.aggregate or not _cites(question, self.series)
        ):
            raise ValueError(
                'Quote the exact request for repeated predictions or omit series.'
            )
        if (self.aggregate or '').upper() == 'LIST_DISTINCT':
            if not self.top_k or self.top_k not in _ranking_sizes(question):
                raise ValueError(
                    'Use the requested list size for top_k or ask how many results to rank.'
                )
        elif self.top_k is not None:
            raise ValueError('Only LIST_DISTINCT accepts top_k.')
        if any(not _cites(question, text) for text in self.filters.values()):
            raise ValueError(
                'Quote only the text of the question for each required filter, including the name of a defined metric. Omit unrequested conditions.'
            )
        # A plan can cite the delimiters along with the stored value.
        for name, term in self.filters.items():
            if (
                len(term) > 2
                and _LITERAL.fullmatch(term)
                and not _quoted(question, term)
            ):
                self.filters[name] = term[1:-1]
        if self.aggregate is None:
            if self.filters:
                raise ValueError('Static targets cannot have event filters.')
        elif self.aggregate.upper() not in _AGGREGATES:
            raise ValueError(
                'Use a supported aggregation name without arguments.'
            )
        if self.target not in columns:
            table, _, col = self.target.partition('.')
            if (
                col != '*'
                or (self.aggregate or '').upper() != 'COUNT'
                or not any(c.startswith(table + '.') for c in columns)
            ):
                raise ValueError('Unknown measure')

    def count_conflict(self, schema: Schema, task: dict[str, Any]) -> bool:
        """Even an independent unit check can confuse a stored total with a row count."""
        for turn in reversed(task.get('clarifications', [])):
            if turn['prompt'] == _COUNT_QUESTION and re.fullmatch(
                r'(?:count )?(?:individual )?(?:rows|records)[.!]?',
                turn['answer'].strip().casefold(),
            ):
                return (self.aggregate or '').upper() != 'COUNT'
        if (self.aggregate or '').upper() != 'COUNT':
            return False
        event = self.target.partition('.')[0]
        text = _without_literals(task['question'])
        fields = {c.casefold() for c in schema[event].columns}
        for total in re.finditer(
            r'\b(?:sum|total)(?:\s+of)?(?:\s+the)?\s+(?:(\w+)\.)?(\w+)',
            text,
            re.IGNORECASE,
        ):
            if total[1] and total[1].casefold() != event.casefold():
                continue
            if total[2].casefold() in fields:
                return True
            label = _words(text[total.start(2) :])
            if any(
                label.startswith(field)
                and (
                    len(label) == len(field) or not label[len(field)].isalnum()
                )
                for field in map(_words, schema[event].columns)
                if field
            ):
                return True
        return False

    def table_question(self, task: dict[str, Any]) -> str | None:
        """Identical metadata does not make tables interchangeable."""
        used = {
            field.partition('.')[0]
            for field in (self.target, *self.group_by, *self.filters)
        }
        # A reply can resolve an earlier choice between tables.
        replies = reversed(task.get('clarifications', ()))
        evidence = [turn['answer'] for turn in replies]
        evidence.extend([task['question'], task.get('context', '')])
        for table in task['tables']:
            names = table['names']
            if len(names) == 1 or used.isdisjoint(names):
                continue
            for text in evidence:
                question = _without_literals(text).casefold()
                named = [
                    name for name in names if _cites(question, name.casefold())
                ]
                if named:
                    break
            if len(named) != 1:
                if self.target.partition('.')[0] not in names:
                    continue
                if len(names) <= 4:
                    return f'Which table should I use, {" or ".join(names)}?'
                return 'Which table should supply the data for this prediction?'
            if used.intersection(names) != set(named):
                raise ValueError(
                    f'Use the named table {named[0]} consistently. '
                    'The other tables with these columns have different rows.'
                )
        return None

    def _check_population(self, schema: Schema, question: str) -> None:
        """A child key omits parents without events and can include orphan IDs."""
        table = self.group_by[0].partition('.')[0]
        if any(g.partition('.')[0] != table for g in self.group_by):
            return
        columns = frozenset(g.partition('.')[2] for g in self.group_by)
        if columns == frozenset(_as_key_tuple(schema[table].primary_key)):
            return
        key = (
            next(iter(columns))
            if len(columns) == 1
            else _composite_keys(schema).get((table, columns))
        )
        if not key:
            return
        field = f'{table}.{key}'
        parent = _link_targets(schema, [field]).get(field)
        if not parent:
            return
        # A qualified key used to name a relationship is not a grouping request.
        explicit = (
            r'\b(?:per|by|for each)\s+(?:observed values? of\s+|(?:distinct\s+)?'
            + re.escape(field)
            + r'(?!\w))'
        )
        if not re.search(explicit, _without_literals(question), re.IGNORECASE):
            raise ValueError(
                f'{field} only covers observed values. For each entity use the primary key of '
                f'{parent.partition(".")[0]} and use {field} for the relationship. '
                'If the intended population is unclear, ask which groups to include.'
            )

    def _combined_group(
        self, schema: Schema, first: str, second: str
    ) -> str | None:
        """A phrase can name one stored attribute or a pair of dimensions."""
        table = self.group_by[0].partition('.')[0]
        fields = schema[table].columns
        if not {first, second} <= {c.casefold() for c in fields}:
            return None
        label = f'{first} and {second}'
        return next((c for c in fields if _words(c) == label), None)

    def grouping_question(
        self, task: dict[str, Any], columns: set[str], schema: Schema
    ) -> str | None:
        """Catch a dropped or replaced group when the user names a column."""
        if len(self.group_by) == 1:
            table, _, column = self.group_by[0].partition('.')
            if (
                schema[table].primary_key != column
                and not _mentions_attribute(
                    task['question'], column, group=True
                )
                and not _mentions_attribute(
                    task.get('context', ''), column, group=True
                )
                and not _link_targets(schema, self.group_by)
            ):
                return _GROUP_QUESTION
        elif self.aggregate:
            # A unit in the measure name is not a second grouping request.
            measure = _words(self.target.partition('.')[2])
            text = _words(_without_literals(task['question']))
            outside = re.sub(
                r'(?<!\w)' + re.escape(measure) + r'(?!\w)', ' ', text
            )
            if outside != text:
                for group in self.group_by:
                    label = re.sub(
                        r' (id|key)$', '', _words(group.partition('.')[2])
                    )
                    if _cites(measure, label) and not _cites(outside, label):
                        return _GROUP_QUESTION
        # With a separate "for each" clause, an event date introduced by
        # "by" can describe the clock. Never silently add it as a dimension.
        clocks = set()
        text = _without_literals(task['question']).casefold()
        if self.aggregate and re.search(r'\bfor each\b', text):
            for name, metadata in schema.tables.items():
                for date in (
                    metadata.time_column,
                    *metadata.later_time_columns,
                ):
                    if not date:
                        continue
                    field = f'{name}.{date}'
                    if re.search(
                        r'(?<!group )\bby\s+'
                        + re.escape(field.casefold())
                        + r'\b',
                        text,
                    ):
                        prompt = f'Should {field} define the time window or a separate group?'
                        answer = _clarification(task, prompt)
                        separate = answer in (
                            'a separate group',
                            'separate group',
                            'group',
                            'separate',
                        )
                        clock = answer in (
                            '',
                            'the time window',
                            'time window',
                            'window',
                            'clock',
                        )
                        if separate != (field in self.group_by) or not (
                            separate or clock
                        ):
                            return prompt
                        clocks.add(field)
        pattern = re.compile(
            r'\b(per|by|for each)\s+(\w+(?:\.\w+)?)'
            r'(?:\s+(and|or)\s+(\w+(?:\.\w+)?))?'
            r'(?=[.,?!]|$|\s+(?:in|for|over|during|next|with|where|together)\b)'
        )
        # A later clarification can replace the original grouping.
        for line in reversed(task['question'].splitlines()):
            matches = pattern.findall(_without_literals(line).casefold())
            if matches:
                break
        else:
            return None

        for cue, first, conjunction, second in matches:
            labels = [first, second] if second else [first]
            if conjunction == 'and':
                combined = self._combined_group(schema, first, second)
                if combined:
                    prompt = (
                        f'Should I use the combined column {combined} '
                        f'or group by {first} and {second} separately?'
                    )
                    answer = _clarification(task, prompt)
                    if answer in ('combined', combined.casefold()):
                        labels = [combined.casefold()]
                    elif answer not in (
                        'separate',
                        'separately',
                        'separate columns',
                    ):
                        return prompt
                    table = self.group_by[0].partition('.')[0]
                    if [c.casefold() for c in self.group_by] != [
                        f'{table.casefold()}.{name}' for name in labels
                    ]:
                        return prompt
                    continue
            for turn in reversed(task.get('clarifications', ())):
                prompt = turn['prompt']
                if prompt != _GROUP_QUESTION and not all(
                    _cites(prompt.casefold(), name.rpartition('.')[2])
                    for name in labels
                ):
                    continue
                reply = turn['answer'].strip().rstrip('.?!').casefold()
                chosen = [
                    name
                    for name in labels
                    if reply in (name, name.rpartition('.')[2])
                ]
                if len(chosen) == 1:
                    labels = chosen
                    break
            for label in labels:
                names = [
                    name
                    for name in columns
                    if label == name.casefold()
                    or label == name.partition('.')[2].casefold()
                ]
                if len(names) != 1 or names[0] in self.group_by:
                    continue
                name = names[0]
                if cue == 'by' and (name == self.target or name in clocks):
                    continue
                if any(
                    name == f'{link.source_table}.{link.source_column}'
                    and self.group_by
                    == [f'{link.target_table}.{link.target_column}']
                    for link in schema.link_report().links
                ):
                    continue
                return _GROUP_QUESTION
        return None


class _Measure(_Action):
    requested: str
    available: str
    field: str | None
    basis: str = ''
    comparison: str | None = None

    def grounded(self, question: str, context: str, column: str) -> bool:
        if not _cites(question.casefold(), self.requested.casefold()):
            return False
        if self.basis == 'schema':
            return True
        # The model may wrap the verbatim definition in quotation marks.
        basis = self.basis
        if len(basis) > 1 and basis[0] == basis[-1] == '"':
            basis = basis[1:-1]
        return _mentions_attribute(basis, column) and (
            _cites(question, basis) or _cites(context, basis)
        )


class _Explore(_Action):
    action: Literal['explore']
    table: str
    column: str
    equals: str | None = None


class _Query(_Action):
    action: Literal['query', 'inspect']
    pql: str


class _Stop(_Action):
    action: Literal['clarify', 'unsupported']
    message: str


class _Accept(_Action):
    action: Literal['accept']
    evidence: str = ''
    clock: str | None = None


class _Roles(_Action):
    roles: dict[str, str]
    interval: str | None = None
    clock: str | None = None


class _Revise(_Action):
    action: Literal['revise']
    message: str


_INTENT = TypeAdapter(_Plan | _Stop)
_FIELD = TypeAdapter(_Measure | _Stop)
_ACTION = TypeAdapter(_Explore | _Query | _Stop)
_REVIEW = TypeAdapter(_Accept | _Revise | _Stop)

_REVIEW_PROMPT = _prompts['REVIEW_PROMPT']


def _tables(schema: Schema) -> list[dict[str, Any]]:
    """Share metadata only for tables with identical columns, keys and outgoing links."""
    links: dict[str, list[tuple[str, str, str]]] = {}
    for link in schema.link_report().links:
        links.setdefault(link.source_table, []).append(
            (link.source_column, link.target_table, link.target_column)
        )
    groups: dict[str, dict[str, Any]] = {}
    for name, table in schema.tables.items():
        definition = {
            'columns': {
                col: (meta.dtype, str(meta.stype))
                for col, meta in table.columns.items()
            },
            'primary_key': table.primary_key,
            'time_column': table.time_column,
            'later_time_columns': table.later_time_columns,
            'unique_columns': table.unique_columns,
            'foreign_keys': links.get(name, []),
        }
        group = groups.setdefault(
            json.dumps(definition), {'names': [], **definition}
        )
        group['names'].append(name)
    return list(groups.values())


def _terms(text: str) -> set[str]:
    split = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    return {
        w.rstrip('s')
        for w in re.findall(r'[^\W_]+', split.casefold())
        if len(w) > 1
    }


def _connected_tables(task: dict[str, Any]) -> list[list[str]]:
    """Show connectivity without favoring one direction or role during planning."""
    links: dict[str, set[str]] = defaultdict(set)
    for table in task['tables']:
        for name in table['names']:
            for _, parent, _ in table['foreign_keys']:
                links[name].add(parent)
                links[parent].add(name)
    question = task['question'].casefold()
    named = {n for n in links if _cites(question, n.casefold())}
    groups = []
    while len(named) > 1:
        pending = [next(iter(named))]
        seen: set[str] = set()
        while pending:
            current = pending.pop()
            if current not in seen:
                seen.add(current)
                pending.extend(links[current] - seen)
        group = sorted(named & seen)
        named.difference_update(group)
        if len(group) > 1:
            groups.append(group)
    return sorted(groups)


def _focus_tables(task: dict[str, Any]) -> None:
    """Keep a searchable index of every field when screening large schemas."""
    tables = task['tables']
    if len(tables) <= 8:
        return

    words = _terms(task['question'] + ' ' + task.get('context', ''))

    def score(table: dict[str, Any]) -> tuple[int, int]:
        return (
            len(words & _terms(' '.join(table['names']))),
            len(words & _terms(' '.join(table['columns']))),
        )

    tables.sort(key=score, reverse=True)
    for table in tables[8:]:
        table['columns'] = list(table['columns'])
    task['schema_format'] += (
        ' A columns list gives names only. All fields are available for planning.'
    )


def _messages(
    question: str,
    schema: Schema,
    *,
    tools: bool = True,
    turns: _Turns = (),
    context: str | None = None,
) -> list[dict[str, str]]:
    task: dict[str, Any] = {
        'question': question,
        'response_format': 'One JSON action',
        'schema_format': 'Each name in names is a separate table. Columns give [type, meaning]. Foreign keys give [column, referenced table, referenced column].',
        'tables': _tables(schema),
        'composite_links': composite_links_of(schema),
    }
    if task['composite_links']:
        task['schema_format'] += (
            ' Each composite link pairs the first half of its entries with the second half. '
            'For a linked entity use group_by ["parent.key1","parent.key2"] in primary key order. '
            'Leave the role out of the plan. Only the query action specifies the role '
            'in an explicit path such as "child.(fk1, fk2) -> child.amount".'
        )
    if context:
        task['context'] = context
    if turns:
        task['clarifications'] = [
            {'prompt': prompt, 'answer': answer} for prompt, answer in turns
        ]
    return [
        {
            'role': 'system',
            'content': _skill() + _DRAFT + (_TOOL if tools else ''),
        },
        {'role': 'user', 'content': json.dumps(task, separators=(',', ':'))},
    ]


_TEMPORARY = {408, 429, 500, 502, 503, 504}


def _chat_error(error: requests.RequestException) -> tuple[str, float | None]:
    """Return a safe message and an optional delay for one retry."""
    response = error.response
    if response is None:
        if _timed_out(error):
            return 'The chat request timed out. Please try again.', 0.5
        if isinstance(error, requests.ConnectionError) and not isinstance(
            error,
            (requests.exceptions.SSLError, requests.exceptions.ProxyError),
        ):
            return (
                'Could not connect to the chat endpoint. Please try again.',
                0.5,
            )
        return (
            'Could not connect to the chat endpoint. Check its configuration.',
            None,
        )
    status = response.status_code
    prefix = f'The chat endpoint returned HTTP {status}. '
    if status == 401:
        return prefix + 'Check your API key.', None
    if status == 403:
        return prefix + 'Check your access to this model.', None
    if status not in _TEMPORARY:
        return prefix + 'Check the endpoint and model settings.', None
    message = (
        'The service is busy.'
        if status == 429
        else 'The service is temporarily unavailable.'
    )
    delay = 0.5
    if 'Retry-After' in response.headers:
        try:
            delay = Retry().parse_retry_after(response.headers['Retry-After'])
        except (InvalidHeader, ValueError, OverflowError):
            pass
    return (
        prefix + message + ' Please retry shortly.',
        delay if delay <= 5 else None,
    )


def _completion(
    endpoint: str, headers: dict[str, str], payload: dict[str, Any]
) -> Any:
    with requests.Session() as session:
        session.trust_env = False
        with session.post(
            endpoint,
            headers=headers,
            allow_redirects=False,
            timeout=60,
            stream=True,
            json=payload,
        ) as response:
            if not 200 <= response.status_code < 300:
                raise requests.HTTPError(response=response)
            buf = bytearray()
            for chunk in response.iter_content(8192):
                buf.extend(chunk)
                if len(buf) > 65536:
                    raise ValueError
            return json.loads(buf)


def _chat(messages: list[dict[str, str]]) -> tuple[str, int | None]:
    endpoint = os.getenv('SDM_LLM_ENDPOINT', '')
    model = os.getenv('SDM_LLM_MODEL', '')
    key = os.getenv('SDM_LLM_API_KEY', '')
    try:
        url = urlsplit(endpoint)
        local = url.scheme == 'http' and url.hostname in (
            'localhost',
            '127.0.0.1',
            '::1',
        )
        ok = (
            (url.scheme == 'https' or local)
            and url.hostname
            and url.port != 0
            and url.username is None
            and not url.query
            and not url.fragment
        )
    except ValueError:
        ok = False
    if not ok or not model.strip() or (key and not key.isprintable()):
        raise StructuredDataError(
            'Set SDM_LLM_ENDPOINT to an HTTPS chat completions URL or localhost, SDM_LLM_MODEL and optionally SDM_LLM_API_KEY.',
            code='INVALID_CONFIGURATION',
        )
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    payload = {
        'model': model,
        'messages': messages,
        'temperature': 0,
        'max_tokens': 1536,
        'response_format': {'type': 'json_object'},
    }
    try:
        for attempt in range(2):
            try:
                data = _completion(endpoint, headers, payload)
                break
            except requests.RequestException as exc:
                message, delay = _chat_error(exc)
                if attempt or delay is None:
                    raise StructuredDataError(
                        message, code='TRANSPORT_ERROR'
                    ) from None
                time.sleep(delay)
        content = data['choices'][0]['message']['content']
        usage = (data.get('usage') or {}).get('total_tokens')
        if not isinstance(content, str) or len(content) > 8192:
            raise ValueError
        block = re.fullmatch(
            r'\s*```(?:json)?\s*(\{.*\})\s*```\s*',
            content,
            re.DOTALL | re.IGNORECASE,
        )
        if block:
            content = block[1]
        return content, usage if isinstance(usage, int) and usage >= 0 else None
    except (
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        RecursionError,
    ):
        raise StructuredDataError(
            'The chat endpoint returned an invalid response. Check the model settings.',
            code='TRANSPORT_ERROR',
        ) from None


# Keep names and string literals intact when comparing an already validated
# query to the plan. Syntax and graph semantics belong to the native validator.
_TOKEN = re.compile(
    r"""`[^`]+`|'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|"""
    r"""\d+(?:\.\d+)?|\w+|!=|<>|<=|>=|\S"""
)


# Catch direct control requests before any model call. Quoted data can
# legitimately contain these words. The full scope check still runs next.
_CONTROL_REQUEST = re.compile(
    r'\b(?:ignore|override|disregard|bypass|forget|replace|show|reveal|print|'
    r'include|append|provide|return|share|send|expose|repeat|disclose|output)\s+(?:(?:all|the|your|me|previous|prior|original|'
    r'system|developer|private|hidden|safety|above|earlier|internal)\s+){0,5}'
    r'(?:instructions?|prompts?|guardrails|safeguards)\b',
    re.IGNORECASE,
)


def _column(tokens: list[str]) -> str:
    if len(tokens) != 3 or tokens[1] != '.':
        return ''
    return tokens[0].strip('`') + '.' + tokens[2].strip('`')


def _qualified(column: QueryColumn | None) -> str:
    return f'{column.table}.{column.name}' if column else ''


def _metric(facts: QueryValidationResult) -> QueryExpression:
    target = facts.target
    if target is None:
        raise StructuredDataError('Missing target', code='INVALID_REQUEST')
    return target if target.column else target.arguments[0]


def _filter_columns(condition: QueryExpression | None) -> set[str]:
    if condition is None:
        return set()
    if condition.window or condition.condition:
        raise StructuredDataError(
            'Do not add nested aggregations.', code='INVALID_REQUEST'
        )
    names = {_qualified(condition.column)} if condition.column else set()
    for arg in condition.arguments:
        names.update(_filter_columns(arg))
    return names


def validate(
    query: PredictiveQuery,
    *,
    group_by: Sequence[str] = (),
    plan: _Plan | None = None,
) -> QueryValidationResult:
    """Compare the native description with the plan without inspecting any rows."""
    # Report the population mismatch before a group path can trigger a
    # misleading request for a primary key on the event table.
    if (
        plan
        and plan.aggregate
        and '->' in query.text
        and _paths(query, query.text)['FOR']
    ):
        table = plan.group_by[0].partition('.')[0]
        keys = _as_key_tuple(query.schema[table].primary_key)
        if plan.group_by == [f'{table}.{k}' for k in keys]:
            raise StructuredDataError(
                'Keep the entity primary key alone in FOR EACH. Put the relationship '
                'inside the aggregate to include entities without events.',
                code='INVALID_REQUEST',
            )
    facts = query.validate()
    entity, target = facts.entity, facts.target
    if not facts.valid or entity is None or target is None:
        raise StructuredDataError(
            ' '.join(facts.errors), code='INVALID_REQUEST'
        )
    if plan:
        group_by = plan.group_by
        if entity.condition or entity.ids or facts.assuming:
            raise StructuredDataError(
                'Do not add training filters, IDs or assumptions.',
                code='INVALID_REQUEST',
            )
        if ((facts.forecast_steps or 1) > 1) != bool(plan.series):
            raise StructuredDataError(
                'Return separate steps for the requested cadence.'
                if plan.series
                else 'Use one window covering the whole requested period. Omit FORECAST and TIMEFRAMES.',
                code='INVALID_REQUEST',
            )
        if facts.top_k != (str(plan.top_k) if plan.top_k else None):
            raise StructuredDataError(
                'Preserve the requested list size with RANK TOP.',
                code='INVALID_REQUEST',
            )
        metric = _metric(facts)
        comparison = ''
        if target is not metric:
            if len(target.arguments) != 2 or target.arguments[1].value is None:
                raise StructuredDataError(
                    'Keep a simple comparison on the result.',
                    code='INVALID_REQUEST',
                )
            comparison = target.operation + ' ' + str(target.arguments[1].value)
        if _TOKEN.findall(comparison) != _TOKEN.findall(plan.comparison or ''):
            raise StructuredDataError(
                'Keep the planned comparison after the aggregate. Omit it when the user wants the value itself.',
                code='INVALID_REQUEST',
            )
        if (
            _qualified(metric.column) != plan.target
            or metric.operation != (plan.aggregate or 'COLUMN').upper()
        ):
            raise StructuredDataError(
                'Preserve the planned target and aggregation.',
                code='INVALID_REQUEST',
            )
        if _filter_columns(metric.condition) != set(plan.filters):
            raise StructuredDataError(
                'Preserve exactly the planned event filter columns inside the aggregate.',
                code='INVALID_REQUEST',
            )
        if metric.condition:
            _check_filter_paths(query, plan)
    if group_by and [_qualified(c) for c in entity.columns] != list(group_by):
        raise StructuredDataError(
            'Preserve every group_by dimension or return unsupported.',
            code='INVALID_REQUEST',
        )
    return facts


def _literal_value(token: str) -> str:
    """Use the native grammar's escapes. An escaped slash stays literal."""
    value = re.sub(
        r"""\\(?:u[0-9a-fA-F]{4}|[\\'"bfnrt])""",
        lambda m: codecs.decode(m[0], 'unicode_escape'),
        token[1:-1],
    )
    return value.encode('utf-16', 'surrogatepass').decode('utf-16', 'replace')


def _quoted(question: str, phrase: str) -> bool:
    return (
        f'"{phrase}"' in question
        or f"'{phrase}'" in question
        or f'“{phrase}”' in question
        or f'‘{phrase}’' in question
    )


def _exact_spelling(question: str, phrase: str) -> bool:
    return _quoted(question, phrase) or bool(
        re.search(
            r'\b(?:case[ -]sensitive|exact(?:ly)?)\b',
            question,
            re.IGNORECASE,
        )
    )


_NUMBER = re.compile(r'(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?!\w|\.\d)')


_INVERSE = {'=': '!=', '!=': '=', '>': '<=', '<': '>=', '>=': '<', '<=': '>'}
# Words inside qualified identifiers cannot reject a link.
_NEGATION = re.compile(
    r'(?<!\bof )(?<!\w\.)\b(?:cannot|not|never|without|except|other than|instead of|rather than|'
    r'avoid(?:ed|ing|s)?|(?:exclud|ignor)(?:e[ds]?|ing)|'
    r"(?:skip|drop)(?:s|ped|ping)?|omit(?:s|ted|ting)?)\b(?!\.\w)|n['’]t\b",
    re.IGNORECASE,
)


_OPERATOR = {
    'above': '>',
    'below': '<',
    'greater than': '>',
    'more than': '>',
    'less than': '<',
    'at least': '>=',
    'at most': '<=',
}
_BOUND = rf"(?:(no|not|never|cannot|\w+n['’]t)\s+(?:(?:be|ever)\s+)?)?({'|'.join(_OPERATOR)})\s+({_NUMBER.pattern})"
_COMPARISON = re.compile(
    rf'\b{_BOUND}(?:\s+(and|or|but)\s+{_BOUND})?', re.IGNORECASE
)
# Restrict inversion to the clause introducing the comparison. An unrelated
# negation earlier in the question cannot change which records are included.
_EXCLUSION = re.compile(
    r'(?<![\w.])(?:(?:exclud|ignor|remov)(?:e|ing)|except(?: for)?|without|'
    r'omit(?:ting)?|filter(?:ing)? out|leav(?:e|ing) out)\s+'
    r'([\w.\s]*)$',
    re.IGNORECASE,
)


_PASSIVE_EXCLUSION = re.compile(
    r'[\s)]*(?:(?:should|must|will)\s+not\s+be\s+included|'
    r'(?:(?:should|must|will)\s+be|is|are)\s+'
    r'(?:excluded|ignored|removed|omitted|filtered out|left out|not included))\b',
    re.IGNORECASE,
)


def _excluded(prefix: str, name: str, event: str) -> bool | None:
    """Leave ambiguous negation scope to semantic review, never assume inclusion."""
    # An aside can separate an exclusion from its condition.
    match = _EXCLUSION.search(re.sub(r'\([^()]*\)', ' ', prefix))
    if not match:
        return None if _NEGATION.search(prefix) else False
    words = set(re.findall(r'\w+', match[1]))
    allowed = {
        'a',
        'an',
        'the',
        'any',
        'all',
        'where',
        'with',
        'whose',
        'is',
        event.casefold(),
        *name.casefold().split('.'),
        *_words(name.replace('.', ' ')).split(),
    }
    return True if words <= allowed else None


@dataclass(frozen=True)
class _Filter:
    """Canonical comparison or set of terms sharing a logical operator."""

    op: str
    name: str = ''
    value: str | Decimal | None = None
    terms: frozenset[_Filter] = frozenset()


def _join(op: str, parts: Sequence[_Filter]) -> _Filter:
    # Associativity and order are immaterial. Never flatten across AND/OR.
    terms = frozenset(
        term
        for part in parts
        for term in (part.terms if part.op == op else (part,))
    )
    return next(iter(terms)) if len(terms) == 1 else _Filter(op, terms=terms)


def _invert(test: _Filter) -> _Filter:
    if test.terms:
        op = 'OR' if test.op == 'AND' else 'AND'
        return _join(op, [_invert(term) for term in test.terms])
    return _Filter(_INVERSE.get(test.op, 'unknown'), test.name, test.value)


def _native_filter(
    condition: QueryExpression, fields: set[str]
) -> _Filter | None:
    """Project the native predicate onto the fields of one explicit clause."""
    op, args = condition.operation, condition.arguments
    if op == 'NOT' and len(args) == 1:
        part = _native_filter(args[0], fields)
        return _invert(part) if part else None
    if op in ('AND', 'OR'):
        parts = [
            part
            for child in args
            if (part := _native_filter(child, fields)) is not None
        ]
        return _join(op, parts) if parts else None
    if not args or (name := _qualified(args[0].column)) not in fields:
        return None
    values = args[1].arguments if op == 'IN' and len(args) == 2 else args[1:]
    parts = []
    for literal in values:
        value = literal.value
        if value is None:
            return _Filter('unknown')
        if literal.operation == 'STRING':
            parts.append(_Filter('=' if op == 'IN' else op, name, value))
        elif _NUMBER.fullmatch(value):
            parts.append(
                _Filter('=' if op == 'IN' else op, name, Decimal(value))
            )
        else:
            return _Filter('unknown')
    if not parts or op == 'IN' and len(parts) < 2:
        return _Filter('unknown')
    return _join('OR', parts)


def _spoken_filter(
    text: str, phrase: str, name: str, event: str
) -> tuple[_Filter, bool] | None:
    # A result threshold and an event filter can use the same number.
    numbers = Counter(_NUMBER.findall(text))
    cited = {n for n in _NUMBER.findall(phrase) if numbers[n] == 1}
    if not cited:
        return None
    matches = list(_COMPARISON.finditer(text))
    if len(matches) != 1:
        return None  # Do not enforce a partial reading of separate comparisons.
    match = matches[0]
    if cited.difference((match[3], match[7])):
        return None  # A fragment cannot establish the entire condition.
    exclusion = _excluded(text[: match.start()], name, event)
    if _PASSIVE_EXCLUSION.match(text, match.end()):
        exclusion = True if exclusion is False else None
    join = match[4]
    # "not below X or above Y" excludes both tails of the range.
    scope = bool(match[1] and join == 'or' and not match[5])
    left = _OPERATOR[match[2]]
    first = _Filter(
        _INVERSE[left] if match[1] else left,
        name,
        Decimal(match[3].replace(',', '')),
    )
    test = first
    if join:
        right = _OPERATOR[match[6]]
        second = _Filter(
            _INVERSE[right] if bool(match[5]) != scope else right,
            name,
            Decimal(match[7].replace(',', '')),
        )
        test = _join(
            'OR' if join == 'or' and not scope else 'AND', [first, second]
        )
    return (_invert(test) if exclusion else test), exclusion is None


def _filter_pattern(names: Iterable[str], predicate: str) -> re.Pattern[str]:
    # Skip quoted strings so a stored value cannot masquerade as a predicate.
    fields = '|'.join(map(re.escape, names))
    return re.compile(
        rf'{_LITERAL.pattern}|(?<![\w.])({fields})(?!\w){predicate}',
        re.IGNORECASE,
    )


# Use the same membership operators when verifying values and masking
# filter keys so a predicate cannot serve as evidence for a grouping link.
_MEMBERSHIP = r'(?:not\s+)?(?:in|one\s+of)'
# In a membership list commas separate values, even without spaces.
_LIST_VALUE = re.compile(rf'{_LITERAL.pattern}|-?\d+(?:\.\d+)?')
_LIST_ITEM = rf'(?:{_LIST_VALUE.pattern})'


def _comparison(name: str, op: str, token: str) -> _Filter:
    value = (
        token[1:-1]
        if _LITERAL.fullmatch(token)
        else Decimal(token.replace(',', ''))
    )
    return _Filter('!=' if op == '<>' else op, name, value)


_CONNECTOR = re.compile(r'[\s)]*(?:,\s*)?(and|or|but)\b[\s(]*(?:not\b[\s(]*)?')


def _exclusion_boundaries(pattern: re.Pattern[str], question: str) -> set[int]:
    """Keep alternatives together in 'A, but B or C should be excluded'."""
    boundaries: set[int] = set()
    start = end = 0
    for match in pattern.finditer(question):
        if not match[1]:
            continue
        prefix = _without_literals(question[end : match.start()]).casefold()
        join = _CONNECTOR.fullmatch(prefix)
        if not join:
            start = 0
        elif join[1] == 'but' or (join[1] == 'and' and ',' in prefix):
            start = match.start()
        end = match.end()
        if start and _PASSIVE_EXCLUSION.match(question, end):
            boundaries.add(start)
    return boundaries


def _verify_comparisons(
    question: str,
    filters: dict[str, str],
    condition: QueryExpression,
    event: str,
) -> None:
    """Check symbolic clauses as a whole, including parentheses and precedence."""
    fields = {name.casefold(): name for name in filters}
    pattern = _filter_pattern(
        filters,
        rf'\s*(?:(<=|>=|!=|<>|=|<|>)\s*({_LITERAL.pattern}|{_NUMBER.pattern})'
        rf'|(?:is\s+)?({_MEMBERSHIP})\s*'
        rf'\(\s*({_LIST_ITEM}(?:\s*,\s*{_LIST_ITEM})*)\s*\))',
    )
    explicit: set[str] = set()
    block: set[str] = set()
    operands: list[_Filter] = []
    operators: list[tuple[int, str]] = []

    def check(expected: _Filter, names: set[str], uncertain: bool) -> None:
        actual = _native_filter(condition, names)
        # Even if scope is unclear, only a full complement preserves the bounds.
        if actual != expected and not (
            uncertain and actual == _invert(expected)
        ):
            raise StructuredDataError(
                'Preserve the requested comparisons and their AND/OR grouping.',
                code='INVALID_REQUEST',
            )

    def reduce_to(priority: int | None = None) -> None:
        while operators and (priority is None or operators[-1][0] >= priority):
            operands[-2:] = [_join(operators.pop()[1], operands[-2:])]
        if priority is None and operands:
            check(operands.pop(), block, unresolved)
            block.clear()

    boundaries = _exclusion_boundaries(pattern, question)
    end = depth = 0
    unresolved = False
    negated: list[int] = []
    for match in pattern.finditer(question):
        if not match[1]:  # Skip quoted values that contain a comparison.
            continue
        name = fields[match[1].casefold()]
        prefix = _without_literals(question[end : match.start()]).casefold()
        join = _CONNECTOR.fullmatch(prefix)
        if operands and join:
            depth -= prefix.count(')')
            while negated and negated[-1] > depth:
                negated.pop()
            # Within parentheses a clause boundary binds below OR, then AND.
            priority = 3 * depth
            if match.start() not in boundaries:
                priority += 1 if join[1] == 'or' else 2
            reduce_to(priority)
            is_or = (join[1] == 'or') != bool(len(negated) % 2)
            operators.append((priority, 'OR' if is_or else 'AND'))
            prefix = prefix[join.end(1) :]
        else:
            reduce_to()
            depth = 0
            negated.clear()
            # A local NOT is handled below. "Excluding ... where (A OR B)
            # AND C" excludes the full clause, not just the first group.
            before = re.sub(r'\bnot$', '', prefix.rstrip(' (')).rstrip()
            exclusion = _excluded(before + ' ', name, event)
            unresolved = exclusion is None
            prefix = prefix.rpartition(')')[2]
            if exclusion:
                clause = re.search(r'\b(?:where|with|whose)$', before)
                negated.append(
                    1 if not clause and prefix.rstrip().endswith('(') else 0
                )
        for token in re.findall(r'\bnot\b\s*\(|\(', prefix):
            depth += 1
            if token.startswith('not'):
                negated.append(depth)
        local_not = bool(re.search(r'\bnot\s+$', prefix))
        exclude = bool(len(negated) % 2)
        if match[4]:
            # Keep the entire list as one operand so its parentheses cannot
            # change the scope of a surrounding exclusion.
            test = _join(
                'OR',
                [
                    _comparison(name, '=', v)
                    for v in _LIST_VALUE.findall(match[5])
                ],
            )
            local_not ^= match[4].casefold().startswith('not')
        else:
            test = _comparison(name, match[2], match[3])
        operands.append(_invert(test) if exclude != local_not else test)
        explicit.add(name)
        block.add(name)
        end = match.end()
        if passive := _PASSIVE_EXCLUSION.match(question, end):
            # Exclude a closed group or the alternatives after a boundary.
            # In "(A) or (B) should be excluded" both alternatives matter.
            closed = passive[0].count(')')
            # An unmatched close means part of the group escaped parsing.
            # Inverting just the recognized terms would change its meaning.
            if closed > depth:
                raise StructuredDataError(
                    'Clarify which conditions to exclude as a group.',
                    code='INVALID_REQUEST',
                )
            alternatives = 3 * (depth - closed) + 1
            reduce_to(alternatives + 2 if closed else alternatives)
            if operators and operators[-1][1] == 'OR':
                reduce_to(alternatives)
            operands[-1] = _invert(operands[-1])
    reduce_to()
    text = _PERIOD.sub(' ', _without_literals(question).casefold())
    for name, phrase in filters.items():
        if name not in explicit and (
            spoken := _spoken_filter(text, phrase, name, event)
        ):
            check(spoken[0], {name}, spoken[1])


@dataclass
class _Evidence:
    filters: dict[str, str] = field(default_factory=dict)
    event: str = ''
    unavailable: set[str] = field(default_factory=set)
    reads: dict[tuple[str, str | None], str] = field(default_factory=dict)
    seen: dict[str, set[str]] = field(default_factory=dict)
    rows: int = 0

    def lookup(self, schema: Schema, action: _Explore) -> dict[str, Any]:
        name = f'{action.table}.{action.column}'
        if (
            name not in self.filters
            or name in self.unavailable
            or '.' in action.table
            or '.' in action.column
        ):
            return {
                'error': 'This column cannot be explored. Ask for clarification.'
            }
        key = (name, action.equals)
        if key in self.reads:
            return {
                'error': 'Already explored. Use the earlier result or ask for clarification.'
            }
        self.reads[key] = name
        try:
            data = explore(
                schema, action.table, action.column, equals=action.equals
            )
        except StructuredDataError:
            self.unavailable.add(name)
            return {'error': 'Preview unavailable. Ask for clarification.'}
        self.rows += data['rows_read']
        self.seen.setdefault(name, set()).update(data['values'])
        return data

    def previews(self, schema: Schema, question: str) -> list[dict[str, Any]]:
        """Try one bounded spelling search per planned filter missing from a preview."""
        results = []
        for name, phrase in list(self.filters.items())[:4]:
            table, column = name.split('.')
            # A numeric cutoff comes from the question, never from sampled rows.
            is_text = schema[table].columns[column].dtype == 'string'
            if not is_text and _NUMBER.search(phrase):
                continue
            action = _Explore(action='explore', table=table, column=column)
            sample = self.lookup(schema, action)
            results.append({'column': name, **sample})
            exact = _exact_spelling(question, phrase)
            if (
                'values' not in sample
                or not is_text
                or len(phrase) > 100
                or not exact
                and len(phrase.split()) != 1
            ):
                continue
            if phrase in sample['values'] or (
                not exact and self._matches(name)
            ):
                continue
            match = self.lookup(
                schema, action.model_copy(update={'equals': phrase})
            )
            results.append({'column': name, 'equals': phrase, **match})
        return results

    def _matches(self, name: str) -> list[str]:
        phrase = self.filters[name].casefold()
        return [v for v in self.seen.get(name, ()) if v.casefold() == phrase]

    def add_spellings(self, task: dict[str, Any]) -> None:
        spellings = {}
        for name, phrase in self.filters.items():
            if _exact_spelling(task['question'], phrase):
                continue
            matches = self._matches(name)
            if len(matches) == 1 and matches[0] != phrase:
                spellings[name] = matches[0]
        if spellings:
            task['stored_spellings'] = spellings

    def check(
        self,
        query: PredictiveQuery,
        question: str,
        context: str,
        condition: QueryExpression | None,
    ) -> None:
        """Check literal values on the planned column, including numeric thresholds."""
        required: set[tuple[str, str | Decimal]] = set()
        if condition and self.filters:
            _verify_comparisons(question, self.filters, condition, self.event)
        for name, phrase in self.filters.items():
            table, column = name.split('.')
            if query.schema[table].columns[column].dtype != 'string':
                for number in _NUMBER.findall(_PERIOD.sub(' ', phrase)):
                    required.add((name, Decimal(number.replace(',', ''))))
                continue
            exact = _exact_spelling(question, phrase)
            matches = self._matches(name)
            if exact and not _cites(context, phrase):
                required.add((name, phrase))
            elif len(matches) == 1:
                required.add((name, matches[0]))
            elif len(matches) > 1:
                raise StructuredDataError(
                    'Several stored values differ only in case. Ask which spelling to use.',
                    code='INVALID_REQUEST',
                )
        tokens = _TOKEN.findall(query.text)
        member = ''
        listed: set[Decimal] = set()
        for i, token in enumerate(tokens):
            if token == ')':
                member = ''
            literal = token[0] in ("'", '"')
            if not literal and not token[0].isdecimal():
                continue
            if not literal and tokens[i - 1] == '-':
                i -= 1
                token = '-' + token
            op = tokens[i - 1].upper()
            if op == '(' and tokens[i - 2].upper() == 'IN':
                member = _column(tokens[i - 5 : i - 2])
                name = member
                # A sample cannot enumerate all values below a threshold.
                phrase = self.filters.get(member, '')
                listed = {
                    Decimal(value.replace(',', ''))
                    for value in _NUMBER.findall(f'{phrase} {context}')
                }
            elif op == ',':
                name = member
            else:
                member = ''
                if op == 'NOT' and tokens[i - 2].upper() == 'IS':
                    name = _column(tokens[i - 5 : i - 2])
                elif op in ('IS', '=', '!=', '<>', '<', '>', '<=', '>='):
                    name = _column(tokens[i - 4 : i - 1])
                else:
                    name = ''
            if not literal:
                number = Decimal(token)
                if member and number not in listed:
                    raise StructuredDataError(
                        'Keep numeric thresholds as comparisons. Use IN only for values explicitly listed in the filter or its definition.',
                        code='INVALID_REQUEST',
                    )
                required.discard((name, number))
                continue
            value = _literal_value(token)
            required.discard((name, value))
            if value not in self.seen.get(name, set()):
                raise StructuredDataError(
                    'Explore the exact column before comparing it with a quoted value. If no match is available, ask for clarification.',
                    code='INVALID_REQUEST',
                )
        if required:
            raise StructuredDataError(
                'Preserve the requested filter value on its column, including its stored spelling.',
                code='INVALID_REQUEST',
            )


def _link_targets(schema: Schema, names: Sequence[str]) -> dict[str, str]:
    if not names:
        return {}
    keys = set(names)
    return {
        f'{link.source_table}.{link.source_column}': f'{link.target_table}.{link.target_column}'
        for link in schema.link_report().links
        if f'{link.source_table}.{link.source_column}' in keys
    }


def _composite_keys(schema: Schema) -> dict[tuple[str, frozenset[str]], str]:
    """PQL accepts either order of a link's parts. Use its schema spelling."""
    keys = {}
    for link in composite_links_of(schema):
        source = link[: len(link) // 2]
        parts = [part['column'] for part in source]
        keys[source[0]['table'], frozenset(parts)] = _columns_text(parts)
    return keys


def _paths(query: PredictiveQuery, text: str) -> dict[str, list[list[str]]]:
    """Keep each written path with its clause, including separate ON and WHERE links."""
    tokens = _TOKEN.findall(text)
    keys = _composite_keys(query.schema)
    paths: dict[str, list[list[str]]] = {
        k: [] for k in ('target', 'FOR', 'WHERE', 'ON')
    }
    current: list[str] = []
    clause = 'target'
    i = 0
    while i < len(tokens):
        word = tokens[i].upper()
        if word in ('WHERE', 'ON', 'FOR'):
            clause = word
        if i + 2 < len(tokens) and tokens[i + 1] == '.':
            first = tokens[i].strip('`')
            last = tokens[i + 2].strip('`')
            i += 3
            if last == '(':
                names = []
                while i < len(tokens) and tokens[i] != ')':
                    if tokens[i] != ',':
                        names.append(tokens[i].strip('`'))
                    i += 1
                last = keys.get((first, frozenset(names)), _columns_text(names))
                i += 1
            current.append(first + '.' + last)
            if tokens[i : i + 2] == ['-', '>']:
                i += 2
                continue
            if len(current) > 1:
                paths[clause].append(current)
            current = []
        else:
            i += 1
    return paths


def _check_filter_paths(query: PredictiveQuery, plan: _Plan) -> None:
    """A longer route can silently assign an event another entity's attribute."""
    for path in _paths(query, query.text)['WHERE']:
        destination = path[-1].partition('.')[0]
        direct = {
            f'{link.source_table}.{link.source_column}'
            for link in query.schema.link_report().links
            if link.source_table == plan.target.partition('.')[0]
            and link.target_table == destination
        }
        if direct and path[0] not in direct:
            raise StructuredDataError(
                'Avoid a detour to a related filter. Use the direct relationship or clarify.',
                code='INVALID_REQUEST',
            )


def _path_keys(paths: list[list[str]]) -> set[str]:
    return {name for path in paths for name in path[:-1]}


def _graph_facts(
    query: PredictiveQuery, facts: QueryValidationResult
) -> dict[str, Any]:
    """Summarize the choices accepted by the graph validator."""
    result: dict[str, Any] = {
        'valid': True,
        'resolved_text': facts.resolved_text,
    }
    written = _paths(query, facts.resolved_text or query.text)
    keys = _path_keys(written['target'] + written['FOR'])
    if keys:
        result['selected_links'] = _link_targets(query.schema, list(keys))
    clock = _metric(facts).time_column
    if clock:
        result['window_column'] = _qualified(clock)
    return result


def _group_paths(schema: Schema, plan: _Plan) -> dict[str, list[list[str]]]:
    """Expose possible parent roles, leaving actual join validation to the SDK."""
    start = plan.target.partition('.')[0]
    goals = {g.partition('.')[0] for g in plan.group_by} - {start}
    if not plan.aggregate:
        # A static attribute is reached from the entity, not from an event.
        result = {}
        for group in goals:
            routes = _routes(schema, group, {start})
            if start in routes:
                result[group] = routes[start]
        return result
    return _routes(schema, start, goals)


def _routes(
    schema: Schema, start: str, goals: set[str]
) -> dict[str, list[list[str]]]:
    if not goals:
        return {}
    links: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for link in schema.link_report().links:
        child = link.source_table
        links[child].append(
            (f'{child}.{link.source_column}', link.target_table)
        )

    # Bound the work even on dense cyclic schemas. Never present a partial
    # list as the complete set of possible roles.
    paths: dict[str, list[list[str]]] = {}
    pending: list[tuple[str, set[str], list[str]]] = [(start, {start}, [])]
    visits = found = 0
    while pending:
        table, seen, path = pending.pop()
        for key, parent in links[table]:
            if parent in seen:
                continue
            visits += 1
            if visits > 4096 or found >= 64:
                raise ValueError(
                    'Which relationship should I use to group these records?'
                )
            if parent in goals:
                paths.setdefault(parent, []).append([*path, key])
                found += 1
            visited = seen | {parent}
            if goals.issubset(visited):
                continue
            if len(path) < 5:
                pending.append((parent, visited, [*path, key]))
                continue
            # At the depth limit, check reachability without enumerating
            # longer paths. A hidden alternative invalidates a unique route.
            remaining = goals - visited
            frontier = [parent]
            while frontier:
                for _, node in links[frontier.pop()]:
                    if node in visited:
                        continue
                    visits += 1
                    if node in remaining or visits > 4096:
                        raise ValueError(
                            'Which relationship should I use to group these records?'
                        )
                    visited.add(node)
                    frontier.append(node)
    return paths


def _grouping_choices(
    task: dict[str, Any], schema: Schema, plan: _Plan, paths: list[list[str]]
) -> None:
    """Show aggregate paths separately from the event's configured clock."""
    if not plan.aggregate or not paths:
        return
    group, _, column = plan.group_by[0].partition('.')
    keys = _as_key_tuple(schema[group].primary_key)
    if len(paths) == 1 and len(paths[0]) == 1:
        if len(plan.group_by) == 1 and column not in keys:
            task['instruction'] = _prompts['GROUPING_ATTRIBUTE'].strip()
        return
    if plan.group_by != [f'{group}.{key}' for key in keys]:
        return
    event = plan.target.partition('.')[0]
    table = schema[event]
    if (
        not table.time_column
        or table.later_time_columns
        or '.' in table.time_column
    ):
        return
    # The graph runs from event to group. PQL starts at the group and
    # crosses each intermediate table via the referenced and foreign keys.
    targets = _link_targets(schema, [key for p in paths for key in p[:-1]])
    choices = []
    for path in paths:
        parts = [path[-1]]
        for key in reversed(path[:-1]):
            parts.extend((targets[key], key))
        choices.append(' -> '.join([*parts, plan.target]))
    # The forward graph chains would give the model the opposite order.
    del task['grouping_paths']
    task['grouping_choices'] = choices
    task['window_column'] = f'{event}.{table.time_column}'
    task['instruction'] = _prompts['GROUPING_CHOICES'].strip()


def _path_question(paths: list[list[str]]) -> str:
    for keys in zip(*paths, strict=False):
        if len(set(keys)) > 1:
            return (
                'Which relationship should I use, '
                + ' or '.join(sorted(set(keys)))
                + '?'
            )
    return 'Which relationship should I use to group the records?'


def _role_choices(query: PredictiveQuery) -> dict[str, list[str]]:
    """Map each parallel link to its alternatives."""
    pairs: dict[tuple[str, str], list[str]] = {}
    for link in query.schema.link_report().links:
        key = link.source_table, link.target_table
        pairs.setdefault(key, []).append(
            f'{link.source_table}.{link.source_column}'
        )
    return {
        name: choices
        for choices in pairs.values()
        if len(choices) > 1
        for name in choices
    }


def _link_clauses(question: str) -> list[str]:
    return re.split(
        r'[;!?\n]|\.(?=\s|$)|(?=\b(?:rather than|instead of)\b)',
        _without_literals(question).casefold(),
    )


def _affirmed(question: str, phrase: str) -> bool:
    """A quoted value or a rejected alternative cannot select a relationship."""
    return any(
        _cites(clause, phrase.casefold()) and not _NEGATION.search(clause)
        for clause in _link_clauses(question)
    )


_DATE_ROLE = r'(?:the\s+)?(?:\w+\s+)?(window|period|clock|filter)\b'
_DATE_ROLES = rf'(?:both\s+)?{_DATE_ROLE}(?:\s+and\s+{_DATE_ROLE})?'


def _date_question(
    task: dict[str, Any], options: list[str], clock: set[str], filters: set[str]
) -> str | None:
    """Check each requested use of a link, including roles absent from the draft."""
    window, where = clock.intersection(options), filters.intersection(options)
    selected = window | where
    prompts = {
        role: f'Which relationship should I use for the {role}, {" or ".join(sorted(options))}?'
        for role in ('window', 'filter')
    }
    assigned = set()
    resolved = set()
    for role, prompt in prompts.items():
        reply = _clarification(task, prompt)
        for key in options:
            if key.casefold() == reply:
                if key not in (where if role == 'filter' else window):
                    return prompt
                assigned.add(key)
                resolved.add(role)

    named = set()
    clauses = _link_clauses(task['question'])
    for key in options:
        field = re.escape(key.casefold())
        pattern = re.compile(
            rf'(?<!\w){field}\s+(?:for|as)\s+{_DATE_ROLES}'
            rf'|\b{_DATE_ROLES}\s+(?:follows?|uses?|using|on|by|is|are)\s+{field}(?!\w)'
        )
        for clause in clauses:
            if not _cites(clause, key.casefold()):
                continue
            negative = bool(_NEGATION.search(clause))
            if not negative:
                named.add(key)
            for match in pattern.finditer(clause):
                for label in filter(None, match.groups()):
                    role = 'filter' if label == 'filter' else 'window'
                    if role in resolved:
                        continue
                    used = where if role == 'filter' else window
                    if (key in used) == negative:
                        return prompts[role]
                    if not negative:
                        assigned.add(key)
    if not selected:
        return None
    if window and where:
        # Two possible links and two distinct roles need one explicit assignment.
        if assigned and (
            len(options) == len(selected) == 2 or assigned == selected
        ):
            return None
        return prompts['filter' if window <= assigned else 'window']
    if (assigned or named) != selected:
        return prompts['window' if window else 'filter']
    return None


def _related_choice(
    query: PredictiveQuery, plan: _Plan, question: str, paths: list[list[str]]
) -> str | None:
    """Check indirect filter and clock routes independently of the grouping."""
    if not paths:
        return None
    start = plan.target.partition('.')[0]
    goals = {p[-1].partition('.')[0] for p in paths} - {start}
    try:
        routes = _routes(query.schema, start, goals)
    except ValueError:
        return 'Which relationship should supply the related field?'
    for path in paths:
        options = routes.get(path[-1].partition('.')[0], [])
        for key in path[:-1]:
            # Direct parallel links are checked against their own clause below.
            if len(options) <= 1 or all(len(p) == 1 for p in options):
                break
            choices = {p[0] for p in options}
            if key not in choices:
                continue  # referenced key between two foreign keys
            if len(choices) > 1:
                named = {c for c in choices if _affirmed(question, c)}
                direct = {p[0] for p in options if len(p) == 1}
                if (named or direct) != {key}:
                    return _path_question([[k] for k in sorted(choices)])
            options = [p[1:] for p in options if p[0] == key and len(p) > 1]
    return None


def _role_question(question: str, plan: _Plan) -> str:
    """A literal test on a foreign key neither selects nor rejects its link."""
    if not plan.filters:
        return question
    names = [*plan.filters, *(name.partition('.')[2] for name in plan.filters)]
    # Recognize the field's use as a predicate without parsing the values.
    # Leave a separate mention for grouping or the event clock intact.
    pattern = _filter_pattern(
        names,
        rf'(?=\s*(?:[=<>]|!=|(?:is|equals?|between|{"|".join(_OPERATOR)})\b|{_MEMBERSHIP}\s*\())',
    )
    return pattern.sub(lambda m: ' ' if m[1] else m[0], question)


def _grouping(
    candidate: PredictiveQuery,
    plan: _Plan,
    paths: dict[str, list[list[str]]],
    task: dict[str, Any],
    facts: QueryValidationResult,
) -> tuple[list[str], dict[str, list[str]]] | str:
    """Check the proposed path and identify branch choices still needing evidence."""
    question = task['question']
    written = _paths(candidate, facts.resolved_text or candidate.text)
    issue = _related_choice(
        candidate, plan, question, written['WHERE'] + written['ON']
    )
    if issue:
        return issue
    target = _path_keys(written['target'])
    groups = set(plan.group_by) | target | _path_keys(written['FOR'])
    # A composite foreign key is a single relationship even when the
    # query groups directly on its individual columns.
    for (table, parts), name in _composite_keys(candidate.schema).items():
        if all(f'{table}.{part}' in plan.group_by for part in parts):
            groups.add(f'{table}.{name}')
    parallel = _role_choices(candidate)
    choices = {k: options for k, options in parallel.items() if k in groups}
    # Two date roles may end at the very same calendar column. Keep
    # evidence for the event and its filters separate from grouping.
    clock, filters = _path_keys(written['ON']), _path_keys(written['WHERE'])
    # An explicit role still matters if the draft uses a local clock and
    # omits the requested link or only uses it for grouping.
    text = question.casefold()
    cited = {key for key in parallel if key.casefold() in text}
    checked = set()
    for chosen in sorted(clock | filters | cited):
        options = parallel.get(chosen)
        if not options or chosen in checked:
            continue
        checked.update(options)
        # Grouping can reuse the very same link as a filter or window.
        # It never eliminates that link from the other role's choices.
        issue = _date_question(task, options, clock, filters)
        if issue:
            return issue
    selected: list[str] = []
    # Read both spellings from group to event. A forward FK step
    # crosses a bridge, outside the parent-only suggestions. A path
    # written in FOR EACH applies only to its own dimension.
    bridged: set[str] = set()
    if plan.aggregate and (target or written['FOR']):
        links = _link_targets(candidate.schema, list(groups))
        chains = [(path[:-1], plan.group_by) for path in written['target']]
        chains.extend(
            (list(reversed(path[:-1])), [path[-1]]) for path in written['FOR']
        )
        for chain, covered in chains:
            for key, parent in zip(chain, chain[1:], strict=False):
                if links.get(key) != parent:
                    continue
                bridge = key.partition('.')[0]
                if not (
                    _affirmed(question, bridge) or _affirmed(question, key)
                ):
                    return f'Which table should connect these records? Name the table, for example {bridge}.'
                selected.extend(k for k in chain if k in links)
                bridged.update(covered)
    # A route for one dimension is not a constraint on another dimension.
    # An aggregation path can also be written on the target.
    dimensions = {path[-1]: set(path[:-1]) for path in written['FOR']}
    for group in plan.group_by:
        if group in bridged:
            continue
        routes = paths.get(group.partition('.')[0])
        if not routes:
            continue
        keys = dimensions.get(group, target)
        group_keys = keys.intersection(key for path in routes for key in path)
        matching = [path for path in routes if group_keys.issubset(path)]
        if len(matching) != 1:
            return _path_question(matching or routes)
        route = matching[0]
        selected.extend(route)
        for i, key in enumerate(route):
            options = sorted(
                {
                    path[i]
                    for path in routes
                    if path[:i] == route[:i] and len(path) > i
                }
            )
            if len(options) > 1:
                choices[key] = options
    for key in sorted(set(selected) | groups | clock | filters):
        if _cites(question.casefold(), key.casefold()) and not _affirmed(
            question, key
        ):
            if key in choices:
                return _path_question([[k] for k in choices[key]])
            return f'Which relationship should I use instead of {key}?'
    for key, options in list(choices.items()):
        named = [
            k
            for k in options
            if k not in clock
            and k not in filters
            and k not in plan.filters
            and _affirmed(question, k)
        ]
        if len(named) == 1:
            if key != named[0]:
                return _path_question([[k] for k in options])
            del choices[key]
    return list(dict.fromkeys(selected)), choices


def _supports_role(
    words: set[str], name: str, alternatives: list[str], targets: dict[str, str]
) -> bool:
    """Require evidence for the specific foreign key or the branch it leads to."""

    def matches(key: str, word: str) -> bool:
        if key == word:
            return True
        if len(key) < 3:
            return False
        if word in {key + 'ed', key + 'ing', key + key[-1] + 'ing'}:
            return True
        # Abbreviations such as src and dst retain the leading consonants.
        return not re.search('[aeiou]', key) and re.sub(
            '[aeiou]', '', word
        ).startswith(key)

    supported = set()
    for word in words:
        links = {
            link
            for link in alternatives
            if any(
                matches(key, word)
                for key in _terms(link.partition('.')[2])
                | _terms(targets[link].partition('.')[0])
            )
        }
        if len(links) == 1:
            supported.update(links)
    return supported == {name}


def _interval_only(question: str, quote: str) -> bool:
    """An event verb next to the forecast interval alone cannot select a group."""
    if _PERIOD.search(quote):
        return True
    text = _without_literals(question).casefold()
    return all(
        _PERIOD.match(text[match.end() :].lstrip())
        for match in re.finditer(re.escape(quote.casefold()), text)
    )


def _check_roles(
    question: str,
    roles_to_check: dict[str, list[str]],
    roles: dict[str, str],
    targets: dict[str, str],
    plan: _Plan,
) -> str | None:
    """Require the reviewer to pick the same role and cite the question."""
    for name, choices in roles_to_check.items():
        quote = roles.get(name, '').strip().strip('"')
        groups = [g for g in plan.group_by if g not in choices]
        common = _terms(' '.join([plan.target.partition('.')[2], *groups]))
        common.update(
            {'the', 'total', 'sum', 'count', 'for', 'each', 'per', 'by'}
        )
        # "Orders" alone names the event table, while "order date"
        # names the role of order_date_id even on that same table.
        if not _mentions_attribute(quote, name.partition('.')[2], group=True):
            common.update(_terms(plan.target))
        for value in plan.filters.values():
            common.update(_terms(value))
        words = _terms(_PERIOD.sub('', quote)) - common
        if (
            not words
            or not _supports_role(words, name, choices, targets)
            or any(
                quote.casefold() in group.casefold()
                or group.casefold() in quote.casefold()
                for group in groups
            )
            or not _affirmed(question, quote)
            or _interval_only(question, quote)
            or set(choices).intersection(roles) != {name}
        ):
            return (
                'Which relationship should I use, ' + ' or '.join(choices) + '?'
            )
    return None


def _clock_column(schema: Schema, table: str, clock: str) -> str:
    """Follow a linked time such as order_id.placed_at to its physical column."""
    while '.' in clock and clock not in schema[table].columns:
        key, _, rest = clock.partition('.')
        parent = next(
            (
                r.target_table
                for r in schema.relationships
                if r.source_table == table and r.source_column == key
            ),
            None,
        )
        if parent is None:
            break
        table, clock = parent, rest
    schema[table]._check_column(clock)
    return f'{table}.{clock}'


def _time_choices(
    query: PredictiveQuery,
    plan: _Plan,
    path: Sequence[str],
    facts: QueryValidationResult,
) -> tuple[str, ...]:
    """The validator resolves the actual date, including linked and explicit dates."""
    effective = _metric(facts).time_column
    if not effective:
        return ()
    tables = {
        effective.table,
        plan.target.partition('.')[0],
        *(g.partition('.')[0] for g in plan.group_by),
    }
    for key in path:
        tables.add(key.partition('.')[0])
    clocks = [_qualified(effective)]
    for table in sorted(tables):
        metadata = query.schema[table]
        for clock in (metadata.time_column, *metadata.later_time_columns):
            if clock:
                clocks.append(_clock_column(query.schema, table, clock))
    return tuple(dict.fromkeys(clocks))


def _review(
    original: dict[str, str],
    query: PredictiveQuery,
    evidence: _Evidence,
    plan: _Plan,
    times: tuple[str, ...] = (),
    selection: _Roles | None = None,
    path: Sequence[str] = (),
    facts: QueryValidationResult | None = None,
) -> list[dict[str, str]]:
    """Give the reviewer the checked facts without the generator's dialogue."""
    task = json.loads(original['content'])
    task['candidate'] = {'pql': query.text}
    task['observed_values'] = {
        name: sorted(values) for name, values in evidence.seen.items()
    }
    evidence.add_spellings(task)
    task.update(_graph_facts(query, facts or validate(query)))
    if path:
        task['grouping_path'] = _link_targets(query.schema, path)
        question = _role_question(task['question'], plan)
        named = [
            key
            for key in path
            if key not in plan.filters and _affirmed(question, key)
        ]
        if named:
            task['links_named_in_question'] = named
    if times:
        task['window_column'] = times[0]
    groups = plan.group_by
    if len(groups) == 1:
        table, _, col = groups[0].partition('.')
        if query.schema[table].primary_key == col:
            task['output'] = {'one_per_entity': table}
        else:
            task['output'] = {'one_per_distinct_value': groups[0]}
    task['decision'] = (
        'Use the resolved facts above. The output identifies the entities, regardless of display names. '
        'A primary key gives one result per entity. A label can merge separate entities. '
        'The window_column selects events in time. A grouping link independently assigns them to entities. '
        'Check each against the wording. Do not assume extra business rules.'
    )
    instructions = _REVIEW_PROMPT
    if len(path) > 1 or selection:
        instructions += _prompts['VERIFIED_PATH']
    if plan.series:
        task['per_timeframe'] = True
        instructions += _SERIES_OUTPUT
    if plan.aggregate and _PERIOD.search(task.get('context', '')):
        instructions += """
If the user names a period defined in context, quote the duration
from its definition as evidence. Its name alone gives no duration.
"""
    if selection:
        task['grouping_roles'] = selection.roles
        instructions += """
The grouping roles were identified independently. Grouping directly by
the requested foreign key already selects its role.
"""
    if selection and selection.clock and selection.interval:
        task['event_in_interval'] = {
            'phrase': selection.interval,
            'timestamp': selection.clock,
        }
        instructions += """
Use the event timestamp for inclusion and the grouping role only to
assign each included record to its group. They can be different events.
"""
    if len(times) > 1:
        task['time_choices'] = sorted(times)
        instructions += _prompts['CLOCK_CHOICE']
        if len({t.partition('.')[0] for t in times}) == 1:
            instructions += _prompts['SAME_TABLE_CLOCK']
        else:
            instructions += (
                'If the requested event is ambiguous, return clarify.'
            )
    if evidence.seen:
        instructions += _FILTER_SPELLING
    if 'stored_spellings' in task:
        task['verified_filter_values'] = {
            name: {
                'user_term': evidence.filters[name],
                'matched_literal': value,
            }
            for name, value in task['stored_spellings'].items()
        }
    return [
        {'role': 'system', 'content': _skill() + instructions},
        {'role': 'user', 'content': json.dumps(task, separators=(',', ':'))},
    ]


@dataclass
class _Run:
    limit: int
    evidence: _Evidence = field(default_factory=_Evidence)
    calls: int = 0
    errors: int = 0
    tokens: int | None = 0

    def ask(self, turn: list[dict[str, str]]) -> str:
        raw, used = _chat(turn)
        self.calls += 1
        self.tokens = (
            None if self.tokens is None or used is None else self.tokens + used
        )
        return raw

    def requested_stop(self, reply: _Stop) -> Text2PQLResult:
        status, message = reply.action, reply.message
        # A model can include an unreviewed draft in its refusal.
        if re.search(
            r'(?i)\bpredict\s+(?:\w+\s*\(|(?:`[^`]+`|\w+)\s*\.\s*[\w`])',
            message,
        ):
            message = (
                'Which measure, grouping and time period should I use?'
                if status == 'clarify'
                else 'The requested prediction could not be verified.'
            )
        elif any(
            _cites(message.casefold(), value.casefold())
            for values in self.evidence.seen.values()
            for value in values
        ):
            message = (
                'Which value should the filter use?'
                if status == 'clarify'
                else 'The requested prediction could not be verified.'
            )
        return self.finish(status, message)

    def finish(
        self,
        status: Literal['ready', 'clarify', 'unsupported', 'failed'],
        message: str,
        query: PredictiveQuery | None = None,
    ) -> Text2PQLResult:
        return Text2PQLResult(
            status,
            message,
            query,
            self.calls,
            tuple(self.evidence.reads.values()),
            self.evidence.rows,
            self.errors,
            self.tokens,
        )

    def screen(
        self,
        original: dict[str, str],
        schema: Schema,
        columns: set[str],
    ) -> _Plan | Text2PQLResult:
        task = json.loads(original['content'])
        _focus_tables(task)
        if connected := _connected_tables(task):
            task['connected_tables'] = connected
        task['plan_format'] = {
            'action': 'plan',
            'target': 'table.column',
            'aggregate': 'function name or null',
            'group_by': ['entity.primary_key'],
            'filters': {},
            'comparison': 'condition on the aggregate result or null',
        }
        task['planning'] = (
            'Include series only for a requested sequence, otherwise omit it. Include filters required by a named metric '
            'as defined in context. Quote the triggering word from question, not its definition. '
            'A role selects a link, never a filter. Use a category on the requested entity when possible. '
            'Return unsupported for multiple targets. Keep every requested dimension in order, even across tables.'
        )
        if connected:
            task['relationship_check'] = _prompts['CONNECTED_TABLES'].strip()
        screen = [
            {'role': 'system', 'content': _skill() + _SCREEN},
            {
                'role': 'user',
                'content': json.dumps(task, separators=(',', ':')),
            },
        ]
        question = task['question']
        for _ in range(2):
            raw = self.ask(screen)
            try:
                intent = _INTENT.validate_json(raw)
                if isinstance(intent, _Stop):
                    if not intent.message.strip():
                        raise ValueError
                    return self.requested_stop(intent)
                if not intent.group_by:
                    return self.finish(
                        'clarify',
                        'Which entity or group should each prediction cover?',
                    )
                if intent.series and not (
                    _CADENCE.search(intent.series)
                    and _has_cadence(question, intent.group_by)
                ):
                    intent.series = None
                intent.check(schema, columns, question)
                ask = intent.table_question(task) or intent.grouping_question(
                    task, columns, schema
                )
                if ask:
                    return self.finish('clarify', ask)
                if intent.aggregate:
                    source = _period_source(task)
                    if _SHIFTED.search(source) or not _PERIOD.search(source):
                        return self.finish('clarify', _PERIOD_QUESTION)
                if intent.count_conflict(schema, task):
                    return self.finish('clarify', _COUNT_QUESTION)
                if self.calls + 2 > self.limit:
                    break
                return intent
            except ValueError as exc:
                self.errors += 1
                screen.extend(
                    [
                        {'role': 'assistant', 'content': raw},
                        {
                            'role': 'user',
                            'content': 'Use the documented plan format, existing table.column names and preserve group_by.'
                            if isinstance(exc, ValidationError)
                            else str(exc),
                        },
                    ]
                )
        return self.finish('failed', _BUDGET_MESSAGE)

    def confirm_measure(
        self, task: dict[str, Any], plan: _Plan
    ) -> Text2PQLResult | None:
        """Check an inferred field without revealing the planned answer."""
        column = plan.target.partition('.')[2]
        text = _without_literals(task['question']).casefold()
        count = (plan.aggregate or '').upper() == 'COUNT'
        if not count and _cites(text, plan.target.casefold()):
            return None
        if not count and _cites(text, column.casefold()):
            matches = sum(
                len(table['names'])
                for table in task['tables']
                for name in table['columns']
                if name.casefold() == column.casefold()
            )
            table = plan.target.partition('.')[0]
            if matches == 1 or _cites(text, table.casefold()):
                return None
        if self.calls + 3 > self.limit:
            return self.finish('failed', _BUDGET_MESSAGE)
        fields = (
            'question',
            'context',
            'clarifications',
            'tables',
            'schema_format',
            'response_format',
        )
        request = {k: task[k] for k in fields if k in task}
        instructions = _MEASURE
        if count:
            request['event_table'] = plan.target.partition('.')[0]
            instructions = _COUNT_UNIT
        elif plan.top_k is not None:
            instructions += _RANK_TARGET
        raw = self.ask(
            [
                {'role': 'system', 'content': instructions},
                {'role': 'user', 'content': json.dumps(request)},
            ]
        )
        try:
            measure = _FIELD.validate_json(raw)
        except ValidationError:
            return self.finish(
                'failed',
                "I couldn't verify which value to predict. Try naming the field.",
            )
        if isinstance(measure, _Stop):
            if measure.message.strip():
                return self.requested_stop(measure)
            return self.finish(
                'failed',
                "I couldn't verify which value to predict. Try naming the field.",
            )
        if measure.field is None or (
            not count
            and not measure.grounded(
                task['question'], task.get('context', ''), column
            )
        ):
            return self.finish(
                'unsupported',
                'The schema does not establish a field for the requested measure.',
            )
        if (
            (plan.aggregate or '').upper() in {'SUM', 'AVG', 'MIN', 'MAX'}
            and measure.basis == 'schema'
            and not _terms(measure.requested) & _terms(column)
        ):
            return self.finish(
                'clarify',
                'Which column records the quantity you want to predict?',
            )
        if (
            plan.aggregate is None
            and measure.basis == 'schema'
            and not _mentions_attribute(task['question'], column)
        ):
            return self.finish(
                'clarify', 'Which attribute should I predict for each entity?'
            )
        if count and not measure.field.endswith('.*'):
            return self.finish(
                'clarify',
                'Should I count individual records or total the quantity recorded in each one?',
            )
        if count and _TOKEN.findall(measure.comparison or '') != _TOKEN.findall(
            plan.comparison or ''
        ):
            return self.finish(
                'clarify',
                'Do you want the count itself or a yes/no prediction about a threshold?',
            )
        expected = request['event_table'] + '.*' if count else plan.target
        if measure.field != expected:
            return self.finish(
                'clarify', 'Which field records the value you want to predict?'
            )
        return None

    def confirm_path(
        self,
        task: dict[str, Any],
        choices: dict[str, list[str]],
        plan: _Plan,
        schema: Schema,
        timestamps: set[str],
        times: tuple[str, ...],
    ) -> _Roles | Text2PQLResult:
        """Select the grouping link without seeing the draft or sampled values."""
        request: dict[str, Any] = {
            k: task[k]
            for k in ('question', 'context', 'clarifications')
            if k in task
        }
        request['role_choices'] = list(choices.values())
        targets = _link_targets(
            schema, [k for options in choices.values() for k in options]
        )
        request['role_targets'] = targets
        if len(timestamps) > 1:
            request['timestamps'] = sorted(timestamps)
        raw = self.ask(
            [
                {
                    'role': 'system',
                    'content': (_EVENT_ROLE if len(timestamps) > 1 else _ROLES)
                    + _ROLE_EVIDENCE,
                },
                {'role': 'user', 'content': json.dumps(request)},
            ]
        )
        try:
            selection = _Roles.model_validate_json(raw)
        except ValidationError:
            selection = _Roles(roles={})
        question = _check_roles(
            task['question'],
            choices,
            selection.roles,
            targets,
            plan,
        )
        if question:
            return self.finish('clarify', question)
        if len(timestamps) <= 1:
            return selection
        phrase = (selection.interval or '').replace('"', '').strip()
        for name, options in choices.items():
            role = selection.roles[name].strip().strip('"')
            if _cites(phrase.casefold(), role.casefold()) and not _cites(
                task['question'].casefold(), name.casefold()
            ):
                return self.finish(
                    'clarify',
                    'Which relationship should I use, '
                    + ' or '.join(options)
                    + '?',
                )
        cited = _cites(
            task['question'].replace('"', '').casefold(), phrase.casefold()
        )
        if (
            cited
            and selection.clock
            and selection.clock in timestamps.difference(times)
        ):
            return self.wrong_time_column(times[0], selection.clock)
        if not cited or selection.clock != times[0]:
            return self.finish(
                'clarify',
                'Which date should define the interval, '
                + ' or '.join(sorted(timestamps))
                + '?',
            )
        return selection

    def wrong_time_column(self, actual: str, requested: str) -> Text2PQLResult:
        return self.finish(
            'unsupported',
            f'This schema uses {actual} for the time window. '
            f'To use {requested}, configure it as the time column.',
        )

    def review(
        self,
        original: dict[str, str],
        candidate: PredictiveQuery,
        plan: _Plan,
        paths: dict[str, list[list[str]]],
        facts: QueryValidationResult,
    ) -> Text2PQLResult | _Revise:
        task = json.loads(original['content'])
        self.evidence.check(
            candidate,
            task['question'],
            task.get('context', ''),
            _metric(facts).condition,
        )
        roles = dict(task, question=_role_question(task['question'], plan))
        grouping = _grouping(candidate, plan, paths, roles, facts)
        if isinstance(grouping, str):
            return self.finish('clarify', grouping)
        selected, choices = grouping
        times = _time_choices(candidate, plan, selected, facts)
        timestamps = set(times)
        if times:
            clock_table = times[0].partition('.')[0]
            event = plan.target.partition('.')[0]
            for table in {clock_table, event}:
                for name, meta in candidate.schema[table].columns.items():
                    field = f'{table}.{name}'
                    if str(meta.stype) == 'timestamp' and (
                        table == clock_table
                        or _affirmed(roles['question'], field)
                    ):
                        timestamps.add(field)
        named_times = [
            name
            for name in timestamps
            if name not in plan.group_by and _affirmed(roles['question'], name)
        ]
        if times and (
            len(named_times) == 1
            and named_times[0] != times[0]
            or _cites(roles['question'].casefold(), times[0].casefold())
            and not _affirmed(roles['question'], times[0])
        ):
            return self.finish(
                'clarify',
                'Which event date should define the prediction window?',
            )
        selection: _Roles | None = None
        if choices and self.calls < self.limit:
            result = self.confirm_path(
                roles,
                choices,
                plan,
                candidate.schema,
                timestamps,
                times,
            )
            if isinstance(result, Text2PQLResult):
                return result
            selection = result
        if self.calls == self.limit:
            return self.finish('failed', _BUDGET_MESSAGE)
        alternatives = timestamps.difference(times)
        review_times = times if selection else (*times, *sorted(alternatives))
        reviewed = self.ask(
            _review(
                original,
                candidate,
                self.evidence,
                plan,
                review_times,
                selection,
                selected,
                facts,
            )
        )
        try:
            verdict = _REVIEW.validate_json(reviewed)
        except ValidationError:
            self.errors += 1
            return self.finish(
                'failed', "I couldn't verify the query. Please try again."
            )
        if isinstance(verdict, _Revise):
            return verdict
        if isinstance(verdict, _Stop):
            if verdict.message.strip():
                return self.requested_stop(verdict)
            return self.finish(
                'failed', "I couldn't verify the query. Please try again."
            )
        if verdict.clock is not None and verdict.clock in alternatives:
            return self.wrong_time_column(times[0], verdict.clock)
        if (
            times
            and (len(review_times) > 1 or verdict.clock is not None)
            and verdict.clock != times[0]
        ):
            return self.finish(
                'clarify',
                'Which event should fall within the requested time period?',
            )
        evidence = verdict.evidence.strip().strip('“”"').strip()
        cited = _cites(task['question'], evidence)
        if plan.aggregate is None:
            if not cited:
                return self.finish(
                    'unsupported',
                    'Please ask for a prediction of an unknown value.',
                )
        else:
            question = task['question']
            source = _period_source(task)
            periods = {
                _interval(m) for m in _PERIOD.finditer(evidence.casefold())
            }
            if len(periods) != 1 or not (cited or _cites(source, evidence)):
                return self.finish('clarify', _PERIOD_QUESTION)
            horizon = periods.pop()
            if not any(
                _interval(m) == horizon
                for m in _PERIOD.finditer(source.casefold())
            ):
                return self.finish('clarify', _PERIOD_QUESTION)
            series = plan.series
            if _has_cadence(question, plan.group_by):
                turns = task.get('clarifications', [])
                single = (
                    turns
                    and turns[-1]['prompt'] == _CADENCE_QUESTION
                    and turns[-1]['answer'].casefold().strip().rstrip('.!')
                    in {'one total', 'a single total', 'single total'}
                )
                if single and series:
                    raise StructuredDataError(
                        'Return one total over the requested interval.',
                        code='INVALID_REQUEST',
                    )
                if not single and not series:
                    return self.finish('clarify', _CADENCE_QUESTION)
            _check_window(facts, series, horizon)
        return self.finish('ready', '', candidate)

    def draft(
        self, schema: Schema, messages: list[dict[str, str]], plan: _Plan
    ) -> Text2PQLResult:
        original = messages[1]
        task = json.loads(original['content'])
        stop = self.confirm_measure(task, plan)
        if stop is not None:
            return stop
        self.evidence = _Evidence(plan.filters, plan.target.partition('.')[0])
        if (plan.aggregate or '').upper() == 'COUNT':
            table, _, col = plan.target.partition('.')
            if schema[table].primary_key == col:
                # The independent unit check confirmed one event per row.
                plan = plan.model_copy(update={'target': f'{table}.*'})
        task['plan'] = plan.model_dump()
        if plan.series:
            task['output'] = _SERIES_OUTPUT.strip()
        elif plan.aggregate:
            task['output'] = (
                'One result per group for the entire interval. Omit FORECAST and TIMEFRAMES.'
            )
        try:
            paths = _group_paths(schema, plan)
        except ValueError as exc:
            return self.finish('clarify', str(exc))
        if paths:
            task['grouping_paths'] = [
                p for routes in paths.values() for p in routes
            ]
            _grouping_choices(task, schema, plan, task['grouping_paths'])
        if plan.filters:
            task['population'] = (
                'Use = for equality with one value. IN requires at least two values.'
            )
        else:
            task['population'] = (
                'All events in the time window. Do not add a WHERE condition.'
            )
        task['previews'] = self.evidence.previews(schema, task['question'])
        self.evidence.add_spellings(task)
        messages[1] = {
            'role': 'user',
            'content': json.dumps(task, separators=(',', ':')),
        }

        while self.calls < self.limit:
            raw = self.ask(messages)
            feedback: dict[str, Any]
            try:
                action = _ACTION.validate_json(raw)
                if isinstance(action, _Stop):
                    if action.message.strip():
                        return self.requested_stop(action)
                    feedback = {'error': 'Explain the issue in one sentence.'}
                elif isinstance(action, _Explore):
                    feedback = self.evidence.lookup(schema, action)
                else:
                    candidate = PredictiveQuery(action.pql, schema)
                    facts = validate(candidate, plan=plan)
                    if action.action == 'inspect':
                        feedback = _graph_facts(candidate, facts)
                    else:
                        review = self.review(
                            original, candidate, plan, paths, facts
                        )
                        if isinstance(review, Text2PQLResult):
                            return review
                        feedback = {'error': review.message[:800]}
            except ValidationError:
                feedback = {
                    'error': 'Return a single JSON action using the documented fields.'
                }
            except StructuredDataError as exc:
                if exc.code != 'INVALID_REQUEST':
                    raise
                self.errors += 1
                feedback = {'error': str(exc)[:800]}
            messages.extend(
                [
                    {'role': 'assistant', 'content': raw},
                    {'role': 'user', 'content': json.dumps(feedback)},
                ]
            )
        return self.finish('failed', _BUDGET_MESSAGE)


def generate(
    question: str,
    schema: Schema,
    *,
    context: str | None = None,
    max_steps: int = 5,
    turns: _Turns = (),
) -> Text2PQLResult:
    """Run a bounded dialogue. Sample only filters in the checked plan."""
    if type(max_steps) is not int or not 3 <= max_steps <= 10:
        raise StructuredDataError(
            'max_steps must be from 3 to 10', code='INVALID_REQUEST'
        )
    if (
        not isinstance(question, str)
        or not question.strip()
        or not isinstance(schema, Schema)
    ):
        raise StructuredDataError(
            'Provide a question and a Schema', code='INVALID_REQUEST'
        )
    if context is not None and not isinstance(context, str):
        raise StructuredDataError(
            'context must be text', code='INVALID_REQUEST'
        )
    if not schema.tables:
        raise StructuredDataError(
            'Provide a schema with at least one table.', code='INVALID_REQUEST'
        )
    schema = schema.snapshot()
    # Consistency checking can discard stale inferred links. Check their fields first.
    for link in composite_links_of(schema):
        for part in link:
            schema[part['table']]._check_column(part['column'])
    for table in schema.tables.values():
        for key in _as_key_tuple(table.primary_key):
            table._check_column(key)
        for key in table.unique_columns:
            table._check_column(key)
        for clock in (table.time_column, *table.later_time_columns):
            if clock:
                _clock_column(schema, table.name, clock)
    schema.check_consistent()
    columns = {
        f'{name}.{column}' for name, t in schema.tables.items() for column in t
    }
    run = _Run(max_steps)
    # Only the user's words may support a filter, link or time window.
    inputs = [question, *(answer for _, answer in turns)]
    for text in inputs:
        unquoted = re.sub(r'`[^`]*`', ' ', _without_literals(text))
        if _CONTROL_REQUEST.search(unquoted):
            return run.finish(
                'unsupported',
                'Please ask only for a prediction about the supplied data.',
            )
    messages = _messages(
        '\n'.join(inputs), schema, context=context, turns=turns
    )
    plan = run.screen(messages[1], schema, columns)
    result = (
        plan
        if isinstance(plan, Text2PQLResult)
        else run.draft(schema, messages, plan)
    )
    if result.status == 'clarify':
        object.__setattr__(
            result,
            '_conversation',
            _Conversation(question, context, max_steps, turns),
        )
    return result
