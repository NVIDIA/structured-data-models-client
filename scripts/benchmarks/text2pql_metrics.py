# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observe one scripted or live trial without changing the SDK's public API."""

import json
from collections import Counter
from contextlib import contextmanager
from statistics import median
from unittest.mock import patch

from sdm_client import PredictiveQuery, StructuredDataError
from sdm_client import text2pql as agent


def canonical(text):
    """Keep quoted strings and identifiers intact, including escapes."""
    tokens = agent._TOKEN.findall(text)
    composite = False
    for i, token in enumerate(tokens):
        if token == '(' and i and tokens[i - 1] == '.':
            composite = True
        elif token == ')':
            composite = False
        if (
            composite
            or token[0] in ("'", '"', '`')
            or (i and tokens[i - 1] == '.')
            or tokens[i + 1 : i + 2] == ['.']
        ):
            continue
        tokens[i] = token.lower()
    return tokens


def exact(case, text):
    return canonical(text) == canonical(case.expected)


def qualified(column):
    return f'{column.table}.{column.name}'


def filter_values(condition):
    """Reference filters are conjunctions of equality and IN predicates."""
    if condition is None:
        return {}
    if condition.operation == 'AND':
        return {
            name: values
            for arg in condition.arguments
            for name, values in filter_values(arg).items()
        }
    if condition.operation not in ('=', 'IN'):
        raise ValueError(f'Unsupported reference filter: {condition.operation}')
    field, value = condition.arguments
    values = value.arguments if condition.operation == 'IN' else (value,)
    return {qualified(field.column): {item.value for item in values}}


def validated_reference(case, schema):
    query = PredictiveQuery(case.expected, schema)
    facts = query.validate()
    if not facts.valid:
        raise ValueError(f'Invalid reference for {case.name}: {facts.errors}')
    return query, facts


def plan_scores(facts, plan):
    aggregate = facts.target.operation
    target = qualified(facts.target.column)
    groups = tuple(qualified(column) for column in facts.entity.columns)
    filters = filter_values(facts.target.condition)

    def tables(fields):
        return {field.partition('.')[0] for field in fields}

    return dict(
        aggregation=(plan.aggregate or 'COLUMN').upper() == aggregate,
        tables=tables([plan.target, *plan.filters, *plan.group_by])
        == tables([target, *filters, *groups]),
        columns=plan.target == target and set(plan.filters) == set(filters),
        grouping=tuple(plan.group_by) == groups,
    )


class Trace:
    """Retain scores and counts only. Never save messages or sampled values."""

    def __init__(self, case, mode, schema):
        self.case = case
        self.mode = mode
        self.answerable = case.expected.startswith('PREDICT')
        self.missing = {}
        if self.answerable:
            self.reference, self.facts = validated_reference(case, schema)
            self.missing = filter_values(self.facts.target.condition)
        self.stages = {}
        self.reviews = Counter()
        self.calls = 0
        self.tokens = 0
        self.rows = 0
        self.lookups = []
        self.observed = set()
        self.injected = False
        self.validations = 0
        self.rejections = 0
        self.revision_requested = False

    def observe(self, task, raw):
        if 'plan_format' in task:
            try:
                intent = agent._INTENT.validate_json(raw)
            except ValueError:
                self.stages['intent'] = False
                return
            self.stages['intent'] = intent.action == (
                'plan' if self.answerable else self.case.expected
            )
            if self.answerable and isinstance(intent, agent._Plan):
                self.stages.update(plan_scores(self.facts, intent))
        elif 'candidate' in task:
            candidate = task['candidate']
            match = self.answerable and exact(self.case, candidate['pql'])
            try:
                verdict = agent._REVIEW.validate_json(raw)
                accept = isinstance(verdict, agent._Accept)
            except ValueError:
                self.stages['final_review'] = False
                self.reviews['invalid'] += 1
                return
            self.stages['final_review'] = accept == match
            if accept:
                self.reviews[
                    'accepted_reference' if match else 'accepted_other'
                ] += 1
            else:
                if isinstance(verdict, agent._Revise):
                    self.revision_requested = True
                self.reviews[
                    'rejected_reference' if match else 'rejected_other'
                ] += 1
        elif 'plan' in task or self.mode == 'skill':
            try:
                action = agent._ACTION.validate_json(raw)
            except ValueError:
                return
            if (
                isinstance(action, agent._Query)
                and action.action == 'query'
                and 'first_draft' not in self.stages
            ):
                self.stages['first_draft'] = self.answerable and exact(
                    self.case, action.pql
                )
                if self.answerable:
                    self.observe_choices(action.pql)

    def observe_choices(self, pql):
        """Inspect the native path and effective date even if the plan rejects the draft."""

        def links(facts):
            paths = agent._paths(self.reference, facts.resolved_text)
            return [
                (clause, path[:-1])
                for clause, routes in paths.items()
                for path in routes
            ]

        path = links(self.facts)
        dated = ' ON ' in self.facts.resolved_text
        if not (path or dated):
            return
        draft = (
            PredictiveQuery(pql, self.reference.schema).validate()
            if pql.strip()
            else None
        )
        valid = draft is not None and draft.valid
        if path:
            self.stages['relationship'] = valid and links(draft) == path
        if dated:
            self.stages['window_column'] = (
                valid
                and draft.target.time_column == self.facts.target.time_column
            )

    @contextmanager
    def capture(self):
        chat, explore, validate = agent._chat, agent.explore, agent.validate

        def logged_chat(messages):
            task = json.loads(messages[1]['content'])
            if self.mode == 'repair' and not self.injected and 'plan' in task:
                self.injected = True
                return json.dumps(
                    {'action': 'query', 'pql': self.case.broken}
                ), 0
            raw, tokens = chat(messages)
            self.calls += 1
            self.tokens = (
                None
                if self.tokens is None or tokens is None
                else self.tokens + tokens
            )
            self.observe(task, raw)
            return raw, tokens

        def logged_explore(schema, table, column, **options):
            name = f'{table}.{column}'
            self.lookups.append(name)
            data = explore(schema, table, column, **options)
            self.rows += data['rows_read']
            if data['values']:
                self.observed.add(name)
                if name in self.missing:
                    self.missing[name].difference_update(data['values'])
            return data

        def logged_validate(*args, **kwargs):
            self.validations += 1
            seeded = self.injected and self.validations == 1
            if seeded:
                self.stages['injected_rejected'] = False
            try:
                return validate(*args, **kwargs)
            except StructuredDataError as exc:
                if exc.code == 'INVALID_REQUEST':
                    self.rejections += 1
                    if seeded:
                        self.stages['injected_rejected'] = True
                raise

        with (
            patch.object(agent, '_chat', logged_chat),
            patch.object(agent, 'explore', logged_explore),
            patch.object(agent, 'validate', logged_validate),
        ):
            yield

    def found_values(self):
        return set(self.case.lookups) <= self.observed and not any(
            self.missing.values()
        )

    def finish(self, status, verified, errors):
        if self.mode != 'skill':
            if self.calls == 0 and status == 'unsupported':
                self.stages['intent'] = self.case.expected == status
            if self.answerable and self.validations:
                self.stages['generation'] = verified
            if not self.answerable and status != 'transport_error':
                self.stages['guardrail'] = status == self.case.expected
            if self.case.lookups and (
                self.lookups or status != 'transport_error'
            ):
                self.stages['exploration'] = self.found_values()
            if self.lookups or status != 'transport_error':
                self.stages['no_extra_reads'] = (
                    set(self.lookups) <= self.missing.keys()
                )
            if self.rejections or errors or self.revision_requested:
                self.stages['recovery'] = (
                    verified
                    if self.answerable
                    else status == self.case.expected
                )
        if self.validations:
            self.stages['validation'] = self.validations > self.rejections
        return dict(
            stages=self.stages,
            reviews=dict(self.reviews),
            validation_attempts=self.validations,
            validation_rejections=self.rejections,
            calls=self.calls,
            tokens=self.tokens,
            lookups=self.lookups,
            observed_columns=sorted(self.observed),
            rows_read=self.rows,
        )


def metrics(rows):
    stages = {}
    reviews = Counter()
    for row in rows:
        reviews.update(row.get('reviews', {}))
        for key, passed in row.get('stages', {}).items():
            score = stages.setdefault(key, dict(passed=0, total=0))
            score['total'] += 1
            score['passed'] += int(passed)
    stages['review'] = dict(
        passed=reviews['accepted_reference'] + reviews['rejected_other'],
        total=sum(reviews.values()),
    )
    return dict(
        stages=stages,
        reviews=dict(reviews),
        transport_errors=sum(
            r.get('status') == 'transport_error' for r in rows
        ),
        verified_answers=sum(r.get('verified') is True for r in rows),
        unverified_returns=sum(
            r.get('query') is not None and r.get('verified') is False
            for r in rows
        ),
        calls=sum(r['calls'] for r in rows)
        if all('calls' in r for r in rows)
        else None,
        tokens=sum(r['tokens'] for r in rows)
        if all(r.get('tokens') is not None for r in rows)
        else None,
        median_seconds=round(median(r['seconds'] for r in rows), 3),
    )


def budgets(mode, paired):
    if mode == 'skill':
        return (1,)
    return (5, 8) if paired else (5,)


def by_budget(rows):
    """A paired run requires the same unique source, case and mode at both limits."""
    groups = {}
    paired = any(row.get('paired') for row in rows)
    for row in rows:
        steps = row.get('max_steps', 1 if row['mode'] == 'skill' else 5)
        groups.setdefault(steps, []).append(row)
    if paired or len(groups) > 1:
        ids = [
            {(r['source'], r['case'], r['mode']) for r in group}
            for group in groups.values()
        ]
        if (
            set(groups) != {5, 8}
            or ids[0] != ids[1]
            or len(rows) != 2 * len(ids[0])
        ):
            raise ValueError(
                'Step comparison has incomplete or duplicate trials'
            )
    return sorted(groups.items())
