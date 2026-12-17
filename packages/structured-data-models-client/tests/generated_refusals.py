# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The refusal register: every refusal a generated case may end in.

Each entry names the oracle's rule it stands for (`generated_oracle.
NoAnswer.reason`), the refusal's sentence (`StructuredDataError.
_sentence`, the stable identifier of one refusal), why no answer exists,
the remedy, words the refusal must hold (`says`, and where a rule is worded
per column one of `one_of`), and the date the owner approved it. Checked both
ways: where the oracle finds no answer the client must refuse with the
entry's sentence and words, and a refusal with no entry fails the run.
Adding an entry is the owner's decision
(`docs/development/designs/generated-coverage.md`, 4); the entries of
2 Dec are the owner's scope note for the generated suite: a semantic type
a column cannot hold, and a target no model can predict, are expected
refusals.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Refusal:
    reason: str
    sentence: str
    why: str
    remedy: str
    #: Words the refusal holds, every one.
    says: tuple[str, ...]
    approved: str | None
    #: Words of which the refusal holds at least one, where a rule is
    #: worded per column.
    one_of: tuple[str, ...] = ()
    #: Exact alternative sentences only when independent rules both refuse.
    other_sentences: tuple[str, ...] = ()

    def missing(self, text: str) -> list[str]:
        """The words the refusal `text` should hold and does not."""
        out = [words for words in self.says if words not in text]
        if self.one_of and not any(words in text for words in self.one_of):
            out.append(' or '.join(repr(w) for w in self.one_of))
        return out


REGISTER: list[Refusal] = [
    Refusal(
        reason='required-links',
        sentence='target_path_incomplete',
        why='A multi-hop target must not silently discard in-window facts '
        'whose required parents or intermediate bridge entries are absent.',
        remedy='Repair missing parents or bridge entries before calculating '
        'complete totals.',
        says=(
            'required links',
            'requested target windows',
            'Repair missing parents or bridge entries',
        ),
        approved='2026-12-07',
    ),
    Refusal(
        reason='required-links-or-no-context',
        sentence='target_path_incomplete',
        other_sentences=(
            'context_too_restrictive',
            'no_label',
            'no_label_filtered',
        ),
        why='The independent graph check proves missing required links and '
        'the independent label calculation proves no context examples. '
        'Either existing refusal is valid; no total can be returned.',
        remedy='Repair required links and supply rows or filters that yield '
        'context examples.',
        says=(),
        one_of=('required links', 'Failed to collect any context examples'),
        approved='2026-12-07',
    ),
    Refusal(
        reason='past',
        sentence='unresolved',
        why='A target window that ends at the prediction time reads rows '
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
    Refusal(
        reason='meaning',
        sentence='meaning_not_carried',
        why='A column cannot mean what its values cannot be: booleans are not '
        'numbers, numbers are not free text, timestamps are only timestamps.',
        remedy='Declare a semantic type the column can hold, or convert it.',
        says=('which cannot mean',),
        approved='2026-12-02',
    ),
    Refusal(
        reason='not-dates',
        sentence='frame_time_empty',
        why='A text column declared a timestamp whose values read as no date.',
        remedy='Supply timestamps, or declare the column as text.',
        says=('read as a date',),
        approved='2026-12-02',
    ),
    Refusal(
        reason='aggregate',
        sentence='unresolved',
        why='SUM, AVG, MIN and MAX aggregate numbers; a category, an ID, free '
        'text or a timestamp has no sum or order a model predicts.',
        remedy='Aggregate a numerical column, or COUNT the rows.',
        says=(),
        one_of=(
            'can only operate on integers and floats',
            'categorical columns are not supported',
            'ID columns are not supported',
            'not intended to operate on foreign keys and ID-type columns',
            'which cannot be predicted',
        ),
        approved='2026-12-02',
    ),
    Refusal(
        reason='unpredictable',
        sentence='unresolved',
        why='Free text and timestamps are not values a model predicts.',
        remedy='Predict a numerical or categorical column.',
        says=(),
        one_of=(
            'which cannot be predicted',
            'Aggregations of text columns are not supported',
            'Aggregations of timestamp columns are not supported',
        ),
        approved='2026-12-02',
    ),
    Refusal(
        reason='linked-target',
        sentence='unresolved',
        why='A static target is one value for each entity; a column of a '
        'table many of whose rows one entity reaches has none.',
        remedy='Aggregate the other table inside a window, or filter on it.',
        says=('we have found multiple',),
        approved='2026-12-02',
    ),
    Refusal(
        reason='event-column',
        sentence='unresolved',
        why='The entity filter compares one value for each entity; a column '
        'of a table many of whose rows one entity reaches has no one value.',
        remedy='Move the condition inside an aggregation, such as '
        'COUNT(t.* WHERE ..., -INF, 0, days) > 0.',
        says=('Move this condition inside an aggregation',),
        one_of=(),
        approved='2026-12-03',
    ),
    Refusal(
        reason='missing-foreign-key',
        sentence='unresolved',
        why='With no path written, an aggregation follows the one foreign '
        "key of its table that points at the entity's key, and a column of "
        'another table the one link up to its key; there is none. No path '
        "can be written that leaves the entity's table by a column other "
        'than its key, or from the values of a column.',
        remedy='Write the path the aggregation or the column follows, or '
        'ask for the entities of a table the path starts from by its key.',
        says=('No foreign key of table',),
        approved='2026-12-16',
    ),
    Refusal(
        reason='ambiguous-foreign-key',
        sentence='unresolved',
        why='Two foreign keys join the same two tables, and the query does '
        'not say which one it follows.',
        remedy='Write the path the aggregation or the column follows.',
        says=('so the query must write the one it follows',),
        approved='2026-12-16',
    ),
    Refusal(
        reason='link-not-the-key',
        sentence='link_not_the_key',
        why="A link points at a column that is neither its table's key nor "
        'declared unique, so one row may reach several. The schema is '
        'refused as it is built, whatever the query asks.',
        remedy='Declare the column unique, or remove the relationship.',
        says=('does not join to a primary key or a unique column', 'unique'),
        approved='2026-12-16',
    ),
    Refusal(
        reason='link-composite-key',
        sentence='link_composite_key',
        why='A link points at one column of a key of several, from a table '
        "that does not hold the key's other columns. The schema is refused "
        'as it is built, whatever the query asks.',
        remedy="Name the referring columns as the key's columns are named, "
        'or declare that column unique.',
        says=(
            'cannot be the target of a relationship',
            'declare that column unique',
        ),
        approved='2026-12-16',
    ),
    Refusal(
        reason='many-rows',
        sentence='unresolved',
        why="A column in an aggregation's filter is one value for each row "
        'aggregated; a column of a table many of whose rows one such row '
        'reaches has none.',
        remedy='Filter on a column one row holds, or aggregate the other '
        'table instead.',
        says=('holds many rows for one row of table',),
        approved='2026-12-16',
    ),
]


REGISTER.append(
    Refusal(
        reason='no-context',
        sentence='context_too_restrictive',
        why='No entity has a label at any moment before the context anchor: '
        'there is no example to learn from.',
        remedy='Loosen the filters, widen the window, or move the context '
        'anchor.',
        says=('Failed to collect any context examples',),
        approved='2026-12-02',
    )
)


def entry(reason: str) -> Refusal | None:
    """The approved entry for the oracle's rule `reason`."""
    for refusal in REGISTER:
        if refusal.reason == reason and refusal.approved:
            return refusal
    return None
