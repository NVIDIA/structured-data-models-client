# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""The tables a request is about, and what the model should make of them.

A:class:`Schema` holds your tables, what each column means, and how the tables
relate. One table or many is the same object. A single-table model is the
degenerate case of the same shape, not a second system, which is why this is
not called a graph.

Everything is inferred. You override only where inference is wrong:

>>> schema = Schema.from_data({'users': users_df})
>>> schema['users'].primary_key = 'user_id'
>>> schema['users']['churn'].stype = 'categorical'

**:meth:`Schema.from_data` reads values, so a code stored as a number reads
as a number.** A postcode, a store number or a status code is ``numerical``
there, and the model will treat its distances as meaningful. No amount of
inference settles that. Only you know the column is a label. Correct it:

>>> schema['users']['zip_code'].stype = 'categorical'

:meth:`Schema.from_source` guesses by other rules, so it can read the same
column differently. Declare types where the guess matters.

Relationship inference is deliberately conservative in the same spirit: it
links a column only to a primary key of exactly the same name, so
``orders.user_id`` finds ``users.user_id`` but not ``users.id``. A wrong link
changes what the model is shown and is harder to notice than a missing one, so
pass ``relationships=`` when the names do not line up.

Nothing here contacts a model. Inference reads your frames locally.
"""

from __future__ import annotations

import functools
import io
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

import pandas as pd

from sdm_client.core.warnings import SDMWarning
from sdm_client.errors import StructuredDataError
from sdm_client.inference import InferenceConfig
from sdm_client.reports import (
    ColumnMetadata,
    LinkMetadata,
    LinkReport,
    MetadataReport,
    TableMetadata,
)
from sdm_client.wire import (
    UNTYPED,
    infer_tfm_dtype,
    require_scalar_cells,
)

if TYPE_CHECKING:
    from sdm_client._rust.results import SourceFacts
    from sdm_client.provider import Source
    from sdm_client.relational_task import RelationalTask
    from sdm_client.request import Request
    from sdm_client.static_range import StaticRangeTarget

# Semantic types this client can declare. These are the contract's, and match
# ``predictive_query.Stype`` one for one.
SEMANTIC_TYPES = frozenset(
    {
        'ID',
        'categorical',
        'multicategorical',
        'numerical',
        'sequence',
        'text',
        'timestamp',
    }
)

# Above this many distinct values, a string column is prose rather than a set
# of labels. The exact number matters less than having one: a model encodes
# the two differently, and 'text' on a 3-value column wastes the signal.
_MAX_CATEGORICAL_CARDINALITY = 64

_T = TypeVar('_T', bound='_TableShape')


@dataclass
class Column:
    r"""Describe one column and how the model should treat it.

    Attributes:
        name: The column name, as it appears in the frame.
        dtype: The wire dtype, e.g. ``'int64'`` or ``'timestamp[us]'``.
            Inferred from the values; correcting it is rarely necessary.
        stype: What the column *means*: ``'numerical'``, ``'categorical'``,
            ``'ID'``, ``'text'``, ``'timestamp'``. This is the one worth
            correcting: it decides how the model encodes the column.
        timestamp_format: A calendar pattern or Unix epoch unit for reading this
            column as a time. The default uses the standard date reader.
        stype_declared: Whether the meaning was assigned rather than inferred.
            An all-null column is typed ``categorical`` because a schema has to
            say something, and that placeholder is not a claim about the
            values; a meaning the caller assigned is. Recorded so the two can
            be told apart, since only the second is worth refusing a
            contradiction against.
        untyped: Whether the values carried no type at all, as in an all-null
            object column. ``dtype`` is ``'string'`` for those, because a
            schema has to name something and a string round-trips whatever
            arrives, but the frame being scored may hold real values and
            decide the dtype instead. Recorded so the adapter can read it
            here rather than re-deriving it from the frame, which is how the
            schema and the request came to disagree.
    """

    name: str
    dtype: str
    stype: str
    timestamp_format: str | None = None
    untyped: bool = field(init=False, default=False)
    stype_declared: bool = field(init=False, default=False)
    _stype_before_key: str | None = field(init=False, default=None, repr=False)
    #: What the source said of the column, where the core described it
    #: (``sdm_client._rust.results.SourceFacts``): kept with the
    #: column, copied and pickled with it, and handed back whole to the
    #: core, which reads a column with none from the source. Out of repr
    #: and equality, so a column is what it says, however it was made.
    _source: SourceFacts | None = field(
        init=False, default=None, repr=False, compare=False
    )

    def __init__(
        self,
        name: str,
        dtype: str,
        stype: str,
        timestamp_format: str | None = None,
    ) -> None:
        self.name = name
        self.dtype = dtype
        self.timestamp_format = timestamp_format
        self.stype = stype

    def _mark_as_key(self) -> None:
        r"""Type this column as an identifier because the schema joins on it.

        A key typed from its dtype alone becomes ``numerical``, the model
        stores it as a float, and the join against an integer key fails
        downstream. That is true of a column the caller called ``numerical``
        too: what a key means is settled by its being a key, not by a
        preference, so a declared meaning is overridden here rather than
        honoured. Like an inferred meaning, it is recorded so it returns if
        the column stops being a key.

        This goes around ``__setattr__``: routed through it the schema's own
        marking set ``stype_declared``, becoming indistinguishable from a
        meaning the caller chose, and what had been decided was gone with
        nothing to restore.
        """
        if self.stype == 'ID':
            return
        object.__setattr__(self, '_stype_before_key', self.stype)
        object.__setattr__(self, 'stype', 'ID')

    def _release_as_key(self) -> None:
        r"""Restore a column's meaning after the schema stops joining on it.

        Through the same adoption an assignment goes through: a column that
        means `timestamp` orders the table it belongs to, and restoring the
        meaning around that left a table saying it held a timestamp while
        naming no time column. `check_consistent` accepted that state, and
        every temporal query then failed on.
        """
        if self._stype_before_key is None:
            return
        restored = self._stype_before_key
        object.__setattr__(self, 'stype', restored)
        object.__setattr__(self, '_stype_before_key', None)
        if restored == 'timestamp':
            self._adopt_as_time_column()

    def __setattr__(self, key: str, value: Any) -> None:
        r"""Assign a field, keeping the three that describe each other true.

        `untyped` is derived rather than declared. It records that inference
        found no type, and the adapter reads it as authority over `dtype`, so
        letting it be set is letting a column claim a dtype and hold none.
        Naming the dtype is the information it was missing, which is why doing
        so clears it and the adapter stops substituting.

        `stype_declared` separates a meaning that was chosen from one that was
        inferred, and a second assignment is what distinguishes them.
        """
        if (
            key == 'timestamp_format'
            and value is not None
            and (not isinstance(value, str) or not value.strip())
        ):
            raise StructuredDataError(
                f'column {self.name!r} requires a nonempty timestamp format',
                code='INVALID_REQUEST',
            )
        if key == 'untyped':
            raise StructuredDataError(
                "'untyped' is inferred from the values and cannot be set; "
                'assign the dtype you want instead',
                code='INVALID_REQUEST',
            )
        if key == 'stype':
            from sdm_client._rust import edits

            if edits.column(self, value):
                return
            edits.check_column(self, value, validate_stype=True)
            if hasattr(self, 'stype'):
                object.__setattr__(self, 'stype_declared', True)
        if key == 'dtype' and getattr(self, 'untyped', False):
            object.__setattr__(self, 'untyped', False)
        object.__setattr__(self, key, value)
        if key == 'stype' and value == 'timestamp':
            self._adopt_as_time_column()
        if key == 'stype':
            self._stay_a_key_if_the_schema_joins_on_this(value)

    def _stay_a_key_if_the_schema_joins_on_this(self, declared: str) -> None:
        r"""Put ``ID`` back if this column is one the schema joins on.

        A key's meaning is settled by its being a key, and the schema says so
        wherever it is asked. The answer was only re-derived when the
        keys changed, so between declaring a meaning on a live key and the
        next such moment the column read as whatever was declared. Nothing was
        sent that way, because a request re-derives as it takes its copy; the
        object simply described itself wrongly in the meantime.

        The declaration replaces what there was to give back, rather than
        being discarded beside it: declaring ``ID`` on a column that is
        already a key left the meaning inference had found still recorded, and
        moving the key elsewhere handed that back over the caller's own word.
        """
        if declared == 'ID':
            object.__setattr__(self, '_stype_before_key', None)
            return
        table = getattr(self, '_table', None)
        schema = getattr(table, '_schema', None) if table is not None else None
        if schema is None:
            if table is not None and self.name in _as_key_tuple(
                getattr(table, 'primary_key', None)
            ):
                self._mark_as_key()
            return
        schema._mark_key_columns()

    def _adopt_as_time_column(self) -> None:
        r"""Let a column named as a timestamp order the table it belongs to.

        Naming a time column already sets that column's stype. Only that
        direction was wired, so
        a caller correcting an inferred schema the way the SDK's own error
        messages teach, ``schema[table][column].stype = 'timestamp'``, got
        a table reporting `stype='timestamp'` and `time_column=None` at the
        same time, and every temporal query on it was refused for want of a
        time column the schema said was there.

        Only an absent time column is filled: naming a second timestamp does
        not displace the first. Nothing is adopted when inference already
        chose, so this resolves the contradiction rather than overriding a
        decision.

        A column that is also part of the key is left alone rather than
        refused: the two meanings contradict, and raising from an stype
        assignment would report it from the wrong place. `check_consistent`
        is where that is said.

        The time column is set directly because the checked route assigns this
        column's stype, which would re-enter here before the attribute it
        guards on exists.
        """
        table = getattr(self, '_table', None)
        if table is None or getattr(table, 'time_column', None) is not None:
            return
        if self.name in _as_key_tuple(getattr(table, 'primary_key', None)):
            return
        object.__setattr__(table, 'time_column', self.name)

    def check_consistent(self) -> None:
        r"""Refuse a column whose storage and meaning contradict each other.

        Assigning a meaning is checked against the storage as it happens, but
        the reverse is not, because a caller re-declaring storage often has to
        set the two one at a time and either order passes through a pair that
        does not hold. The pair is asked about here instead, once the caller
        has finished and before anything is sent.
        """
        if self.dtype is None or self.stype is None:
            return
        from sdm_client._rust import edits

        edits.check_column(self, self.stype, validate_stype=False)

    @staticmethod
    def _check_stype(value: Any) -> None:
        if value not in SEMANTIC_TYPES:
            raise StructuredDataError(
                f'{value!r} is not a semantic type; use one of '
                f'{sorted(SEMANTIC_TYPES)}',
                code='INVALID_REQUEST',
            )

    def _check_supports_dtype(self, stype: str, dtype: str | None) -> None:
        r"""Refuse a meaning the values cannot carry.

        The language already decides this, and used to decide it at
        ``materialize``, several cells after the assignment that caused it,
        as a bare ``ValueError``. Asking the same question here changes only
        when the answer arrives. Nothing is refused that was going to be
        accepted.
        """
        if dtype is None:
            return
        if not supports_dtype(stype, dtype):
            raise StructuredDataError(
                f'column {self.name!r} holds {dtype!r}, which cannot mean '
                f'{stype!r}',
                code='INVALID_REQUEST',
            )

    def __repr__(self) -> str:
        untyped = ', untyped=True' if self.untyped else ''
        return (
            f'Column({self.name!r}, dtype={self.dtype!r}, '
            f'stype={self.stype!r}{untyped})'
        )


class _TableShape:
    r"""What a table says about itself, whether or not it holds the rows.

    Keys, the time column and what each column means are declared the same
    way on a table of rows and on one that stays in its source; only the
    checks that read rows differ, and those ask for the rows rather than
    assume them.
    """

    name: str
    columns: dict[str, Column]
    primary_key: str | tuple[str, ...] | None
    time_column: str | None
    end_time_column: str | None
    duplicate_keys: int | None

    @property
    def later_time_columns(self) -> tuple[str, ...]:
        r"""The table's other time columns, after:attr:`time_column`, as
        ``time_columns=`` named them when the schema was built. Each is
        blanked on a row while it is after the example's anchor."""
        return getattr(self, '_later_time_columns', ())

    @property
    def unique_columns(self) -> tuple[str, ...]:
        r"""The columns declared unique, as ``unique_columns=`` or
        :meth:`Schema.with_unique_columns` named them. A relationship may
        point at one, as at the key."""
        return getattr(self, '_unique_columns', ())

    def metadata_report(self) -> TableMetadata:
        """Snapshot existing metadata without reading table rows, with
        where each type and the key came from where the schema recorded
        it."""
        key = self.primary_key
        held = getattr(self, '_schema', None)
        holds = held is not None and any(
            table is self for table in vars(held).get('_tables', {}).values()
        )
        state = (getattr(held, '_inference', None) if holds else None) or {}
        declared = state.get('stype_declared')
        given = (
            None
            if declared is None
            else {
                ref['column'] for ref in declared if ref['table'] == self.name
            }
        )
        return TableMetadata(
            self.name,
            tuple(
                ColumnMetadata(
                    c.name,
                    c.dtype,
                    c.stype,
                    None if given is None else c.name not in given,
                )
                for c in self.columns.values()
            ),
            ()
            if key is None
            else (key,)
            if isinstance(key, str)
            else tuple(key),
            self.time_column,
            getattr(self, 'end_time_column', None),
            self.name in state.get('key_inferred', ()),
        )

    def print_metadata(self) -> None:
        """Print existing table metadata locally."""
        self.metadata_report().print()

    def _own_columns(self) -> None:
        r"""Point every column at this table, and take a copy of any that is
        already pointing somewhere else.

        The back-reference is what lets a column make itself the time column
        when it is told it is a timestamp. One `Column` handed to two tables
        could only point at one of them, so setting the stype through the
        first would have ordered the second. A column belongs to a table;
        handing the same one to two is asking for two columns.

        A borrowed column is copied into a new dict, so that a caller holding
        the one they passed does not find entries in it they did not put
        there. The back-reference itself is set directly: it is not a field,
        and must stay out of equality and `repr`.
        """
        # By identity. A `Table` is a dataclass, so `in (None, self)` asks
        # `==`, which compares the frames inside and raises on any table that
        # holds one.
        borrowed = [
            name
            for name, column in self.columns.items()
            if (owner := getattr(column, '_table', None)) is not None
            and owner is not self
        ]
        if borrowed:
            object.__setattr__(self, 'columns', dict(self.columns))
            for name in borrowed:
                self.columns[name] = _copy_column(self.columns[name])
        for column in self.columns.values():
            object.__setattr__(column, '_table', self)

    def __eq__(self, other: object) -> bool:
        r"""Whether two tables describe the same thing.

        Written out because the generated one compares the frames with `==`,
        which for a DataFrame is a frame of booleans. Asking whether two
        tables are equal raised `ValueError: The truth value of a DataFrame is
        ambiguous` from inside pandas, naming nothing the caller wrote. The
        rows are compared as rows, and everything else by value, which is what
        the question means.
        """
        if not isinstance(other, _TableShape) or type(other) is not type(self):
            return NotImplemented
        described = (
            self.name == other.name
            and self.columns == other.columns
            and _as_key_tuple(self.primary_key)
            == _as_key_tuple(other.primary_key)
            and self.time_column == other.time_column
            and self.later_time_columns == other.later_time_columns
            and self.unique_columns == other.unique_columns
            and getattr(self, 'end_time_column', None)
            == getattr(other, 'end_time_column', None)
            and getattr(self, '_calculated_columns', ())
            == getattr(other, '_calculated_columns', ())
            and getattr(self, 'source_name', None)
            == getattr(other, 'source_name', None)
        )
        if not described:
            return False
        mine = getattr(self, 'data', None)
        theirs = getattr(other, 'data', None)
        if mine is None or theirs is None:
            return mine is theirs
        return bool(mine.equals(theirs))

    __hash__ = None  # type: ignore[assignment]

    def __copy__(self: _T) -> _T:
        r"""A shallow copy is still a table of its own columns.

        Sharing them left the copy unable to answer for itself. Its columns
        pointed at the table they came from, so changing the copy's key typed
        nothing. It could also retype the original once the copy was put in a
        schema.
        """
        return _copy_table(self)

    def __setattr__(self, key: str, value: Any) -> None:
        r"""A key or time column named is checked and made on the core, over
        the schema holding this table, or this table alone; any other field,
        and one given a table still being built, is assigned."""
        if key in ('primary_key', 'time_column', 'end_time_column'):
            from sdm_client._rust import edits

            if edits.table(self, key, value):
                return
        object.__setattr__(self, key, value)

    def _check_name(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise StructuredDataError(
                f'The name {name!r} must be a non-empty string.',
                code='INVALID_REQUEST',
            )
        name_invalid_chars = _invalid_name_chars(name)
        if len(name_invalid_chars) > 0:
            raise StructuredDataError(
                f'The name {name!r} contains '
                f'one or more invalid characters: {name_invalid_chars}.',
                code='INVALID_REQUEST',
            )

    def _check_column(self, name: str) -> None:
        if name not in getattr(self, 'columns', {}):
            raise StructuredDataError(
                f'table {self.name!r} has no column {name!r}; it has '
                f'{sorted(getattr(self, "columns", {}))}',
                code='INVALID_REQUEST',
            )

    def __getitem__(self, column: str) -> Column:
        try:
            return self.columns[column]
        except KeyError:
            raise StructuredDataError(
                f'table {self.name!r} has no column {column!r}; it has '
                f'{sorted(self.columns)}',
                code='INVALID_REQUEST',
            ) from None

    def __contains__(self, column: object) -> bool:
        return column in self.columns

    def __iter__(self) -> Iterator[str]:
        return iter(self.columns)

    def __len__(self) -> int:
        return len(self.columns)


# `eq=False` on both, so the comparison above is the one they use: a
# generated one would compare the frames with `==`.
@dataclass(eq=False)
class Table(_TableShape):
    r"""One table: its rows, its columns, and which column identifies a row.

    Attributes:
        name: The name the schema knows this table by. A query names columns
            through it, so it is part of the interface rather than a label.
        data: The rows.
        columns: Column metadata, keyed by column name.
        primary_key: The column identifying a row, or ``None``. A single-table
            request needs none; a relational one needs one per table, and it is
            inferred, so you rarely set it.
        time_column: The column ordering rows in time, or ``None``. Only a
            temporal question needs one.
    """

    name: str
    data: pd.DataFrame
    columns: dict[str, Column]
    primary_key: str | tuple[str, ...] | None = None
    time_column: str | None = None
    end_time_column: str | None = None
    #: How many rows repeat a primary key value another row already used.
    #: Inference tolerates a few, deliberately; this is what it tolerated.
    #: Not an init argument: the generated ``__init__`` assigns fields in
    #: order, so a settable one would overwrite what assigning the key just
    #: computed, and every explicitly-built table would report zero.
    duplicate_keys: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        r"""Check the names and the cells, and take ownership of the columns.

        `Schema.from_data` checks the cells while inferring, but a hand-built
        `Table` reached the adapters unchecked, where a list cell surfaced
        much later as `TypeError: unhashable type: 'list'` raised from label
        collection, naming nothing the caller had written.
        """
        self._check_name(self.name)
        frame = getattr(self, 'data', None)
        if frame is not None:
            for column in frame.columns:
                self._check_name(column)
                require_scalar_cells(frame[column], f'{self.name}.{column}')
        self._own_columns()

    def __repr__(self) -> str:
        key = f', primary_key={self.primary_key!r}' if self.primary_key else ''
        time = f', time_column={self.time_column!r}' if self.time_column else ''
        repeats = (
            f', {self.duplicate_keys} repeated keys'
            if self.duplicate_keys
            else ''
        )
        return (
            f'Table({self.name!r}, {len(self.data)} rows, '
            f'{len(self.columns)} columns{key}{time}{repeats})'
        )


@dataclass(eq=False)
class SourceTable(_TableShape):
    r"""One table that stays in its source: its columns, and its keys.

    Built by:meth:`Schema.from_source`. It holds no rows: sampling reads them
    from the source, a hop at a time, when a query is materialized. Keys, time
    columns and semantic types are corrected exactly as on a:class:`Table`.

    Attributes:
        name: The name the schema knows this table by. A query names columns
            through it.
        source_name: The table's name in the source.
        columns: Column metadata, keyed by column name.
        primary_key: The column identifying a row, or ``None``.
        time_column: The column ordering rows in time, or ``None``.
    """

    name: str
    source_name: str
    columns: dict[str, Column]
    primary_key: str | tuple[str, ...] | None = None
    time_column: str | None = None
    end_time_column: str | None = None
    #: How many rows repeat a primary key value another row already used, as
    #::meth:`Schema.from_source` counted them in the source. Zero for a key
    #: the source enforces, and for a table with no key. ``None`` where
    #: nothing was counted: ``check_keys=False``, a semantic model's table,
    #: or a key named after the schema was built.
    duplicate_keys: int | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self._check_name(self.name)
        if not isinstance(self.source_name, str) or not self.source_name:
            raise StructuredDataError(
                f'table {self.name!r} needs the name it has in its source, '
                f'got {self.source_name!r}',
                code='INVALID_REQUEST',
            )
        for column in self.columns:
            self._check_name(column)
        self._own_columns()

    def __delitem__(self, column: str) -> None:
        r"""Leave a column out: it is neither read from the source nor sent.

        >>> del schema['orders']['rowguid']

        A table in its source cannot be edited to suit a request, and some
        columns only mislead a model: a per-row UUID identifies a row and
        says nothing about it. A table of frames drops a column from its frame
        before:meth:`Schema.from_data` instead.
        """
        if _edits_on_the_core(getattr(self, '_schema', None)):
            # A core-built schema's table: the core checks and makes the
            # edit, and its answer is stored.
            from sdm_client._rust import edits

            if edits.leave_out(self, column):
                return
        self._check_column(column)
        role = (
            'primary key'
            if column in _as_key_tuple(self.primary_key)
            else 'time column'
            if column == self.time_column
            else None
        )
        if role is not None:
            raise StructuredDataError(
                f"{self.name}.{column} is the table's {role}; set that to "
                f'something else, or None, before leaving the column out',
                code='INVALID_REQUEST',
            )
        del self.columns[column]

    def __repr__(self) -> str:
        key = f', primary_key={self.primary_key!r}' if self.primary_key else ''
        time = f', time_column={self.time_column!r}' if self.time_column else ''
        return (
            f'SourceTable({self.name!r}, from {self.source_name!r}, '
            f'{len(self.columns)} columns{key}{time})'
        )


class ColumnPairs(Mapping[str, str]):
    r"""A relationship's column pairs, each column of the source to the
    column of the target it names, in the order given. Read-only; equal to
    the same pairs in any order."""

    __slots__ = ('_pairs',)
    _pairs: tuple[tuple[str, str], ...]

    def __init__(self, pairs: Iterable[tuple[str, str]]) -> None:
        object.__setattr__(self, '_pairs', tuple(pairs))

    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError('column pairs cannot be changed')

    def __getitem__(self, source: str) -> str:
        for column, target in self._pairs:
            if column == source:
                return target
        raise KeyError(source)

    def __iter__(self) -> Iterator[str]:
        return (column for column, _ in self._pairs)

    def __len__(self) -> int:
        return len(self._pairs)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mapping):
            return NotImplemented
        return set(self.items()) == set(other.items())

    def __hash__(self) -> int:
        return hash(frozenset(self._pairs))

    def __repr__(self) -> str:
        return repr(dict(self._pairs))

    def __reduce__(self) -> tuple[Any, ...]:
        return (ColumnPairs, (self._pairs,))


@dataclass(frozen=True)
class Relationship:
    r"""A foreign key: ``source_table.source_column`` points at a table's key.

    Directed from the many side to the one side, which is the direction a join
    reads and the direction the wire envelope carries.

    One column a side takes four arguments:
    ``Relationship('Sales', 'StoreKey', 'Stores', 'StoreKey')``. A link of
    several columns pairs each source column with the target column it
    names, and takes three:
    ``Relationship('Sales', {'StoreKey': 'StoreKey', 'Month': 'Month'},
    'Budget')``. Its ``source_column`` then holds the pairs, read-only, and
    two relationships with the same pairs in another order are equal. One
    pair is the link of one column:
    ``Relationship('Sales', {'StoreKey': 'StoreKey'}, 'Stores')`` is
    ``Relationship('Sales', 'StoreKey', 'Stores', 'StoreKey')``.
    """

    source_table: str
    source_column: str | Mapping[str, str]
    target_table: str
    target_column: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.source_column, Mapping) and not isinstance(
            self.source_column, ColumnPairs
        ):
            object.__setattr__(
                self, 'source_column', ColumnPairs(self.source_column.items())
            )
        pairs = self.source_column
        if (
            isinstance(pairs, ColumnPairs)
            and len(pairs) == 1
            and self.target_column is None
        ):
            # One pair is the link of one column, in its four-field form.
            ((source, target),) = pairs.items()
            object.__setattr__(self, 'source_column', source)
            object.__setattr__(self, 'target_column', target)

    def _ends(self) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        r"""Each end's columns, pair by pair; None for a shape no
        relationship takes."""
        column, target = self.source_column, self.target_column
        if isinstance(column, str) and isinstance(target, str):
            return (column,), (target,)
        if isinstance(column, ColumnPairs) and target is None:
            return tuple(column), tuple(column.values())
        return None

    def __repr__(self) -> str:
        ends = self._ends()
        if ends is None or not isinstance(self.source_column, ColumnPairs):
            return (
                f'{self.source_table}.{self.source_column} -> '
                f'{self.target_table}.{self.target_column}'
            )
        return (
            f'{self.source_table}.{_columns_text(ends[0])} -> '
            f'{self.target_table}.{_columns_text(ends[1])}'
        )


class RelationshipOrigin(NamedTuple):
    """An existing relationship and its engine-recorded origin."""

    relationship: Relationship
    origin: str


class Schema:
    r"""The tables a request is about.

    Build one with:meth:`from_data`. Index it by table name, and index a table
    by column name:

    >>> schema = Schema.from_data({'users': users, 'orders': orders})
    >>> schema['orders']['price'].stype
    'numerical'

    One table and many tables are the same object. A single-table model simply
    rejects a schema that has relationships, and says so before anything is
    sent.
    """

    _text2pql_values: tuple[str, ...] = ()

    def with_text2pql_values(self, columns: Sequence[str]) -> Schema:
        """Return a schema copy allowing Text2PQL to sample only these columns.

        Use table.column names. The list replaces any previous permissions.
        An empty list disables previews. Rows and the Source are shared.
        This controls samples sent to the chat model, not access to predictions.
        """
        allowed = self._checked_columns(columns)
        copied = self.snapshot()
        copied._text2pql_values = tuple(dict.fromkeys(allowed))
        return copied

    def _checked_columns(self, columns: Sequence[str]) -> tuple[str, ...]:
        if isinstance(columns, Sequence) and not isinstance(
            columns, (str, bytes)
        ):
            names = tuple(columns)
            for name in names:
                if not isinstance(name, str) or name.count('.') != 1:
                    break
                table, column = name.split('.')
                if (
                    table not in self.tables
                    or column not in self.tables[table].columns
                ):
                    break
            else:
                return names
        raise StructuredDataError(
            'Specify existing columns as a list of table.column names.',
            code='INVALID_REQUEST',
        )

    def check_consistent(self) -> None:
        r"""Refuse any column whose storage and meaning contradict, and any
        relationship that cannot join.

        Asked once, as the schema becomes a request, because a caller
        re-declaring a column sets its storage and its meaning one at a time
        and either order passes through a pair that does not hold.

        The relationships are asked about here as well as on assignment.
        `relationships` is an ordinary list, so `schema.relationships.append(
        link)` reaches it without passing the setter, and this is the question
        a caller runs to find out whether their schema holds together. It
        should not be the one place that does not look.

        Which columns are keys is re-derived first. `tables` and a table's
        `columns` are ordinary dictionaries, so a table or a column replaced
        through one arrives never having been asked, and a relationship key
        left typed ``numerical`` would otherwise pass this and be sent as a
        float.
        """
        from sdm_client._rust import edits

        edits.check_schema(self)

    def __init__(
        self,
        tables: Mapping[str, Table | SourceTable],
        relationships: Sequence[Relationship] = (),
        *,
        source: Source | None = None,
    ) -> None:
        _require_one_kind_of_table(tables, source)
        self._source = source
        # Copied, because a schema types the key columns of its own tables
        # and two schemas handed the same ones fought over them: building an
        # unlinked schema retyped a linked schema's join key, and checking the
        # linked one retyped the unlinked one's back.
        self._tables = {
            name: _copy_table(table) for name, table in tables.items()
        }
        # Declared source metadata is editable without pretending a catalog
        # described it. Only actual frame tables carry frame observations.
        origin = (
            'frames'
            if source is None
            and all(isinstance(table, Table) for table in self._tables.values())
            else 'declared'
        )
        object.__setattr__(self, '_core_origin', origin)
        for table in self._tables.values():
            object.__setattr__(table, '_core_origin', origin)
            object.__setattr__(table, '_schema', self)
        # Fresh declarations are distinguishable from older records whose
        # inference history was never recorded. Missing choices stay inferable.
        self._inference: dict[str, Any] | None = {
            'unknown_tables': [],
            'key_declared': [
                name
                for name, table in self._tables.items()
                if table.primary_key
            ],
            'time_declared': [
                name
                for name, table in self._tables.items()
                if table.time_column is not None
            ],
            'times': {},
            'links': [],
        }
        object.__setattr__(self, 'relationships', _Links([], self))
        self.relationships = relationships
        # The engine's own reading of the source's tables, kept so that each
        # question does not read them again. Set by the first read.
        self._engine_tables: Any = None
        self._conversion_notes: tuple[str, ...] = ()
        # This constructor takes declared relationships, including an empty
        # list. Only from_data/from_source infer links; snapshot/copy preserve
        # the compound links already held by a schema.

    def static_range_labels(self, target: StaticRangeTarget) -> pd.DataFrame:
        """Calculate complete historical totals for an explicit static task.

        Returns ENTITY, ANCHOR_TIMESTAMP (just before the first outcome) and TARGET. Pass
        these examples to ``materialize_examples`` with a regression task.
        Unknown outcomes are omitted with a warning. No target column or
        relationship is added to this schema, and no relative PQL window is used.
        Entity availability must reflect when its features were known, rather
        than the period start. It must precede the returned anchor.
        """
        from sdm_client._rust.static_range import extract

        return extract(self, target)

    def materialize_examples(
        self,
        task: RelationalTask,
        context: Any,
        predict: Any,
        *,
        num_neighbors: Sequence[int] | None = None,
        rows_per_call: int | None = None,
        random_seed: int = 42,
        inference: Mapping[str, Any] | InferenceConfig | None = None,
    ) -> Request:
        """Gather a Relational request from supplied labels and entity IDs.

        Use RelationalTask for task meaning and DataFrame/Arrow example tables.
        Context has ENTITY, TARGET and optional ANCHOR_TIMESTAMP; predictions
        omit TARGET. Rust validates and snapshots every input before returning.
        A ``temporal_link_prediction`` task is refused with
        ``UnsupportedRequestError`` before any work, since no released Kumo
        Relational model serves it.
        """
        from sdm_client._rust.examples import materialize

        return materialize(
            self,
            task,
            context,
            predict,
            num_neighbors=num_neighbors,
            rows_per_call=rows_per_call,
            random_seed=random_seed,
            inference=inference,
        )

    def with_source(self, source: Source) -> Schema:
        """Return this schema using a replacement caller-owned database source.

        Source class, backend, namespace and semantic-model settings must match.
        Rust checks the replacement tables and column types without reinference
        or a full key-uniqueness scan. Neither connection is closed or changed.
        Existing queries and requests retain their original source.
        """
        from sdm_client._rust.rebind import rebind

        return rebind(self, source)

    def with_sql_column(self, table: str, name: str, expression: str) -> Schema:
        """Return a schema with a provider-dialect SQL column over physical source columns.

        The source evaluates caller-supplied SQL under its existing credentials.
        Existing columns cannot be overwritten. No warehouse table is modified.
        In-memory inputs should calculate their columns before schema admission.
        """
        from sdm_client._rust.sql_column import add

        return add(self, table, name, expression)

    def infer_metadata(self) -> Schema:
        """Return a schema with missing, non-disabled key/time choices inferred."""
        from sdm_client._rust.refine import infer

        return infer(self, False)

    def infer_links(self) -> Schema:
        """Return a schema with unambiguous missing relationships inferred.

        A link of several columns is taken only where the catalog declares
        it; none is found by names.
        """
        from sdm_client._rust.refine import infer

        return infer(self, True)

    def without_table(self, name: str) -> Schema:
        """Return a schema without a table and all its incident relationships."""
        from sdm_client._rust.refine import changed
        from sdm_client.errors import StructuredDataError

        if not isinstance(name, str):
            raise StructuredDataError(
                'table name must be a string', code='INVALID_REQUEST'
            )
        return changed(self, {'edit': 'remove_table', 'table': name})

    def with_relationship(self, relationship: Relationship) -> Schema:
        """Add a relationship atomically; identical additions are idempotent."""
        from sdm_client._rust.refine import link_edit

        return link_edit(self, relationship, False)

    def with_unique_columns(self, table: str, columns: Sequence[str]) -> Schema:
        """Return a schema declaring these columns of ``table`` unique, in
        place of those declared before; an empty list clears them.

        A relationship may point at a unique column, as at the key. Clearing
        a column that a relationship points at is refused.
        """
        from sdm_client._rust import codec
        from sdm_client._rust.refine import changed
        from sdm_client.errors import StructuredDataError

        if not isinstance(table, str):
            raise StructuredDataError(
                'table name must be a string', code='INVALID_REQUEST'
            )
        return changed(
            self,
            {
                'edit': 'unique_columns',
                'table': table,
                'columns': codec.given_names(columns),
            },
        )

    def without_relationship(self, relationship: Relationship) -> Schema:
        """Remove an existing relationship atomically."""
        from sdm_client._rust.refine import link_edit

        return link_edit(self, relationship, True)

    @property
    def link_origins(self) -> tuple[RelationshipOrigin, ...]:
        """Ordered engine provenance; historical records are explicitly unknown."""
        state = getattr(self, '_inference', None) or {}
        origins = {
            _relationship_of(record['link']): record['origin']
            for record in state.get('links', ())
        }
        return tuple(
            RelationshipOrigin(link, origins.get(link, 'unknown'))
            for link in self.relationships
        )

    def to_mermaid(self, show_columns: bool = True) -> str:
        """Return an offline schema diagram from metadata, without reading rows."""
        from sdm_client._visualization import mermaid

        return mermaid(self, show_columns)

    def to_html(self, show_columns: bool = True) -> str:
        """Return self-contained offline HTML with the bundled Mermaid renderer."""
        from sdm_client._visualization import document

        return document(self.to_mermaid(show_columns))

    def visualize(
        self,
        path: Path | str | io.BytesIO | None = None,
        show_columns: bool = True,
        height: int = 540,
    ) -> None:
        """Display in a notebook or export.mmd/.html/.png/.svg.

        HTML and Mermaid stay offline. Explicit PNG/SVG and BytesIO exports
        send schema metadata (never rows) to https://mermaid.ink.
        BytesIO receives PNG and stays open. Other environments print Mermaid.
        """
        from sdm_client._visualization import visualize

        visualize(self, path, show_columns, height)

    @property
    def source(self) -> Source | None:
        r"""Where the tables are, for a schema built with:meth:`from_source`.

        ``None`` for a schema of frames. A schema has one source or none,
        because sampling runs against one: see:meth:`from_source`.
        """
        return self._source

    @property
    def conversion_notes(self) -> tuple[str, ...]:
        r"""How:meth:`from_source` read a semantic model where nothing was
        lost, for a person to read.

        For a Databricks metric view, one note each: the predictive query
        aggregation that matches a simple measure, such as
        ``'revenue' is SUM(order_lines.LineTotal, 0, 30, days)``, the time
        column taken in place of a date the view truncates, unless
        ``time_columns`` named another, and a parameter read as its default.
        Tables are named as the schema names them. What a model loses is
        said in an:class:`SDMWarning` instead, and a time column taken in
        place of a truncated date is said in the warning on how time columns
        were inferred as well, with the override that names another. Empty
        for every other schema.

        The wording of a note is not part of the contract, so do not parse
        it.
        """
        return self._conversion_notes

    def __setattr__(self, key: str, value: Any) -> None:
        r"""Hold an assigned relationship to the same standard as a passed one.

        `Schema.from_data(relationships=[link])` checks that both columns exist
        and that their dtypes can join; `schema.relationships = [link]` is the
        same statement, so the core checks and makes it, and its answer is
        stored. Building a schema assigns its relationships the same way.
        """
        if key == 'relationships' and 'relationships' in vars(self):
            from sdm_client._rust import edits

            edits.relationships(self, value)
            return
        object.__setattr__(self, key, value)

    def __copy__(self) -> Schema:
        r"""A shallow copy is still a schema of its own tables.

        `copy.copy` shared the tables and their columns, so editing the copy
        edited the original. This was always a trap, and became a
        destructive one once key columns were re-derived: clearing the copy's
        relationships retyped a column of a schema that still had them.

        The rows are still shared, as they are in `snapshot`: they are the
        data, and copying a warehouse extract is not what a caller asking for
        a copy of the schema is asking for.
        """
        return self.snapshot()

    def __getstate__(self) -> dict[str, Any]:
        r"""The schema's state, refused for a schema over a source.

        A source holds an open connection, or a caller's own data access,
        neither of which can be pickled: the schema refuses whatever the
        source's class would do.
        """
        if self.__dict__.get('_source') is not None:
            raise TypeError(
                'a Source holds an open connection, which cannot be pickled'
            )
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        r"""Restore a copied or unpickled schema with its links still checked.

        Pickle and `deepcopy` put the attributes back without going through
        `__setattr__`, so the copy would hold a plain list and quietly stop
        checking what is added to it. Said nothing while it does: a copy is
        not a new declaration, and the notices were given when the schema it
        was copied from was built.

        A schema pickled before it could be bound to a source has neither
        that source nor the engine's reading of it, which is what it is: a
        schema of frames.
        """
        object.__setattr__(
            self,
            '__dict__',
            {
                '_source': None,
                '_engine_tables': None,
                '_conversion_notes': (),
                # The core's description of the source an earlier client
                # kept beside the schema: its columns now carry
                # what the source said of them, and a column with none is
                # read from the source again.
                **{
                    key: value
                    for key, value in state.items()
                    if key != '_core_description'
                },
            },
        )
        if '_core_origin' not in state:
            # Pickled before the core made a schema's edits: a schema of
            # frames when every table holds its rows, as one built now is.
            origin = (
                'frames'
                if all(isinstance(t, Table) for t in self._tables.values())
                else 'declared'
            )
            object.__setattr__(self, '_core_origin', origin)
            for table in self._tables.values():
                object.__setattr__(table, '_core_origin', origin)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SDMWarning)
            self.relationships = list(state.get('relationships') or ())
        object.__setattr__(self, '_inference', state.get('_inference'))

    def snapshot(self) -> Schema:
        r"""This schema as it stands, so a later edit cannot reach back.

        `materialize` is the gathering step and what it returns is read as
        finished, but the request kept the caller's schema by reference and the
        adapter reads it again at send time. Editing a column's meaning
        after materializing changed what was sent, silently, and an agent
        reusing one schema across several questions had no way to see it.

        The rows are shared rather than copied: they are the data, they are
        what the request is about, and duplicating a warehouse extract per
        question to guard against an edit nobody makes to a frame would cost
        more than the defect. What is copied is everything a schema *says*.
        """
        copied = Schema.__new__(Schema)
        object.__setattr__(copied, '_source', self._source)
        object.__setattr__(
            copied, '_core_origin', getattr(self, '_core_origin', None)
        )
        tables = {
            name: _copy_table(table) for name, table in self._tables.items()
        }
        object.__setattr__(copied, '_tables', tables)
        for table in tables.values():
            object.__setattr__(table, '_schema', copied)
        object.__setattr__(
            copied, 'relationships', _Links(self.relationships, copied)
        )
        import copy

        copied._inference = copy.deepcopy(getattr(self, '_inference', None))
        copied._engine_tables = self._engine_tables
        copied._conversion_notes = self._conversion_notes
        copied._text2pql_values = self._text2pql_values
        return copied

    @classmethod
    def from_data(
        cls,
        tables: Mapping[str, pd.DataFrame],
        *,
        primary_keys: Mapping[str, str | tuple[str, ...] | None] | None = None,
        time_columns: Mapping[str, str | Sequence[str] | None] | None = None,
        unique_columns: Mapping[str, Sequence[str]] | None = None,
        timestamp_formats: Mapping[str, Mapping[str, str]] | None = None,
        relationships: Sequence[Relationship] | None = None,
        column_permissions: Mapping[str, Mapping[str, str | Mapping[str, str]]]
        | None = None,
    ) -> Schema:
        r"""Infer a schema from frames.

        Each column's semantic type is guessed from its stored type, and a
        table's key from a column's name ending (``id`` or ``key``).
        :meth:`from_source` takes a catalog's keys and links first and
        guesses by other rules, so the two can guess differently for the same
        data: declare keys, links and types where the guess matters.

        Args:
            tables: Frames by table name. The name matters: a predictive query
                names columns through it.
            column_permissions: Decisions by table and column before inference.
                Use "secret" to omit a table, "exclude" to omit a column,
                or {"key": purpose} or {"feature": purpose} to approve a
                personal identifier for a specific use. Excluding a column
                overrides a name match, but a secret label omits the table.
            primary_keys: Overrides for the inferred key of a table: a
                column's name, or a tuple of names for a key of several
                columns, such as ``('StoreKey', 'Month')``. A list names
                several separate things, so it is refused as a key.
                ``None`` says the table has no key.
            time_columns: Overrides for the inferred time column of a table.
                ``None`` says the table has none. A list names several: the
                first says when a row is known, and each later one is
                blanked on a row while it is after the example's anchor.
            unique_columns: The columns of a table declared unique, as a
                list. A relationship may point at one, as at the key.
            timestamp_formats: Per-table column formats, such as ``%d/%m/%Y``,
                or explicit Unix epoch units ``s``, ``ms``, ``us``, and ``ns``.
            relationships: Overrides for the inferred relationships. Pass an
                empty sequence to assert there are none. A link of several
                columns is never inferred: give it as its column pairs.

        Returns:
            A schema with every dtype, semantic type, key, time column and
            relationship filled in.

        Raises:
            StructuredDataError: If ``tables`` is empty, a value is not a
                DataFrame, a name is not a string, or an override names
                something that does not exist.

        An inferred relationship is held to the same contract as an explicit
        one, and dropped rather than refused when it fails. Inference matches
        on name alone, so it can pair columns whose dtypes cannot join, and
        `query.py` would send that edge unchanged; a caller who wrote the
        relationship is told it cannot join, while a caller who never asked
        for it is not refused for a guess this made on their behalf.
        """
        from sdm_client._rust.frame_schema import from_data

        return from_data(
            cls,
            tables,
            column_permissions=column_permissions,
            primary_keys=primary_keys,
            time_columns=time_columns,
            timestamp_formats=_timestamp_formats(timestamp_formats),
            relationships=relationships,
            unique_columns=unique_columns,
        )

    @classmethod
    def from_relbench(
        cls,
        name: str,
        *,
        cache_dir: str | Path | None = None,
        offline: bool = False,
    ) -> Schema:
        """Load a pinned RelBench dataset with its declared keys, times and links.

        Downloads are cached and SHA-256 verified on every use.
        ``offline=True`` requires a complete valid cache and never uses HTTP.
        The default cache is ``~/.cache/sdm/relbench``.
        """
        from sdm_client._relbench import load

        return load(cls, name, cache_dir=cache_dir, offline=offline)

    @classmethod
    def from_source(
        cls,
        source: Source,
        tables: Mapping[str, str] | None = None,
        *,
        primary_keys: Mapping[str, str | tuple[str, ...] | None] | None = None,
        time_columns: Mapping[str, str | Sequence[str] | None] | None = None,
        unique_columns: Mapping[str, Sequence[str]] | None = None,
        timestamp_formats: Mapping[str, Mapping[str, str]] | None = None,
        relationships: Sequence[Relationship] | None = None,
        check_keys: bool = True,
        column_permissions: Mapping[str, Mapping[str, str | Mapping[str, str]]]
        | None = None,
    ) -> Schema:
        r"""Describe tables that stay in their source.

        >>> source = DatabricksSource(spark, catalog='main', schema='sales')
        >>> schema = Schema.from_source(
        ... source,
        ... {'customers': 'adventureworks_customers',
        ... 'orders': 'adventureworks_orders'},
        ... time_columns={'orders': 'order_date'},
        ... )

        The client reads catalog declarations and previews up to 1,000 rows.
        When values can affect a column's meaning, it can also draw one
        shared sample of up to 1,000 rows per table. A warning gives the
        sample size and seed. A sample can miss rare values. Custom sources
        without stable sampling may need a scan within their fallback limits.

        Keys and relationships come from catalog constraints or, when
        absent, from names using the same rules as :meth:`from_data`.

        Each key is then checked against every row, by the rules
        :meth:`from_data` applies to a frame. Databricks and Snowflake do not
        enforce a declared key, and a key inferred from a preview has only
        been seen to hold there, so a repeated value would otherwise surface
        as rows that change between seeds and context examples that
        contradict each other. A declared key, or one named in
        ``primary_keys``, warns when up to 1% of rows repeat a value and is
        refused beyond that; an inferred key is declined beyond it. The count
        is one statement for all the tables, a full scan of each, and it is
        skipped for a key the source enforces, such as a PostgreSQL or DuckDB
        primary key.:attr:`SourceTable.duplicate_keys` holds what it found.

        A semantic model, such as a Databricks metric view or a Snowflake
        semantic view, is a source of its own, and already says how its
        tables join:

        >>> schema = Schema.from_source(source.semantic_model('sales_metrics'))

        Its keys and relationships come from the model, and its tables are
        named as the model names them. No relationship is inferred from
        column names beside the model's own joins, which would give a table
        a second path the model never declared. ``relationships=`` replaces
        the model's own, so to add one, pass them with it:
        ``relationships=[*Schema.from_source(model).relationships, extra]``.
        What the model has that a schema cannot hold is said in one
        :class:`SDMWarning`, and how it was read where nothing was lost, such
        as the aggregation each measure is, is in:attr:`conversion_notes`.

        Everything that differs between warehouses belongs to the source, so
        this reads the same whichever one the tables are in. A schema has
        exactly one source: sampling sends the ids each hop found to the next
        query, so it runs against one engine.

        Args:
            source: Where the tables are: a built-in source such as
                :class:`~sdm_client.DuckDBSource`, the semantic model one
                reads, or the caller's own :class:`~sdm_client.Source`.
            tables: For each name a query will use, the table's name in the
                source. Left out, every table the source describes is taken,
                under its own name: every table in the namespace, or every
                table of the semantic model.
            column_permissions: Decisions by table and column before inference.
                Use "secret" to omit a table, "exclude" to omit a column,
                or {"key": purpose} or {"feature": purpose} to approve a
                personal identifier for a specific use. Excluding a column
                overrides a name match, but a secret label omits the table.
            primary_keys: Overrides for a table's key: a column's name, or
                a tuple of names for a key of several columns. A list is
                refused as a key. ``None`` says the table has no key.
            time_columns: Overrides for a table's time column. ``None``
                says the table has none. A list names several: the first
                says when a row is known, and each later one is blanked on
                a row while it is after the example's anchor.
            unique_columns: The columns of a table declared unique, as a
                list. A relationship may point at one, as at the key. A
                source's own unique constraint declares none.
            timestamp_formats: Calendar patterns or Unix epoch units for time
                columns, keyed by table name and then column name.
            relationships: Replaces the relationships, the catalog's links
                of several columns and a semantic model's own included.
                Pass an empty sequence to assert there are none.
            check_keys: Count each key's repeats and missing values in the
                source. ``False`` skips the scan, and the checks with it, and
                leaves:attr:`SourceTable.duplicate_keys` ``None``. The tables
                of a semantic model are never counted: the model derives them.

        Returns:
            A schema of:class:`SourceTable`, bound to ``source``.

        Raises:
            StructuredDataError: If ``tables`` is empty, a name is not a
                string, a table is not in the source, the source describes no
                table, an override names something that does not exist, or a
                declared or named key repeats a value in more than 1% of rows
                or a named key has no value in some row.
        """
        from sdm_client._rust.schema import from_source

        _require_a_source(source)
        if tables is not None:
            _require_table_names(tables)
        return from_source(
            cls,
            source,
            tables,
            column_permissions=column_permissions,
            primary_keys=primary_keys,
            time_columns=time_columns,
            timestamp_formats=_timestamp_formats(timestamp_formats),
            relationships=relationships,
            check_keys=check_keys,
            unique_columns=unique_columns,
        )

    def metadata_report(self) -> MetadataReport:
        """Snapshot existing table descriptors without inference or source reads."""
        return MetadataReport(
            tuple(t.metadata_report() for t in self.tables.values())
        )

    def link_report(self) -> LinkReport:
        """Snapshot existing directed relationships.

        A link of several columns writes each end's columns ``(a, b)``.
        """
        made = []
        for r in self.relationships:
            ends = r._ends()
            sources, targets = ends or (
                (str(r.source_column),),
                (str(r.target_column),),
            )
            made.append(
                LinkMetadata(
                    r.source_table,
                    sources[0] if len(sources) == 1 else _columns_text(sources),
                    r.target_table,
                    targets[0] if len(targets) == 1 else _columns_text(targets),
                )
            )
        return LinkReport(tuple(made))

    def print_metadata(self) -> None:
        """Print existing schema metadata locally."""
        self.metadata_report().print()

    def print_links(self) -> None:
        """Print existing schema relationships locally."""
        self.link_report().print()

    @property
    def tables(self) -> dict[str, Table | SourceTable]:
        r"""The tables, by name."""
        return self._tables

    def __getitem__(self, table: str) -> Table | SourceTable:
        try:
            return self._tables[table]
        except KeyError:
            raise StructuredDataError(
                f'no table {table!r} in this schema; it has '
                f'{sorted(self._tables)}',
                code='INVALID_REQUEST',
            ) from None

    def __contains__(self, table: object) -> bool:
        return table in self._tables

    def __iter__(self) -> Iterator[str]:
        return iter(self._tables)

    def __len__(self) -> int:
        return len(self._tables)

    def _own_tables(self) -> None:
        r"""Take a copy of any table that still belongs to another schema.

        `tables` hands back the live dictionary, so a table can arrive from a
        schema that is still using it. Typing its key columns for this
        schema would retype them for that one. The same rule a table applies
        to the columns it is handed.
        """
        borrowed = [
            name
            for name, table in self._tables.items()
            if (owner := getattr(table, '_schema', None)) is not None
            and owner is not self
        ]
        for name in borrowed:
            self._tables[name] = _copy_table(self._tables[name])
        for table in self._tables.values():
            object.__setattr__(table, '_schema', self)
            # And the columns inside them, for the same reason: a column
            # inserted through `table.columns` arrives still belonging to the
            # table it came from, and typing it here typed it there.
            table._own_columns()

    def _mark_key_columns(self) -> None:
        r"""Mark columns this schema joins on or no longer joins on.

        Derived from the schema as it stands rather than applied once when it
        was built. Marking only on the way in meant a relationship dropped
        afterwards left its source column typed ``ID``, so two schemas with
        the same tables and no relationships asked different questions: one
        a regression and the other a multiclass classification, according to a
        link only one of them had ever had.
        """
        self._own_tables()
        keys: dict[str, set[str]] = {}
        for name, table in self._tables.items():
            keys[name] = {
                column
                for column in _as_key_tuple(table.primary_key)
                if column in table.columns
            }
        for link in self.relationships:
            # As the core marks them: a link of several columns leaves its
            # columns' meanings alone.
            if not isinstance(link.source_column, str):
                continue
            source = self._tables.get(link.source_table)
            if source is not None and link.source_column in source.columns:
                keys[link.source_table].add(link.source_column)

        for name, table in self._tables.items():
            for column_name, column in table.columns.items():
                # A column replaced through the ordinary `columns` dictionary
                # arrives with no idea which table it is in, and could not be
                # asked about again.
                object.__setattr__(column, '_table', table)
                if column_name in keys[name]:
                    column._mark_as_key()
                else:
                    column._release_as_key()

    def __repr__(self) -> str:
        return (
            f'Schema({len(self._tables)} tables: {sorted(self._tables)}, '
            f'{len(self.relationships)} relationships)'
        )


def _require_table(tables: Mapping[str, _T], name: str) -> _T:
    if name not in tables:
        raise StructuredDataError(
            f'no table {name!r} in this schema; it has {sorted(tables)}',
            code='INVALID_REQUEST',
        )
    return tables[name]


_SKIP_THE_CHECK = (
    'Name another key with primary_keys=, or pass check_keys=False to skip '
    '(one full scan per table).'
)


def _require_table_names(tables: Mapping[str, str]) -> None:
    if not tables:
        raise StructuredDataError(
            'a schema needs at least one table; leave tables out to take every '
            'table the source describes',
            code='INVALID_REQUEST',
        )
    for name, source_name in tables.items():
        if not isinstance(name, str) or not name:
            raise StructuredDataError(
                f'table names must be non-empty strings; got {name!r}',
                code='INVALID_REQUEST',
            )
        if not isinstance(source_name, str) or not source_name:
            raise StructuredDataError(
                f'table {name!r} must map to its name in the source, a '
                f'non-empty string; got {source_name!r}',
                code='INVALID_REQUEST',
            )


def _require_a_source(source: object) -> None:
    from sdm_client.provider import Source

    if not isinstance(source, Source):
        raise StructuredDataError(
            f'a schema over tables in place needs a Source, got '
            f'{type(source).__name__}. Build one from a connection, such as '
            f'DatabricksSource(databricks.sql.connect(...), catalog=..., '
            f'schema=...), or DatabricksSource(spark, ...) in a notebook, or '
            f'subclass sdm_client.Source to read data your own way',
            code='INVALID_REQUEST',
        )


def _require_one_kind_of_table(
    tables: Mapping[str, Table | SourceTable], source: object
) -> None:
    r"""Refuse a schema that mixes frames with tables in place, or tables in
    place without the source they are in.

    The engine samples one graph with one sampler: an in-memory one over
    frames, or SQL against one source. A mixture has no sampler to run it.
    """
    in_place = sorted(
        name for name, table in tables.items() if isinstance(table, SourceTable)
    )
    in_memory = sorted(
        name
        for name, table in tables.items()
        if not isinstance(table, SourceTable)
    )
    if in_place and in_memory:
        raise StructuredDataError(
            f'{in_place} stay in their source and {in_memory} are frames; a '
            f'schema samples one or the other, so read the first into frames '
            f'or put the second in the source',
            code='INVALID_REQUEST',
        )
    if in_place and source is None:
        raise StructuredDataError(
            f'{in_place} stay in their source, so the schema needs that '
            f'source; build it with Schema.from_source',
            code='INVALID_REQUEST',
        )
    if in_memory and source is not None:
        raise StructuredDataError(
            f'{in_memory} are frames, which a source does not hold; drop '
            f'source= or build the schema with Schema.from_source',
            code='INVALID_REQUEST',
        )
    if source is not None:
        _require_a_source(source)


# What a name in a predictive query cannot hold: `table.column` splits at the
# dot, and a backtick or line break ends the name.
_INVALID_NAME_CHARS = ('`', '\n', '\r', '.')


def _invalid_name_chars(name: str) -> list[str]:
    return [char for char in _INVALID_NAME_CHARS if char in name]


def names_a_query_cannot_say(schema: Schema) -> bool:
    r"""Whether a table of ``schema`` holds a column whose name the old
    validator's language cannot say: one holding a dot, a backtick or a
    line break. Only the core route keeps such a column, and only the core
    resolves a query naming it.
    """
    return any(
        _invalid_name_chars(name)
        for table in schema.tables.values()
        for name in table.columns
    )


def _edits_on_the_core(schema: Any) -> bool:
    """Frame provenance or retained catalog facts select shared edit policy.

    Frame origin is independent of catalog facts: it must never make a frame
    column appear described by a warehouse provider.
    """
    if schema is not None and vars(schema).get('_core_origin') in (
        'frames',
        'declared',
    ):
        return True
    return _described_on_the_core(schema)


def _described_on_the_core(schema: Any) -> bool:
    """Whether columns retain actual catalog provenance from core description."""
    tables = vars(schema).get('_tables') if schema is not None else None
    return any(
        column._source is not None
        for table in (tables or {}).values()
        for column in table.columns.values()
    )


def _as_key_tuple(key: Any) -> tuple[str, ...]:
    r"""A primary key as the tuple of column names it is: one name, or a
    tuple of them. A list, or any other collection, names several separate
    things, and is refused saying to write a tuple."""
    from sdm_client._rust.codec import key_not_a_tuple

    if key is None:
        return ()
    if isinstance(key, str):
        return (key,)
    if isinstance(key, tuple) and all(isinstance(name, str) for name in key):
        return key
    raise key_not_a_tuple(key)


def _timestamp_formats(
    formats: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, dict[str, str]]:
    """Validate public mappings and encode them as plain contract objects."""
    if formats is None:
        return {}
    if not isinstance(formats, Mapping):
        raise StructuredDataError(
            'timestamp_formats must map table names to column formats',
            code='INVALID_REQUEST',
        )
    encoded: dict[str, dict[str, str]] = {}
    for table, columns in formats.items():
        if not isinstance(table, str) or not isinstance(columns, Mapping):
            raise StructuredDataError(
                f'timestamp_formats requires a column mapping for table {table!r}',
                code='INVALID_REQUEST',
            )
        encoded[table] = {}
        for name, pattern in columns.items():
            if (
                not isinstance(name, str)
                or not isinstance(pattern, str)
                or not pattern.strip()
            ):
                raise StructuredDataError(
                    f'{table}.{name} requires a column name and a nonempty timestamp format',
                    code='INVALID_REQUEST',
                )
            encoded[table][name] = pattern
    return encoded


def _set_timestamp_formats(
    schema: Schema, formats: Mapping[str, Mapping[str, str]] | None
) -> None:
    for table, columns in (formats or {}).items():
        for name, pattern in columns.items():
            if table not in schema.tables or name not in schema[table].columns:
                raise StructuredDataError(
                    f'timestamp format names unknown column {table}.{name}',
                    code='INVALID_REQUEST',
                )
            schema[table][name].timestamp_format = pattern


def _copy_table(table: _T) -> _T:
    r"""The same table again, field for field, judging nothing.

    Built without the constructor and without the checked setters, for two
    reasons. Inference deliberately accepts a key with a null in it. It warns
    and continues because refusing would break frames that worked. However,
    assignment refuses one, so copying through the setter turned a schema
    `from_data` had accepted into a request that could not be materialized.
    And `Table.__post_init__` walks every cell of every column, which on a
    warehouse extract is a second full scan added to every single request.
    """
    copied = type(table).__new__(type(table))
    object.__setattr__(copied, 'name', table.name)
    for held in (
        'data',
        'source_name',
        '_calculated_columns',
        '_later_time_columns',
        '_unique_columns',
    ):
        if hasattr(table, held):
            object.__setattr__(copied, held, getattr(table, held))
    object.__setattr__(
        copied,
        'columns',
        {name: _copy_column(column) for name, column in table.columns.items()},
    )
    if getattr(table, '_core_origin', None) == 'frames':
        object.__setattr__(copied, '_core_origin', 'frames')
    for carried in (
        'primary_key',
        'time_column',
        'end_time_column',
        'duplicate_keys',
        '_null_time_rows',
    ):
        object.__setattr__(copied, carried, getattr(table, carried, None))
    for column in copied.columns.values():
        object.__setattr__(column, '_table', copied)
    return copied


def _copy_column(column: Column) -> Column:
    r"""The same column again, without re-judging it.

    Built field by field rather than through the constructor: a schema is
    allowed to be inconsistent between two assignments. That is what
    `check_consistent` checks later, so copying one must not be
    the moment its storage and meaning are held against each other.
    """
    made = Column.__new__(Column)
    for field_name in (
        'name',
        'dtype',
        'stype',
        'untyped',
        'stype_declared',
        '_stype_before_key',
        'timestamp_format',
    ):
        object.__setattr__(made, field_name, getattr(column, field_name))
    # What the source said of it, frozen, so shared; a column
    # unpickled from before it had any holds none.
    object.__setattr__(made, '_source', getattr(column, '_source', None))
    return made


def _column(series: pd.Series, name: str) -> Column:
    r"""One column, with the record of whether inference had anything to go on.

    `untyped` is set after construction because it is not an init field: a
    caller must not be able to build a column that names a dtype and claims to
    have none, which is the state the adapter resolves by discarding the dtype.

    The values are read once and the answer passed down. `infer_tfm_dtype` on
    an object column walks every cell. Asking it three times for the dtype,
    again inside the stype, and again for `untyped` is what made
    describing a million rows of warehouse `Decimal` take five seconds before
    anything was sent. The same data already typed takes three hundredths.
    """
    inferred = infer_tfm_dtype(series)
    built = Column(
        name=name,
        dtype=_dtype_of(inferred),
        stype=_stype_of(series, inferred),
    )
    if inferred == UNTYPED:
        object.__setattr__(built, 'untyped', True)
    return built


def _dtype_of(inferred: str) -> str:
    # An all-null object column carries no type. Calling it a string is the
    # safe fallback: it round-trips whatever arrives without claiming a width.
    return 'string' if inferred == UNTYPED else inferred


def _stype_of(series: pd.Series, inferred: str | None = None) -> str:
    dtype = _dtype_of(infer_tfm_dtype(series) if inferred is None else inferred)
    if dtype.startswith('timestamp'):
        return 'timestamp'
    if dtype in {'int32', 'int64', 'float32', 'float64'}:
        return 'numerical'
    if dtype == 'bool':
        return 'categorical'
    distinct = series.nunique(dropna=True)
    return 'categorical' if distinct <= _MAX_CATEGORICAL_CARDINALITY else 'text'


class _Links(list):
    _schema: Schema

    r"""The relationships of one schema, checked however they are added.

    `append` is the route this client's own advice prints, and a check on
    assignment alone left it unchecked.
    """

    def __init__(self, links: Sequence[Relationship], schema: Schema) -> None:
        super().__init__(links)
        object.__setattr__(self, '_schema', schema)

    def _resettle(self, links: list[Relationship]) -> None:
        # The core checks and makes the edit, and its answer is stored in
        # this list.
        from sdm_client._rust import edits

        edits.relationships(self._schema, links, into=self)

    def remove(self, link: Any) -> None:
        kept = list(self)
        kept.remove(link)
        self._resettle(kept)

    def pop(self, index: Any = -1) -> Relationship:
        kept = list(self)
        gone = kept.pop(index)
        self._resettle(kept)
        return gone

    def clear(self) -> None:
        self._resettle([])

    def __delitem__(self, index: Any) -> None:
        kept = list(self)
        del kept[index]
        self._resettle(kept)

    def append(self, link: Relationship) -> None:
        self._resettle([*self, link])

    def extend(self, links: Any) -> None:
        self._resettle([*self, *links])

    def insert(self, index: Any, link: Any) -> None:
        kept = list(self)
        kept.insert(index, link)
        self._resettle(kept)

    def __iadd__(self, links: Any) -> _Links:  # type: ignore[misc]
        self._resettle([*self, *links])
        return self

    def __imul__(self, count: Any) -> _Links:  # type: ignore[misc]
        self._resettle(list(self) * count)
        return self

    def __setitem__(self, index: Any, link: Any) -> None:
        kept = list(self)
        kept[index] = link
        self._resettle(kept)

    def __reduce__(self) -> tuple[Any, ...]:
        r"""Copied and pickled as a plain list, and re-checked on arrival.

        The schema this belongs to is held here, so copying the list the
        ordinary way copies the schema, whose state is restored after its
        own `__setattr__` would have run. `Schema.__setstate__` puts the list
        back under this type once the copy has its tables.
        """
        return (list, (list(self),))


def supports_dtype(stype: str, dtype: str) -> bool:
    r"""Check known semantic/storage pairs against the shared Rust type policy.

    Unknown names pass through for the operation that validates them.
    """
    named = language_dtype(dtype)
    if stype not in STYPES or named not in DTYPES:
        return True
    return (stype, named) in _meanings(_the_core())


def _the_core() -> Any:
    from sdm_client import _native

    return _native


@functools.cache
def _meanings(native: Any) -> frozenset[tuple[str, str]]:
    r"""The core's table of each meaning a data type carries."""
    return frozenset((stype, dtype) for stype, dtype in native.MEANINGS)


class _KeyQuality(NamedTuple):
    r"""What one pass over a key column found.

    Computed once and handed on. The check, the count that gets recorded and
    the example in the message all used to derive this separately, which meant
    three full passes over the same column for every key assignment.
    """

    duplicates: int
    nulls: int
    example: Any


def _key_quality(frame: pd.DataFrame, names: Sequence[str]) -> _KeyQuality:
    columns = list(names)
    if any(name not in frame.columns for name in columns):
        return _KeyQuality(0, 0, None)
    key = frame[columns[0]] if len(columns) == 1 else frame[columns]
    nulls = int(
        key.isna().any(axis=1).sum() if len(columns) > 1 else key.isna().sum()
    )
    # `duplicated` treats null as equal to null, so nulls would otherwise be
    # counted as repeats and reported as a duplicate problem, which has a
    # different fix. Count them separately and leave them out of this.
    present = (
        key[~key.isna().any(axis=1)] if len(columns) > 1 else key[key.notna()]
    )
    repeated_mask = present.duplicated()
    duplicates = int(repeated_mask.sum())
    example = None
    if duplicates:
        first = present[repeated_mask].iloc[0]
        example = first if len(columns) == 1 else tuple(first)
    return _KeyQuality(duplicates, nulls, example)


#: The data types and meanings the contract names, as it spells them
#: (``sdm_contract::ops::Dtype`` and ``Stype``, the language's own):
#: :func:`supports_dtype` checks only a pair of these.
DTYPES = frozenset(
    {
        'bool',
        'int',
        'byte',
        'int16',
        'int32',
        'int64',
        'float',
        'float32',
        'float64',
        'string',
        'binary',
        'date',
        'time',
        'timedelta',
        'floatlist',
        'intlist',
        'stringlist',
        'unsupported',
    }
)
STYPES = frozenset(
    {
        'numerical',
        'categorical',
        'multicategorical',
        'ID',
        'text',
        'timestamp',
        'sequence',
        'image',
        'unsupported',
    }
)


def links_of(schema: Schema) -> list[list[dict[str, str]]]:
    r"""``schema``'s relationships of one column a side as the contract
    writes links, each ``[foreign key, referenced key]``. A link of several
    columns is held in the schema's inference."""
    return [
        [
            {'table': link.source_table, 'column': link.source_column},
            {'table': link.target_table, 'column': str(link.target_column)},
        ]
        for link in schema.relationships
        if isinstance(link.source_column, str)
    ]


def relationships_of(described: Mapping[str, Any]) -> list[Relationship]:
    r"""The relationships of a schema the core described: its links of one
    column a side, then those of several columns, each as its column pairs
    in the target key's order."""
    inference = described.get('inference') or {}
    return [
        _relationship_of(refs)
        for refs in (
            *described.get('links', ()),
            *inference.get('composite_links', ()),
        )
    ]


def _relationship_of(refs: Sequence[Mapping[str, Any]]) -> Relationship:
    r"""A link the core writes as references, ``2n`` of them: the source's
    columns, then the target's, pair by pair. One pair is a link of one
    column."""
    half = len(refs) // 2
    return Relationship(
        refs[0]['table'],
        {
            source['column']: target['column']
            for source, target in zip(refs[:half], refs[half:], strict=True)
        },
        refs[half]['table'],
    )


def _columns_text(columns: Iterable[str]) -> str:
    r"""A key of several columns as a person reads it: ``(a, b)``."""
    return '(' + ', '.join(columns) + ')'


def composite_links_of(schema: Schema) -> list[list[dict[str, str]]]:
    r"""``schema``'s links between keys of several columns, as the contract
    writes them: the foreign key's columns, then the referenced key's
    (``composite-keys.md``). Held privately, never among its
    ``relationships``."""
    state = getattr(schema, '_inference', None) or {}
    return [
        [dict(end) for end in link] for link in state.get('composite_links', ())
    ]


def language_dtype(dtype: str) -> str:
    """Resolve a host dtype spelling through the shared Rust type table."""
    return _native_dtype_names(_the_core()).get(dtype, dtype)


@functools.cache
def _native_dtype_names(native: Any) -> dict[str, str]:
    return dict(native.DTYPE_NAMES)
