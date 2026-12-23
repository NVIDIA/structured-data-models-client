# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""A caller's own source of data, answering the core's data requests.

The core never sends SQL to a source. It sends one of a fixed set of
typed requests (:data:`DataRequest`), and the source answers each with
Arrow rows. Every request a source receives is one its
:class:`Capabilities` declared, or :class:`Describe` and :class:`Scan`,
which every source answers. Subclass :class:`Source` and pass an instance
wherever a source is taken:

>>> schema = Schema.from_source(MySource(), primary_keys=...)

The core checks rows from scans and samples against the query's own
rules, so these reads may return more rows than a value filter holds for,
but never fewer. Aggregate answers and masked/grouped relations must apply
their complete filters and windows exactly; these cannot be repaired from
rows locally. A filter kind the source does not declare
(``Capabilities.filters``) is never sent to it; the core applies it to the
rows read. The seeds of a :class:`Neighbors` or :class:`Lookup` holding
more keys than ``Capabilities.max_keys_per_request`` reach the source
already split into several requests.

Each value in a request is a :class:`Value`: a plain Python value with
the Arrow type the core holds it as, which a source needs to write it
exactly (an integer's width and sign, a decimal's precision, a time's
unit and zone, the type of a null). The plain values are ``None``,
``int``, ``float``, ``bool``, ``str``, :class:`~decimal.Decimal`,
``bytes``, :class:`datetime.date`, :class:`datetime.time`, and
:class:`datetime.datetime` and :class:`datetime.timedelta` for timestamps
and durations. A nanosecond timestamp or duration is a
:class:`pandas.Timestamp` or :class:`pandas.Timedelta`, which are those
types keeping nanoseconds, and a time of day with nanoseconds a
:class:`pandas.Timedelta` since midnight; a date or timestamp outside the
years :mod:`datetime` holds is a :class:`numpy.datetime64`. A timestamp
without a zone is a wall clock; one with a zone, an instant in that zone.

The library reads a source's :meth:`Source.capabilities` once at the start
of each operation, before any request of it, and then calls
:meth:`Source.answer` from the thread that runs the operation, one request
at a time.
"""

from __future__ import annotations

import abc
import enum
import threading
from collections.abc import Iterable, Mapping
from dataclasses import FrozenInstanceError, dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = [
    'BATCH_COLUMN',
    'PATH_GROUP',
    'PATH_COUNT',
    'PATH_HIGH',
    'PATH_LOW',
    'PATH_VALUE',
    'Grouped',
    'GroupedPart',
    'GroupedSide',
    'Masked',
    'Membership',
    'MembershipPart',
    'MembershipStep',
    'DerivedTimeColumn',
    'DerivedTimeStep',
    'TimeReading',
    'PathTotals',
    'PathRead',
    'PathHop',
    'PathTotal',
    'PathAggregation',
    'MATCHES_COLUMN',
    'SEED_BATCH',
    'SEED_KEY',
    'AllBut',
    'AllOf',
    'AnyOf',
    'ArrowStream',
    'Bound',
    'Capabilities',
    'ColumnRanges',
    'Compare',
    'CompareOp',
    'Count',
    'CountRows',
    'DataRequest',
    'Describe',
    'DescribePart',
    'FailureFacts',
    'FailureReason',
    'Fallback',
    'Filter',
    'FilterKind',
    'HasRows',
    'In',
    'IndexAdvice',
    'IsNull',
    'KeyCounts',
    'KeyIn',
    'KeySet',
    'Lookup',
    'NeighborLimit',
    'Neighbors',
    'NotNull',
    'NullOrder',
    'OptionalRequest',
    'Preview',
    'ProviderFailure',
    'Relation',
    'RelationColumn',
    'RepeatedKey',
    'SampleEntities',
    'Sampling',
    'Scan',
    'SeedBound',
    'SemanticModel',
    'Source',
    'SqlLimit',
    'TableColumn',
    'TableKey',
    'TextOrder',
    'TextTimes',
    'TieTerm',
    'TimeBounds',
    'TimeRange',
    'Unusable',
    'Value',
    'Window',
]

#: The answer column naming the seed a :class:`Neighbors` or :class:`Lookup`
#: row answers.
BATCH_COLUMN = '__kumo_batch__'
#: The answer column of a :class:`Lookup` counting the rows that hold the
#: seed's key.
MATCHES_COLUMN = '__kumo_matches__'
#: The column of a seed key set holding each seed's key (``key``; ``key_1``,
#: ``key_2``, ... for a key of several columns).
SEED_KEY = 'key'
#: The column of a seed key set holding each seed's batch position.
SEED_BATCH = 'batch'

#: PathTotals answer columns: group, count, exact sum parts, and extrema.
PATH_GROUP = '__sdm_group'
PATH_COUNT = '__sdm_count'
PATH_HIGH = '__sdm_high'
PATH_LOW = '__sdm_low'
PATH_VALUE = '__sdm_value'


# --- enumerations ---------------------------------------------------------


class OptionalRequest(str, enum.Enum):
    r"""A request a source may answer itself; the core answers an
    undeclared one in memory, from the rows a :class:`Scan` reads, within
    ``Capabilities.fallback``, or refuses it."""

    PREVIEW = 'preview'
    COUNT_ROWS = 'count_rows'
    KEY_COUNTS = 'key_counts'
    TIME_BOUNDS = 'time_bounds'
    COLUMN_RANGES = 'column_ranges'
    REPEATED_KEY = 'repeated_key'
    SAMPLE_ENTITIES = 'sample_entities'
    NEIGHBORS = 'neighbors'
    LOOKUP = 'lookup'


class FilterKind(str, enum.Enum):
    r"""A kind of value filter a source may declare it applies
    (``Capabilities.filters``)."""

    COMPARE = 'compare'
    IN = 'in'
    IS_NULL = 'is_null'
    ANY_OF = 'any_of'
    ALL_OF = 'all_of'
    HAS_ROWS = 'has_rows'


class CompareOp(str, enum.Enum):
    r"""How a :class:`Compare` compares."""

    EQ = 'eq'
    NE = 'ne'
    LT = 'lt'
    LE = 'le'
    GT = 'gt'
    GE = 'ge'


class DescribePart(str, enum.Enum):
    r"""Which part of the catalog a :class:`Describe` asks for; its answer
    has the schema the request's ``expected`` gives."""

    TABLES = 'tables'
    COLUMNS = 'columns'
    KEYS = 'keys'
    FOREIGN_KEYS = 'foreign_keys'
    INDEXES = 'indexes'
    INDEX_COLUMNS = 'index_columns'
    NAMESPACE = 'namespace'
    KEY_ENFORCEMENT = 'key_enforcement'
    VIEW_DEFINITION = 'view_definition'


class Sampling(str, enum.Enum):
    r"""Whether a sample drawn with the same seed is the same rows every
    time."""

    SEEDED_STABLE = 'seeded_stable'
    UNSEEDED = 'unseeded'


class NullOrder(str, enum.Enum):
    r"""Where nulls go when the source orders rows."""

    FIRST = 'first'
    LAST = 'last'


class TextTimes(str, enum.Enum):
    r"""How the core reads a time the source stores as text."""

    #: Each value on its own, as pandas reads one (``to_datetime``).
    VALUE_BY_VALUE = 'value_by_value'
    #: By the client's date rules, mixed offsets read at UTC.
    CLIENT_RULES = 'client_rules'


class IndexAdvice(str, enum.Enum):
    r"""Which of the source's indexes serve the sampler's reads, for its
    warning of the indexes it finds missing."""

    #: An index over exactly the one column read.
    SINGLE_COLUMN = 'single_column'
    #: Any index whose first column is the read's first column.
    LEADING_COLUMN = 'leading_column'


class TextOrder(str, enum.Enum):
    r"""How the source compares text, where the core compares it for the
    source in memory (``Capabilities.fallback_text_order``)."""

    #: By the exact UTF-8 bytes: no locale, case folding or normalization.
    BINARY_UTF8 = 'binary_utf8'


class Unusable(str, enum.Enum):
    r"""Why a table the source failed to read cannot be used."""

    #: It does not exist, or the caller may not see it.
    MISSING = 'missing'
    #: The caller may not read it.
    FORBIDDEN = 'forbidden'


class FailureReason(str, enum.Enum):
    r"""What went wrong, where a source's failure says."""

    VALUE_NOT_CONVERTED = 'value_not_converted'
    DIVISION_BY_ZERO = 'division_by_zero'
    OUT_OF_RANGE = 'out_of_range'
    COLUMN_UNRESOLVED = 'column_unresolved'
    TABLE_UNRESOLVED = 'table_unresolved'
    PERMISSION_DENIED = 'permission_denied'
    SYNTAX_REJECTED = 'syntax_rejected'
    TYPES_INCOMPATIBLE = 'types_incompatible'


@runtime_checkable
class ArrowStream(Protocol):
    r"""Any object exporting an Arrow stream through the Arrow PyCapsule
    interface: a pyarrow ``Table`` or ``RecordBatchReader``, a DuckDB or
    Polars result."""

    def __arrow_c_stream__(
        self, requested_schema: object | None = None
    ) -> object: ...


# --- capabilities and failures --------------------------------------------


@dataclass(frozen=True)
class Fallback:
    r"""The most rows the core reads of one table, and the most bytes it
    holds, to answer a request in memory: ``max_rows`` holds each scan on
    its own, ``max_bytes`` everything one request holds at once."""

    max_rows: int
    max_bytes: int

    def __post_init__(self) -> None:
        if not (_positive(self.max_rows) and _positive(self.max_bytes)):
            raise ValueError('fallback limits must be positive integers')


@dataclass(frozen=True)
class SemanticModel:
    r"""The semantic model a source is read through: its name, and whether
    its expressions calling functions other than pure built-ins are kept
    (they run as SQL under the caller's credentials)."""

    name: str
    trust_expressions: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('a semantic model needs its name')
        if not isinstance(self.trust_expressions, bool):
            raise TypeError('trust_expressions is True or False')


@dataclass(frozen=True)
class Capabilities:
    r"""What a :class:`Source` answers, and how.

    Every source answers :class:`Describe` and :class:`Scan`. Each other
    request is answered by the source when declared in ``optional``;
    otherwise the core answers it itself, in memory, from the rows a scan
    reads, within ``fallback``'s limits, or refuses it with
    ``UNSUPPORTED_REQUEST`` when no fallback is declared.

    The rest describe the source to the core: how it names its tables, what
    its column types mean, and how it reads what the core asks. Each
    default is a plain source of tables; the built-in sources declare their
    engine's.

    Attributes:
        optional: The optional requests the source answers itself.
        max_keys_per_request: The most seeds one :class:`Neighbors` or
            :class:`Lookup` may carry; more reach the source as several
            requests, whose answers the core joins. ``None`` is no limit.
        sampling: Whether a sample drawn with the same seed is the same
            rows every time.
        max_seed: The largest sampling seed the source takes, an unsigned
            64-bit integer.
        null_order: Where the source puts nulls when it orders rows;
            ``None``, and the core never asks it for rows in an order.
        fallback: The limits within which the core answers undeclared
            optional requests in memory; ``None`` declares no fallback.
        filters: The value filters the source applies to a sample or
            scan; the core sends it no other kind, and checks every row it
            keeps itself, so a source may return more rows than a value
            filter holds for but never fewer. A scan's key filter
            (:class:`KeyIn`) is sent only to a source declaring ``IN``, and
            its time range (:class:`TimeRange`) only to one declaring
            ``COMPARE``.
        fallback_text_order: How the source compares text, where the core's
            in-memory fallback compares text for it. The fallback compares
            text by its bytes; a source that answers a request comparing
            text itself (any optional request but ``preview``,
            ``count_rows`` and ``time_bounds``) declares the same order,
            or the fallback refuses such a comparison by name. A source
            answering none compares no text, and need not declare it.
        text_times: How the core reads a time the source stores as text;
            ``None``, and it refuses to.
        index_advice: Which indexes serve the sampler's reads; ``None``,
            and the core neither reads the source's indexes nor warns of
            missing ones.
        engine: The database engine the source is, by the name messages
            name it by (``'duckdb'``, ``'sqlite'``, ``'postgres'``,
            ``'databricks'``, ``'snowflake'``); its semantic models are read
            in that engine's SQL. ``None`` for any other.
        namespace: The namespace a table named by one part is read under,
            outermost first, such as ``('main', 'sales')``.
        ask_namespace_first: Whether the core asks the source its namespace
            (a :class:`Describe` of :attr:`DescribePart.NAMESPACE`, answered
            in full) before it reads a table named by one part.
        retry_upper_case_names: Whether a table the catalog does not find
            as named is tried again upper-cased, as an engine folding
            unquoted names does.
        column_types_are_affinities: Whether a column's declared type is
            only an affinity, so its type is read from its values.
        reread_tables_every_run: Whether each run reads the tables as they
            stand, rather than as a schema given to it holds them.
        semantic_model: The semantic model the source is read through.
        derived_relations: Whether the source reads a derived
            :class:`Relation`.
        grouped_relations: Whether the source reads typed grouped and masked
            relations exactly, including member filters and cutoffs. Unlike
            scan filters, these filters must not return extra members.
        group_memberships: Whether the source reads the core's typed
            membership relations of a group across tables exactly
            (:attr:`Relation.membership`). Left out, the core builds them
            from its own bounded reads.
        group_member_reads: Whether the source answers every read of a
            membership relation as of a table: its grouping, and its rows
            by seeds, windows and limits. With ``group_memberships`` and
            ``grouped_relations``, and ``grouped_parts`` for a group of
            several parts, the core never holds the group's rows. Left out,
            the source is sent only the one ``scan`` of them
            ``group_memberships`` declares.
        group_member_paths: Whether the source reads membership relations
            whose key, or a link a step follows, has several columns
            (:attr:`Membership.key_columns`, :class:`MembershipStep`). Left
            out, the core builds such relations from its own reads.
        grouped_parts: Whether the source reads grouped relations of
            several columns exactly (:attr:`Grouped.parts`). Left out, the
            core builds such tables itself and never asks the source for
            one.
        derived_times: Whether the source reads typed derived time columns,
            following every link and preserving missing values.
        join_paths: Whether the source answers :class:`PathTotals` exactly,
            including all joins and each seed's date window. These aggregate
            answers cannot be corrected from rows locally. False uses the
            existing bounded step-by-step reads.
        sample_by_row_count: Whether the source sizes a sample by the
            table's rows, which the core counts first and names on each
            :class:`SampleEntities`.
        sample_by_key_type: Whether the source orders a seeded sample by
            the key's data type, which the core names on each
            :class:`SampleEntities`.
        neighbor_lookback: Whether neighbor reads by a foreign key over a
            table with a time column look back from each seed only as far
            as the table's rate of rows suggests. Leave this disabled to
            keep older eligible rows for infrequent keys.
        keys_optional: Whether a failed read of a table's declared keys is
            read as no declared keys, rather than failing the description.
        key_enforcement: Whether the catalog answers which tables enforce
            their keys (:attr:`DescribePart.KEY_ENFORCEMENT`).
        compares_stored_times: Whether the source compares a window's
            bounds with the stored text of the window's column. The core
            parses text clocks before filtering or ordering their rows,
            using bounded scans when the stored text cannot safely serve
            as a timestamp. This can read more rows than a source-side
            time window; the original feature and key values are retained.
        nan_is_missing: Whether a NaN the source answers is read as
            missing, and ``-0.0`` as ``0.0``.
        opaque_vendor: The vendor whose opaque Arrow extension types
            (``arrow.opaque``) the source hands over, read by that vendor's
            layout; ``None``, and such a column is read as its storage.
    """

    optional: frozenset[OptionalRequest] = frozenset()
    max_keys_per_request: int | None = None
    sampling: Sampling = Sampling.SEEDED_STABLE
    max_seed: int = 2**63 - 1
    null_order: NullOrder | None = NullOrder.LAST
    fallback: Fallback | None = None
    filters: frozenset[FilterKind] = frozenset()
    fallback_text_order: TextOrder | None = None
    text_times: TextTimes | None = None
    index_advice: IndexAdvice | None = None
    engine: str | None = None
    namespace: tuple[str, ...] = ()
    ask_namespace_first: bool = False
    retry_upper_case_names: bool = False
    column_types_are_affinities: bool = False
    reread_tables_every_run: bool = False
    semantic_model: SemanticModel | None = None
    derived_relations: bool = False
    sample_by_row_count: bool = False
    sample_by_key_type: bool = False
    neighbor_lookback: bool = False
    keys_optional: bool = False
    key_enforcement: bool = False
    compares_stored_times: bool = False
    nan_is_missing: bool = False
    opaque_vendor: str | None = None
    grouped_relations: bool = False
    derived_times: bool = False
    join_paths: bool = False
    group_memberships: bool = False
    grouped_parts: bool = False
    group_member_reads: bool = False
    group_member_paths: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, 'optional', _members(self.optional, OptionalRequest)
        )
        object.__setattr__(self, 'filters', _members(self.filters, FilterKind))
        object.__setattr__(self, 'sampling', Sampling(self.sampling))
        for name, kind in (
            ('null_order', NullOrder),
            ('fallback_text_order', TextOrder),
            ('text_times', TextTimes),
            ('index_advice', IndexAdvice),
        ):
            given = getattr(self, name)
            if given is not None:
                object.__setattr__(self, name, kind(given))
        if self.max_keys_per_request is not None and not _positive(
            self.max_keys_per_request
        ):
            raise ValueError('max_keys_per_request must be a positive integer')
        if not _integer(self.max_seed) or not 0 <= self.max_seed < 2**64:
            raise ValueError('max_seed must be an unsigned 64-bit integer')
        if self.fallback is not None and not isinstance(
            self.fallback, Fallback
        ):
            raise TypeError('fallback must be a Fallback')
        if isinstance(self.namespace, str):
            raise TypeError('namespace is a sequence of name parts')
        object.__setattr__(self, 'namespace', tuple(self.namespace))
        for part in self.namespace:
            if not isinstance(part, str) or not part:
                raise ValueError('each namespace part is a non-empty string')
        for name in ('engine', 'opaque_vendor'):
            given = getattr(self, name)
            if given is not None and (not isinstance(given, str) or not given):
                raise ValueError(f'{name} is a non-empty string or None')
        if self.semantic_model is not None and not isinstance(
            self.semantic_model, SemanticModel
        ):
            raise TypeError('semantic_model must be a SemanticModel')
        for name in (
            'ask_namespace_first',
            'retry_upper_case_names',
            'column_types_are_affinities',
            'reread_tables_every_run',
            'derived_relations',
            'grouped_relations',
            'group_memberships',
            'group_member_reads',
            'group_member_paths',
            'grouped_parts',
            'derived_times',
            'join_paths',
            'sample_by_row_count',
            'sample_by_key_type',
            'neighbor_lookback',
            'keys_optional',
            'key_enforcement',
            'compares_stored_times',
            'nan_is_missing',
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f'{name} is True or False')


@dataclass(frozen=True)
class FailureFacts:
    r"""What a source's failure means, as the core reads it.

    Attributes:
        not_found: The table asked for does not exist under the name asked;
            a name tried in another spelling is tried next.
        refuses_expression: The source refused an expression it was asked
            to read, for what it says or reads.
        unusable: Why a table that failed to be read cannot be used.
        denied: The source denied the caller access to what was asked.
        reason: What went wrong, where the failure says.
    """

    not_found: bool = False
    refuses_expression: bool = False
    unusable: Unusable | None = None
    denied: bool = False
    reason: FailureReason | None = None

    def __post_init__(self) -> None:
        if self.unusable is not None:
            object.__setattr__(self, 'unusable', Unusable(self.unusable))
        if self.reason is not None:
            object.__setattr__(self, 'reason', FailureReason(self.reason))


@dataclass(frozen=True)
class ProviderFailure:
    r"""What a source's failure tells the core: each field where the
    failure says one.

    Attributes:
        sqlstate: The SQLSTATE, as a database driver gives it.
        vendor_code: The database's own error code.
        error_class: The source's own error class name, where it has one.
        message: The internal diagnostic; logged by the core, never shown
            to end users.
        facts: What the failure means, where the source reads it itself;
            ``None``, and the core reads only what the SQL standard's codes
            say (a SQLSTATE of ``42501`` is a denial).
    """

    sqlstate: str | None = None
    vendor_code: str | None = None
    error_class: str | None = None
    message: str | None = None
    facts: FailureFacts | None = None

    def __post_init__(self) -> None:
        if self.facts is not None and not isinstance(self.facts, FailureFacts):
            raise TypeError('facts must be a FailureFacts')


# --- parts of requests ----------------------------------------------------


@dataclass(frozen=True)
class Value:
    r"""A value of a request: the plain Python value, and the Arrow type
    the core holds it as.

    Attributes:
        value: The value (see the module's description of each type's).
        type: Its Arrow type, such as ``pa.int64()`` or
            ``pa.timestamp('us', tz='UTC')``.
    """

    value: Any
    type: pa.DataType


@dataclass(frozen=True)
class RelationColumn:
    r"""A column of a derived :class:`Relation`: its name, and what it
    reads, exactly one of a column of the source (``column``) or an
    expression in the source's own SQL (``expression``)."""

    name: str
    column: str | None = None
    expression: str | None = None


@dataclass(frozen=True)
class Relation:
    r"""A table, by its name's parts, each quoted alone
    (``('main', 't')`` is ``t`` of ``main``).

    A source declaring ``Capabilities.derived_relations`` may be asked for a
    derived relation, as a semantic model's definition gives one: its
    ``columns``, each a name with the source column or SQL expression it
    reads, and a ``filter``, an SQL condition every row of it holds. Both
    are text of the source's own SQL. With ``found``, the columns are the
    ones the source's catalog found, each read by its own name, and the
    source may read the table through them.

    Attributes:
        parts: The name's parts, outermost first.
        columns: The relation's columns, where it is derived; empty for
            the table's own.
        filter: The condition every row holds; ``None`` for every row.
        found: Whether ``columns`` are the ones the catalog found.
        group: A typed grouped relation; requires ``grouped_relations``.
        mask: A typed exact column mask; requires ``grouped_relations``.
        derived_time: A typed appended clock; requires ``derived_times``.
        membership: The typed membership rows of a group across tables;
            requires ``group_memberships``, and any read of them but one
            ``scan``, ``group_member_reads``.
    """

    parts: tuple[str, ...]
    columns: tuple[RelationColumn, ...] = ()
    filter: str | None = None
    found: bool = False
    group: Grouped | None = None
    mask: Masked | None = None
    derived_time: DerivedTimeColumn | None = None
    membership: Membership | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'parts', tuple(self.parts))
        object.__setattr__(self, 'columns', tuple(self.columns))
        if not self.parts:
            raise ValueError('a relation has at least one name part')

    @property
    def table(self) -> str:
        r"""The last part: the table's own name."""
        return self.parts[-1]


class TimeReading(str, enum.Enum):
    """Read a derived clock as a time/date or a whole YYYYMMDD date."""

    TIME = 'time'
    YYYYMMDD = 'yyyymmdd'


@dataclass(frozen=True)
class DerivedTimeStep:
    """Follow ``link`` to ``table.key``; missing links produce null times."""

    link: str
    table: Relation
    key: str


@dataclass(frozen=True)
class DerivedTimeColumn:
    """Append ``column`` from ``read`` after following ``steps`` in order."""

    column: str
    steps: tuple[DerivedTimeStep, ...]
    read: str
    reading: TimeReading

    def __post_init__(self) -> None:
        object.__setattr__(self, 'steps', tuple(self.steps))
        object.__setattr__(self, 'reading', TimeReading(self.reading))


@dataclass(frozen=True)
class GroupedSide:
    """Values in ``columns[0]``, then the member time column where given."""

    table: Relation
    columns: tuple[str, ...]
    members: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, 'columns', tuple(self.columns))


@dataclass(frozen=True)
class GroupedPart:
    """How one column of a grouping by several columns is ordered and
    read: text by its UTF-8 bytes when ``binary_order``; a float with -0.0
    read as 0.0 when ``floats``."""

    binary_order: bool = False
    floats: bool = False


@dataclass(frozen=True)
class Grouped:
    """Distinct non-null values across sides, member counts, and first time.

    ``columns`` names the value, count, and optional earliest time columns.
    Count only member rows at or before ``cutoff`` (zone-less nanoseconds),
    or ``stored`` for sources comparing stored text clocks. Text uses UTF-8
    byte order when ``binary_order``; ``floats`` normalizes -0.0 to 0.0.

    With ``parts``, one entry for each column of a grouping by several
    columns, in the key's order: the key is then the first as many of
    ``columns``, and each side's values the first as many of its
    ``columns``, before the count and time columns; a row missing any part
    is in no group. ``binary_order`` and ``floats`` are then each part's.
    Sent only to a source declaring ``Capabilities.grouped_parts``.
    """

    columns: tuple[str, ...]
    sides: tuple[GroupedSide, ...]
    cutoff: int | None = None
    stored: Value | None = None
    binary_order: bool = False
    floats: bool = False
    parts: tuple[GroupedPart, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'columns', tuple(self.columns))
        object.__setattr__(self, 'sides', tuple(self.sides))
        object.__setattr__(self, 'parts', tuple(self.parts))


@dataclass(frozen=True)
class Masked:
    """Read ``column`` as null where ``filter`` does not hold exactly.

    ``columns`` names every column of the relation, in order.
    """

    column: str
    columns: tuple[str, ...]
    filter: Filter

    def __post_init__(self) -> None:
        object.__setattr__(self, 'columns', tuple(self.columns))


@dataclass(frozen=True)
class MembershipStep:
    """The rows of ``table`` whose ``to_columns`` equal the ``from_columns``
    of the rows so far, column by column in order, up a link or down it
    alike.

    A link of several columns is sent only to a source declaring
    ``Capabilities.group_member_paths``. A name alone is one column.
    """

    from_columns: tuple[str, ...]
    table: Relation
    to_columns: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'from_columns', _names(self.from_columns))
        object.__setattr__(self, 'to_columns', _names(self.to_columns))

    @property
    def from_(self) -> str:
        r"""The link's one column on the rows so far; a ``ValueError``
        where it has several."""
        return _only(self.from_columns, 'from_columns')

    @property
    def to(self) -> str:
        r"""The link's one column on ``table``; a ``ValueError`` where it
        has several."""
        return _only(self.to_columns, 'to_columns')


@dataclass(frozen=True)
class MembershipPart:
    """One part of a group across tables: the ``steps`` from the summed
    table, none for its own column, and the ``column`` read on the rows the
    last step reaches."""

    steps: tuple[MembershipStep, ...]
    column: str

    def __post_init__(self) -> None:
        object.__setattr__(self, 'steps', tuple(self.steps))


@dataclass(frozen=True)
class Membership:
    """The membership rows of a group across tables, each once.

    Every row of ``summed`` is followed along each part's steps to the rows
    they reach, joined on equal values; a row missing any of
    ``key_columns``, a null or a link naming no row on a step, or a missing
    part value gives none. ``columns`` names its columns in order: the
    summed row's ``key_columns``, each part's value, then, where ``time`` is
    given, the summed row's ``time``, each as the source holds it.
    ``summed`` is read as any relation is, its derived time included.

    A key of several columns is sent only to a source declaring
    ``Capabilities.group_member_paths``. A name alone is one column.
    """

    summed: Relation
    key_columns: tuple[str, ...]
    parts: tuple[MembershipPart, ...]
    columns: tuple[str, ...]
    time: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'key_columns', _names(self.key_columns))
        object.__setattr__(self, 'parts', tuple(self.parts))
        object.__setattr__(self, 'columns', tuple(self.columns))

    @property
    def key(self) -> str:
        r"""The key's one column; a ``ValueError`` where it has several."""
        return _only(self.key_columns, 'key_columns')


def _names(given: str | Iterable[str]) -> tuple[str, ...]:
    r"""The column names given; a name alone is one column."""
    return (given,) if isinstance(given, str) else tuple(given)


def _only(columns: tuple[str, ...], accessor: str) -> str:
    r"""The one name of ``columns``; several are read from ``accessor``."""
    if len(columns) != 1:
        raise ValueError(f'{len(columns)} columns {columns}: read {accessor}')
    return columns[0]


class KeySet:
    r"""A set of keys the core sent: its columns, and its rows as a
    pyarrow stream, which a source may read as often as it needs.

    Each read of ``reader`` is a new stream of every row, from the first,
    so a source may read the key set again, and hold several streams of it
    at once, read in any order. The key set reads the ``reader`` it is
    built from whole, once, when it is first read.

    Attributes:
        schema: The key set's columns, as the core declares them, each with
            what the core notes of it in its field metadata (such as the
            joined key's declared type), which a source may ignore.
    """

    __slots__ = ('_given', '_lock', '_rows', 'schema')

    schema: pa.Schema
    _given: pa.RecordBatchReader | None
    _rows: pa.Table | None
    _lock: threading.Lock

    def __init__(self, schema: pa.Schema, reader: pa.RecordBatchReader) -> None:
        object.__setattr__(self, 'schema', schema)
        object.__setattr__(self, '_given', reader)
        object.__setattr__(self, '_rows', None)
        object.__setattr__(self, '_lock', threading.Lock())

    def __setattr__(self, name: str, value: object) -> None:
        raise FrozenInstanceError(f'cannot assign to field {name!r}')

    def __delattr__(self, name: str) -> None:
        raise FrozenInstanceError(f'cannot delete field {name!r}')

    def __repr__(self) -> str:
        return f'KeySet(schema={self.schema!r})'

    @property
    def reader(self) -> pa.RecordBatchReader:
        r"""A new stream of the key set's rows, from the first."""
        with self._lock:
            rows = self._rows
            if rows is None:
                assert self._given is not None
                rows = self._given.read_all()
                object.__setattr__(self, '_rows', rows)
                object.__setattr__(self, '_given', None)
        return rows.to_reader()

    @property
    def columns(self) -> tuple[str, ...]:
        r"""The key set's column names, in order."""
        return tuple(self.schema.names)


@dataclass(frozen=True)
class Bound:
    r"""A bound on a value."""

    value: Value
    inclusive: bool


@dataclass(frozen=True)
class SeedBound:
    r"""A bound read from the seed's own time column ``seed_column``."""

    seed_column: str
    inclusive: bool


@dataclass(frozen=True)
class Window:
    r"""Which of a seed's rows count: the row's ``column`` against the
    seed's own time columns, named in the seed key set. ``source_type`` is
    the column's type as the source's catalog declares it, where the core
    read it."""

    column: str
    lower: SeedBound | None
    upper: SeedBound | None
    source_type: str | None = None


@dataclass(frozen=True)
class Count:
    r"""At most ``count`` rows per seed."""

    count: int


@dataclass(frozen=True)
class AllBut:
    r"""All but the last ``|value|`` rows per seed, as a negative limit in
    the reference means; ``value`` is the number as written."""

    value: str


@dataclass(frozen=True)
class SqlLimit:
    r"""As many rows per seed as ``expression``, in the source's own SQL,
    says, as a query writes one."""

    expression: str


NeighborLimit = Count | AllBut | SqlLimit


@dataclass(frozen=True)
class TieTerm:
    r"""One term of a row order."""

    column: str
    as_timestamp: bool
    descending: bool
    nulls_last: bool
    string_like: bool


@dataclass(frozen=True)
class TableColumn:
    r"""A column of a table."""

    table: Relation
    column: str


@dataclass(frozen=True)
class TableKey:
    r"""A key of a table, with the label its answer row carries."""

    table: Relation
    columns: tuple[str, ...]
    label: int
    unique: bool


# --- filters --------------------------------------------------------------


@dataclass(frozen=True)
class KeyIn:
    r"""The row's ``columns`` equal one of the key set's rows."""

    columns: tuple[str, ...]
    keys: KeySet


@dataclass(frozen=True)
class TimeRange:
    r"""The row's time ``column`` within the bounds given."""

    column: str
    lower: Bound | None
    upper: Bound | None


@dataclass(frozen=True)
class NotNull:
    r"""The row holds a value in ``column``."""

    column: str


@dataclass(frozen=True)
class Compare:
    r"""The row's ``column`` compared with ``value`` by ``op``; a null
    meets none."""

    column: str
    op: CompareOp
    value: Value


@dataclass(frozen=True)
class In:
    r"""The row's ``column`` equals one of ``values``."""

    column: str
    values: tuple[Value, ...]


@dataclass(frozen=True)
class IsNull:
    r"""The row holds no value in ``column``."""

    column: str


@dataclass(frozen=True)
class AnyOf:
    r"""At least one of ``filters`` holds."""

    filters: tuple[Filter, ...]


@dataclass(frozen=True)
class AllOf:
    r"""Every one of ``filters`` holds."""

    filters: tuple[Filter, ...]


@dataclass(frozen=True)
class HasRows:
    r"""At least ``at_least`` rows of ``table`` whose ``key`` is the row's
    ``column``, among the rows meeting every one of ``filters``."""

    column: str
    table: Relation
    key: str
    filters: tuple[Filter, ...]
    at_least: int


Filter = (
    KeyIn
    | TimeRange
    | NotNull
    | Compare
    | In
    | IsNull
    | AnyOf
    | AllOf
    | HasRows
)


# --- requests -------------------------------------------------------------


class _Request:
    r"""What every request has: its name in the core's contract."""

    #: The request's name in the core's contract, such as ``'neighbors'``.
    name: str = ''


@dataclass(frozen=True)
class Describe(_Request):
    r"""One part of the catalog, for the tables named (every table when
    ``tables`` is empty)."""

    tables: tuple[Relation, ...]
    part: DescribePart
    name = 'describe'


@dataclass(frozen=True)
class Scan(_Request):
    r"""Every row of ``table`` meeting all ``filters``, ``columns`` in
    order. With a ``limit``, any ``limit`` of those rows."""

    table: Relation
    columns: tuple[str, ...]
    filters: tuple[Filter, ...]
    limit: int | None
    name = 'scan'


@dataclass(frozen=True)
class Preview(_Request):
    r"""At most ``limit`` rows of ``table``, ``columns`` in order."""

    table: Relation
    columns: tuple[str, ...]
    limit: int
    name = 'preview'


@dataclass(frozen=True)
class CountRows(_Request):
    r"""One row, one ``int64`` column: the rows of ``table`` meeting all
    filters."""

    table: Relation
    filters: tuple[Filter, ...]
    name = 'count_rows'


@dataclass(frozen=True)
class KeyCounts(_Request):
    r"""One row per key, in order: its label, the table's rows, the key's
    distinct values among rows holding all of it, and the rows missing any
    part of it (schema given as ``expected``)."""

    keys: tuple[TableKey, ...]
    name = 'key_counts'


@dataclass(frozen=True)
class TimeBounds(_Request):
    r"""One row per column, in order: ``table_index``, its position (an
    ``int32`` or ``int64``), then ``min_date`` and ``max_date``, its
    smallest and largest value, null where no row holds one, each of the
    column's own type: a timestamp of any unit or zone, a date, or text as
    a source with no time type stores it (read by
    ``Capabilities.text_times``)."""

    columns: tuple[TableColumn, ...]
    name = 'time_bounds'


@dataclass(frozen=True)
class ColumnRanges(_Request):
    r"""One row: the rows of ``table``, then for each column in order its
    smallest value, largest value (each of the column's own type, null when
    no row holds one) and the rows holding a value."""

    table: Relation
    columns: tuple[str, ...]
    name = 'column_ranges'


@dataclass(frozen=True)
class RepeatedKey(_Request):
    r"""At most one row: a value of ``key`` that more than one row of
    ``table`` holds."""

    table: Relation
    key: tuple[str, ...]
    name = 'repeated_key'


@dataclass(frozen=True)
class SampleEntities(_Request):
    r"""A sample of ``n`` entities of ``table`` by ``key``, drawn with
    ``seed``: ``columns`` in order, from the rows meeting every filter.
    ``rows`` is the table's row count, where the core counted it
    (``Capabilities.sample_by_row_count``); ``key_dtype`` the schema's data
    type of a key of one column, where the source samples by it
    (``Capabilities.sample_by_key_type``)."""

    table: Relation
    key: tuple[str, ...]
    n: int
    seed: Value
    columns: tuple[str, ...]
    filters: tuple[Filter, ...]
    rows: int | None
    key_dtype: str | None = None
    name = 'sample_entities'


@dataclass(frozen=True)
class Neighbors(_Request):
    r"""The rows of ``table`` whose ``key`` equals a seed's key: first
    :data:`BATCH_COLUMN`, the seed's ``batch`` position (of the seed key
    set's ``batch`` column's type), then ``columns`` in order.

    A row is kept for a seed only within the seed's ``window``, where one is
    given. With ``per_seed``, at most that many rows per seed, the first in
    ``order``, and the answer is ordered by ``(batch, order)``; without it,
    there is no order.
    """

    table: Relation
    key: tuple[str, ...]
    columns: tuple[str, ...]
    seeds: KeySet
    window: Window | None
    per_seed: NeighborLimit | None
    order: tuple[TieTerm, ...]
    name = 'neighbors'


@dataclass(frozen=True)
class Lookup(_Request):
    r"""One row per seed whose key ``table`` holds: :data:`BATCH_COLUMN`,
    the seed's ``batch`` position; :data:`MATCHES_COLUMN`, the rows holding
    that key (non-null ``int64``); then ``columns`` in order. Which row of a
    key several rows hold is not defined."""

    table: Relation
    key: tuple[str, ...]
    columns: tuple[str, ...]
    seeds: KeySet
    name = 'lookup'


class PathAggregation(str, enum.Enum):
    """An exact integer aggregation computed by a PathTotals request."""

    COUNT = 'count'
    SUM = 'sum'
    MIN = 'min'
    MAX = 'max'


@dataclass(frozen=True)
class PathHop:
    """Join held keys to ``table.key`` and retain distinct non-null ``column``."""

    table: Relation
    key: str
    column: str


@dataclass(frozen=True)
class PathRead:
    """Follow each entity's distinct keys through hops, then read its window.

    The first ``climb`` hops identify the group. An entity whose climb
    breaks has a null group. A unique climb key identifies a shared group;
    otherwise group by entity. Repeated join keys never multiply facts.
    Seeds hold ``key``, ``batch``, and the window's named bound columns.
    """

    seeds: KeySet
    hops: tuple[PathHop, ...]
    climb: int
    table: Relation
    key: str
    window: Window

    def __post_init__(self) -> None:
        object.__setattr__(self, 'hops', tuple(self.hops))


@dataclass(frozen=True)
class PathTotal:
    """Count non-null ``column`` values (rows if None), plus sum or extrema."""

    aggregation: PathAggregation
    column: str | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, 'aggregation', PathAggregation(self.aggregation)
        )


@dataclass(frozen=True)
class PathTotals(_Request):
    """One exact aggregate row per seed, with int64 answer columns.

    Return BATCH_COLUMN, PATH_GROUP (null for a broken climb), PATH_COUNT,
    PATH_HIGH, PATH_LOW, PATH_VALUE. The exact sum is high * 2**32 + low;
    value is the minimum/maximum, null for an empty window. Counts and sum
    parts are zero for empty windows. No extra rows may contribute.
    """

    path: PathRead
    total: PathTotal
    name = 'path_totals'


DataRequest = (
    Describe
    | Scan
    | Preview
    | CountRows
    | KeyCounts
    | TimeBounds
    | ColumnRanges
    | RepeatedKey
    | SampleEntities
    | Neighbors
    | Lookup
    | PathTotals
)


# --- the source -----------------------------------------------------------


class Source(abc.ABC):
    r"""Where a schema's data is read, answering the core's data requests.

    Subclass it to read data your own way: implement :meth:`capabilities`
    and :meth:`answer`, and pass an instance wherever a source is taken:

    >>> schema = Schema.from_source(MySource(), primary_keys=...)

    The built-in sources (:class:`~sdm_client.DuckDBSource`,
    :class:`~sdm_client.PostgresSource`, :class:`~sdm_client.SQLiteSource`,
    :class:`~sdm_client.DatabricksSource`,
    :class:`~sdm_client.SnowflakeSource`) are sources like any other: each
    answers these requests with the library's own SQL for its database, and
    the core reaches every source the same way.

    A source holds live data access, so a source, and a schema over one,
    cannot be pickled. The library never closes it.
    """

    def column_sensitivity(self) -> Mapping[str, Mapping[str, str]]:
        """Return catalog labels by physical table and column, without reading rows.

        Use "secret" for credentials and "personal" for identifiers that need
        approval. Omit unclassified columns.
        """
        return {}

    @abc.abstractmethod
    def capabilities(self) -> Capabilities:
        r"""What this source answers; read once at the start of each
        operation, before any request of it."""

    @abc.abstractmethod
    def answer(
        self, request: DataRequest, expected: pa.Schema | None
    ) -> ArrowStream:
        r"""Answers one request with every row it asks for.

        Args:
            request: The request.
            expected: The exact schema the answer must have, where the
                request fixes one (:class:`Describe`, :class:`KeyCounts`);
                otherwise ``None``, and the answer holds the columns the
                request names, in order, typed as the source stores them.

        Returns:
            Any object exporting an Arrow stream (:class:`ArrowStream`):
            a pyarrow ``Table`` or ``RecordBatchReader``, or a DuckDB or
            Polars result.

        Raises:
            Exception: Any failure; the operation then fails with
                ``PROVIDER_ERROR``.
        """

    def failure(self, error: Exception) -> ProviderFailure | None:
        r"""What one of this source's failures tells the core beyond its
        class.

        By default ``None``: the failure's ``sqlstate`` and ``vendor_code``
        attributes, as database drivers set them, and its message are read.
        """
        return None

    def __reduce__(self) -> Any:
        raise TypeError(
            'a Source holds an open connection, which cannot be pickled'
        )


# --- helpers --------------------------------------------------------------


def _integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _positive(value: object) -> bool:
    return _integer(value) and value > 0  # type: ignore[operator]


def _members(values: Iterable[Any], kind: type[enum.Enum]) -> frozenset[Any]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f'expected a collection of {kind.__name__}')
    return frozenset(kind(value) for value in values)
