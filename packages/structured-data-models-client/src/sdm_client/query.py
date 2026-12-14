# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Asking a question in PQL, and gathering the data that answers it.

A predictive query says *what* to predict. A relational query can also name
the rows to score with ``FOR users.user_id IN (1, 2, 3)``. If you also pass
``indices``, only IDs in both lists are scored. With ``FOR EACH``, pass
``indices`` when you materialize the query.

>>> query = PredictiveQuery(
... 'PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id',
... {'users': users_df, 'orders': orders_df},
... )
>>> request = query.materialize(indices=[1, 2, 3])

:meth:`~PredictiveQuery.materialize` is the gathering step, and it is explicit
because it is the expensive one: it parses the query, finds labelled examples
in history, samples the neighbourhood of each entity, and encodes the result.
Nothing is sent. What comes back is a:class:`~sdm_client.Request` gathered
for one model. Which one follows the schema's shape unless ``model`` says
otherwise, and the model asked to answer it has to be that same one.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any, NoReturn

import pandas as pd

from sdm_client.base import PROFILE_MODELS
from sdm_client.decompose import (
    FORECAST,
    RANKING,
    Decomposition,
    _decimal_as_typed,
    said_as_parts_are,
)
from sdm_client.errors import MissingExtraError, StructuredDataError
from sdm_client.materializers import RelationalMaterializer
from sdm_client.models import Model, spec_for
from sdm_client.request import Request
from sdm_client.schema import _MAX_CATEGORICAL_CARDINALITY as _MAX_CATEGORICAL
from sdm_client.schema import Schema
from sdm_client.validation import QueryValidationResult

#: Query validation profiles understood by the shared Rust core.
RELATIONAL = 'RELATIONAL'
TABULAR = 'TABULAR'

if TYPE_CHECKING:
    from sdm_client._rust.results import CoreParts, CoreQuery
    from sdm_client.accuracy import AccuracyReport
    from sdm_client.client import SDMClient


def _refuse_the_task(task: str, why: str) -> NoReturn:
    r"""The refusal of ``task=`` on a call whose query settles its kind."""
    raise StructuredDataError(
        f'task={task!r} settles what a single-table question is '
        f'asking, which is the only route that has to decide. '
        f'{why.capitalize()} resolves to its own kind, so state it in '
        f'the query rather than beside it',
        code='INVALID_REQUEST',
        details={'task': repr(task)},
    )


def _alone(asked: Any) -> bool:
    r"""Whether ``asked`` is a query only the core resolves, read
    on the core route only, where the bridge is imported."""
    from sdm_client._rust.results import CoreQuery

    return isinstance(asked, CoreQuery)


class PredictiveQuery:
    r"""A question expressed in PQL and answered from the tables in its schema.

    Use :meth:`validate` to inspect a query before :meth:`materialize` builds a
    request.

    A window counts by its table's time column. Where the table has
    several, or none, the query names the date after the window:
    ``COUNT(sales.*, 0, 30, days ON sales.shipped_at)``.

    Args:
        query: PQL query text.
        data: A schema or mapping of table names to DataFrames.

    Raises:
        StructuredDataError: If the query is empty or the data is invalid.
    """

    def __init__(
        self,
        query: str,
        data: Schema | Mapping[str, pd.DataFrame],
    ) -> None:
        if not isinstance(query, str) or not query.strip():
            raise StructuredDataError(
                'query must be a non-empty string', code='INVALID_REQUEST'
            )
        self.text = query
        if isinstance(data, Schema):
            self.schema = data
        else:
            from sdm_client._rust.frame_schema import from_data

            # An empty target already has a specific error at materialization.
            self.schema = from_data(Schema, dict(data), report_empty=False)
        self._relational_materializer = RelationalMaterializer(self.schema)

    def validate(self) -> QueryValidationResult:
        """Check relational PQL against this schema without reading rows.

        This checks the relational profile only. No scoring IDs or endpoint
        are needed. Query refusals return an invalid result. Technical
        failures raise. Materialization checks data, IDs and model options.
        """
        from sdm_client._rust import errors, s0
        from sdm_client._rust.spec import held_schema

        try:
            accepted, messages, warnings, facts, remedy, _ = s0.validate(
                self.text, held_schema(self.schema), RELATIONAL, preview=True
            )
        except StructuredDataError as error:
            if (
                error.code not in ('INVALID_REQUEST', 'UNSUPPORTED_REQUEST')
                or error.details.get('field') != 'query'
            ):
                raise
            return QueryValidationResult(False, (error.message,), None, None)
        errors.warn_held(warnings)
        if not accepted:
            if remedy and messages:
                messages[0] += remedy
            return QueryValidationResult(False, tuple(messages), None, None)
        if facts is None or facts.preview is None:
            raise StructuredDataError(
                'Missing validated query description', code='INTERNAL_ERROR'
            )
        return facts.preview

    def labels(
        self,
        size: int,
        *,
        anchor_time: pd.Timestamp | str | None = None,
        random_seed: int | None = 42,
        max_iterations: int = 10,
    ) -> pd.DataFrame:
        """Compute historical ground truth without calling a model.

        Returns ENTITY, ANCHOR_TIMESTAMP and TARGET columns, with at most
        ``size`` rows, drawn from at most ``size * max_iterations``
        candidate examples. Each label covers the query's window after its
        anchor. An entity with no label there is absent, as for an average
        over a window that holds no row. Link targets contain lists of
        identifiers. Forecasts select one entity and return one scalar
        target per successive anchor, capped by ``size``.

        For past totals, call it once per past period, with
        ``anchor_time`` at the period's start and ``size`` at least the
        number of entities.

        ``anchor_time='entity'`` uses each entity's timestamp for static
        targets. Other text is read as ``pandas.Timestamp`` reads it, such as
        ``'2024-06-01'``. A missing anchor uses historical bounds and the full
        forecast horizon. No eligible entity is an error; eligible entities
        with no qualifying labels produce a typed empty DataFrame.
        Decimal categories use strings if numeric conversion would merge
        distinct classes; zero-row output cannot observe those collisions.
        """
        from sdm_client._rust.labels import extract

        return extract(
            self._relational_materializer,
            self.text,
            size,
            anchor_time,
            random_seed,
            max_iterations,
        )

    def accuracy_report(
        self,
        client: SDMClient,
        *,
        model: str | Model,
        held_back: int = 100,
        random_seed: int = 42,
        anchor_time: pd.Timestamp | str | None = None,
        **options: Any,
    ) -> AccuracyReport:
        r"""Score ``model`` on rows of this query's past whose answer is known.

        Holds back ``held_back`` such rows, a random sample drawn with
        ``random_seed``, hides their answers from the model as any prediction
        does, predicts them, and compares. A yes/no or class prediction
        scores the share predicted right; a number, the mean absolute error.

        Pass ``data_coverage`` to score the latest fully recorded period.
        The full window at an explicit ``anchor_time`` must be covered.
        If coverage is unknown, the report warns that answers may be
        incomplete and uses observed dates for the default.

        The report calls the model once per 10,000 held-back rows.
        A forecast and a ranking are refused before any source is read.

        Args:
            client: The client that calls the model.
            model: A model handle such as ``KumoRelational``, or a model id.
            held_back: How many rows to hold back. Fewer come back where fewer
                have a known answer.
            random_seed: The seed of the sample.
            anchor_time: The past date to score a windowed query at, as a
                ``pandas.Timestamp`` or as text such as ``'2024-06-01'``.
            **options: What :meth:`materialize` takes besides the rows to
                predict, such as ``num_context_samples``.

        Returns:
            An :class:`~sdm_client.accuracy.AccuracyReport`.

        Raises:
            StructuredDataError: If the query is a forecast or a ranking, or
                no row has a known answer, or no complete scoring period fits.
        """
        from sdm_client.accuracy import _HeldBack

        return _HeldBack(self, client, model, options).report(
            held_back, random_seed, anchor_time
        )

    def materialize(
        self,
        *,
        indices: Sequence[Any] | None = None,
        context_indices: Sequence[Any] | None = None,
        predict: pd.DataFrame | None = None,
        num_context_samples: int | None = None,
        model: str | Model | None = None,
        candidates: Sequence[Any] | None = None,
        task: str | None = None,
        **options: Any,
    ) -> Request:
        r"""Build a request with the data needed to answer this query.

        The request takes one of three paths: predict=<frame> uses the single
        table as context, the tabular route builds the request directly in
        pandas, and the relational route gathers the tables as a graph. Either
        single-table path samples the context down to what the endpoint
        accepts, and says so when it does.

        ``model`` chooses between the last two. Left unsaid, the schema's shape
        decides, and the shape that counts is the one
        :attr:`~sdm_client.Request.is_relational` reports: a relationship sends
        a schema relationally as surely as a second table does, so a lone table
        that points at itself is gathered as the graph it is. Name a model when
        that default is not what you want. A single table with no
        relationships is a graph of one node, and the relational model answers
        it.

        Args:
            indices: Keys of rows already present in the tables. Mutually
                exclusive with ``predict``. A relational query with ``FOR t.id = v``
                or ``FOR t.id IN (...)`` can omit this argument. If both are
                given, only listed keys are scored, in the supplied order.
                ``FOR EACH`` still requires indices. More entities than
                the endpoint scores in one call are gathered as several calls,
                and:meth:`~sdm_client.SDMClient.predict` answers them as one.
                A question asked in parts, a ranking or a forecast, is one
                call per part and is refused rather than batched.
            predict: Rows supplied directly for scoring. Supported for
                single-table schemas and mutually exclusive with ``indices``.
            context_indices: Optional keys eligible to provide labelled
                context. Selected rows still need a label and must pass the
                query's filters. Scored rows are excluded for static targets.
                Omitted, the existing context selection is unchanged.
            num_context_samples: For ``indices`` requests, the maximum number
                of labelled context rows to use. Capped at what the endpoint
                accepts. When omitted, a single-table request uses every
                eligible row up to that cap, and a relational one uses up to
                1,000.
            model: The model this request is being gathered for, as a handle
                such as ``KumoRelational`` or a model id. Defaults to the
                schema's shape.
            candidates: The rows a ranking is over. A ranking is answered as
                one question per candidate, so the set has to be named rather
                than assumed, and one call is made for each.
            task: The kind of question this is, when the target does not
                settle it. Authoritative, and single-table only: passing it
                with a relational or decomposed query is refused.
            **options: Relational sampling options, such as ``num_neighbors``
                and ``anchor_time``, a ``pandas.Timestamp``, a date as text
                or ``'entity'``; ``prediction_statistic``: what a
                regression's prediction reports of its predicted distribution,
                ``'median'`` (the default) or ``'mean'``;
                ``rows_per_call``: how many entities one call scores, 10,000
                by default, taken as asked; and ``max_groups``: the most
                groups a ``FOR EACH`` on a column that is not a key predicts
                for, 10,000 by default. A request for more is refused before
                any model call. ``data_coverage`` maps table names
                to confirmed recording intervals, each a pair of ISO date or
                timestamp strings with an inclusive start and exclusive end.
                Temporal context uses complete intervals without changing
                forecast dates. An incomplete explicit context date is refused.
                ``context_step``: how far apart the past examples' dates are,
                one unit and a whole number from 1, such as ``{'days': 7}``
                or ``{'months': 1}``; one window by default. The newest date
                does not move. ``context_sampling``: which past examples a
                cap on their number keeps, ``'newest'`` (the default) or
                ``'across_dates'``, as many from each date.

        Returns:
            A:class:`~sdm_client.Request` carrying the data.

        Raises:
            UnknownModelError: If ``model`` is an id the contract does not
                carry.
            StructuredDataError: If no rows are selected, if both
                ``indices`` and ``predict`` are given, if an option is not one this accepts, or if
                ``model`` cannot answer a schema of this shape.
            UnsupportedRequestError: If the query is a temporal link
                prediction asked without candidates, a ``LIST_DISTINCT``
                with no ``RANK TOP k``, which no released Kumo Relational
                model serves. It is refused before any source is read; rank
                with ``RANK TOP k`` and ``candidates=`` instead.
        """
        spec = spec_for(model) if model is not None else None
        in_place = self.schema.source is not None
        relational = (
            spec.profile == RELATIONAL
            if spec is not None
            else in_place
            or len(self.schema) > 1
            or bool(self.schema.relationships)
        )
        asked = None
        route_refusal = None
        if (
            not relational
            and (indices is None) != (predict is None)
            and any(
                isinstance(table.primary_key, (tuple, list))
                and len(table.primary_key) > 1
                for table in self.schema.tables.values()
            )
        ):
            # Only a declared tuple key can select this route. The core's
            # existing validation decides whether the query actually names it.
            try:
                asked = self._resolve(TABULAR, route_composite=True)
            except StructuredDataError as error:
                # Routing must not move an ordinary call's argument refusal
                # behind an invalid query just because its table has a tuple key.
                route_refusal = error
            if asked is not None and asked.composite_entity:
                if spec is not None:
                    raise StructuredDataError(
                        'A composite entity query requires KumoRelational.',
                        code='UNSUPPORTED_REQUEST',
                    )
                relational = True
        if in_place and predict is not None and relational:
            raise StructuredDataError(
                'predict= carries rows, and a schema over tables in their '
                'source is sampled there instead; name the entities to score '
                'with indices=',
                code='INVALID_REQUEST',
            )
        if in_place and not relational:
            raise StructuredDataError(
                'a schema over tables in their source is sampled with SQL, '
                'which only the relational model reads; the tabular model '
                'takes rows in memory. Use model=KumoRelational() with '
                'indices=, or build the schema with Schema.from_data from the '
                'rows you want',
                code='INVALID_REQUEST',
            )
        self._validate_materialize_args(
            relational=relational,
            model_id=spec.model_id if spec is not None else None,
            len_schema=len(self.schema),
            relationships=len(self.schema.relationships),
            indices=indices,
            predict=predict,
            num_context_samples=num_context_samples,
            options=options,
            bounded_by_the_core=relational,
        )
        if route_refusal is not None:
            raise route_refusal
        if asked is None:
            asked = self._resolve(RELATIONAL if relational else TABULAR)
        if relational:
            # The call's own checks first, as for any relational query.
            if task is not None:
                _refuse_the_task(task, 'a relational query')
            return self._on_the_core(
                asked,
                indices=indices,
                context_indices=context_indices,
                num_context_samples=num_context_samples,
                candidates=candidates,
                options=options,
            )
        if not relational:
            if candidates is not None:
                raise StructuredDataError(
                    f'candidates are the rows a ranking is over, and {self.text!r} does '
                    'not rank anything. Ask it without candidates, or rank with '
                    '"RANK TOP k", which is the question they are for',
                    code='INVALID_REQUEST',
                )
            from sdm_client._rust.tabular_materialize import materialize

            return materialize(
                self.schema,
                asked,
                indices=indices,
                context_indices=context_indices,
                predict=predict,
                num_context_samples=num_context_samples,
                task=task,
            )

    @staticmethod
    def _validate_materialize_args(
        *,
        relational: bool,
        model_id: str | None,
        len_schema: int,
        relationships: int,
        indices: Sequence[Any] | None,
        predict: pd.DataFrame | None,
        num_context_samples: int | None,
        options: dict[str, Any] | None,
        bounded_by_the_core: bool = False,
    ) -> None:
        r"""Refuse a call that cannot be gathered, in an order that advises.

        Which rows to score is a property of the call rather than of the route,
        and naming a model resolves neither, so both are settled before
        anything below can suggest one. The route comes next, because a model
        that cannot read this schema at all explains every refusal after it.

        Each message names a way out that works, which sometimes depends on the
        schema rather than only on the call. Gathering options are honoured by
        the relational model, which scores rows the tables already hold, so
        naming that model alone would land the caller on the next refusal and
        the message names ``indices`` too. A supplied frame can be gathered
        tabularly only where the schema has no relationship to lose, so where
        it has one the message says to drop it rather than to name a model that
        would be refused for it.
        """
        if indices is not None and predict is not None:
            raise StructuredDataError(
                'pass either indices=[...] to score rows the tables already '
                'contain, or predict=<frame> to score rows they do not, not both',
                code='INVALID_REQUEST',
            )

        if not relational and indices is None and predict is None:
            raise StructuredDataError(
                'materialize() needs the rows to score: pass indices=[...] '
                'naming the entities, or pass model=KumoRelational() to score '
                'the IDs a FOR ... = or FOR ... IN query names. There is no '
                'all-rows default, because it would silently score an entire '
                'table',
                code='INVALID_REQUEST',
            )

        if not relational and len_schema != 1:
            raise StructuredDataError(
                f'{model_id} answers from a single table, and this schema has '
                f'{len_schema}. Pass model=KumoRelational() to gather them as '
                f'a graph',
                code='INVALID_REQUEST',
            )

        if not relational and relationships:
            raise StructuredDataError(
                f'{model_id} reads no relationships, and this schema declares '
                f'{relationships}. Pass model=KumoRelational() to gather it as '
                f'a graph, or drop the relationship to ask about the table on '
                f'its own',
                code='INVALID_REQUEST',
            )

        if not relational and options:
            raise StructuredDataError(
                f'gathering options apply only to relational materialization: '
                f'{sorted(options)}. Pass indices=[...] with '
                f'model=KumoRelational() to gather this schema as a graph',
                code='INVALID_REQUEST',
            )

        if predict is not None:
            if len_schema != 1:
                raise StructuredDataError(
                    f'predict=<frame> requires a single-table schema; '
                    f'got {len_schema} tables. For a relational schema, use '
                    f'indices=[...] to select entities already in the tables',
                    code='INVALID_REQUEST',
                )
            if relational:
                instead = (
                    'drop the relationship to gather this table for the '
                    'tabular model'
                    if relationships
                    else 'gather this request for the tabular model'
                )
                raise StructuredDataError(
                    'predict=<frame> is the single-table form, and '
                    f'{model_id or "a relational gather"} scores rows the '
                    f'tables already contain. Pass indices=[...] naming them, '
                    f'or {instead}',
                    code='INVALID_REQUEST',
                )
            if num_context_samples is not None:
                raise StructuredDataError(
                    'num_context_samples cannot be used with '
                    'predict=<frame>: the schema table is the context. To '
                    'choose the context, build the schema from the rows you '
                    'want',
                    code='INVALID_REQUEST',
                )

        if indices is not None:
            if not isinstance(indices, Sequence) or isinstance(
                indices, (str, bytes)
            ):
                raise StructuredDataError(
                    f'indices must be a sequence of entity keys, got '
                    f'{type(indices).__name__}',
                    code='INVALID_REQUEST',
                )
            from sdm_client._rust.codec import id_not_a_tuple

            for value in indices:
                if isinstance(value, list):
                    raise id_not_a_tuple(value, 'indices')
            unusable = [value for value in indices if not _is_hashable(value)]
            if unusable:
                kinds = sorted({type(v).__name__ for v in unusable})
                raise StructuredDataError(
                    f'indices must be entity keys, and {len(unusable)} of the '
                    f'{len(indices)} given cannot be one: {kinds}. A key is '
                    f'looked up by value, so it has to be hashable. This is '
                    f'what a row of json.loads(...) or '
                    f'frame.to_dict("records") gives you; pass the key field '
                    f'of each instead, e.g. [row[{"<key>"!r}] for row in '
                    f'rows].',
                    code='INVALID_REQUEST',
                )

        if num_context_samples is not None:
            if isinstance(num_context_samples, bool) or not isinstance(
                num_context_samples, Integral
            ):
                raise StructuredDataError(
                    'num_context_samples must be a whole number of labelled '
                    f'examples, got {type(num_context_samples).__name__} '
                    f'{num_context_samples!r}',
                    code='INVALID_REQUEST',
                )
            if num_context_samples < 1 and not bounded_by_the_core:
                raise StructuredDataError(
                    'num_context_samples must be at least 1; a model predicts '
                    f'from labelled examples, and {num_context_samples} '
                    f'leaves it none',
                    code='INVALID_REQUEST',
                )

    def _on_the_core(
        self,
        asked: CoreQuery,
        *,
        indices: Sequence[Any] | None,
        context_indices: Sequence[Any] | None,
        num_context_samples: int | None,
        candidates: Sequence[Any] | None,
        options: dict[str, Any],
    ) -> Request:
        r"""A query gathered on the core, which asks a forecast as one
        regression per step and a ranking as one binary
        question per candidate, kept together as:meth:`_in_parts`
        keeps the parts it gathers. The core's refusals are said as this
        client says them of any query (func:`decompose.said_as_parts_are`):
        of the step or the candidate they happened in, which the core names,
        and, for a query only the core resolves that the core does
        not resolve either, with the old validator's diagnostics."""
        given = None if candidates is None else list(candidates)

        def candidate(fields: dict[str, Any]) -> Any:
            # A candidate the core names by its position among those given.
            assert given is not None
            return given[fields['candidate']]

        from sdm_client._rust import errors

        try:
            # What only this client holds, which the core's sentences name:
            # the question as written, and a candidate as given, its type's
            # name and its value written as the column's type.
            with errors.holding(
                query=lambda fields: self.text,
                candidate=candidate,
                part_candidate=lambda fields: given[
                    fields['ranking_candidate']
                ],
                candidate_type=lambda fields: type(candidate(fields)).__name__,
                written=lambda fields: _decimal_as_typed(
                    candidate(fields), fields.get('dtype')
                ),
            ):
                whole = self._relational_materializer.materialize(
                    query=asked,
                    indices=indices,
                    context_indices=context_indices,
                    num_context_samples=num_context_samples,
                    options=options,
                    candidates=given,
                )
        except MissingExtraError:
            raise
        except StructuredDataError as error:
            details = getattr(error, 'details', None) or {}
            if (
                _alone(asked)
                and asked.refusal is not None
                and error.code == 'INVALID_REQUEST'
                and details.get('rule') is None
                and details.get('field') == 'query'
            ):
                # The core does not resolve it either: the old validator's
                # diagnostics say why, a mistyped column's among them.
                raise asked.refusal from error
            # The core's own words, its part's included: raised as the core
            # raised them, with no cause chained, the details as the old
            # route's.
            said_as_parts_are(error, given)
            raise
        parts = None if whole._core is None else whole._core.parts
        if parts is None:
            return whole
        if parts.kind == 'ranking':
            assert given is not None
            return self._kept_as_parts(whole, parts, given, whole.indices)
        return self._kept_as_steps(
            whole, parts, Decomposition(FORECAST, ()), whole.indices
        )

    def _kept_as_parts(
        self,
        whole: Request,
        parts: CoreParts,
        given: list[Any],
        indices: Sequence[Any],
    ) -> Request:
        r"""A ranking the core gathered as one question per candidate, kept
        together as:meth:`_in_parts` keeps the parts it gathers: one
        request per candidate, with its question's payload and query, each
        about the candidate as the caller gave it."""
        import copy

        from sdm_client._rust.results import CoreRanking, CoreRequest

        version = whole._core.version
        gathered = []
        for position, named, payload, query in [
            (parts.position, parts.name, whole._envelopes[0], parts.query),
            *(
                (part.position, part.name, part.payload, part.query)
                for part in parts.later
            ),
        ]:
            part = Request.materialized(
                payloads=(payload,),
                windowed=whole._windowed,
                schema=self.schema.snapshot(),
                query=query,
                indices=list(indices),
                entity_table=whole.entity_table,
                requested_inference=whole.requested_inference,
            )
            part._sanitization_report = whole.sanitization_report
            part._context_report = whole.context_report
            part._prediction_windows = whole.prediction_windows[
                len(gathered) : len(gathered) + 1
            ]
            part._core = CoreRequest(version=version)
            gathered.append((part, query, position, named))
        carrier = copy.copy(gathered[0][0])
        carrier._prediction_windows = whole.prediction_windows
        carrier._parts = tuple(part for part, *_ in gathered)
        carrier._decomposition = Decomposition(
            RANKING,
            tuple(
                (query, given[position]) for _, query, position, _ in gathered
            ),
            parts.top_k,
        )
        # What predict on the core reads of the ranking: how many candidates
        # a row keeps, and each question's candidate by its position among
        # those given and by its name in the result.
        carrier._core = CoreRequest(
            version=version,
            ranking=CoreRanking(
                top_k=parts.top_k,
                positions=tuple(position for _, _, position, _ in gathered),
                values=tuple(str(named) for *_, named in gathered),
            ),
        )
        carrier._asked = self.text
        carrier._result_query = whole._result_query
        return carrier

    def _kept_as_steps(
        self,
        whole: Request,
        parts: CoreParts,
        rewritten: Decomposition,
        indices: Sequence[Any],
    ) -> Request:
        r"""A forecast the core gathered in steps, kept together as
        :meth:`_in_parts` keeps the parts it gathers: one request per step,
        with the step's payload and query."""
        import copy

        from sdm_client._rust.results import CoreRequest

        version = whole._core.version
        gathered = []
        for step, payload, query in [
            (parts.position, whole._envelopes[0], parts.query),
            *(
                (part.position, part.payload, part.query)
                for part in parts.later
            ),
        ]:
            part = Request.materialized(
                payloads=(payload,),
                windowed=whole._windowed,
                schema=self.schema.snapshot(),
                query=query,
                indices=list(indices),
                entity_table=whole.entity_table,
                requested_inference=whole.requested_inference,
            )
            part._sanitization_report = whole.sanitization_report
            part._context_report = whole.context_report
            part._prediction_windows = whole.prediction_windows[
                len(gathered) : len(gathered) + 1
            ]
            part._core = CoreRequest(version=version)
            gathered.append((part, query, step))
        carrier = copy.copy(gathered[0][0])
        carrier._prediction_windows = whole.prediction_windows
        carrier._parts = tuple(part for part, _, _ in gathered)
        carrier._decomposition = dataclasses.replace(
            rewritten,
            parts=tuple((query, step) for _, query, step in gathered),
        )
        carrier._asked = self.text
        carrier._result_query = whole._result_query
        return carrier

    def _resolve(
        self,
        profile: str,
        *,
        route_composite: bool = False,
        include_data_hints: bool = True,
    ) -> CoreQuery:
        """Validate and resolve the query with the shared Rust implementation."""
        from sdm_client._rust import errors, s0
        from sdm_client._rust.results import CoreQuery
        from sdm_client._rust.spec import held_schema

        schema = held_schema(self.schema)

        def validate(chosen: str):
            return s0.validate(
                self.text,
                schema,
                chosen,
                **({'defer_refusal_warnings': True} if route_composite else {}),
            )

        accepted, messages, held, resolved, remedy, reason = validate(profile)
        if not accepted and route_composite:
            # A tuple query may use relational-only expressions or filters.
            # Retry that profile only after Tabular refuses; retain its usual
            # refusal unless the core confirms a valid composite entity.
            alternative = validate(RELATIONAL)
            if (
                alternative[0]
                and alternative[3] is not None
                and alternative[3].composite_entity
            ):
                accepted, messages, held, resolved, remedy, reason = alternative
        errors.warn_held(held)
        if not accepted:
            raise self._refusal(
                messages, profile, remedy, reason, include_data_hints=include_data_hints
            )
        return CoreQuery(
            text=str(
                (None if resolved is None else resolved.text) or self.text
            ),
            num_forecasts=None if resolved is None else resolved.num_forecasts,
            refusal=None,
            columns=None if resolved is None else resolved.columns,
            composite_entity=resolved is not None and resolved.composite_entity,
            result_query=None if resolved is None else resolved.result_query,
        )

    def _refusal(
        self,
        messages: list[str],
        profile: str,
        remedy: str,
        reason: str | None = None,
        *,
        include_data_hints: bool,
    ) -> StructuredDataError:
        r"""The refusal of a query the language does not accept.

        The hints below recognise the refusal by the old validator's wording.
        On the core route the messages are the core's diagnostics, whose
        wording is not promised, so a hint may not appear there; S0 parity is
        the validity and the code, never the text.
        """
        reasons = (
            '; '.join(
                _without_the_validator_trace(message) for message in messages
            )
            or 'the query did not resolve'
        )
        hint = (
            self._why_the_target_is_text(reasons, profile)
            if include_data_hints
            else ''
        )
        refused = StructuredDataError(
            f'{self.text!r} is not a query {PROFILE_MODELS[profile]} '
            f'can answer: {_without_a_remedy_this_caller_cannot_run(reasons)}'
            f'{hint}{remedy}',
            code='INVALID_REQUEST',
            reason=reason,
        )
        # The refusal the core gives an unresolved query, named alike
        # whichever side words it.
        refused._sentence = 'unresolved'
        return refused

    def _why_the_target_is_text(self, reasons: str, profile: str) -> str:
        r"""Say why a target is `text`, when that is what refused the query.

        Inference types a string column by how many distinct values it holds,
        and past sixty-four it is `text` rather than `categorical`. That is a
        reasonable rule for a feature and a poor one for a target: an ordinary
        multiclass label with seventy classes is refused as unpredictable, and
        the refusal names a semantic type the caller never chose. Worse, it
        depends on how many rows were handed to `from_data`, so the same query
        answers on a sample and stops answering on the full table.

        Setting the meaning by hand fixes it, verified at seventy classes and
        at two hundred, so the refusal now says so.

        The column named is the target rather than whichever text column comes
        first. A schema with a free-text feature and a many-class label has
        two, and naming the wrong one offers a remedy that changes nothing
        about the refusal.
        """
        if 'semantic type text' not in reasons:
            return ''
        named = self._target_named_by_the_query()
        if named is None:
            return ''
        table, name = named
        column = self.schema[table].columns.get(name)
        if column is None or column.stype != 'text' or column.stype_declared:
            return ''
        frame = getattr(self.schema[table], 'data', None)
        distinct = frame[name].nunique() if frame is not None else None
        holds = (
            f'holds {distinct:,} distinct values'
            if distinct is not None
            else 'was read as prose'
        )
        said = (
            f'. {table}.{name} {holds}, and a '
            f'string column with more than {_MAX_CATEGORICAL} is typed text '
            f'rather than categorical. That is fair for a feature and a poor '
            f'one for a label'
        )
        return (
            f'{said}. If it is a label, say so with '
            f"schema[{table!r}][{name!r}].stype = 'categorical'"
        )

    def _target_named_by_the_query(self) -> tuple[str, str] | None:
        r"""The table and column the query predicts, read from its text.

        Read from the text rather than from a resolved query, because this runs
        precisely when resolution failed.
        """
        match = _PREDICTED_COLUMN.search(self.text)
        if match is None:
            return None
        table, name = match.group(1), match.group(2)
        if table not in self.schema:
            return None
        return table, name

    def __repr__(self) -> str:
        return f'PredictiveQuery({self.text!r}, {self.schema!r})'


#: `PREDICT <table>.<column>` is the plain column target, which is the only
#: shape a semantic type can be refused for.
_PREDICTED_COLUMN = re.compile(
    r'PREDICT\s+([A-Za-z_]\w*)\.([A-Za-z_]\w*)\s', re.IGNORECASE
)

#: The English sentence inside a pydantic validation error, without the
#: `[type=..., input_value=...]` tail the library appends to it.
_VALIDATOR_SENTENCE = re.compile(r'Value error, (.+?)(?= \[type=)', re.DOTALL)


_A_REMEDY_IN_THE_LANGUAGE_S_OWN_WORDS = re.compile(
    r'\s*(?:Keep the one this query means and drop the rest, for example:'
    r'|You can drop the extra foreign keys? with:)'
    r'[^.]*?(?:schema|graph)\.unlink\([^)]*\)'
    r'(?:\s*;\s*(?:schema|graph)\.unlink\([^)]*\))*\.?'
)


def _without_a_remedy_this_caller_cannot_run(reasons: str) -> str:
    r"""The refusal without the repair written in the language's vocabulary.

    The query language advises `schema.unlink(...)`, a call on its own
    `SchemaDefinition` and not on the `Schema` a caller holds, and it chooses
    which link to keep by position. This object restates both in terms the
    caller can run, and two remedies that disagree about which link to keep
    are worse than one: followed in order they keep the wrong one. So the one
    that cannot be run is removed rather than printed beside it.
    """
    return _A_REMEDY_IN_THE_LANGUAGE_S_OWN_WORDS.sub('', reasons)


def _without_the_validator_trace(message: str) -> str:
    r"""The sentence a refusal is making, without the trace around it.

    A few window errors, including zero-width and inverted windows, are raised
    by
    the grammar's own models rather than by its parser, so they arrive as a
    pydantic trace: an error count, the internal type that raised, the repr of
    the arguments it was given, and a link to pydantic's documentation. The
    English inside is as actionable as the parser's own row-and-column
    messages; nothing around it is, and none of it is this package's to show.

    A message written any other way is left alone, so a validator that stops
    wrapping its errors this way loses the scaffolding rather than the text.
    """
    said = _VALIDATOR_SENTENCE.findall(message)
    return '; '.join(part.strip() for part in said) if said else message


def _is_hashable(value: Any) -> bool:
    r"""Whether this value can be a dict key, asked by trying.

    `isinstance(value, Hashable)` is structural: a class that defines
    `__hash__` and raises from it passes, and the `TypeError` surfaces later
    from inside pandas, which is the shape of failure this check exists to
    prevent.
    """
    try:
        hash(value)
    except TypeError:
        return False
    return True
