# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate predictive queries through the shared Rust implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sdm_client._rust import errors, results
from sdm_client._rust.run import run
from sdm_client.errors import StructuredDataError

# Emit literal warnings once, after validation or before propagating a refusal.
DEFERRED_WARNINGS = frozenset(
    {'DATE_LITERAL_DAY_FIRST', 'INVALID_STRING_ESCAPE'}
)

if TYPE_CHECKING:
    from sdm_client._rust.results import QueryFacts


#: The language's named profiles, which the core validates a query for.
PROFILES = ('FINE_TUNING', 'RELATIONAL', 'TABULAR', 'TIMESERIES', 'ANOMALY')


def _profile(profile: str) -> dict[str, Any]:
    r"""A profile, named, as the contract's ``ProfileSpec``: one of the
    named five, with no object of the old PQL package (rule 11)."""
    if profile in PROFILES:
        return {'name': profile, 'model': None}
    raise StructuredDataError(
        'the core validates a query for one of the named profiles only',
        code='INTERNAL_ERROR',
    )


def validate(
    text: str,
    schema: dict[str, Any],
    profile: str,
    *,
    defer_refusal_warnings: bool = False,
    preview: bool = False,
) -> tuple[
    bool, list[str], list[dict[str, Any]], QueryFacts | None, str, str | None
]:
    """Return validity, diagnostics, deferred warnings, resolved query facts,
    the core's remedy of a refusal in this client's words (`` <words>``,
    or empty where it gives none), and the refusal's reason (``None``
    where none fits).

    Query text and schema travel as attachments rather than control messages.
    Internal profile selection can defer refusal warnings until it settles
    which validation supplies the final result.
    """
    from sdm_client._rust import codec

    operation = {
        'op': 'validate_query',
        'query': 1,
        'schema': 2,
        'profile': _profile(profile),
    }
    if preview:
        operation['preview'] = True
    attachments = {
        1: codec.attachment(codec.question(text)),
        2: codec.attachment(schema),
    }
    kept: list[dict[str, Any]] = []
    try:
        result = results.expect(
            run(
                operation, attachments, quiet=DEFERRED_WARNINGS, kept=kept
            ).result,
            results.Validated,
        )
    except StructuredDataError:
        # Preserve warnings emitted before a later validation error.
        errors.warn_held(kept)
        raise
    if not result.accepted and not defer_refusal_warnings:
        # A refused query has no later result on which to emit warnings.
        errors.warn_held(kept)
        kept = []
    refusals = [
        diagnostic
        for diagnostic in result.diagnostics
        if diagnostic.severity == 'error'
    ]
    remedy = next(
        (
            f' {errors.said(diagnostic.remedy)}'
            for diagnostic in refusals
            if diagnostic.remedy is not None
        ),
        '',
    )
    reason = next(
        (
            diagnostic.refusal_reason
            for diagnostic in refusals
            if diagnostic.refusal_reason is not None
        ),
        None,
    )
    return (
        result.accepted,
        [diagnostic.message for diagnostic in refusals],
        kept,
        result.query,
        remedy,
        reason,
    )
