# Unbounded window in an entity filter

Status: proposed, not implemented.

## Problem

`PREDICT SUM(C.c_amt, 0, 30, days) FOR EACH B.b_id WHERE COUNT(C.*, -INF, 0, days) > 0` fails with `INTERNAL_ERROR`, while the same filter over `-30, 0` works.
It fails for every aggregation in the filter (`COUNT`, `SUM`, ...), along a chain of links, and on both the in-memory and the source (DuckDB) path, in Python and Java.
The target is not affected: validation refuses a past window there with a named `INVALID_REQUEST`.

## Root cause

`shape` in `rust/crates/sdm-core/src/materialize.rs` (line 670) turns every windowed aggregation, the entity filter's included, into a `Windowed` whose `start` is a plain `Offset` (line 396).
A window with no start is refused there as `unvalidated("a window with no start")`, on the belief that validation refuses it first; it does so only for the target.
The parser, the PQL tree and the label engine already carry an open start (`Window.start: Option<i32>`, `labels::Bounds.starts: Option<&[i64]>`), and the provider contract already takes a window with no lower bound (`sdm-contract` `data.rs`, `window.lower`).

## Fix

The core only; no grammar, wire or public API change in Python or Java.
- `materialize.rs`: `Windowed.start` and `Fetch.start` become `Option<Offset>`; `shape` and `target_shape` pass the start through; `pooled` treats `None` as the earliest start; the label step passes `starts: None` to `labels::aggregate`; the fetch asks for rows with no lower time bound.
- `materialize/pushdown.rs`: `WindowCheck.start` becomes `Option<Offset>`, and the check it sends a source has no lower bound when the window has none.
- Remove "a window with no start" from the list of what validation refuses in the `unvalidated` comment.

## Tests

Each checks that every example the `-INF` filter keeps has an event at or before its anchor, computed directly, that the filter leaves some out, and that it keeps the same examples as a finite window longer than all of the data, for `COUNT` and `SUM`, in memory and over DuckDB.
- Python: `packages/structured-data-models-client/tests/test_an_unbounded_past_window_filters_the_entities.py`.
- Java: `java/src/test/java/com/nvidia/sdm/UnboundedPastWindowFilterTest.java`.
- Rust unit tests in `sdm-core` for `shape` with an open start and for `pooled` with `None`, added with the fix.

## Review (approved, folded in)

The in-memory read in `materialize/frames.rs` also takes an optional start and sets no lower bound.
On the source path, the start seed is left out and `by_time` is asked for an upper bound only; providers need no change.
`lag.rs` keeps a plain start, unwrapped with a named internal error, since only targets reach it.
The chain branch from the chain-of-links fix re-maps an optional start the same way as a present one; add a chain case to the tests.
The target's own `-INF` refusal stays.

`choosing_checks` and `written` in `pushdown.rs` pass the open start through every `AND`, `OR` and `NOT` branch (from `mixed-entity-filter.md`; its tests are part of this fix).
