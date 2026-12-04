# Entity filter mixing a column condition and an aggregate

Status: implemented; no code of its own, closed by the unbounded window filter fix (fix E).

## Problem

`FOR EACH customers.cid WHERE customers.segment = 'retail' OR COUNT(transactions.*, -INF, 0, days) > 0` fails with `INTERNAL_ERROR`, in memory and over DuckDB, in Python and Java.
The mix is not the cause: with a finite window (`-30, 0`) every combination of `AND`, `OR`, `NOT` and nesting keeps exactly the customers a direct computation keeps, on both paths.
With an open start (`-INF`) every combination fails, the aggregate alone included.
The fix B tests met it through `AT_LEAST_ONE`, which uses `-INF`.

## Root cause

The one described in `unbounded-window-filter.md`.
`shape` in `rust/crates/sdm-core/src/materialize.rs` (line 670) refuses a window with no start as `unvalidated("a window with no start")`, since `Windowed.start` (line 396) is a plain `Offset`.
Validation refuses an open start only in the target, so an entity filter reaches that refusal, which surfaces as `INTERNAL_ERROR`.

## Fix

The core only, as fix E designs it: `Windowed.start`, `Fetch.start` and `WindowCheck.start` (`materialize/pushdown.rs`, line 108) become `Option<Offset>`.
The mixed shapes add one requirement to fix E: `choosing_checks` and `written` in `pushdown.rs` must pass an open start through every branch of `AND`, `OR` and `NOT`, never drop the check under `AND` nor write a lower bound.
No grammar, wire or public API change.

## Tests

Eleven filters (the aggregate alone, under `NOT`, and mixed with a column under `AND`, `OR`, `NOT` and nesting), each in memory and over DuckDB, against a direct computation at every context anchor.
- Python: `packages/structured-data-models-client/tests/test_mixed_entity_filter.py`.
- Java: `java/src/test/java/com/nvidia/sdm/MixedEntityFilterTest.java`.
- `a_finite_window_keeps_the_customers_the_filter_keeps` passes today, as a guard (22 cases per language).
- `an_open_start_keeps_the_customers_the_filter_keeps` fails today with `INTERNAL_ERROR` (22 cases per language) and passes once fix E lands.
