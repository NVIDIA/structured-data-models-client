# Times held in a zone (B34)

## Problem

A caller's own Source that returns a time column with a zone (`timestamp[us, America/New_York]`) could not run any windowed query.
The client's in-memory reading of such a Source took only times with no zone.
Frames and the built-in sources already answered.

## Rule

- A time held in a zone is read as its UTC instant, as frames and the built-in sources read it.
- A window then counts the same rows on every source, across a daylight-saving change.
- Whatever zone a database session is set to (B45): on Postgres, a seed time sent to a `timestamptz` column carries `+00:00`, so the session's zone never shifts it; a column of no zone or a date ignores the offset.
- DuckDB normalizes zoned values to UTC before comparing them; the session zone never changes an instant.
- SQLite normalizes ISO text offsets for comparisons without rounding fractional seconds. Different explicit offsets, including those across daylight saving changes, are allowed. Mixing text values with and without offsets remains refused.
- No API change.

## Where it lives

The one function that reads a Source's time values in memory (`sdm-core`, the fallback).
Arrow already holds a zoned time as its UTC instant; the zone only says how to show it, so only the type check widens.

## Tests

`test_zoned_times.py`: `COUNT(orders.*, 0, 30, days) FOR EACH customers` with order times in UTC and in a zone with a daylight-saving change, labels checked against pandas on frames, DuckDB, Postgres, SQLite and two custom Sources.
