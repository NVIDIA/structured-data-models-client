# A date or timestamp key (B24)

## Problem

A table keyed by a date or a timestamp was refused: "cannot identify a row".
This is the snapshot table: one row per day, keyed by its date, which is also its time.
A date identifies a row as well as a number does.

## Why it needs more than allowing the type

The model cannot use one column as both a row's key and its time.
So the key needs its own column, and the real column stays the time.

## Rule

- A key of one date or timestamp column is allowed.
- The key goes to the model as a hidden text column built by the shared codec, as a key of several columns does. The real column stays the time column.
- A link to it is built the same way at both ends, so it matches by the exact value; a date and a midnight timestamp match.
- When the client asks a source for rows by key, it turns the hidden values back into the real column's type, zone and unit.
- A link from a column of another kind (text, a number) to a date key is refused by name.
- Rows after the anchor are hidden as for any time column.
- Predicting for each row of a date-keyed table (`FOR EACH balances.snapshot`) is not built yet: it is refused by name (rule `date_key_entity`, B44). This is a known gap, not a final rule: the query has an answer, and SQLite, which holds a date as text, already answers it. B44 maps the entity column to the folded key and turns folded values back into the column's type in the results.
- No API change.

## Tests

Labels checked against pandas on frames, DuckDB, Postgres, SQLite and two custom Sources, for a date, a whole-second timestamp, a timestamp with microseconds and a timestamp held in a zone with a daylight-saving change:

- the key is also the time column: `SUM(balances.balance, 0, 30, days) FOR EACH accounts`;
- a table linking to the key joins by the exact value: `COUNT(events.*, 0, 30, days) FOR EACH accounts`;
- a text column linking to a date key is refused;
- `FOR EACH balances.snapshot` is refused by name.

Known, tracked apart: SQLite windows a time held as text as if its fraction of a second or its zone offset were not there (B43, any time column); a custom Source reads no zoned time (B34).
