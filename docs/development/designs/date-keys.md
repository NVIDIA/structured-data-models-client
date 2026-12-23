# A date or timestamp key (B24)

## Problem

A table keyed by a date or a timestamp was refused: "cannot identify a row".
This is the snapshot table: one row per day, keyed by its date, which is also its time.
A date identifies a row as well as a number does.

## Why it needs more than allowing the type

The model cannot use one column as both a row's key and its time.
So the key needs its own column, and the real column stays the time.

## Rule

- A key of one date or timestamp column is allowed when every value is present and unique.
- A key of one time-of-day column is refused: the same time repeats every day. It can still be one part of a key of several.
- The key goes to the model as a hidden text column built by the shared codec, as a key of several columns does. The real column stays the time column.
- A link to it is built the same way at both ends, so it matches by the exact value; a date and a midnight timestamp match.
- When the client asks a source for rows by key, it turns the hidden values back into the real column's type, zone and unit.
- For a timestamp key with a named time zone, include a UTC offset or Z in text IDs. The two occurrences of 1 AM when clocks go back have different offsets.
- A link from a column of another kind (text, a number) to a date key is refused by name.
- Rows after the anchor are hidden as for any time column.
- Predicting for each row of a date-keyed table (`FOR EACH balances.snapshot`) is answered (B44).
  The query check reads the entity as the folded key, so it is an ordinary key everywhere after.
  Indices are given as the dates the column holds and folded like its rows; labels give the entity back as the column's own values.
  Prediction results also return dates in their original type, zone and precision. Saved requests retain this information as client-only metadata, which is removed before sending to the model.
- No API change.

## Tests

Labels checked against pandas on frames, DuckDB, Postgres, SQLite and two custom Sources, for a date, a whole-second timestamp, a timestamp with microseconds and a timestamp held in a zone with a daylight-saving change:

- the key is also the time column: `SUM(balances.balance, 0, 30, days) FOR EACH accounts`;
- a table linking to the key joins by the exact value: `COUNT(events.*, 0, 30, days) FOR EACH accounts`;
- a text column linking to a date key is refused;
- `FOR EACH balances.snapshot` is answered, and scoring takes the dates as indices.

SQLite retains ISO text keys and compares their times at UTC with fractional seconds preserved. Frame sampling applies the exact timestamp cutoff, including fractions of a second.
