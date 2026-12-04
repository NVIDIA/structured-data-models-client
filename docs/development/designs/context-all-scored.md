# A context with nothing left to learn from

## Problem

For a column target (`PREDICT parents.pv FOR EACH parents.a`), the rows being scored are taken out of the context, because they carry the answer.
When every entity with a value is being scored, nothing is left.
Today the request is sent anyway, with an empty context, and no error.
The request also says how many context examples it has using the count from before the scored rows were taken out.

## Rule

The context is the examples left after the scored rows are taken out.
If none are left, the query is refused with the message a prediction already uses: "no context rows are left ... Score fewer rows".
The request's count of context examples is the number of rows it sends.

## Where the fix lives

The request builder (`sdm-request` `payload.rs`).
It is the one place that takes the scored rows out, so it is the one place that knows how many are left.
It refuses there, before any bytes are built, so the refusal comes at `materialize`, not only at predict.
It reuses the code and words predict already has (`no_context_rows`); it is not the windowed "Failed to collect any context examples", which has another cause and other advice.
Java gets the same refusal through the core, with no Java code.
The count it writes is the same number.
The core still says, as a warning, how many were taken out; it makes no second check.

## Tests

`test_context_all_scored.py`, on frames, DuckDB, Postgres, SQLite and the custom Sources.
Every entity scored: refused, code `no_context_rows`.
Some scored: the count equals the rows sent.
Scored entities with no value: nothing is taken out, and the count is unchanged.
