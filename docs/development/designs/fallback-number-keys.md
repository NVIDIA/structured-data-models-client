# A float key meets an integer key on every source

## Problem

A float foreign key that points at an integer key works on frames and DuckDB.
On a custom Source that only answers `describe` and `scan`, the query is refused.
The client's own join (the in-memory fallback) only paired keys of one type, or integers of two widths.

## Rule

Two numbers are the same key when the one key codec writes them the same.
`3.0` and `3` are the same key.
A float with a fraction never equals an integer.
A NaN is a missing key and meets nothing; so is a null.
A decimal is written without trailing zeros, so `2.00` is the key `2`.
The codec already writes a whole float as its integer (`Key::float`), so `3.0` and `3` are both `i3`.
Integers past 2^53 against floats: the float's exact value is compared, which can differ from a warehouse that casts both to a double; out of scope here.

## Where the fix lives

The fallback join in `sdm-core` (`fallback.rs`, `joined`).
When the two sides hold numbers of different kinds, each side goes through one shared function next to the key codec, `sdm_engine::fold::key_values`, and the results are compared.
Frames or any other join the client does can use the same function.
This is the same codec that folds keys of several columns, so every source pairs numbers the same way.
Readers and hosts do not change.

## Tests

A custom Source with a float `customer_id` on orders and an integer key on customers.
Labels match a plain SQL join on frames, DuckDB, Postgres, SQLite and both custom Sources.
A float with a fraction (`3.5`) links to nothing; a NaN and a null link to nothing; a decimal key `2.00` meets `2`.
