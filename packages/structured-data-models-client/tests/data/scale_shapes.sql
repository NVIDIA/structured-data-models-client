-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
-- All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
--
-- The tables of the cost-at-scale shapes, in DuckDB: a fact table of
-- {rows} rows and the tables it links to. Every column is integer
-- arithmetic on the row number, so the data is the same on every DuckDB
-- version and in every host that runs this file
-- (test_cost_at_scale.py, CostAtScaleTest.java and
-- scripts/benchmarks/client_cost.py). The fact times spread over three
-- years, not in time order on disk; a tenth of the facts name country 0,
-- the hub.
--
-- Placeholders: {rows}, {customers}, {accounts}, {branches}, {cards}.
-- Statements end with a semicolon on its own line's end.

CREATE TABLE countries AS
SELECT CAST(i AS INTEGER) AS country_id
FROM range(200) t(i);

CREATE TABLE customers AS
SELECT
    CAST(i AS INTEGER) AS customer_id,
    'country_' || lpad(CAST((i * 7) % 200 AS VARCHAR), 3, '0') AS country
FROM range({customers}) t(i);

CREATE TABLE branches AS
SELECT CAST(i AS INTEGER) AS branch_id
FROM range({branches}) t(i);

CREATE TABLE accounts AS
SELECT
    CAST(i AS INTEGER) AS account_id,
    CAST((i * 40503) % {branches} AS INTEGER) AS branch_id
FROM range({accounts}) t(i);

CREATE TABLE cards AS
SELECT
    CAST(i AS INTEGER) AS card_id,
    CAST((i * 69069 + 1) % {branches} AS INTEGER) AS branch_id
FROM range({cards}) t(i);

CREATE TABLE facts AS
SELECT
    i AS fact_id,
    CAST((i * 2246822519) % {customers} AS INTEGER) AS customer_id,
    CAST((i * 3266489917) % {accounts} AS INTEGER) AS account_id,
    CAST(
        CASE WHEN h % 10 = 0 THEN 0 ELSE (h // 10) % 200 END AS INTEGER
    ) AS country_id,
    TIMESTAMP '2021-01-01' + to_seconds((i * 7919) % 94608000) AS ts,
    CAST(h % 50 AS BIGINT) AS qty,
    CAST(h % 100000 AS DOUBLE) / 100 - 100 AS amount
FROM (
    SELECT i, (i * 2654435761) % 4294967296 AS h FROM range({rows}) t(i)
);
