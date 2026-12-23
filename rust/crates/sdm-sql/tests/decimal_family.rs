// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Focused SQL rendering expectations for this data-type family.
//! Companion sdm-testkit tests execute the family cases through DuckDB
//! and check outcomes, result encoding and query-log consistency.

use sdm_contract::data::DataRequest;

use sdm_sql::Sql;
use sdm_sql::plan::{Dialect, SqlChoice, SqlPlan};

/// Each request, as the contract writes it, and its statement.
const PINS: &[(&str, &str)] = &[
    (
        r#"{"columns": ["user_id", "age", "country", "tier"], "limit": 1000, "request": "preview", "table": {"source": ["users"]}}"#,
        r#"SELECT "user_id", "age", "country", "tier" FROM "users" LIMIT 1000"#,
    ),
    (
        r#"{"columns": ["user_id", "tier"], "filters": [{"column": "user_id", "filter": "not_null"}], "key": ["user_id"], "n": 10000, "request": "sample_entities", "seed": {"t": "u64", "v": "42"}, "table": {"source": ["users"]}}"#,
        r#"SELECT "user_id", "tier"
FROM (SELECT * FROM "users"
WHERE "user_id" IS NOT NULL)
USING SAMPLE reservoir(10000 ROWS) REPEATABLE (42)"#,
    ),
    // decimal.sum-10-2
    (
        r#"{"columns": ["order_id", "user_id", "price", "ts", "amount"], "limit": 1000, "request": "preview", "table": {"source": ["orders"]}}"#,
        r#"SELECT "order_id", "user_id", "price", "ts", "amount" FROM "orders" LIMIT 1000"#,
    ),
    // decimal.compare-finer-gt
    (
        r#"{"columns": ["user_id", "age", "country", "d"], "limit": 1000, "request": "preview", "table": {"source": ["users"]}}"#,
        r#"SELECT "user_id", "age", "country", "d" FROM "users" LIMIT 1000"#,
    ),
    // decimal.feature-inexact-38-18
    (
        r#"{"columns": ["user_id", "age", "country", "f", "g"], "limit": 1000, "request": "preview", "table": {"source": ["users"]}}"#,
        r#"SELECT "user_id", "age", "country", "f", "g" FROM "users" LIMIT 1000"#,
    ),
    // decimal.compare-finer-gt
    (
        r#"{"columns": ["user_id", "d"], "filters": [{"column": "user_id", "filter": "not_null"}], "key": ["user_id"], "n": 10000, "request": "sample_entities", "seed": {"t": "u64", "v": "42"}, "table": {"source": ["users"]}}"#,
        r#"SELECT "user_id", "d"
FROM (SELECT * FROM "users"
WHERE "user_id" IS NOT NULL)
USING SAMPLE reservoir(10000 ROWS) REPEATABLE (42)"#,
    ),
    // decimal.feature-inexact-38-18
    (
        r#"{"columns": ["user_id", "age", "country", "f", "g"], "key": ["user_id"], "request": "lookup", "seeds": {"attachment": 2, "columns": [{"name": "key", "nullable": true, "type": {"type": "int64"}}, {"name": "batch", "nullable": false, "type": {"type": "int64"}}]}, "table": {"source": ["users"]}}"#,
        r#"SELECT s."batch" AS "__kumo_batch__", COUNT(*) OVER (PARTITION BY s."batch") AS "__kumo_matches__", t."user_id", t."age", t."country", t."f", t."g"
FROM "__sdm_seeds__" s
JOIN "users" t
  ON t."user_id" = s."key"
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY s."batch"
) = 1"#,
    ),
    // decimal.sum-10-2
    (
        r#"{"columns": ["order_id", "user_id", "price", "ts", "amount"], "key": ["user_id"], "order": [{"as_timestamp": true, "column": "ts", "descending": true, "nulls_last": true}, {"as_timestamp": false, "column": "order_id", "descending": false, "nulls_last": true}], "per_seed": 32, "request": "neighbors", "seeds": {"attachment": 3, "columns": [{"name": "key", "nullable": true, "type": {"type": "int64"}}, {"name": "batch", "nullable": false, "type": {"type": "int64"}}, {"name": "time", "nullable": false, "type": {"type": "timestamp", "unit": "ns", "zone": null}}]}, "table": {"source": ["orders"]}, "window": {"column": "ts", "lower": null, "upper": {"inclusive": true, "seed_column": "time"}}}"#,
        r#"SELECT s."batch" AS "__kumo_batch__", t."order_id", t."user_id", t."price", t."ts", t."amount"
FROM "__sdm_seeds__" s
JOIN "orders" t
  ON t."user_id" = s."key"
 AND CASE WHEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' ELSE CAST(t."ts" AS TIMESTAMP) END BETWEEN TIMESTAMP '1677-09-21 00:12:43.145225' AND TIMESTAMP '2262-04-11 23:47:16.854775' THEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS) ELSE CAST(t."ts" AS TIMESTAMP_NS) END END <= s."time"
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY s."batch"
  ORDER BY CASE WHEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' ELSE CAST(t."ts" AS TIMESTAMP) END BETWEEN TIMESTAMP '1677-09-21 00:12:43.145225' AND TIMESTAMP '2262-04-11 23:47:16.854775' THEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS) ELSE CAST(t."ts" AS TIMESTAMP_NS) END END DESC NULLS LAST, t."order_id" ASC NULLS LAST
) <= 32
ORDER BY s."batch", CASE WHEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' ELSE CAST(t."ts" AS TIMESTAMP) END BETWEEN TIMESTAMP '1677-09-21 00:12:43.145225' AND TIMESTAMP '2262-04-11 23:47:16.854775' THEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS) ELSE CAST(t."ts" AS TIMESTAMP_NS) END END DESC NULLS LAST, t."order_id" ASC NULLS LAST"#,
    ),
    // decimal.sum-10-2
    (
        r#"{"columns": ["ts", "amount"], "key": ["user_id"], "order": null, "per_seed": null, "request": "neighbors", "seeds": {"attachment": 1, "columns": [{"name": "key", "nullable": true, "type": {"type": "int64"}}, {"name": "batch", "nullable": false, "type": {"type": "int64"}}, {"name": "end", "nullable": false, "type": {"type": "timestamp", "unit": "ns", "zone": null}}, {"name": "start", "nullable": false, "type": {"type": "timestamp", "unit": "ns", "zone": null}}]}, "table": {"source": ["orders"]}, "window": {"column": "ts", "lower": {"inclusive": false, "seed_column": "start"}, "upper": {"inclusive": true, "seed_column": "end"}}}"#,
        r#"SELECT s."batch" AS "__kumo_batch__", t."ts", t."amount"
FROM "__sdm_seeds__" s
JOIN "orders" t
  ON t."user_id" = s."key"
 AND CASE WHEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' ELSE CAST(t."ts" AS TIMESTAMP) END BETWEEN TIMESTAMP '1677-09-21 00:12:43.145225' AND TIMESTAMP '2262-04-11 23:47:16.854775' THEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS) ELSE CAST(t."ts" AS TIMESTAMP_NS) END END <= s."end"
 AND CASE WHEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' ELSE CAST(t."ts" AS TIMESTAMP) END BETWEEN TIMESTAMP '1677-09-21 00:12:43.145225' AND TIMESTAMP '2262-04-11 23:47:16.854775' THEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS) ELSE CAST(t."ts" AS TIMESTAMP_NS) END END > s."start""#,
    ),
    // decimal.target-regression-collide
    (
        r#"{"columns": ["user_id", "age", "country", "t"], "limit": 1000, "request": "preview", "table": {"source": ["users"]}}"#,
        r#"SELECT "user_id", "age", "country", "t" FROM "users" LIMIT 1000"#,
    ),
    // decimal.target-regression-collide
    (
        r#"{"columns": ["user_id", "t"], "filters": [{"column": "user_id", "filter": "not_null"}], "key": ["user_id"], "n": 10000, "request": "sample_entities", "seed": {"t": "u64", "v": "42"}, "table": {"source": ["users"]}}"#,
        r#"SELECT "user_id", "t"
FROM (SELECT * FROM "users"
WHERE "user_id" IS NOT NULL)
USING SAMPLE reservoir(10000 ROWS) REPEATABLE (42)"#,
    ),
];

#[test]
fn each_request_of_the_decimal_family_renders_its_pinned_statement() {
    let duckdb = SqlChoice {
        timestamp_encoding: None,
        dialect: Dialect::new("duckdb"),
        namespace: Vec::new(),
        view: None,
    };
    assert!(!PINS.is_empty());
    for (written, pinned) in PINS {
        let request: DataRequest = serde_json::from_str(written).expect("a data request");
        let SqlPlan { statements, .. } = Sql::new().plan(&request, &duckdb).unwrap();
        assert_eq!(statements.len(), 1, "{written}");
        assert_eq!(statements[0].text, *pinned, "{written}");
    }
}
