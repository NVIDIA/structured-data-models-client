// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Approved UTC windows on zoned warehouse timestamps, with wall clocks
//! preserved for NTZ and DATE. No session state changes are permitted.
use sdm_contract::data::DataRequest;
use sdm_sql::Sql;
use sdm_sql::plan::{SqlChoice, SqlPlan};
use serde_json::json;

fn sql(dialect: &str, source_type: &str) -> String {
    let parts = if dialect == "postgres" {
        vec!["S", "orders"]
    } else {
        vec!["D", "S", "orders"]
    };
    let request: DataRequest = serde_json::from_value(json!({
        "request": "neighbors", "table": {"source": parts},
        "key": ["user_id"], "columns": ["ts"],
        "seeds": {"attachment": 1, "columns": [
            {"name": "key", "type": {"type": "int64"}, "nullable": false},
            {"name": "batch", "type": {"type": "int64"}, "nullable": false},
            {"name": "end", "type": {"type": "timestamp", "unit": "ns", "zone": null}, "nullable": true}
        ]},
        "window": {"column": "ts", "source_type": source_type, "lower": null,
                   "upper": {"seed_column": "end", "inclusive": true}},
        "per_seed": null, "order": null
    })).unwrap();
    let SqlPlan { statements, .. } = Sql::new().plan(&request, &SqlChoice::new(dialect)).unwrap();
    statements
        .into_iter()
        .map(|s| s.text)
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn postgres_zoned_bounds_use_utc_with_declared_fractional_precision() {
    for kind in [
        "timestamptz",
        "timestamptz(3)",
        "timestamp with time zone",
        "timestamp(0) with time zone",
        "timestamp(3) with time zone",
    ] {
        let text = sql("postgres", kind);
        assert!(text.contains("|| '+00:00'"), "{kind}: {text}");
    }
    for kind in [
        "timestamp without time zone",
        "timestamp(3) without time zone",
        "date",
        "text",
    ] {
        let text = sql("postgres", kind);
        assert!(!text.contains("|| '+00:00'"), "{kind}: {text}");
    }
}

#[test]
fn snowflake_zoned_windows_compare_utc_and_wall_clocks_stay_unchanged() {
    for kind in ["TIMESTAMP_LTZ(6)", "TIMESTAMP_TZ(9)"] {
        let text = sql("snowflake", kind);
        assert!(
            text.contains("CONVERT_TIMEZONE('UTC', \"ts\")::TIMESTAMP_NTZ"),
            "{text}"
        );
        assert!(!text.contains("ALTER SESSION"));
    }
    for kind in ["TIMESTAMP_NTZ(9)", "DATE"] {
        let text = sql("snowflake", kind);
        assert!(!text.contains("CONVERT_TIMEZONE"), "{text}");
    }
}

#[test]
fn databricks_zoned_bounds_name_utc_and_ntz_bounds_name_wall_time() {
    for kind in ["TIMESTAMP", "TIMESTAMP_LTZ"] {
        let text = sql("databricks", kind);
        assert!(
            text.contains("CAST(CONCAT(col.e, 'Z') AS TIMESTAMP)"),
            "{text}"
        );
        assert!(!text.contains("SET TIME ZONE"));
    }
    for kind in ["TIMESTAMP_NTZ", "DATE"] {
        let text = sql("databricks", kind);
        assert!(text.contains("CAST(col.e AS TIMESTAMP_NTZ)"), "{text}");
        assert!(!text.contains("CONCAT(col.e, 'Z')"));
    }
}
