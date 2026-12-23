// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Key sets bound by each dialect (design S4): `Sql::bind`
//! writes a Databricks or Postgres key set as the JSON text its statement
//! reads, one text cell per fetch, split past the dialect's budget of
//! 900,000 bytes as the old client splits it (`_chunk_rows`, at
//! `DB/sampler.py:32-44` and `PG/sampler.py:125-182`), each chunk's batch
//! offset in its SQL where the text does not carry it; DuckDB and SQLite
//! keep binding the core's Arrow key set as a relation.
//!
//! The JSON is the old client's spelling per dialect: Databricks's a JSON
//! array of each key (one column) or of an object per seed keyed by column
//! name (several), the batch left out, ASCII only (`json.dumps`' default);
//! Postgres's an array of rows, each an array of its cells' texts, the
//! batch included, as the core route has bound it (its
//! characters as they are).

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, BinaryArray, Decimal128Array, Float64Array, Int64Array, RecordBatch,
    StringArray, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::data::{AttachmentId, BoundFetch, BoundRequest, DataRequest, KeyData};
use sdm_sql::Sql;
use sdm_sql::plan::{SqlChoice, SqlParam, SqlPlan, SqlStatement};

/// The budget of one key set's text, in bytes, on Databricks and Postgres.
const BUDGET: usize = 900_000;

/// The choice of `dialect`; Postgres's naming its schema, which a source
/// must name or read from its session.
fn choice(dialect: &str) -> SqlChoice {
    let namespace = if dialect == "postgres" {
        r#","namespace":["public"]"#
    } else {
        ""
    };
    serde_json::from_str(&format!(
        r#"{{"provider":"sql","dialect":"{dialect}"{namespace}}}"#
    ))
    .unwrap()
}

/// A lookup of `users` against seeds of a key of `key_type` (as the
/// contract writes a type) and the batch, on a relation of `parts`.
fn lookup(key_type: &str, parts: &str) -> DataRequest {
    serde_json::from_str(&format!(
        r#"{{"columns":["user_id","age"],"key":["user_id"],"request":"lookup","seeds":{{"attachment":2,"columns":[{{"name":"key","nullable":true,"type":{key_type}}},{{"name":"batch","nullable":false,"type":{{"type":"int64"}}}}]}},"table":{{"source":[{parts}]}}}}"#
    ))
    .unwrap()
}

/// A neighbor read of `orders` against seeds of an `int64` key, the batch,
/// and the window's two bounds, zone-less nanosecond times.
fn neighbors(parts: &str) -> DataRequest {
    serde_json::from_str(&format!(
        r#"{{"columns":["ts"],"key":["user_id"],"order":null,"per_seed":null,"request":"neighbors","seeds":{{"attachment":2,"columns":[{{"name":"key","nullable":true,"type":{{"type":"int64"}}}},{{"name":"batch","nullable":false,"type":{{"type":"int64"}}}},{{"name":"end","nullable":false,"type":{{"type":"timestamp","unit":"ns","zone":null}}}},{{"name":"start","nullable":false,"type":{{"type":"timestamp","unit":"ns","zone":null}}}}]}},"table":{{"source":[{parts}]}},"window":{{"column":"ts","lower":{{"inclusive":false,"seed_column":"start"}},"upper":{{"inclusive":true,"seed_column":"end"}}}}}}"#
    ))
    .unwrap()
}

const DATABRICKS_USERS: &str = r#""main","shop","users""#;
const DATABRICKS_ORDERS: &str = r#""main","shop","orders""#;

/// Seeds of `keys` and their batch positions, from 0.
fn seeds(keys: ArrayRef) -> KeyData {
    let rows = keys.len();
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", keys.data_type().clone(), true),
        Field::new("batch", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![keys, Arc::new(Int64Array::from_iter_values(0..rows as i64))],
    )
    .unwrap();
    KeyData {
        schema,
        batches: vec![batch],
    }
}

/// `request` planned and bound on `dialect` with `keys` as its seeds.
fn bind_on(
    dialect: &str,
    request: &DataRequest,
    keys: KeyData,
) -> (SqlPlan, BoundRequest<SqlPlan>) {
    let data = Sql::new();
    let provider = choice(dialect);
    let plan = data.plan(request, &provider).unwrap();
    let mut handed = BTreeMap::new();
    handed.insert(AttachmentId(2), keys);
    let bound = data
        .bind(&provider, request, plan.clone(), &handed, reference_float)
        .unwrap();
    (plan, bound)
}

/// The text the old client's language gives each double these tests bind
/// (its `repr`), the oracle, a table of the values used; the core passes in
/// the parser crate's own (`sdm_pql::float_repr`).
fn reference_float(x: f64) -> String {
    const WRITTEN: &[(f64, &str)] = &[
        (1.5, "1.5"),
        (0.1, "0.1"),
        (-2.0, "-2.0"),
        (2.5, "2.5"),
        (-0.05, "-0.05"),
        (1e16, "1e+16"),
        (1e-5, "1e-05"),
        (123456789.0, "123456789.0"),
        (12345678901234568.0, "1.2345678901234568e+16"),
        (0.15, "0.15"),
    ];
    WRITTEN
        .iter()
        .find(|(value, _)| value.to_bits() == x.to_bits())
        .map_or_else(
            || panic!("no reference text for {x:?}"),
            |(_, text)| (*text).to_owned(),
        )
}

/// The statements of a SQL plan.
fn statements(plan: &SqlPlan) -> &[SqlStatement] {
    &plan.statements
}

/// The one text a fetch binds: its last statement's one parameter, a
/// text parameter, and the one cell of the batch its local reference
/// names, a one-row, one-column text batch.
fn text(fetch: &BoundFetch<SqlPlan>) -> String {
    let last = statements(&fetch.plan).last().unwrap();
    let [SqlParam::Text { attachment }] = &last.params[..] else {
        panic!("not one text parameter: {:?}", last.params);
    };
    let data = &fetch.batches[attachment];
    assert_eq!(data.schema.fields().len(), 1);
    assert_eq!(data.schema.field(0).data_type(), &DataType::Utf8);
    let cells: Vec<String> = data
        .batches
        .iter()
        .flat_map(|b| {
            let column = b.column(0).as_string::<i32>();
            (0..column.len())
                .map(|row| column.value(row).to_owned())
                .collect::<Vec<_>>()
        })
        .collect();
    let [cell] = &cells[..] else {
        panic!("not one cell: {} cells", cells.len());
    };
    assert_eq!(fetch.batches.len(), 1, "a fetch binds one text");
    cell.clone()
}

/// The texts of every fetch, in order.
fn texts(bound: &BoundRequest<SqlPlan>) -> Vec<String> {
    bound.fetches.iter().map(text).collect()
}

/// The old client's chunking (`_chunk_rows`), transcribed as the oracle
/// over each row's JSON text: each row its text and one separator, the
/// brackets two, never an empty chunk unless there is no row.
fn reference_chunks(rows: &[String], budget: usize) -> Vec<Vec<String>> {
    let mut chunks = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut size = 2;
    for row in rows {
        let more = row.len() + 1;
        if !current.is_empty() && size + more > budget {
            chunks.push(std::mem::take(&mut current));
            size = 2;
        }
        current.push(row.clone());
        size += more;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    if chunks.is_empty() {
        chunks.push(Vec::new());
    }
    chunks
}

fn joined(rows: &[String]) -> String {
    format!("[{}]", rows.join(","))
}

// --- Databricks ------------------------------------------------------------------

#[test]
fn a_databricks_key_set_is_one_text_of_the_old_client_s_json() {
    let request = lookup(r#"{"type":"int64"}"#, DATABRICKS_USERS);
    let keys = seeds(Arc::new(Int64Array::from(vec![Some(3), None, Some(-5)])));
    let (plan, bound) = bind_on("databricks", &request, keys);
    let [fetch] = &bound.fetches[..] else {
        panic!("one fetch: {}", bound.fetches.len());
    };
    // The batch left out: its position in the array is the seed's batch.
    assert_eq!(text(fetch), "[3,null,-5]");
    // The statements are the plan's, the key set's parameter now the text.
    let before: Vec<&str> = statements(&plan).iter().map(|s| s.text.as_str()).collect();
    let after: Vec<&str> = statements(&fetch.plan)
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert_eq!(before, after);
    assert!(
        statements(&fetch.plan)
            .iter()
            .flat_map(|s| &s.params)
            .all(|p| !matches!(p, SqlParam::KeySet { .. })),
        "no key set travels as Arrow on Databricks"
    );
}

#[test]
fn a_databricks_text_key_is_written_ascii_only() {
    let request = lookup(r#"{"type":"utf8"}"#, DATABRICKS_USERS);
    let keys = seeds(Arc::new(StringArray::from(vec![
        "é",
        "a\"b\\c",
        "x\ny\t\u{1}",
        "\u{1F600}",
        "\u{7f}",
    ])));
    let (_, bound) = bind_on("databricks", &request, keys);
    let [only] = &texts(&bound)[..] else {
        panic!("one fetch")
    };
    assert_eq!(
        only,
        r#"["\u00e9","a\"b\\c","x\ny\t\u0001","\ud83d\ude00","\u007f"]"#
    );
    assert!(only.is_ascii());
}

#[test]
fn a_databricks_float_or_decimal_key_is_a_double_and_a_whole_decimal_an_integer() {
    let request = lookup(r#"{"type":"float64"}"#, DATABRICKS_USERS);
    let keys = seeds(Arc::new(Float64Array::from(vec![
        1.5,
        0.1,
        -2.0,
        1e16,
        1e-5,
        f64::NAN,
        f64::NEG_INFINITY,
    ])));
    let (_, bound) = bind_on("databricks", &request, keys);
    // Each double as the old client's language writes it (`repr`), a NaN
    // and an infinity as its JSON does.
    assert_eq!(texts(&bound), ["[1.5,0.1,-2.0,1e+16,1e-05,NaN,-Infinity]"]);

    let request = lookup(
        r#"{"type":"decimal128","precision":10,"scale":2}"#,
        DATABRICKS_USERS,
    );
    let decimals = Decimal128Array::from(vec![150, -5])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let (_, bound) = bind_on("databricks", &request, seeds(Arc::new(decimals)));
    assert_eq!(texts(&bound), ["[1.5,-0.05]"]);

    let request = lookup(
        r#"{"type":"decimal128","precision":38,"scale":0}"#,
        DATABRICKS_USERS,
    );
    let whole = Decimal128Array::from(vec![12_345_678_901_i128])
        .with_precision_and_scale(38, 0)
        .unwrap();
    let (_, bound) = bind_on("databricks", &request, seeds(Arc::new(whole)));
    assert_eq!(texts(&bound), ["[12345678901]"]);
}

#[test]
fn a_databricks_windowed_key_set_is_an_object_per_seed_its_times_to_the_second() {
    let request = neighbors(DATABRICKS_ORDERS);
    let time = DataType::Timestamp(TimeUnit::Nanosecond, None);
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, true),
        Field::new("batch", DataType::Int64, false),
        Field::new("end", time.clone(), false),
        Field::new("start", time, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![7, 8])),
            Arc::new(Int64Array::from(vec![0, 1])),
            Arc::new(TimestampNanosecondArray::from(vec![
                1_709_251_200_500_000_000,
                0,
            ])),
            Arc::new(TimestampNanosecondArray::from(vec![
                1_709_164_800_000_000_001,
                -1,
            ])),
        ],
    )
    .unwrap();
    let (_, bound) = bind_on(
        "databricks",
        &request,
        KeyData {
            schema,
            batches: vec![batch],
        },
    );
    assert_eq!(
        texts(&bound),
        [concat!(
            r#"[{"id":7,"e":"2024-03-01 00:00:00","s":"2024-02-29 00:00:00"},"#,
            r#"{"id":8,"e":"1970-01-01 00:00:00","s":"1969-12-31 23:59:59"}]"#
        )]
    );
}

#[test]
fn an_empty_databricks_key_set_is_one_fetch_of_an_empty_array() {
    let request = lookup(r#"{"type":"int64"}"#, DATABRICKS_USERS);
    let (_, bound) = bind_on(
        "databricks",
        &request,
        seeds(Arc::new(Int64Array::from(Vec::<i64>::new()))),
    );
    assert_eq!(texts(&bound), ["[]"]);
}

/// Many seeds of six-digit keys, past the budget.
fn many_keys(count: i64) -> Int64Array {
    Int64Array::from_iter_values((0..count).map(|i| 100_000 + i % 900_000))
}

#[test]
fn a_databricks_key_set_past_the_budget_is_split_as_the_old_client_splits_it() {
    let request = lookup(r#"{"type":"int64"}"#, DATABRICKS_USERS);
    let keys = many_keys(300_000);
    let rows: Vec<String> = keys.values().iter().map(i64::to_string).collect();
    let expected = reference_chunks(&rows, BUDGET);
    assert!(expected.len() >= 3, "{}", expected.len());
    let (plan, bound) = bind_on("databricks", &request, seeds(Arc::new(keys)));
    let sent = texts(&bound);
    assert_eq!(
        sent,
        expected.iter().map(|c| joined(c)).collect::<Vec<_>>(),
        "the old client's chunks, byte for byte"
    );
    assert!(sent.iter().all(|t| t.len() <= BUDGET));
    // Each chunk's batches continue from the one before: the first reads
    // the array's positions as they are, each later one moved by the
    // seeds before it.
    let original = &statements(&plan).last().unwrap().text;
    let mut offset = 0;
    for (fetch, chunk) in bound.fetches.iter().zip(&expected) {
        let last = &statements(&fetch.plan).last().unwrap().text;
        if offset == 0 {
            assert_eq!(last, original);
        } else {
            assert!(
                last.contains(&format!("CAST(pos AS BIGINT) + {offset} AS `batch`")),
                "chunk at {offset}: {last}"
            );
            assert_eq!(
                last.replacen(
                    &format!("CAST(pos AS BIGINT) + {offset} AS"),
                    "CAST(pos AS BIGINT) AS",
                    1,
                ),
                *original
            );
        }
        offset += chunk.len();
    }
}

#[test]
fn one_databricks_key_past_the_budget_alone_is_a_chunk_of_its_own() {
    let request = lookup(r#"{"type":"utf8"}"#, DATABRICKS_USERS);
    let huge = "k".repeat(BUDGET + 10);
    let keys = seeds(Arc::new(StringArray::from(vec!["a", huge.as_str(), "b"])));
    let (_, bound) = bind_on("databricks", &request, keys);
    assert_eq!(
        texts(&bound),
        [
            r#"["a"]"#.to_owned(),
            format!(r#"["{huge}"]"#),
            r#"["b"]"#.to_owned()
        ]
    );
    let offsets: Vec<bool> = bound
        .fetches
        .iter()
        .map(|f| {
            statements(&f.plan)
                .last()
                .unwrap()
                .text
                .contains("CAST(pos AS BIGINT) + 2 AS")
        })
        .collect();
    assert_eq!(offsets, [false, false, true]);
}

// --- Postgres --------------------------------------------------------------------

#[test]
fn a_postgres_key_set_is_one_text_of_its_keys_its_batch_its_position() {
    let request = lookup(r#"{"type":"int64"}"#, r#""users""#);
    let keys = seeds(Arc::new(Int64Array::from(vec![Some(3), None])));
    let (plan, bound) = bind_on("postgres", &request, keys);
    // The old client's: each key alone, the batch its position.
    assert_eq!(texts(&bound), ["[3,null]"]);
    let [fetch] = &bound.fetches[..] else {
        panic!("one fetch")
    };
    let before: Vec<&str> = statements(&plan).iter().map(|s| s.text.as_str()).collect();
    let after: Vec<&str> = statements(&fetch.plan)
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert_eq!(before, after);
}

#[test]
fn a_postgres_key_is_written_as_the_old_client_writes_it_ascii_only() {
    let request = lookup(r#"{"type":"utf8"}"#, r#""users""#);
    let keys = seeds(Arc::new(StringArray::from(vec!["é\"\n", "\u{7f}"])));
    let (_, bound) = bind_on("postgres", &request, keys);
    assert_eq!(texts(&bound), [r#"["\u00e9\"\n","\u007f"]"#]);

    let request = lookup(
        r#"{"type":"decimal128","precision":10,"scale":2}"#,
        r#""users""#,
    );
    let decimals = Decimal128Array::from(vec![150, -5])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let (_, bound) = bind_on("postgres", &request, seeds(Arc::new(decimals)));
    // As the old client writes a decimal of a scale: its double's text.
    assert_eq!(texts(&bound), [r#"["1.5","-0.05"]"#]);

    let request = lookup(r#"{"type":"binary"}"#, r#""users""#);
    let binary = BinaryArray::from(vec![&[1_u8, 0xab][..]]);
    let (_, bound) = bind_on("postgres", &request, seeds(Arc::new(binary)));
    assert_eq!(texts(&bound), [r#"["\\x01ab"]"#]);

    let request = lookup(r#"{"type":"float64"}"#, r#""users""#);
    let floats = Float64Array::from(vec![2.5, 0.1]);
    let (_, bound) = bind_on("postgres", &request, seeds(Arc::new(floats)));
    assert_eq!(texts(&bound), ["[2.5,0.1]"]);
}

#[test]
fn postgres_float_seeds_keep_integer_identity_and_fractional_non_matches() {
    let mut request = lookup(r#"{"type":"float64"}"#, r#""users""#);
    if let DataRequest::Lookup { seeds, .. } = &mut request {
        seeds.columns[0]
            .metadata
            .insert(sdm_contract::data::SEED_KEY_TYPE.into(), "bigint".into());
    }
    let floats = Float64Array::from(vec![
        1.0,
        1.5,
        9_007_199_254_740_992.0,
        1_000_000_000_000_000_128.0,
        -0.0,
    ]);
    let (_, bound) = bind_on("postgres", &request, seeds(Arc::new(floats)));
    assert_eq!(
        texts(&bound),
        ["[1,1.5,9007199254740992,1000000000000000128,-0]"]
    );
    let sql = &statements(&bound.fetches[0].plan).last().unwrap().text;
    assert!(sql.contains("::numeric AS \"key\""), "{sql}");
    assert!(!sql.contains("jsonb_populate_record"), "{sql}");
}

#[test]
fn postgres_float_seed_binding_uses_the_destination_declaration() {
    for declared in [
        None,
        Some("real"),
        Some("double precision"),
        Some("smallint"),
        Some("integer"),
        Some("bigint"),
        Some("numeric(20,4)"),
        Some("numeric"),
        Some("my_real_domain"),
    ] {
        let mut request = lookup(r#"{"type":"float64"}"#, r#""users""#);
        if let (Some(kind), DataRequest::Lookup { seeds, .. }) = (declared, &mut request) {
            seeds.columns[0]
                .metadata
                .insert(sdm_contract::data::SEED_KEY_TYPE.into(), kind.into());
        }
        let (plan, _) = bind_on(
            "postgres",
            &request,
            seeds(Arc::new(Float64Array::from(vec![0.1]))),
        );
        let sql = &statements(&plan).last().unwrap().text;
        let numeric = matches!(
            declared,
            Some("smallint" | "integer" | "bigint" | "numeric(20,4)" | "numeric")
        );
        assert_eq!(
            sql.contains("::numeric AS \"key\""),
            numeric,
            "{declared:?}: {sql}"
        );
        assert_eq!(
            sql.contains("jsonb_populate_record"),
            !numeric,
            "{declared:?}: {sql}"
        );
    }
}

#[test]
fn a_postgres_seed_time_is_written_as_the_old_client_writes_it() {
    let request = neighbors(r#""orders""#);
    let time = DataType::Timestamp(TimeUnit::Nanosecond, None);
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, true),
        Field::new("batch", DataType::Int64, false),
        Field::new("end", time.clone(), false),
        Field::new("start", time, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![7])),
            Arc::new(Int64Array::from(vec![0])),
            Arc::new(TimestampNanosecondArray::from(vec![
                1_709_251_200_500_000_000,
            ])),
            Arc::new(TimestampNanosecondArray::from(vec![
                1_709_164_800_000_000_000,
            ])),
        ],
    )
    .unwrap();
    let (_, bound) = bind_on(
        "postgres",
        &request,
        KeyData {
            schema,
            batches: vec![batch],
        },
    );
    assert_eq!(
        texts(&bound),
        [r#"[{"id":7,"e":"2024-03-01T00:00:00.500000","s":"2024-02-29T00:00:00"}]"#]
    );
}

#[test]
fn postgres_window_bounds_round_outward_by_comparison_and_keep_timestamp_keys_exact() {
    let value = 1_717_199_999_999_999_999_i64;
    for (declared, reverse, nanos, expected) in [
        (
            Some("timestamp without time zone"),
            false,
            value,
            "2024-05-31T23:59:59.999999",
        ),
        (
            Some("timestamp with time zone"),
            true,
            value,
            "2024-06-01T00:00:00",
        ),
        (
            Some("timestamp(3) without time zone"),
            false,
            value,
            "2024-05-31T23:59:59.999000",
        ),
        (
            Some("timestamp(0) with time zone"),
            true,
            value,
            "2024-06-01T00:00:00",
        ),
        (Some("date"), false, value, "2024-05-31T00:00:00"),
        (Some("date"), true, value, "2024-06-01T00:00:00"),
        (Some("timestamp"), false, -1, "1969-12-31T23:59:59.999999"),
        (Some("timestamp"), true, -1, "1970-01-01T00:00:00"),
        (Some("text"), false, value, "2024-05-31T23:59:59.999999999"),
        (None, false, value, "2024-05-31T23:59:59.999999999"),
    ] {
        let mut request = neighbors(r#""orders""#);
        let DataRequest::Neighbors { seeds, window, .. } = &mut request else {
            unreachable!()
        };
        seeds.columns[0].column_type = sdm_contract::ColumnType::Timestamp {
            unit: sdm_contract::Unit::Ns,
            zone: None,
        };
        let window = window.as_mut().unwrap();
        window.source_type = declared.map(str::to_owned);
        window.lower.as_mut().unwrap().inclusive = reverse;
        window.upper.as_mut().unwrap().inclusive = !reverse;
        let time = DataType::Timestamp(TimeUnit::Nanosecond, None);
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", time.clone(), true),
            Field::new("batch", DataType::Int64, false),
            Field::new("end", time.clone(), false),
            Field::new("start", time, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampNanosecondArray::from(vec![value])),
                Arc::new(Int64Array::from(vec![0])),
                Arc::new(TimestampNanosecondArray::from(vec![nanos])),
                Arc::new(TimestampNanosecondArray::from(vec![nanos])),
            ],
        )
        .unwrap();
        let (_, bound) = bind_on(
            "postgres",
            &request,
            KeyData {
                schema,
                batches: vec![batch],
            },
        );
        let text = texts(&bound);
        assert_eq!(
            text,
            [format!(
                r#"[{{"id":"2024-05-31 23:59:59.999999999","e":"{expected}","s":"{expected}"}}]"#
            )],
            "{declared:?} reversed={reverse}"
        );
    }
}

#[test]
fn a_postgres_key_set_past_the_budget_is_split_as_the_old_client_splits_it() {
    let request = lookup(r#"{"type":"int64"}"#, r#""users""#);
    let keys = many_keys(300_000);
    let rows: Vec<String> = keys.values().iter().map(i64::to_string).collect();
    let expected = reference_chunks(&rows, BUDGET);
    assert!(expected.len() >= 2, "{}", expected.len());
    let (plan, bound) = bind_on("postgres", &request, seeds(Arc::new(keys)));
    assert_eq!(
        texts(&bound),
        expected.iter().map(|c| joined(c)).collect::<Vec<_>>()
    );
    // Each later chunk numbers its seeds from the seeds before it.
    let original = &statements(&plan).last().unwrap().text;
    let mut offset = 0;
    for (fetch, chunk) in bound.fetches.iter().zip(&expected) {
        let last = &statements(&fetch.plan).last().unwrap().text;
        if offset == 0 {
            assert_eq!(last, original);
        } else {
            assert_eq!(
                *last,
                original.replacen(
                    "(r.ordinality - 1)::bigint",
                    &format!("(r.ordinality - 1 + {offset})::bigint"),
                    1
                )
            );
        }
        offset += chunk.len();
    }
}

#[test]
fn a_postgres_key_of_several_columns_is_an_array_of_its_values() {
    let request: DataRequest = serde_json::from_str(
        r#"{"columns":["v"],"key":["a","b"],"request":"lookup","seeds":{"attachment":2,"columns":[{"name":"key_1","nullable":true,"type":{"type":"int64"}},{"name":"key_2","nullable":true,"type":{"type":"utf8"}},{"name":"batch","nullable":false,"type":{"type":"int64"}}]},"table":{"source":["pairs"]}}"#,
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("key_1", DataType::Int64, true),
        Field::new("key_2", DataType::Utf8, true),
        Field::new("batch", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec!["x", "é"])),
            Arc::new(Int64Array::from(vec![0, 1])),
        ],
    )
    .unwrap();
    let (_, bound) = bind_on(
        "postgres",
        &request,
        KeyData {
            schema,
            batches: vec![batch],
        },
    );
    assert_eq!(texts(&bound), [r#"[[1,"x"],[2,"\u00e9"]]"#]);
}

#[test]
fn a_key_set_whose_batches_are_not_its_positions_is_a_named_defect() {
    // The JSON numbers each seed by its position, as the old client's does.
    for dialect in ["postgres", "databricks"] {
        let parts = if dialect == "postgres" {
            r#""users""#
        } else {
            DATABRICKS_USERS
        };
        let request = lookup(r#"{"type":"int64"}"#, parts);
        let mut keys = seeds(Arc::new(Int64Array::from(vec![1, 2])));
        keys.batches = vec![
            RecordBatch::try_new(
                Arc::clone(&keys.schema),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(Int64Array::from(vec![0, 0])),
                ],
            )
            .unwrap(),
        ];
        let data = Sql::new();
        let provider = choice(dialect);
        let plan = data.plan(&request, &provider).unwrap();
        let refused = data
            .bind(
                &provider,
                &request,
                plan,
                &BTreeMap::from([(AttachmentId(2), keys)]),
                reference_float,
            )
            .unwrap_err();
        assert_eq!(
            refused.code,
            sdm_contract::ErrorCode::InternalError,
            "{dialect}"
        );
    }
}

#[test]
fn a_postgres_decimal_key_is_its_double_s_text_where_that_text_is_its_value() {
    // The old client reads a decimal key as a double and writes its text
    // (`_coerce_id`: `str(value)`), so the core writes the same text
    // wherever it reads back as the decimal's exact value; only a decimal
    // past a double's digits keeps its own (P3K-1).
    let cases: [(u8, i8, Vec<i128>, &str); 3] = [
        (10, 5, vec![1], r#"["1e-05"]"#),
        (18, 1, vec![100_000_000_000_000_000], r#"["1e+16"]"#),
        (10, 2, vec![150, 15], r#"["1.5","0.15"]"#),
    ];
    for (precision, scale, values, written) in cases {
        let request = lookup(
            &format!(r#"{{"type":"decimal128","precision":{precision},"scale":{scale}}}"#),
            r#""users""#,
        );
        let decimals = Decimal128Array::from(values)
            .with_precision_and_scale(precision, scale)
            .unwrap();
        let (_, bound) = bind_on("postgres", &request, seeds(Arc::new(decimals)));
        assert_eq!(texts(&bound), [written], "{precision},{scale}");
    }
    let request = lookup(
        r#"{"type":"decimal128","precision":38,"scale":10}"#,
        r#""users""#,
    );
    let exact = Decimal128Array::from(vec![123_456_789_012_345_671_234_567_891_i128])
        .with_precision_and_scale(38, 10)
        .unwrap();
    let (_, bound) = bind_on("postgres", &request, seeds(Arc::new(exact)));
    assert_eq!(texts(&bound), [r#"["12345678901234567.1234567891"]"#]);
}

#[test]
fn a_postgres_boolean_date_or_time_key_is_the_old_client_s_text_of_it() {
    use arrow_array::{BooleanArray, Date32Array};
    // `str(value)` of the value pandas holds: `True`, a date as a
    // midnight time stamp, a time stamp with a space before its time.
    let request = lookup(r#"{"type":"bool"}"#, r#""users""#);
    let (_, bound) = bind_on(
        "postgres",
        &request,
        seeds(Arc::new(BooleanArray::from(vec![true, false]))),
    );
    assert_eq!(texts(&bound), [r#"["True","False"]"#]);
    let request = lookup(r#"{"type":"date32"}"#, r#""users""#);
    let (_, bound) = bind_on(
        "postgres",
        &request,
        seeds(Arc::new(Date32Array::from(vec![19_723]))),
    );
    assert_eq!(texts(&bound), [r#"["2024-01-01 00:00:00"]"#]);
    let request = lookup(
        r#"{"type":"timestamp","unit":"ns","zone":null}"#,
        r#""users""#,
    );
    let (_, bound) = bind_on(
        "postgres",
        &request,
        seeds(Arc::new(TimestampNanosecondArray::from(vec![
            1_704_164_645_500_000_000,
        ]))),
    );
    assert_eq!(texts(&bound), [r#"["2024-01-02 03:04:05.500000"]"#]);
}

/// A quoted name holding the text a chunk's offset moves.
const ORDINALITY: &str = "(r.ordinality - 1)::bigint";

#[test]
fn a_later_postgres_chunk_moves_its_batches_whatever_its_names_hold() {
    // A table and a column named as the batch's own expression are quoted
    // as written, never taken for it.
    for (table, column) in [(ORDINALITY, "age"), ("users", ORDINALITY)] {
        let request: DataRequest = serde_json::from_str(&format!(
            r#"{{"columns":["user_id",{}],"key":["user_id"],"request":"lookup","seeds":{{"attachment":2,"columns":[{{"name":"key","nullable":true,"type":{{"type":"int64"}}}},{{"name":"batch","nullable":false,"type":{{"type":"int64"}}}}]}},"table":{{"source":[{}]}}}}"#,
            serde_json::to_string(column).unwrap(),
            serde_json::to_string(table).unwrap(),
        ))
        .unwrap();
        let (plan, bound) = bind_on("postgres", &request, seeds(Arc::new(many_keys(300_000))));
        assert!(bound.fetches.len() >= 3, "{table}.{column}");
        let original = &statements(&plan).last().unwrap().text;
        let quoted = format!("\"{ORDINALITY}\"");
        let mut offset = 0;
        for fetch in &bound.fetches {
            let last = &statements(&fetch.plan).last().unwrap().text;
            assert_eq!(
                last.matches(&quoted).count(),
                original.matches(&quoted).count()
            );
            if offset > 0 {
                assert!(
                    last.contains(&format!(
                        "(r.ordinality - 1 + {offset})::bigint AS \"batch\""
                    )),
                    "{last}"
                );
            }
            offset += serde_json::from_str::<Vec<i64>>(&text(fetch))
                .unwrap()
                .len();
        }
    }
}

// --- DuckDB and SQLite -----------------------------------------------------------

#[test]
fn duckdb_and_sqlite_bind_the_core_s_arrow_key_set_as_it_is() {
    for dialect in ["duckdb", "sqlite"] {
        let request = lookup(r#"{"type":"int64"}"#, r#""users""#);
        let keys = seeds(Arc::new(Int64Array::from(vec![1, 2])));
        let (plan, bound) = bind_on(dialect, &request, keys);
        let [fetch] = &bound.fetches[..] else {
            panic!("{dialect}: one fetch")
        };
        assert_eq!(fetch.plan, plan, "{dialect}");
        assert!(fetch.batches.is_empty(), "{dialect}");
    }
}

#[test]
fn a_request_binding_no_key_set_is_its_plan() {
    let request: DataRequest = serde_json::from_str(
        r#"{"request":"preview","table":{"source":["main","shop","users"]},"columns":["user_id"],"limit":5}"#,
    )
    .unwrap();
    let data = Sql::new();
    let provider = choice("databricks");
    let plan = data.plan(&request, &provider).unwrap();
    let bound = data
        .bind(
            &provider,
            &request,
            plan.clone(),
            &BTreeMap::new(),
            reference_float,
        )
        .unwrap();
    assert_eq!(bound, BoundRequest::whole(plan, &request));
}

// --- keys of several columns -------------------------------------------------------

/// A lookup of `offers` keyed by an integer, a decimal with a fraction, a
/// date and a zone-less timestamp, against seeds of each part's own type.
fn several_parts(parts: &str) -> (DataRequest, KeyData) {
    let request = serde_json::from_str(&format!(
        r#"{{"columns":["offer_id"],"key":["offer_id","price","day","at"],"request":"lookup","seeds":{{"attachment":2,"columns":[{{"name":"key_1","nullable":true,"type":{{"type":"int64"}}}},{{"name":"key_2","nullable":true,"type":{{"type":"decimal128","precision":10,"scale":2}}}},{{"name":"key_3","nullable":true,"type":{{"type":"date32"}}}},{{"name":"key_4","nullable":true,"type":{{"type":"timestamp","unit":"us","zone":null}}}},{{"name":"batch","nullable":false,"type":{{"type":"int64"}}}}]}},"table":{{"source":[{parts}]}}}}"#
    ))
    .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("key_1", DataType::Int64, true),
        Field::new("key_2", DataType::Decimal128(10, 2), true),
        Field::new("key_3", DataType::Date32, true),
        Field::new(
            "key_4",
            DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, None),
            true,
        ),
        Field::new("batch", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![7, 8])),
            Arc::new(
                arrow_array::Decimal128Array::from(vec![12345, -5])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(arrow_array::Date32Array::from(vec![19_783, 0])),
            Arc::new(arrow_array::TimestampMicrosecondArray::from(vec![
                1_709_251_200_123_456,
                0,
            ])),
            Arc::new(Int64Array::from(vec![0, 1])),
        ],
    )
    .unwrap();
    (
        request,
        KeyData {
            schema,
            batches: vec![batch],
        },
    )
}

#[test]
fn single_temporal_keys_keep_their_type_and_fraction_on_warehouses() {
    let date: ArrayRef = Arc::new(arrow_array::Date32Array::from(vec![1]));
    let clock = TimestampNanosecondArray::from(vec![-1]);
    let instant = clock.clone().with_timezone("America/New_York");
    for (dialect, table) in [
        ("databricks", DATABRICKS_USERS),
        ("snowflake", r#""DB","SHOP","USERS""#),
    ] {
        let check = |kind: &str, keys: ArrayRef, value: &str, cast: &str| {
            let (plan, bound) = bind_on(dialect, &lookup(kind, table), seeds(keys));
            assert_eq!(texts(&bound), [format!(r#"["{value}"]"#)]);
            let sql = &statements(&plan).last().unwrap().text;
            assert!(sql.contains(cast), "{sql}");
        };
        check(r#"{"type":"date32"}"#, date.clone(), "1970-01-02", "DATE");
        check(
            r#"{"type":"timestamp","unit":"ns","zone":null}"#,
            Arc::new(clock.clone()),
            "1969-12-31 23:59:59.999999999",
            "TIMESTAMP_NTZ",
        );
        if dialect == "databricks" {
            check(
                r#"{"type":"timestamp","unit":"ns","zone":"America/New_York"}"#,
                Arc::new(instant.clone()),
                "1969-12-31 23:59:59.999999999",
                "CONCAT(col, 'Z')",
            );
        }
    }
}

#[test]
fn temporal_keys_past_the_nanosecond_range_are_written_exactly_on_warehouses() {
    use arrow_array::{Date32Array, TimestampMicrosecondArray};
    let cases: [(&str, ArrayRef, [&str; 2]); 2] = [
        (
            r#"{"type":"date32"}"#,
            Arc::new(Date32Array::from(vec![2_932_896, -719_162])),
            ["9999-12-31", "0001-01-01"],
        ),
        (
            r#"{"type":"timestamp","unit":"us","zone":null}"#,
            Arc::new(TimestampMicrosecondArray::from(vec![
                253_402_300_799_999_999,
                -1,
            ])),
            ["9999-12-31 23:59:59.999999", "1969-12-31 23:59:59.999999"],
        ),
    ];
    for (dialect, table) in [
        ("databricks", DATABRICKS_USERS),
        ("snowflake", r#""DB","SHOP","USERS""#),
    ] {
        for (kind, keys, expected) in &cases {
            let (_, bound) = bind_on(dialect, &lookup(kind, table), seeds(Arc::clone(keys)));
            let sent: Vec<String> = serde_json::from_str(&texts(&bound)[0]).unwrap();
            assert_eq!(sent, expected, "{dialect}: {kind}");
        }
    }
}

#[test]
fn databricks_reads_a_zoneless_timestamp_key_by_its_declared_type() {
    let single = lookup(
        r#"{"type":"timestamp","unit":"us","zone":null}"#,
        DATABRICKS_USERS,
    );
    let (several, _) = several_parts(DATABRICKS_USERS);
    for (request, at, value) in [(single, 0, "col"), (several, 3, "col.key_4")] {
        for (declared, instant) in [
            ("timestamp", true),
            ("TIMESTAMP_LTZ", true),
            ("timestamp_ntz", false),
        ] {
            let mut request = request.clone();
            let DataRequest::Lookup { seeds, .. } = &mut request else {
                unreachable!()
            };
            seeds.columns[at]
                .metadata
                .insert(sdm_contract::data::SEED_KEY_TYPE.into(), declared.into());
            let plan = Sql::new().plan(&request, &choice("databricks")).unwrap();
            let sql = &statements(&plan).last().unwrap().text;
            let cast = if instant {
                format!("CAST(CONCAT({value}, 'Z') AS TIMESTAMP) AS")
            } else {
                format!("CAST({value} AS TIMESTAMP_NTZ) AS")
            };
            assert!(sql.contains(&cast), "{declared}: {sql}");
        }
    }
}

#[test]
fn snowflake_reconstructs_utc_instants_after_the_driver_drops_the_zone() {
    let mut request = lookup(
        r#"{"type":"timestamp","unit":"us","zone":null}"#,
        r#""DB","SHOP","USERS""#,
    );
    let DataRequest::Lookup { seeds: keys, .. } = &mut request else {
        unreachable!()
    };
    keys.columns[0].metadata.insert(
        sdm_contract::data::SEED_KEY_TYPE.into(),
        "TIMESTAMP_LTZ(6)".into(),
    );
    let ids = arrow_array::TimestampMicrosecondArray::from(vec![1_730_613_600_123_456]);
    let (plan, bound) = bind_on("snowflake", &request, seeds(Arc::new(ids)));
    assert_eq!(texts(&bound), [r#"["2024-11-03 06:00:00.123456"]"#]);
    let sql = &statements(&plan).last().unwrap().text;
    assert!(sql.contains("' +00:00')::TIMESTAMP_TZ"), "{sql}");
}

#[test]
fn each_part_of_a_key_of_several_columns_is_bound_exactly_on_databricks() {
    let (request, keys) = several_parts(DATABRICKS_USERS);
    let (_, bound) = bind_on("databricks", &request, keys);
    assert_eq!(
        texts(&bound),
        [
            r#"[{"key_1":7,"key_2":"123.45","key_3":"2024-03-01","key_4":"2024-03-01 00:00:00.123456"},{"key_1":8,"key_2":"-0.05","key_3":"1970-01-01","key_4":"1970-01-01 00:00:00"}]"#
        ]
    );
}

/// Snowflake's largest bound text, a `VARCHAR`'s documented maximum.
const SNOWFLAKE_BUDGET: usize = 16_777_216;

#[test]
fn a_snowflake_key_set_past_its_largest_text_is_split_into_statements_that_each_fit() {
    let request = lookup(r#"{"type":"int64"}"#, r#""DB","SHOP","USERS""#);
    // Seven digits and ", " each: about 18.9 MB in one text.
    let keys = Int64Array::from_iter_values((0..2_100_000).map(|i| 1_000_000 + i));
    let rows: Vec<String> = keys.values().iter().map(i64::to_string).collect();
    let (plan, bound) = bind_on("snowflake", &request, seeds(Arc::new(keys)));
    let sent = texts(&bound);
    assert_eq!(sent.len(), 2);
    assert!(sent.iter().all(|t| t.len() <= SNOWFLAKE_BUDGET));
    // Every key once, in order.
    let back: Vec<String> = sent
        .iter()
        .flat_map(|t| {
            t.trim_start_matches('[')
                .trim_end_matches(']')
                .split(", ")
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(back, rows);
    // The second statement's batches continue from the first's.
    let first = sent[0].matches(", ").count() + 1;
    let original = &statements(&plan).last().unwrap().text;
    let later = &statements(&bound.fetches[1].plan).last().unwrap().text;
    assert_eq!(
        later.replacen(&format!("f.index + {first}"), "f.index", 1),
        *original
    );
}

#[test]
fn each_part_of_a_key_of_several_columns_is_bound_exactly_on_snowflake() {
    let (request, keys) = several_parts(r#""DB","SHOP","OFFERS""#);
    let (plan, bound) = bind_on("snowflake", &request, keys);
    assert_eq!(
        texts(&bound),
        [
            r#"[[7, "123.45", "2024-03-01", "2024-03-01 00:00:00.123456"], [8, "-0.05", "1970-01-01", "1970-01-01 00:00:00"]]"#
        ]
    );
    let text = &statements(&plan).last().unwrap().text;
    assert!(
        text.starts_with(
            "WITH TMP as (\n  SELECT\n    f.index as __KUMO_BATCH__,\n    f.value[0]::NUMBER as __KUMO_ID_1__,\n    f.value[1]::VARCHAR::NUMBER(10, 2) as __KUMO_ID_2__,\n    f.value[2]::VARCHAR::DATE as __KUMO_ID_3__,\n    f.value[3]::VARCHAR::TIMESTAMP_NTZ as __KUMO_ID_4__\n  FROM TABLE(FLATTEN(INPUT => PARSE_JSON(?))) f\n)\n"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "ON \"offer_id\" = TMP.__KUMO_ID_1__\n AND \"price\" = TMP.__KUMO_ID_2__\n AND \"day\" = TMP.__KUMO_ID_3__\n AND \"at\" = TMP.__KUMO_ID_4__"
        ),
        "{text}"
    );
}

#[test]
fn a_postgres_text_seed_of_a_table_of_values_takes_its_type_from_the_table_holding_the_values() {
    // `FOR EACH users.city`: the lookup reads the core's grouping of the
    // city's values, a subquery, which names no row type; the seed takes
    // the type `users.city` declares, from a row of `users`.
    let request: DataRequest = serde_json::from_str(
        r#"{"columns":["city","__kumo_rows"],"key":["city"],"request":"lookup","seeds":{"attachment":2,"columns":[{"name":"key","nullable":true,"type":{"type":"utf8"}},{"name":"batch","nullable":false,"type":{"type":"int64"}}]},"table":{"source":["__kumo_values_city"],"group":{"columns":["city","__kumo_rows"],"sides":[{"table":{"source":["users"]},"columns":["home_city"],"members":true}],"binary_order":true}}}"#,
    )
    .unwrap();
    let (plan, _) = bind_on(
        "postgres",
        &request,
        seeds(Arc::new(StringArray::from(vec!["Paris", "Lyon"]))),
    );
    let sql = &statements(&plan).last().unwrap().text;
    assert!(
        sql.contains(
            r#"CROSS JOIN (SELECT ROW(t.*)::"public"."users" AS base FROM "public"."users" AS t LIMIT 1) AS b"#
        ),
        "{sql}"
    );
    assert!(
        sql.contains(r#"jsonb_build_object('home_city', r.value)) AS k"#),
        "{sql}"
    );
    assert!(sql.contains(r#"k."home_city" AS "key""#), "{sql}");
}
