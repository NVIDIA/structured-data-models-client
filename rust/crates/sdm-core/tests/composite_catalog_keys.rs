// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A primary key of several columns as a warehouse's catalog answers it,
//! read by the dialect's own reader and kept whole by inference
//! (`composite-keys.md`). Databricks and Snowflake flag no column of a key
//! in their column listing: the key arrives only as a constraint, from
//! `information_schema` on Databricks and from `DESCRIBE TABLE`'s
//! `primary key` flags on Snowflake. A live run once kept no key here,
//! because inference took a key of several columns only from columns the
//! listing flags.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use sdm_contract::catalog::{CatalogAnswer, CatalogColumn, CatalogKey};
use sdm_contract::data::{DataRequest, DescribePart};
use sdm_schema::infer::{self, TextShare, TextTimes, TextUnread};
use sdm_sql::Sql;
use sdm_sql::plan::SqlChoice;

struct NoTimes;

impl TextTimes for NoTimes {
    fn read(&self, values: &[Option<&str>], _utc: bool) -> Result<Vec<Option<i128>>, TextUnread> {
        Ok(vec![None; values.len()])
    }
    fn share(&self, _values: &[Option<&str>]) -> Result<TextShare, TextUnread> {
        Ok(TextShare {
            fewest: 0,
            listed: 0,
            most: 0,
            unshaped: 0,
        })
    }
    fn day_first_format(&self, _values: &[Option<&str>]) -> Option<String> {
        None
    }
}

fn texts(names: &[&str], rows: &[&[&str]]) -> RecordBatch {
    let fields: Vec<_> = names
        .iter()
        .map(|name| Field::new(*name, DataType::Utf8, true))
        .collect();
    let arrays: Vec<ArrayRef> = (0..names.len())
        .map(|i| {
            Arc::new(StringArray::from(
                rows.iter().map(|r| r[i]).collect::<Vec<_>>(),
            )) as ArrayRef
        })
        .collect();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

/// What `dialect`'s reader makes of `rows`, the answer to a describe of
/// `part` for the table `offers`.
fn catalog_answer(dialect: &str, part: DescribePart, rows: RecordBatch) -> CatalogAnswer {
    let request = DataRequest::Describe {
        tables: vec![
            serde_json::from_value(serde_json::json!({"source":["main","shop","offers"]})).unwrap(),
        ],
        part,
    };
    Sql::new()
        .read(&request, &SqlChoice::new(dialect), &[rows])
        .unwrap()
}

/// `offers`, keyed by `(offer_id, product_id)`, as inference reads it from
/// `catalog` and `keys`: its preview of every offer id with each product.
fn keyed(catalog: Vec<CatalogColumn>, keys: Vec<CatalogKey>) -> Vec<String> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("offer_id", DataType::Int64, false),
        Field::new("product_id", DataType::Int64, false),
        Field::new("seller_id", DataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0, 0, 1, 1])) as ArrayRef,
            Arc::new(Int64Array::from(vec![0, 1, 0, 1])) as ArrayRef,
            Arc::new(Int64Array::from(vec![0, 1, 1, 2])) as ArrayRef,
        ],
    )
    .unwrap();
    let previewed = infer::preview(
        "offers",
        &"offers".into(),
        &catalog,
        &keys,
        &schema,
        &[batch],
        &NoTimes,
        infer::Floats::NanValue,
    )
    .unwrap();
    infer::finish_unchecked(previewed).unwrap().primary_key
}

#[test]
fn a_databricks_key_of_two_columns_is_kept_whole() {
    let CatalogAnswer::Columns(catalog) = catalog_answer(
        "databricks",
        DescribePart::Columns,
        texts(
            &[
                "column_name",
                "full_data_type",
                "is_nullable",
                "table_catalog",
                "table_schema",
                "table_name",
                "table_type",
            ],
            &[
                &[
                    "offer_id", "bigint", "NO", "main", "shop", "offers", "MANAGED",
                ],
                &[
                    "product_id",
                    "bigint",
                    "NO",
                    "main",
                    "shop",
                    "offers",
                    "MANAGED",
                ],
                &[
                    "seller_id",
                    "bigint",
                    "YES",
                    "main",
                    "shop",
                    "offers",
                    "MANAGED",
                ],
            ],
        ),
    ) else {
        panic!("columns")
    };
    // `information_schema.table_constraints` joined to `key_column_usage`,
    // one row per column of the key, in its ordinal order.
    let CatalogAnswer::Keys(keys) = catalog_answer(
        "databricks",
        DescribePart::Keys,
        texts(
            &["constraint_type", "constraint_name", "column_name"],
            &[
                &["PRIMARY KEY", "offers_pk", "offer_id"],
                &["PRIMARY KEY", "offers_pk", "product_id"],
            ],
        ),
    ) else {
        panic!("keys")
    };
    assert!(catalog.iter().all(|c| !c.primary_key));
    assert_eq!(keyed(catalog, keys), ["offer_id", "product_id"]);
}

#[test]
fn a_snowflake_key_of_two_columns_is_kept_whole() {
    // `DESCRIBE TABLE`: name, type, kind, null?, default, primary key,
    // unique key; each column of the key flagged `Y`.
    let describe = || {
        texts(
            &[
                "name",
                "type",
                "kind",
                "null?",
                "default",
                "primary key",
                "unique key",
            ],
            &[
                &["OFFER_ID", "NUMBER(38,0)", "COLUMN", "N", "", "Y", "N"],
                &["PRODUCT_ID", "NUMBER(38,0)", "COLUMN", "N", "", "Y", "N"],
                &["SELLER_ID", "NUMBER(38,0)", "COLUMN", "Y", "", "N", "N"],
            ],
        )
    };
    let CatalogAnswer::Columns(mut catalog) =
        catalog_answer("snowflake", DescribePart::Columns, describe())
    else {
        panic!("columns")
    };
    let CatalogAnswer::Keys(mut keys) = catalog_answer("snowflake", DescribePart::Keys, describe())
    else {
        panic!("keys")
    };
    assert!(catalog.iter().all(|c| !c.primary_key));
    // Unquoted names are stored upper-cased; the preview reads them so.
    for column in &mut catalog {
        column.name = column.name.to_lowercase();
    }
    for key in &mut keys {
        key.columns = key.columns.iter().map(|c| c.to_lowercase()).collect();
    }
    assert_eq!(keyed(catalog, keys), ["offer_id", "product_id"]);
}
