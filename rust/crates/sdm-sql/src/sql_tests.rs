// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The dialect trait's tests (design fix E): each dialect this
//! build renders is found by its name and declares its own depth,
//! quoting, namespace, seed names, casts and quirks; and a dialect that
//! implements only the trait's required hooks gets every shared statement
//! shape from the one builder, as a warehouse dialect will ( onward).
//! The statements themselves are held by the goldens and by
//! `tests/dialect_matrix.rs`.

use crate::plan::SqlParam;
use arrow_array::RecordBatch;
use sdm_contract::catalog::CatalogAnswer;
use sdm_contract::data::{
    DataRequest, DescribePart, Determinism, ExpectedSchema, Filter, KeySet, ProviderCapabilities,
    Relation, SeedBound, TableColumn, TableKey, TieTerm, Window, field, seed_integer,
};
use sdm_contract::{ColumnType, CoreError, Detail, Scalar, Unit};

use crate::PROVIDERS;
use crate::sql::{self, DIALECTS, Sample, SeedRead, SqlDialect};

fn dialect(name: &str) -> &'static dyn SqlDialect {
    sql::dialect(name).unwrap_or_else(|| panic!("no dialect {name}"))
}

fn relation(parts: &[&str]) -> Relation {
    Relation {
        columns: Vec::new(),
        filter: None,
        found: false,
        group: None,
        mask: None,
        derived_time: None,
        source: parts.iter().map(|p| (*p).to_owned()).collect(),
    }
}

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

#[test]
fn each_dialect_is_found_by_its_name_and_only_those() {
    let found: Vec<&str> = DIALECTS.iter().map(|d| d.name()).collect();
    assert_eq!(
        found,
        ["duckdb", "sqlite", "postgres", "databricks", "snowflake"]
    );
    for name in &found {
        assert_eq!(dialect(name).name(), *name);
    }
    // The providers by the names the runners use: a dialect's, or its legs
    // (Databricks's SQL warehouse and Spark session run one dialect).
    assert_eq!(
        PROVIDERS,
        [
            "duckdb",
            "sqlite",
            "postgres",
            "databricks-sql",
            "databricks-spark",
            "snowflake"
        ]
    );
    for name in ["Snowflake", "DuckDB", "", "nope"] {
        assert!(sql::dialect(name).is_none(), "{name}");
    }
}

#[test]
fn each_dialect_declares_its_depth_quoting_and_namespace() {
    for (name, most, namespace, max_seed) in [
        ("duckdb", 3, 0, (1 << 31) - 1),
        ("sqlite", 2, 0, u64::MAX),
        ("postgres", 2, 1, u64::MAX),
        ("databricks", 3, 2, u64::MAX),
        ("snowflake", 3, 2, u64::MAX),
    ] {
        let d = dialect(name);
        assert_eq!(d.most_parts(), most, "{name}");
        assert_eq!(d.namespace_depth(), namespace, "{name}");
        assert_eq!(d.capabilities().max_seed, max_seed, "{name}");
        let quoted = if name == "databricks" {
            "`a\"b.c`"
        } else {
            "\"a\"\"b.c\""
        };
        assert_eq!(d.identifier("a\"b.c"), quoted, "{name}");
    }
}

#[test]
fn each_dialect_names_its_seeds_past_a_table_of_that_name() {
    let request = DataRequest::Preview {
        table: relation(&["t"]),
        columns: names(&["id"]),
        limit: 1,
    };
    let duckdb = dialect("duckdb");
    assert_eq!(
        duckdb.seeds_for(&request, &relation(&["t"])),
        "__sdm_seeds__"
    );
    // DuckDB matches names without case.
    assert_eq!(
        duckdb.seeds_for(&request, &relation(&["main", "__SDM_SEEDS__"])),
        "__sdm_seeds___"
    );
    let postgres = dialect("postgres");
    assert_eq!(
        postgres.seeds_for(&request, &relation(&["__sdm_seeds__"])),
        "__sdm_seeds___"
    );
    // A CTE shadows only a name of one part in its own case.
    assert_eq!(
        postgres.seeds_for(&request, &relation(&["__SDM_SEEDS__"])),
        "__sdm_seeds__"
    );
    assert_eq!(
        postgres.seeds_for(&request, &relation(&["s", "__sdm_seeds__"])),
        "__sdm_seeds__"
    );
    // SQLite's name is the request's own, so each key set of a run has one.
    let sqlite = dialect("sqlite");
    let named = sqlite.seeds_for(&request, &relation(&["t"]));
    assert!(
        named.starts_with("__sdm_seeds_") && named.ends_with("__"),
        "{named}"
    );
    assert_eq!(named.len(), "__sdm_seeds_".len() + 16 + 2);
    let other = DataRequest::Preview {
        table: relation(&["u"]),
        columns: names(&["id"]),
        limit: 1,
    };
    assert_ne!(sqlite.seeds_for(&other, &relation(&["t"])), named);
    assert_eq!(
        sqlite.seeds_for(&request, &relation(&[&named.to_uppercase()])),
        format!("{named}_")
    );
    // Where each reads the relation bound.
    assert_eq!(duckdb.seeds_relation("x"), "\"x\"");
    assert_eq!(postgres.seeds_relation("x"), "\"x\"");
    assert_eq!(sqlite.seeds_relation("x"), "temp.\"x\"");
}

#[test]
fn each_dialect_declares_its_quirks() {
    let quirks = |name: &str| {
        // In its capabilities since contract v28 (P2-MID2-2).
        let c = dialect(name).capabilities();
        (
            c.opaque_vendor,
            c.compares_stored_times,
            c.samples_by_key_dtype,
            c.reads_nan_as_missing,
        )
    };
    assert_eq!(
        quirks("duckdb"),
        (Some("DuckDB".to_owned()), false, false, false)
    );
    assert_eq!(quirks("sqlite"), (None, true, true, false));
    assert_eq!(quirks("postgres"), (None, false, false, true));
    assert_eq!(quirks("databricks"), (None, false, false, false));
    assert_eq!(quirks("snowflake"), (None, false, false, false));
}

/// A dialect of the trait's required hooks alone, quoting with backticks
/// and taking relations of one part, as a new dialect starts.
struct Plain;

impl SqlDialect for Plain {
    fn name(&self) -> &'static str {
        "plain"
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            opaque_vendor: None,
            compares_stored_times: false,
            samples_by_key_dtype: false,
            reads_nan_as_missing: false,
            derived_relations: false,
            grouped_relations: false,
            derived_times: false,
            join_paths: false,
            neighbor_lookback: false,
            keys_optional: false,
            key_enforcement: false,
            sample_rows: false,
            optional: Default::default(),
            filters: Default::default(),
            max_keys_per_request: None,
            sampling: Determinism::SeededStable,
            max_seed: u64::MAX,
            text_times: None,
            null_order: None,
            index_advice: None,
            fallback_text_order: None,
            fallback: None,
            database: None,
            column_affinities: false,
            reads_tables_as_they_stand: false,
            namespace: Vec::new(),
            tries_upper_case_names: false,
            namespace_first: false,
            view: None,
        }
    }

    fn most_parts(&self) -> usize {
        1
    }

    fn identifier(&self, name: &str) -> String {
        format!("`{}`", name.replace('`', "``"))
    }

    fn seeds_for(&self, _request: &DataRequest, _table: &Relation) -> String {
        "seeds".to_owned()
    }

    fn sample_seed(&self, request: &DataRequest, seed: &Scalar) -> Result<i128, CoreError> {
        seed_integer(seed).ok_or_else(|| sql::not_taken(request, "seed", "no such seed"))
    }

    fn sample(&self, sample: &Sample<'_>) -> Vec<String> {
        vec![format!(
            "SELECT {}\nFROM {}{}\nLIMIT {} -- {}",
            sample.projected, sample.table, sample.filtered, sample.n, sample.seed
        )]
    }

    fn neighbors_per_seed(
        &self,
        read: &SeedRead<'_>,
        limit: &sdm_contract::data::NeighborLimit,
        terms: &[TieTerm],
    ) -> String {
        let limit = crate::sql::neighbor_limit(limit);
        let order: Vec<String> = terms
            .iter()
            .map(|t| self.order_term(t, "t.", None))
            .collect();
        format!(
            "{}\nORDER BY {}\nLIMIT {limit}",
            read.joined(),
            order.join(", ")
        )
    }

    fn lookup(&self, read: &SeedRead<'_>) -> String {
        read.joined()
    }

    fn describe(
        &self,
        _request: &DataRequest,
        tables: &[Relation],
        part: DescribePart,
        _namespace: &[String],
    ) -> Result<(String, Vec<SqlParam>), CoreError> {
        // A catalog read binding the name it looks for, as a warehouse's
        // does (Databricks's `lower(?)`).
        Ok(match (part, tables) {
            (DescribePart::Columns, [table]) => (
                "SELECT column_name FROM information_schema.columns WHERE lower(table_name) = lower(?)"
                    .to_owned(),
                vec![SqlParam::Value {
                    value: Scalar::Utf8(table.source.last().cloned().unwrap_or_default()),
                }],
            ),
            _ => ("SHOW TABLES".to_owned(), vec![]),
        })
    }

    fn expected(&self, request: &DataRequest) -> ExpectedSchema {
        request.expected()
    }

    fn read(
        &self,
        _request: &DataRequest,
        part: DescribePart,
        batches: &[RecordBatch],
    ) -> Result<CatalogAnswer, CoreError> {
        sdm_contract::catalog_read::standard(part, batches)
    }
}

/// `request`'s statements on [`Plain`].
fn plain(request: &DataRequest) -> Result<Vec<String>, CoreError> {
    let statements = sql::plan(&Plain, request, &[], 0)?.statements;
    assert!(statements.iter().all(|s| s.dialect.name() == "plain"));
    Ok(statements.into_iter().map(|s| s.text).collect())
}

#[test]
fn a_new_dialect_gets_every_shared_shape_by_implementing_the_trait() {
    let t = || relation(&["t"]);
    let one = |request: DataRequest| plain(&request).unwrap().join("\n;\n");
    assert_eq!(
        one(DataRequest::Preview {
            table: t(),
            columns: names(&["a", "b`c"]),
            limit: 10,
        }),
        "SELECT `a`, `b``c` FROM `t` LIMIT 10"
    );
    assert_eq!(
        one(DataRequest::Scan {
            table: t(),
            columns: names(&["a"]),
            filters: vec![
                Filter::NotNull { column: "a".into() },
                Filter::NotNull { column: "b".into() },
            ],
            limit: Some(5),
        }),
        "SELECT `a` FROM `t` WHERE `a` IS NOT NULL AND `b` IS NOT NULL LIMIT 5"
    );
    assert_eq!(
        one(DataRequest::CountRows {
            table: t(),
            filters: vec![],
        }),
        "SELECT COUNT(*) AS `rows` FROM `t`"
    );
    assert_eq!(
        one(DataRequest::ColumnRanges {
            table: t(),
            columns: names(&["a"]),
        }),
        "SELECT COUNT(*), MIN(`a`), MAX(`a`), COUNT(`a`)\nFROM `t`"
    );
    assert_eq!(
        one(DataRequest::RepeatedKey {
            table: t(),
            key: names(&["a", "b"]),
        }),
        "SELECT `a`, `b`\nFROM `t`\nWHERE `a` IS NOT NULL AND `b` IS NOT NULL\nGROUP BY `a`, `b`\nHAVING COUNT(*) > 1\nLIMIT 1"
    );
    assert_eq!(
        one(DataRequest::KeyCounts {
            keys: vec![
                TableKey {
                    unique: false,
                    table: t(),
                    columns: names(&["a"]),
                    label: None,
                },
                TableKey {
                    unique: false,
                    table: relation(&["u"]),
                    columns: names(&["a", "b"]),
                    label: Some(7),
                },
            ],
        }),
        "SELECT 0 AS k, COUNT(*) AS n, COUNT(DISTINCT `a`) AS d, COUNT(CASE WHEN `a` IS NULL THEN 1 END) AS z\nFROM `t`\nUNION ALL\nSELECT 7 AS k, COUNT(*) AS n, COUNT(DISTINCT (`a`, `b`)) FILTER (WHERE `a` IS NOT NULL AND `b` IS NOT NULL) AS d, COUNT(CASE WHEN `a` IS NULL OR `b` IS NULL THEN 1 END) AS z\nFROM `u`"
    );
    assert_eq!(
        one(DataRequest::TimeBounds {
            columns: vec![TableColumn {
                table: t(),
                column: "at".into(),
            }],
        }),
        "SELECT\n  0 as table_index,\n  MIN(`at`) as min_date,\n  MAX(`at`) as max_date\nFROM `t`"
    );
    assert_eq!(
        one(DataRequest::SampleEntities {
            rows: None,
            table: t(),
            key: names(&["a"]),
            n: 3,
            seed: Scalar::UInt64(42),
            columns: names(&["a"]),
            filters: vec![Filter::NotNull { column: "a".into() }],
            key_dtype: None,
        }),
        "SELECT `a`\nFROM `t`\nWHERE `a` IS NOT NULL\nLIMIT 3 -- 42"
    );
    let timed = |name: &str| {
        field(
            name,
            ColumnType::Timestamp {
                unit: Unit::Ns,
                zone: None,
            },
            false,
        )
    };
    let seeds = KeySet {
        attachment: sdm_contract::data::AttachmentId(1),
        columns: vec![
            field("key_1", ColumnType::Int64, true),
            field("key_2", ColumnType::Int64, true),
            field("batch", ColumnType::Int64, false),
            timed("end"),
        ],
    };
    let neighbors = DataRequest::Neighbors {
        table: t(),
        key: names(&["a", "b"]),
        columns: names(&["a", "at"]),
        seeds: seeds.clone(),
        window: Some(Window {
            source_type: None,
            column: "at".into(),
            lower: None,
            upper: Some(SeedBound {
                seed_column: "end".into(),
                inclusive: true,
            }),
        }),
        per_seed: None,
        order: None,
    };
    assert_eq!(
        one(neighbors),
        "SELECT s.`batch` AS `__kumo_batch__`, t.`a`, t.`at`\nFROM `seeds` s\nJOIN `t` t\n  ON t.`a` = s.`key_1` AND t.`b` = s.`key_2`\n AND t.`at` <= s.`end`"
    );
    assert_eq!(
        one(DataRequest::Neighbors {
            table: t(),
            key: names(&["a", "b"]),
            columns: names(&["a"]),
            seeds: seeds.clone(),
            window: None,
            per_seed: Some(2_u64.into()),
            order: Some(sdm_contract::data::TieBreak(vec![TieTerm {
                string_like: false,
                column: "at".into(),
                as_timestamp: true,
                descending: true,
                nulls_last: true,
            }])),
        }),
        "SELECT s.`batch` AS `__kumo_batch__`, t.`a`\nFROM `seeds` s\nJOIN `t` t\n  ON t.`a` = s.`key_1` AND t.`b` = s.`key_2`\nORDER BY t.`at` DESC NULLS LAST\nLIMIT 2"
    );
    assert_eq!(
        one(DataRequest::Lookup {
            table: t(),
            key: names(&["a", "b"]),
            columns: names(&["a"]),
            seeds,
        }),
        "SELECT s.`batch` AS `__kumo_batch__`, t.`a`\nFROM `seeds` s\nJOIN `t` t\n  ON t.`a` = s.`key_1` AND t.`b` = s.`key_2`"
    );
    assert_eq!(
        one(DataRequest::Describe {
            tables: vec![],
            part: DescribePart::Tables,
        }),
        "SHOW TABLES"
    );
}

#[test]
fn a_catalog_statement_keeps_the_parameters_its_dialect_binds() {
    let request = DataRequest::Describe {
        tables: vec![relation(&["Orders"])],
        part: DescribePart::Columns,
    };
    let statements = sql::plan(&Plain, &request, &[], 0).unwrap().statements;
    let [statement] = statements.as_slice() else {
        panic!("one catalog statement, not {}", statements.len());
    };
    assert_eq!(
        statement.text,
        "SELECT column_name FROM information_schema.columns WHERE lower(table_name) = lower(?)"
    );
    assert_eq!(
        statement.params,
        vec![SqlParam::Value {
            value: Scalar::Utf8("Orders".to_owned()),
        }]
    );
    // A catalog statement binding nothing carries no parameter.
    let statements = sql::plan(
        &Plain,
        &DataRequest::Describe {
            tables: vec![],
            part: DescribePart::Tables,
        },
        &[],
        0,
    )
    .unwrap()
    .statements;
    assert!(statements.iter().all(|s| s.params.is_empty()));
}

#[test]
fn the_shared_builder_refuses_for_every_dialect_alike() {
    let field_of = |error: CoreError, name: &str| error.fields.get(name).cloned();
    // A relation past the dialect's depth, by the rule `relation`.
    let deep = plain(&DataRequest::Preview {
        table: relation(&["s", "t"]),
        columns: names(&["a"]),
        limit: 1,
    })
    .unwrap_err();
    assert_eq!(
        field_of(deep.clone(), "rule"),
        Some(Detail::text("relation"))
    );
    assert_eq!(
        field_of(deep, "most"),
        Some(Detail::Scalar(Scalar::UInt64(1)))
    );
    // A time range of no bounds writes none, and a key filter, which the
    // in-memory fallback re-checks, binds no key set; a read of no
    // columns is refused.
    let filtered = plain(&DataRequest::Scan {
        table: relation(&["t"]),
        columns: names(&["a"]),
        filters: vec![Filter::TimeRange {
            column: "a".into(),
            lower: None,
            upper: None,
        }],
        limit: None,
    })
    .unwrap();
    assert_eq!(filtered, ["SELECT `a` FROM `t`"]);
    let empty = plain(&DataRequest::Preview {
        table: relation(&["t"]),
        columns: vec![],
        limit: 1,
    })
    .unwrap_err();
    assert_eq!(field_of(empty, "field"), Some(Detail::text("columns")));
    // A sample's key outside its columns, before its seed is read.
    let key = plain(&DataRequest::SampleEntities {
        rows: None,
        table: relation(&["t"]),
        key: names(&["k"]),
        n: 1,
        seed: Scalar::Float64(1.5),
        columns: names(&["a"]),
        filters: vec![],
        key_dtype: None,
    })
    .unwrap_err();
    assert_eq!(field_of(key, "field"), Some(Detail::text("key")));
    // Each table of a describe is read through the dialect's depth first.
    let described = plain(&DataRequest::Describe {
        tables: vec![relation(&["s", "t"])],
        part: DescribePart::Columns,
    })
    .unwrap_err();
    assert_eq!(field_of(described, "field"), Some(Detail::text("tables")));
}

#[test]
fn only_postgres_normalizes_keyless_string_tie_terms() {
    let mut term = TieTerm {
        column: "body\"quoted".to_owned(),
        string_like: true,
        as_timestamp: false,
        descending: false,
        nulls_last: true,
    };
    assert_eq!(
        dialect("postgres").order_term(&term, "t.", None),
        "CAST(t.\"body\"\"quoted\" AS text) ASC NULLS LAST"
    );
    for name in ["duckdb", "sqlite", "databricks", "snowflake"] {
        let marked = dialect(name).order_term(&term, "t.", None);
        term.string_like = false;
        assert_eq!(
            marked,
            dialect(name).order_term(&term, "t.", None),
            "{name}"
        );
        term.string_like = true;
    }
    term.string_like = false;
    assert_eq!(
        dialect("postgres").order_term(&term, "t.", None),
        "t.\"body\"\"quoted\" ASC NULLS LAST"
    );
    term.string_like = true;
    term.as_timestamp = true;
    assert_eq!(
        dialect("postgres").order_term(&term, "t.", None),
        "t.\"body\"\"quoted\" ASC NULLS LAST"
    );
}

/// A table of a city's values over `customers`, its member filter a mask.
fn grouped_city(parts: &[&str]) -> Relation {
    use sdm_contract::data::{CompareOp, Grouped, GroupedSide, Masked, MemberFilter};
    let mut customers = relation(parts);
    customers.mask = Some(Box::new(Masked {
        column: "city".into(),
        columns: names(&["cid", "city", "segment", "joined"]),
        filter: MemberFilter(Filter::Compare {
            column: "segment".into(),
            op: CompareOp::Eq,
            value: Scalar::Utf8("retail".into()),
        }),
    }));
    Relation {
        group: Some(Box::new(Grouped {
            columns: names(&["city"]),
            sides: vec![GroupedSide {
                table: customers,
                columns: names(&["city"]),
            }],
            binary_order: true,
            floats: false,
        })),
        ..relation(&["__kumo_values_city"])
    }
}

/// The name parts of `customers` as the dialect `name` reads a table.
fn customers_of(name: &str) -> &'static [&'static str] {
    match name {
        "postgres" => &["public", "customers"],
        "snowflake" | "databricks" => &["db", "public", "customers"],
        _ => &["customers"],
    }
}

#[test]
fn every_dialect_builds_and_draws_a_table_of_values_in_one_statement() {
    for name in ["duckdb", "sqlite", "postgres", "snowflake", "databricks"] {
        let d = dialect(name);
        assert!(d.capabilities().grouped_relations, "{name}");
        let sample = DataRequest::SampleEntities {
            table: grouped_city(customers_of(name)),
            key: names(&["city"]),
            n: 4,
            seed: Scalar::Int64(11),
            columns: names(&["city"]),
            filters: vec![],
            key_dtype: None,
            rows: None,
        };
        let statements = sql::plan(d, &sample, &[], 0).unwrap().statements;
        let [drawn] = statements.as_slice() else {
            panic!("{name}: {statements:?}")
        };
        let text = &drawn.text;
        for part in [
            "GROUP BY",
            "ROW_NUMBER() OVER (ORDER BY",
            "CASE WHEN",
            "IS NOT NULL",
            "% 2147483647",
            "LIMIT 4",
        ] {
            assert!(text.contains(part), "{name} lacks {part}: {text}");
        }
        assert_eq!(text.contains("COLLATE \"C\""), name == "postgres", "{name}");
        // The rank is hashed at 64 bits on every dialect: Databricks'
        // ROW_NUMBER() is 32 bits and refuses the hash's first overflow.
        let rank = d.identifier("__kumo_rank");
        assert!(
            text.contains(&format!("CAST({rank} AS BIGINT)")),
            "{name} hashes the rank at its own width: {text}"
        );
    }
    // A dialect that reads no grouped relation refuses one by name.
    let scan = DataRequest::Scan {
        table: grouped_city(&["customers"]),
        columns: names(&["city"]),
        filters: vec![],
        limit: None,
    };
    assert!(plain(&scan).is_err());
}

/// Every dialect reads a table of values as the values alone, each once:
/// no count of the rows holding a value and no earliest time of them.
///
/// Assumptions:
/// - The table groups `customers.city`, read through a member filter's
///   mask, which renders a `CASE WHEN` of its own and no aggregate.
#[test]
fn every_dialect_reads_a_table_of_values_as_its_values_alone() {
    for name in ["duckdb", "sqlite", "postgres", "snowflake", "databricks"] {
        let d = dialect(name);
        let scan = DataRequest::Scan {
            table: grouped_city(customers_of(name)),
            columns: names(&["city"]),
            filters: vec![],
            limit: None,
        };
        let text = &sql::plan(d, &scan, &[], 0).unwrap().statements[0].text;
        let (value, city) = (d.identifier("__kumo_k"), d.identifier("city"));
        assert!(
            text.contains(&format!("(SELECT {value} AS {city}\nFROM (")),
            "{name}: {text}"
        );
        assert!(
            text.contains(&format!("GROUP BY {value})")),
            "{name}: {text}"
        );
        for aggregate in ["MIN(", "SUM(", "COUNT("] {
            assert!(
                !text.contains(aggregate),
                "{name} reads {aggregate}: {text}"
            );
        }
    }
}

/// `orders` timed by `YYYYMMDD` numbers of its own, and `items` timed
/// through `orders` up to `days`.
fn timed(parts: &[&str]) -> [Relation; 2] {
    use sdm_contract::data::{DerivedTimeColumn, DerivedTimeStep, TimeReading};
    let mut orders = relation(parts);
    orders.derived_time = Some(Box::new(DerivedTimeColumn {
        column: "__kumo_time".into(),
        steps: Vec::new(),
        read: "date_id".into(),
        reading: TimeReading::Yyyymmdd,
    }));
    let mut items = relation(parts);
    items.derived_time = Some(Box::new(DerivedTimeColumn {
        column: "__kumo_time".into(),
        steps: vec![
            DerivedTimeStep {
                link: "order_id".into(),
                table: relation(parts),
                key: "order_id".into(),
            },
            DerivedTimeStep {
                link: "date_id".into(),
                table: relation(parts),
                key: "date_id".into(),
            },
        ],
        read: "date".into(),
        reading: TimeReading::Time,
    }));
    [orders, items]
}

#[test]
fn every_dialect_reading_derived_times_reads_one_as_a_column_of_the_table() {
    for name in ["duckdb", "postgres", "snowflake", "databricks"] {
        let d = dialect(name);
        assert!(d.capabilities().derived_times, "{name}");
        let parts: &[&str] = match name {
            "postgres" => &["public", "t"],
            "snowflake" | "databricks" => &["db", "public", "t"],
            _ => &["t"],
        };
        let [orders, items] = timed(parts);
        for (table, parts) in [
            (orders, &["BETWEEN 10101 AND 99991231", "CASE WHEN"][..]),
            (items, &["LEFT JOIN", "GROUP BY", "MIN("][..]),
        ] {
            for request in [
                DataRequest::Scan {
                    table: table.clone(),
                    columns: names(&["id", "__kumo_time"]),
                    filters: vec![],
                    limit: None,
                },
                DataRequest::TimeBounds {
                    columns: vec![TableColumn {
                        table: table.clone(),
                        column: "__kumo_time".into(),
                    }],
                },
            ] {
                let text = &sql::plan(d, &request, &[], 0).unwrap().statements[0].text;
                let alias = d.identifier("__kumo_d0");
                let column = d.identifier("__kumo_time");
                for part in parts
                    .iter()
                    .copied()
                    .chain([&*format!("{alias}.*"), &*format!("AS {column}")])
                {
                    assert!(text.contains(part), "{name} lacks {part}: {text}");
                }
            }
        }
    }
    // A dialect that reads no derived time refuses one by name.
    let [orders, _] = timed(&["t"]);
    assert!(!dialect("sqlite").capabilities().derived_times);
    let scan = DataRequest::Scan {
        table: orders,
        columns: names(&["id"]),
        filters: vec![],
        limit: None,
    };
    assert!(sql::plan(dialect("sqlite"), &scan, &[], 0).is_err());
    assert!(plain(&scan).is_err());
}
