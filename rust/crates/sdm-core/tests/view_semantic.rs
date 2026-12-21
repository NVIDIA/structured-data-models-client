// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A Snowflake semantic view's conversion (V1 to V7) over a fake data
//! layer, the Snowflake dialect being: the layer answers the view's
//! text in Snowflake's rules (`sdm-sql`'s), and the test answers each read
//! from tables it holds, as any source answers. S5's third
//! sequence: each table is finished, its columns read, its expressions
//! sampled and its rows read, before the next table's first read.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int64Array, ListArray, RecordBatch, StringArray,
    TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::catalog::{CatalogAnswer, ViewDefinition};
use sdm_contract::data::{
    AttachmentId, DataLayer, DataRequest, DescribePart, ProviderCapabilities, ProviderChoice,
    Relation,
};
use sdm_contract::facts::PlatformFacts;
use sdm_contract::ops::{
    DescribeSource, NamedTable, Operation, OperationResult, SourceDescription, SourceSpec,
};
use sdm_contract::run::StartRun;
use sdm_contract::view::{DeclaredType, ViewKind, ViewTextAnswer, ViewTextAsk};
use sdm_contract::{CONTRACT_VERSION, CoreError, HostFacts, Scalar, Step, Unit};
use sdm_core::{
    ArrowData, Attachment, Attachments, CompositionRoot, FetchResult, UnknownZone, Zones, start,
};
use sdm_sql::view_expr::ExprDialect;
use serde_json::json;

struct NoZones;

impl Zones for NoZones {
    fn zone(&self, _: &str) -> Result<jiff::tz::TimeZone, UnknownZone> {
        Err(UnknownZone)
    }
}

/// A semantic view's two tables, `USERS` before `ORDERS`, as Snowflake
/// writes the view out: upper-case names, each column an expression.
const VIEW: &str = r#"
name: shop
tables:
  - name: USERS
    base_table: {database: DB, schema: SHOP, table: USERS}
    primary_key: {columns: [USER_ID]}
    dimensions:
      - {name: USER_ID, expr: user_id, data_type: 'NUMBER(38,0)'}
      - {name: COUNTRY, expr: country, data_type: TEXT}
  - name: ORDERS
    base_table: {database: DB, schema: SHOP, table: ORDERS}
    primary_key: {columns: [ORDER_ID]}
    dimensions:
      - {name: ORDER_ID, expr: order_id, data_type: 'NUMBER(38,0)'}
      - {name: USER_ID, expr: user_id, data_type: 'NUMBER(38,0)'}
    facts:
      - {name: PRICE_WITH_TAX, expr: price * 1.2, data_type: FLOAT}
relationships:
  - name: ORDERS_TO_USERS
    left_table: ORDERS
    right_table: USERS
    relationship_columns: [{left_column: USER_ID, right_column: USER_ID}]
"#;

/// The fake layer: Snowflake's reading of the view's text and the view's
/// definition; every other read is passed to the test as any source's
/// request, each catalog answer the test's tables' in the standard shape.
struct Fake {
    definition: String,
}

/// The test's tables' columns, by name.
fn catalogs() -> BTreeMap<String, Vec<&'static str>> {
    BTreeMap::from([
        ("USERS".to_owned(), vec!["USER_ID", "COUNTRY"]),
        (
            "ORDERS".to_owned(),
            vec!["ORDER_ID", "USER_ID", "PRICE", "TS"],
        ),
    ])
}

/// A catalog answer in the standard shape every source answers in: the
/// columns of the table asked for, and no key.
fn catalog(request: &DataRequest) -> ArrowData {
    use sdm_contract::data::catalog_columns as c;
    let DataRequest::Describe { tables, part } = request else {
        panic!("a read of no catalog");
    };
    let (fields, arrays): (Vec<Field>, Vec<ArrayRef>) = match part {
        DescribePart::Columns => {
            let table = tables[0].source.last().unwrap();
            let names = catalogs()[table].clone();
            let types: Vec<&str> = names
                .iter()
                .map(|name| {
                    if *name == "TS" {
                        "TIMESTAMP_LTZ(6)"
                    } else {
                        ""
                    }
                })
                .collect();
            let none = vec![false; names.len()];
            (
                vec![
                    Field::new(c::NAME, DataType::Utf8, false),
                    Field::new(c::TYPE, DataType::Utf8, false),
                    Field::new(c::NOT_NULL, DataType::Boolean, false),
                    Field::new(c::PRIMARY_KEY, DataType::Boolean, false),
                ],
                vec![
                    Arc::new(StringArray::from(names)),
                    Arc::new(StringArray::from(types)),
                    Arc::new(BooleanArray::from(none.clone())),
                    Arc::new(BooleanArray::from(none)),
                ],
            )
        }
        DescribePart::Keys => {
            let item = Arc::new(Field::new(c::LIST_ITEM, DataType::Utf8, true));
            (
                vec![
                    Field::new(c::KIND, DataType::Utf8, false),
                    Field::new(c::COLUMNS, DataType::List(Arc::clone(&item)), false),
                ],
                vec![
                    Arc::new(StringArray::from(Vec::<&str>::new())),
                    Arc::new(ListArray::new_null(item, 0)),
                ],
            )
        }
        // The view's definition, which the data layer reads.
        DescribePart::ViewDefinition => return ArrowData::new(Arc::new(Schema::empty()), vec![]),
        other => panic!("a read of {other:?}"),
    };
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), arrays).unwrap();
    ArrowData::new(schema, vec![batch])
}

/// The source: a Snowflake semantic view's, as its kit declares it, that
/// reads a derived relation.
fn provider() -> ProviderChoice {
    let source: sdm_sql::plan::SqlChoice = serde_json::from_value(json!({
        "provider": "sql", "dialect": "snowflake",
        "view": {"name": "DB.SHOP.SHOP_VIEW", "trust_expressions": false},
    }))
    .unwrap();
    static SPACES: std::sync::LazyLock<sdm_sql::view_expr::Spaces> =
        std::sync::LazyLock::new(|| sdm_sql::view_expr::Spaces::new(sdm_core::pql::is_space));
    let mut capabilities = sdm_sql::kit::SqlKit::new(source, Some(&SPACES))
        .unwrap()
        .capabilities()
        .unwrap();
    capabilities.derived_relations = true;
    ProviderChoice::new(capabilities)
}

impl DataLayer for Fake {
    fn read_view(
        &self,
        _: &ProviderCapabilities,
        _: &DataRequest,
        _: &[RecordBatch],
    ) -> Result<CatalogAnswer, CoreError> {
        Ok(CatalogAnswer::ViewDefinition(ViewDefinition {
            kind: ViewKind::Semantic,
            text: self.definition.clone(),
            parameters: vec![],
            located: vec![],
            columns: vec![],
        }))
    }

    fn view_kind(&self, _: &ProviderCapabilities) -> Option<ViewKind> {
        Some(ViewKind::Semantic)
    }

    fn view_text(
        &self,
        _: &ProviderCapabilities,
        ask: ViewTextAsk,
    ) -> Result<ViewTextAnswer, CoreError> {
        Ok(sdm_sql::view_expr::answer(
            ask,
            ExprDialect::Snowflake,
            &*Box::leak(Box::new(sdm_sql::view_expr::Spaces::new(
                sdm_core::pql::is_space,
            ))),
            &|_| DeclaredType::Unknown,
        ))
    }
}

fn facts() -> HostFacts {
    HostFacts {
        now: Scalar::Timestamp {
            unit: Unit::Us,
            zone: Some("UTC".into()),
            value: 0,
        },
        local_zone: None,
        zone_roots: vec![],
        platform: PlatformFacts {
            os: "linux".into(),
            strftime_pads_year: false,
        },
        date_literal_range: None,
    }
}

/// The rows of `columns` of a preview: each its name's values in the test's
/// tables, an expression's as a float.
fn rows(relation: &Relation, columns: &[String]) -> ArrowData {
    let fields: Vec<Field> = columns
        .iter()
        .map(|name| {
            let expression = relation
                .columns
                .iter()
                .any(|c| c.name == *name && c.expression.is_some());
            let data_type = match name.to_lowercase().as_str() {
                "country" => DataType::Utf8,
                "ts" | "day_ts" => DataType::Timestamp(TimeUnit::Microsecond, None),
                "user_id" | "order_id" | "age" => DataType::Int64,
                _ if expression => DataType::Float64,
                _ => DataType::Int64,
            };
            Field::new(name.clone(), data_type, true)
        })
        .collect();
    let arrays: Vec<ArrayRef> = fields
        .iter()
        .map(|field| -> ArrayRef {
            match field.data_type() {
                DataType::Utf8 => Arc::new(StringArray::from(vec!["US", "DE", "US"])),
                DataType::Float64 => Arc::new(Float64Array::from(vec![1.2, 2.4, 3.6])),
                DataType::Timestamp(..) => Arc::new(TimestampMicrosecondArray::from(vec![
                    1_704_067_200_000_000,
                    1_704_153_600_000_000,
                    1_704_240_000_000_000,
                ])),
                _ => Arc::new(Int64Array::from(vec![1, 2, 3])),
            }
        })
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), arrays).unwrap();
    ArrowData::new(schema, vec![batch])
}

/// The base table a request reads, by its last name part.
fn table_of(request: &DataRequest) -> Option<String> {
    request
        .relations()
        .first()
        .and_then(|(_, relation)| relation.source.last().cloned())
}

fn source_spec() -> SourceSpec {
    SourceSpec {
        tables: Vec::new(),
        primary_keys: BTreeMap::new(),
        time_columns: BTreeMap::new(),
        relationships: None,
    }
}

fn semantic_run(definition: &str, spec: SourceSpec) -> sdm_core::Run {
    let fake = Fake {
        definition: definition.to_owned(),
    };
    let provider = provider();
    start(
        &CompositionRoot::new(Arc::new(fake)),
        StartRun {
            contract: CONTRACT_VERSION,
            facts: facts(),
            operation: Operation::DescribeSource(DescribeSource {
                provider,
                source: AttachmentId(1),
                check_keys: false,
            }),
        },
        Attachments::from([(
            AttachmentId(1),
            Attachment::Bytes(serde_json::to_vec(&spec).unwrap()),
        )]),
        Arc::new(NoZones),
    )
    .unwrap()
}

fn describe_view(definition: &str, spec: SourceSpec) -> (SourceDescription, Vec<(String, String)>) {
    let mut run = semantic_run(definition, spec);
    let mut read: Vec<(String, String)> = Vec::new();
    let description: SourceDescription = loop {
        match run.next().unwrap() {
            Step::Done { result } => {
                let OperationResult::DescribeSource(described) = result else {
                    panic!("not a description");
                };
                let Some(Attachment::Bytes(bytes)) = run.take_attachment(described.description)
                else {
                    panic!("no description");
                };
                break serde_json::from_slice(&bytes).unwrap();
            }
            Step::Fetch { requests } => {
                for asked in requests {
                    let answer = match &asked.request {
                        DataRequest::Preview { table, columns, .. } => rows(table, columns),
                        DataRequest::Describe { .. } => catalog(&asked.request),
                        _ => ArrowData::new(Arc::new(Schema::empty()), vec![]),
                    };
                    if let Some(table) = table_of(&asked.request) {
                        read.push((table, asked.request.name().to_owned()));
                    }
                    run.submit_fetch(asked.id, FetchResult::Data(answer))
                        .unwrap();
                }
            }
            Step::CallModel(_) => panic!("a description called a model"),
        }
    };
    (description, read)
}

#[test]
fn each_table_is_finished_before_the_next_is_read() {
    let (description, read) = describe_view(VIEW, source_spec());
    // Every read of USERS before the first of ORDERS.
    let first_orders = read.iter().position(|(t, _)| t == "ORDERS").unwrap();
    assert!(
        read[first_orders..].iter().all(|(t, _)| t != "USERS"),
        "{read:?}"
    );
    // Each table: its columns, then its expressions' sample, then its rows.
    let users: Vec<&str> = read
        .iter()
        .filter(|(t, _)| t == "USERS")
        .map(|(_, r)| r.as_str())
        .collect();
    assert_eq!(users, ["describe", "describe", "preview"], "{read:?}");
    let tables: Vec<&str> = description.tables.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(tables, ["USERS", "ORDERS"]);
    assert_eq!(description.links.len(), 1, "{:?}", description.links);
    let orders = &description.tables[1];
    assert_eq!(orders.primary_key, ["ORDER_ID"]);
    assert!(orders.columns.iter().any(|c| c.name == "PRICE_WITH_TAX"));
}

#[test]
fn a_semantic_view_unquotes_its_base_table_name() {
    let definition = VIEW.replace("SHOP, table: USERS}", r#"SHOP, table: '"USERS"'}"#);
    let (description, read) = describe_view(&definition, source_spec());
    assert!(read.iter().any(|(table, _)| table == "USERS"), "{read:?}");
    assert_eq!(description.links.len(), 1);
}

/// Drives the view's description over a source that holds only the base
/// tables `held` accepts, any other name being one it does not hold: the
/// run's end and every name whose catalog was read.
fn describe_holding(
    definition: &str,
    held: impl Fn(&[String]) -> bool,
) -> (Result<(), CoreError>, Vec<Vec<String>>) {
    let mut run = semantic_run(definition, source_spec());
    let mut asked_names = Vec::new();
    loop {
        match run.next() {
            Ok(Step::Done { .. }) => return (Ok(()), asked_names),
            Ok(Step::Fetch { requests }) => {
                for asked in requests {
                    let mut missing = false;
                    if let DataRequest::Describe { tables, part } = &asked.request
                        && matches!(part, DescribePart::Columns | DescribePart::Keys)
                    {
                        asked_names.push(tables[0].source.clone());
                        missing = !held(&tables[0].source);
                    }
                    let result = if missing {
                        FetchResult::Error(
                            serde_json::from_value(json!({
                                "kind": "data_source",
                                "retryable": false,
                                "driver_message": "Object does not exist or not authorized.",
                                "facts": {"not_found": true},
                            }))
                            .unwrap(),
                        )
                    } else {
                        FetchResult::Data(match &asked.request {
                            DataRequest::Preview { table, columns, .. } => rows(table, columns),
                            DataRequest::Describe { .. } => catalog(&asked.request),
                            _ => ArrowData::new(Arc::new(Schema::empty()), vec![]),
                        })
                    };
                    run.submit_fetch(asked.id, result).unwrap();
                }
            }
            Ok(other) => panic!("an unexpected step: {other:?}"),
            Err(error) => return (Err(error), asked_names),
        }
    }
}

#[test]
fn a_quoted_semantic_view_base_table_is_not_read_in_another_case() {
    let definition = VIEW.replace("SHOP, table: USERS}", r#"SHOP, table: '"users"'}"#);
    // Only the upper-case table exists, which is another table.
    let (end, asked) = describe_holding(&definition, |name| {
        name.last().is_some_and(|table| table != "users")
    });
    assert!(end.is_err(), "{asked:?}");
    assert!(
        !asked.contains(&vec!["DB".into(), "SHOP".into(), "USERS".into()]),
        "{asked:?}"
    );
}

#[test]
fn only_the_unquoted_parts_of_a_base_table_name_are_upper_cased() {
    let definition = VIEW.replace(
        "{database: DB, schema: SHOP, table: USERS}",
        r#"{database: '"db"', schema: shop, table: users}"#,
    );
    let wanted: Vec<String> = vec!["db".into(), "SHOP".into(), "USERS".into()];
    let (end, asked) = describe_holding(&definition, |name| {
        name == wanted || name.last().is_some_and(|table| table == "ORDERS")
    });
    assert!(end.is_ok(), "{end:?} {asked:?}");
    assert!(
        asked
            .iter()
            .all(|name| name[0] != "DB" || name[2] == "ORDERS"),
        "{asked:?}"
    );
}

#[test]
fn a_semantic_table_with_no_columns_or_key_does_not_read_or_break_other_tables() {
    let definition = VIEW.replace("tables:\n", "tables:\n  - name: UNUSED\n    base_table: {database: DB, schema: SHOP, table: NEVER_READ}\n");
    let (description, read) = describe_view(
        &definition,
        SourceSpec {
            tables: vec![NamedTable {
                name: "people".into(),
                source: Relation::named("USERS"),
                columns: None,
            }],
            ..source_spec()
        },
    );
    assert_eq!(description.tables.len(), 1);
    assert_eq!(description.tables[0].name, "people");
    assert_eq!(description.tables[0].source, Relation::named("USERS"));
    assert!(!read.iter().any(|(name, _)| name == "NEVER_READ"));
}

#[test]
fn a_failed_semantic_definition_fetch_uses_its_prefetch_kind() {
    let mut run = semantic_run(VIEW, source_spec());
    let Step::Fetch { requests } = run.next().unwrap() else {
        panic!("definition was not fetched");
    };
    assert_eq!(requests.len(), 1);
    assert!(matches!(
        requests[0].request,
        DataRequest::Describe {
            part: DescribePart::ViewDefinition,
            ..
        }
    ));
    run.submit_fetch(
        requests[0].id,
        FetchResult::Error(
            serde_json::from_value(json!({
                "kind": "data_source", "retryable": false, "sqlstate": "42501",
                "driver_message": "No permission to read this semantic view"
            }))
            .unwrap(),
        ),
    )
    .unwrap();
    let error = run.next().unwrap_err();
    assert_eq!(error.sentence, sdm_contract::Sentence::ViewSemanticNotFound);
    assert_eq!(
        error.fields.get("view"),
        Some(&sdm_contract::Detail::text("DB.SHOP.SHOP_VIEW"))
    );
}

#[test]
fn semantic_models_never_infer_additional_links_from_column_names() {
    let definition = VIEW.split("relationships:").next().unwrap();
    let (description, _) = describe_view(definition, source_spec());
    assert_eq!(description.tables.len(), 2);
    assert!(description.links.is_empty(), "{:?}", description.links);
}

#[test]
fn converted_temporal_facts_reach_the_existing_zoned_window_planner() {
    let definition = VIEW.replace("relationships:\n", "    time_dimensions:\n      - {name: DAY_TS, expr: \"DATE_TRUNC('DAY', TS)\", data_type: TIMESTAMP_LTZ(6)}\nrelationships:\n");
    let (description, _) = describe_view(&definition, source_spec());
    let orders = description
        .tables
        .iter()
        .find(|t| t.name == "ORDERS")
        .unwrap();
    let time = orders.columns.iter().find(|c| c.name == "DAY_TS").unwrap();
    assert_eq!(time.declared_type.as_deref(), Some("TIMESTAMP_LTZ(6)"));
    let graph = sdm_engine::graph::Graph::new(&description).unwrap();
    let mut table = graph.table("ORDERS").unwrap().clone();
    table.source = Relation::of(vec!["DB".into(), "SHOP".into(), "ORDERS".into()]);
    let seeds = sdm_contract::data::KeySet {
        attachment: AttachmentId(9),
        columns: vec![
            sdm_contract::data::field("key", sdm_contract::ColumnType::Int64, false),
            sdm_contract::data::field("batch", sdm_contract::ColumnType::Int64, false),
            sdm_contract::data::field(
                "end",
                sdm_contract::ColumnType::Timestamp {
                    unit: Unit::Ns,
                    zone: None,
                },
                false,
            ),
        ],
    };
    let request =
        sdm_engine::sample::by_time(&table, "USER_ID", vec!["DAY_TS".into()], seeds, false)
            .unwrap();
    let DataRequest::Neighbors {
        window: Some(window),
        ..
    } = &request
    else {
        panic!("no temporal window");
    };
    assert_eq!(window.source_type.as_deref(), Some("TIMESTAMP_LTZ(6)"));
    let statements = sdm_sql::Sql::new()
        .plan(&request, &sdm_sql::plan::SqlChoice::new("snowflake"))
        .unwrap()
        .statements;
    assert!(
        statements
            .iter()
            .any(|s| s.text.contains("CONVERT_TIMEZONE('UTC'")),
        "{statements:?}"
    );
}
