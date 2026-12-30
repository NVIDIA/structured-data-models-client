// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The case loader: `contract/cases/*.json`, in the format of
//! `contract/case.schema.json` (`sdm-case/1`). Every key of the format is
//! read, an unknown one refused, so the loader cannot drift from the schema
//! the Python runner validates against: what is required is required, null
//! only where the schema takes it, and the schema's `minItems`,
//! `minProperties` and `minLength` and `expect`'s `if`/`then`/`else` held
//! (`contract/tests/malformed-cases.json` holds both loaders
//! to the same changes). Its patterns and enumerations of text (an id, a
//! slice, a seam, a path or cell, a seed's digits) are the Python
//! validator's alone.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};

/// The case format this loader reads.
pub const FORMAT: &str = "sdm-case/1";

/// One contract case.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub format: String,
    pub id: String,
    #[serde(default, deserialize_with = "present")]
    pub input_factory: Option<InputFactory>,
    pub status: Status,
    pub slice: String,
    /// The databases the case runs on when not all three (design choice
    /// 2); only beside `exclusion`, the owner's decision row.
    #[serde(default, deserialize_with = "some_databases")]
    pub databases: Option<Vec<Database>>,
    #[serde(default, deserialize_with = "some_text")]
    pub exclusion: Option<String>,
    /// The warehouse legs an S2 case runs on, and only there; never beside `databases`.
    #[serde(default, deserialize_with = "some_warehouses")]
    pub warehouses: Option<Vec<Warehouse>>,
    pub paths: Vec<String>,
    pub routes: Vec<String>,
    #[serde(default, deserialize_with = "present")]
    pub seam: Option<String>,
    pub cells: Vec<String>,
    pub input: Input,
    pub until: Until,
    #[serde(default, deserialize_with = "some_core")]
    pub core: Option<CoreInputs>,
    pub expect: Expect,
    #[serde(default, deserialize_with = "some_text")]
    pub register: Option<String>,
    #[serde(deserialize_with = "text")]
    pub why: String,
    #[serde(deserialize_with = "text")]
    pub source: String,
}

/// Large boundary inputs use explicit factories rather than stored rows.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputFactory {
    #[serde(rename = "entity_limit_100000")]
    EntityLimit100000,
    #[serde(rename = "call_limit_100")]
    CallLimit100,
    #[serde(rename = "call_limit_101")]
    CallLimit101,
    #[serde(rename = "ranking_product_100000")]
    RankingProduct100000,
    #[serde(rename = "ranking_product_100200")]
    RankingProduct100200,
    #[serde(rename = "entity_limit_100001")]
    EntityLimit100001,
    #[serde(rename = "ranking_batch_10001")]
    RankingBatch10001,
    #[serde(rename = "prediction_batch_10001")]
    PredictionBatch10001,
    #[serde(rename = "query_attachment_72082")]
    QueryAttachment72082,
}

fn expand_input_factory(case: &mut Case) -> Result<()> {
    let Some(factory) = case.input_factory.take() else {
        return Ok(());
    };
    if matches!(factory, InputFactory::QueryAttachment72082) {
        if case.id != "s0.boundary.start-past-64kb" || case.input.pql != "<generated-query>" {
            bail!("query factory requires its case id and query placeholder");
        }
        let values = ["10.0", "11.5", "13.0", "14.5"].repeat(3000).join(", ");
        case.input.pql = format!(
            "PREDICT COUNT(orders.* WHERE orders.price IN ({values}), 0, 30, days) FOR EACH users.user_id"
        );
        return Ok(());
    }
    let (id, count) = match factory {
        InputFactory::QueryAttachment72082 => unreachable!(),
        InputFactory::CallLimit100 => ("multicall.calls.100", 100),
        InputFactory::CallLimit101 => ("multicall.calls.101", 101),
        InputFactory::RankingProduct100000 => ("rank.entities-by-candidates.at", 500),
        InputFactory::RankingProduct100200 => ("rank.entities-by-candidates.over", 501),
        InputFactory::EntityLimit100000 => ("multicall.entities.100000", 100_000),
        InputFactory::EntityLimit100001 => ("multicall.entities.100001", 100_001),
        InputFactory::RankingBatch10001 => ("rank.batched", 10_001),
        InputFactory::PredictionBatch10001 => ("multicall.entities-per-call.10001", 10_001),
    };
    if case.id != id {
        bail!("boundary input factory has a different case id");
    }
    let Some(core) = case
        .core
        .as_mut()
        .and_then(|core| core.materialize.as_mut())
    else {
        bail!("boundary input factory requires core materialize inputs");
    };
    if !case.input.materialize.indices.is_empty() || !core.indices.is_empty() {
        bail!("boundary factory requires empty indices placeholders");
    }
    case.input.materialize.indices = (0..count).map(|i| Index::Integer(i.to_string())).collect();
    core.indices = (0..count)
        .map(|i| serde_json::json!({"t": "i64", "v": i.to_string()}))
        .collect();
    Ok(())
}

/// A database the corpus runs on, in the order every case runs on them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Database {
    Duckdb,
    Sqlite,
    Postgres,
}

impl Database {
    /// Every database, in order: a case without `databases` runs on each.
    pub const ALL: [Database; 3] = [Database::Duckdb, Database::Sqlite, Database::Postgres];

    /// The name the case format and the observations' keys use.
    pub fn name(self) -> &'static str {
        match self {
            Database::Duckdb => "duckdb",
            Database::Sqlite => "sqlite",
            Database::Postgres => "postgres",
        }
    }
}

/// A warehouse leg, in the order every case runs
/// on them; its observations are keyed `<case>@<leg>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Warehouse {
    DatabricksSql,
    DatabricksSpark,
    Snowflake,
    Lakebase,
}

impl Warehouse {
    /// Every warehouse leg, in order.
    pub const ALL: [Warehouse; 4] = [
        Warehouse::DatabricksSql,
        Warehouse::DatabricksSpark,
        Warehouse::Snowflake,
        Warehouse::Lakebase,
    ];

    /// The name the case format and the observations' keys use.
    pub fn name(self) -> &'static str {
        match self {
            Warehouse::DatabricksSql => "databricks-sql",
            Warehouse::DatabricksSpark => "databricks-spark",
            Warehouse::Snowflake => "snowflake",
            Warehouse::Lakebase => "lakebase",
        }
    }
}

/// The S1 cases left off the warehouse legs: the two 100,001-row batching
/// cases, as `run_python.py`'s `OFF_WAREHOUSES` lists them.
pub const OFF_WAREHOUSES: [&str; 2] = ["multicall.entities.100000", "multicall.entities.100001"];

impl Case {
    /// The databases the case runs on, in [`Database::ALL`]'s order; none
    /// for a case naming `warehouses`, which runs only there.
    pub fn databases(&self) -> Vec<Database> {
        if self.warehouses.is_some() {
            return Vec::new();
        }
        Database::ALL
            .into_iter()
            .filter(|database| {
                self.databases
                    .as_ref()
                    .is_none_or(|named| named.contains(database))
            })
            .collect()
    }

    /// The warehouse legs the case runs on, in [`Warehouse::ALL`]'s order,
    /// as `run_python.py`'s `case_warehouses` says: an S2 case's
    /// `warehouses`; an S1 case without `databases` every leg, but the
    /// batching cases of [`OFF_WAREHOUSES`]; any other none.
    pub fn warehouses(&self) -> Vec<Warehouse> {
        match &self.warehouses {
            Some(named) => Warehouse::ALL
                .into_iter()
                .filter(|leg| named.contains(leg))
                .collect(),
            None if self.slice == "S1"
                && self.databases.is_none()
                && !OFF_WAREHOUSES.contains(&self.id.as_str()) =>
            {
                Warehouse::ALL.to_vec()
            }
            None => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Acceptance,
    Diagnostic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Until {
    FromSource,
    Materialize,
    Predict,
}

/// The public call's inputs. The pure-Rust host reads `pql` for S0, and the
/// base and the setup for an operation that reads data; the
/// public call's arguments are the Python runner's.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub base: String,
    #[serde(default, deserialize_with = "some_statements")]
    pub setup: Option<Vec<String>>,
    #[serde(default, deserialize_with = "some_from_source")]
    pub from_source: Option<FromSource>,
    /// The user's edits to the schema `Schema.from_source` returned, in
    /// order, at least one; the Python runner makes them.
    #[serde(default, deserialize_with = "some_edits")]
    pub edits: Option<Vec<Edit>>,
    #[serde(deserialize_with = "text")]
    pub pql: String,
    pub materialize: Materialize,
    /// The call the scripted endpoint fails, numbered from zero in the
    /// order received (for `main`'s multi-call `predict`); a
    /// JSON integer written as one, `1.0` refused as the Python loader
    /// refuses it.
    #[serde(default, deserialize_with = "some_call")]
    pub fail_call: Option<u64>,
    /// Whether the scripted endpoint answers a classification call asking
    /// for probabilities with them (ranking cases), a JSON boolean.
    #[serde(default, deserialize_with = "present")]
    pub probabilities: Option<bool>,
    /// Whether the scripted endpoint answers a regression call asking for
    /// quantiles with them (forecast cases), a JSON boolean.
    #[serde(default, deserialize_with = "present")]
    pub quantiles: Option<bool>,
    /// The output fields `predict` asks for (the public call's
    /// `outputs=`), as written (quantile cases); absent, the
    /// model's defaults for the task.
    #[serde(default, deserialize_with = "present")]
    pub outputs: Option<Vec<String>>,
    /// Whether the scripted endpoint answers a call asking for an
    /// explanation with one (cases), a JSON boolean.
    #[serde(default, deserialize_with = "present")]
    pub explanation: Option<bool>,
    /// Whether the scripted endpoint gives each item it answers its
    /// metadata (cases), a JSON boolean.
    #[serde(default, deserialize_with = "present")]
    pub item_metadata: Option<bool>,
    /// Whether the scripted endpoint answers a call asking for embeddings
    /// with one on each item (cases), a JSON boolean.
    #[serde(default, deserialize_with = "present")]
    pub embeddings: Option<bool>,
    /// The semantic model the case's source is,
    /// only on a case naming `warehouses`.
    #[serde(default, deserialize_with = "present")]
    pub view: Option<View>,
    /// The connect path the case's connection is opened through, only on a case naming exactly its leg.
    #[serde(default, deserialize_with = "present")]
    pub connect: Option<Connect>,
    /// The one namespace part the case's source names, the other read from
    /// the session (the second early capture): only beside
    /// `warehouses` with two namespace parts, never beside `connect`.
    #[serde(default, deserialize_with = "present")]
    pub named_part: Option<NamedPart>,
    /// Statements the run sends on the warehouse leg after the case's
    /// tables are loaded, at least one; only beside `warehouses`.
    #[serde(default, deserialize_with = "some_statements")]
    pub warehouse_setup: Option<Vec<String>>,
}

/// A namespace part a source may name alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NamedPart {
    Catalog,
    Schema,
}

/// A view an S2 case's source is: its kind, its name (a placeholder the run
/// resolves, for an existing one), the YAML it is created from, and
/// `trust_expressions` as written.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct View {
    pub kind: ViewKind,
    #[serde(deserialize_with = "text")]
    pub name: String,
    #[serde(default, deserialize_with = "some_text")]
    pub yaml: Option<String>,
    #[serde(default, deserialize_with = "present")]
    pub trust_expressions: Option<bool>,
}

/// A view's kind: a Databricks metric view or a Snowflake semantic view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewKind {
    MetricView,
    SemanticView,
}

impl ViewKind {
    /// The legs that keep a view of this kind.
    pub fn legs(self) -> &'static [Warehouse] {
        match self {
            ViewKind::MetricView => &[Warehouse::DatabricksSql, Warehouse::DatabricksSpark],
            ViewKind::SemanticView => &[Warehouse::Snowflake],
        }
    }
}

/// A connect path, and the one leg it opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Connect {
    Warehouse,
    Spark,
    Snowpark,
    Lakebase,
}

impl Connect {
    /// The leg the path opens.
    pub fn leg(self) -> Warehouse {
        match self {
            Connect::Warehouse => Warehouse::DatabricksSql,
            Connect::Spark => Warehouse::DatabricksSpark,
            Connect::Snowpark => Warehouse::Snowflake,
            Connect::Lakebase => Warehouse::Lakebase,
        }
    }
}

/// Keyword arguments to `Schema.from_source`, each as the case gives it.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FromSource {
    #[serde(default, deserialize_with = "present")]
    pub tables: Option<Tables>,
    #[serde(default, deserialize_with = "present")]
    pub primary_keys: Option<serde_json::Map<String, Value>>,
    #[serde(default, deserialize_with = "present")]
    pub time_columns: Option<serde_json::Map<String, Value>>,
    /// The columns declared unique, by table.
    #[serde(default, deserialize_with = "present")]
    pub unique_columns: Option<serde_json::Map<String, Value>>,
    /// The relationships passed in.
    #[serde(default, deserialize_with = "present")]
    pub relationships: Option<Vec<Relationship>>,
}

/// Text the case format requires to hold something: a table or column
/// name of an edit or a relationship.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Name(pub String);

impl<'de> Deserialize<'de> for Name {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Name, D::Error> {
        let text = String::deserialize(deserializer)?;
        if text.is_empty() {
            return Err(D::Error::custom("a name is empty"));
        }
        Ok(Name(text))
    }
}

/// A relationship passed to `Schema.from_source`: the columns of
/// `source_table` refer to those of `target_table`, pair by pair. Read only
/// from an object ([`object_only`]), never from a list of its fields: one
/// pair as `source_column` and `target_column`, or two or more as
/// `columns`, each source column naming the target column it refers to.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(try_from = "Object")]
pub struct Relationship {
    pub source_table: Name,
    pub target_table: Name,
    /// Each source column and the target column it refers to, as written.
    pub columns: Vec<(Name, Name)>,
}

/// One edit to the schema `Schema.from_source` returned (from
/// a key, a time column, a meaning and the relationships set). Read
/// only from an object ([`object_only`]), never from a list of its fields.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(try_from = "Object")]
pub enum Edit {
    /// `schema[table].time_column = None`.
    ClearTimeColumn { table: Name },
    /// `del schema[table][column]`.
    DeleteColumn { table: Name, column: Name },
    /// `schema[table].primary_key = column`: one column, or two or more
    /// in order.
    SetPrimaryKey { table: Name, column: Vec<Name> },
    /// `schema[table].time_column = column`.
    SetTimeColumn { table: Name, column: Name },
    /// `schema[table][column].stype = stype`.
    SetStype {
        table: Name,
        column: Name,
        stype: Name,
    },
    /// `schema.relationships = [Relationship(**link) for link in...]`.
    SetRelationships { relationships: Vec<Relationship> },
}

/// A JSON object, which serde would otherwise let a struct or a tagged enum
/// read from a list of its fields; the case schema takes objects only.
#[derive(Debug, Clone, Deserialize)]
#[serde(transparent)]
pub struct Object(serde_json::Map<String, Value>);

/// What `T` reads from `object`, as the object it is.
fn object_only<T: serde::de::DeserializeOwned>(object: Object) -> Result<T, String> {
    serde_json::from_value(Value::Object(object.0)).map_err(|error| error.to_string())
}

impl TryFrom<Object> for Relationship {
    type Error = String;
    fn try_from(object: Object) -> Result<Relationship, String> {
        if !object.0.contains_key("columns") {
            return object_only::<RelationshipFields>(object).map(|f| Relationship {
                source_table: f.source_table,
                target_table: f.target_table,
                columns: vec![(f.source_column, f.target_column)],
            });
        }
        let pairs = object_only::<PairFields>(object)?;
        if pairs.columns.len() < 2 {
            return Err("a relationship's columns pair fewer than two".to_owned());
        }
        let mut columns = Vec::with_capacity(pairs.columns.len());
        for (source, target) in pairs.columns {
            let source: Name =
                serde_json::from_value(Value::String(source)).map_err(|error| error.to_string())?;
            let target: Name = serde_json::from_value(target).map_err(|error| error.to_string())?;
            columns.push((source, target));
        }
        Ok(Relationship {
            source_table: pairs.source_table,
            target_table: pairs.target_table,
            columns,
        })
    }
}

impl TryFrom<Object> for Edit {
    type Error = String;
    fn try_from(object: Object) -> Result<Edit, String> {
        object_only::<EditFields>(object).map(|edit| match edit {
            EditFields::ClearTimeColumn { table } => Edit::ClearTimeColumn { table },
            EditFields::DeleteColumn { table, column } => Edit::DeleteColumn { table, column },
            EditFields::SetPrimaryKey { table, column } => Edit::SetPrimaryKey { table, column },
            EditFields::SetTimeColumn { table, column } => Edit::SetTimeColumn { table, column },
            EditFields::SetStype {
                table,
                column,
                stype,
            } => Edit::SetStype {
                table,
                column,
                stype,
            },
            EditFields::SetRelationships { relationships } => {
                Edit::SetRelationships { relationships }
            }
        })
    }
}

/// [`Relationship`]'s fields, read from an object.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RelationshipFields {
    source_table: Name,
    source_column: Name,
    target_table: Name,
    target_column: Name,
}

/// [`Relationship`]'s fields of two or more pairs, read from an object.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairFields {
    source_table: Name,
    columns: serde_json::Map<String, Value>,
    target_table: Name,
}

/// [`Edit`]'s fields, read from an object.
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum EditFields {
    ClearTimeColumn {
        table: Name,
    },
    DeleteColumn {
        table: Name,
        column: Name,
    },
    SetPrimaryKey {
        table: Name,
        #[serde(deserialize_with = "key_columns")]
        column: Vec<Name>,
    },
    SetTimeColumn {
        table: Name,
        column: Name,
    },
    SetStype {
        table: Name,
        column: Name,
        stype: Name,
    },
    SetRelationships {
        relationships: Vec<Relationship>,
    },
}

/// A key an edit names: one column, or a list of two or more.
fn key_columns<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Name>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Key {
        One(Name),
        Several(Vec<Name>),
    }
    match Key::deserialize(deserializer)? {
        Key::One(column) => Ok(vec![column]),
        Key::Several(columns) if columns.len() >= 2 => Ok(columns),
        Key::Several(_) => Err(D::Error::custom(
            "a key as a list names fewer than two columns",
        )),
    }
}

/// An optional field the case schema does not let be null: absent is
/// `None` (`serde(default)`), and present is read as `T`, so a null is
/// refused as the Python validator refuses it, never taken for absent.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

/// Text the case schema requires to hold something (`minLength: 1`).
fn text<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let text = String::deserialize(deserializer)?;
    if text.is_empty() {
        return Err(D::Error::custom("a text the case format requires is empty"));
    }
    Ok(text)
}

/// Optional text that, when given, holds something (`minLength: 1`).
fn some_text<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    text(deserializer).map(Some)
}

/// `databases`, when given: at least one, none twice, and not all three,
/// since an exclusion leaves one out (`minItems`, `uniqueItems`,
/// `maxItems`).
fn some_databases<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<Database>>, D::Error> {
    let databases = Vec::<Database>::deserialize(deserializer)?;
    let distinct: BTreeSet<Database> = databases.iter().copied().collect();
    if databases.is_empty()
        || distinct.len() != databases.len()
        || distinct.len() == Database::ALL.len()
    {
        return Err(D::Error::custom(
            "databases is empty, names a database twice or leaves none out",
        ));
    }
    Ok(Some(databases))
}

/// `warehouses`, when given: at least one, none twice (`minItems`,
/// `uniqueItems`).
fn some_warehouses<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<Warehouse>>, D::Error> {
    let legs = Vec::<Warehouse>::deserialize(deserializer)?;
    let distinct: BTreeSet<Warehouse> = legs.iter().copied().collect();
    if legs.is_empty() || distinct.len() != legs.len() {
        return Err(D::Error::custom("warehouses is empty or names a leg twice"));
    }
    Ok(Some(legs))
}

/// `input.fail_call`, when given: a whole number from 0 to `2**64 - 1`
/// written as one; `-0`, a fraction or an exponent, `1.0` included, is
/// refused, as the Python loader refuses them (P2--1).
fn some_call<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<u64>, D::Error> {
    let raw = Box::<RawValue>::deserialize(deserializer)?;
    let text = raw.get().trim();
    if !is_integer_literal(text) || text.starts_with('-') {
        return Err(D::Error::custom(
            "fail_call is not a whole number written as one",
        ));
    }
    text.parse::<u64>()
        .map(Some)
        .map_err(|_| D::Error::custom("fail_call is not from 0 to 2**64 - 1"))
}

/// Whether `text` names a decision row, `KO<phase>-<n>`.
fn is_decision_row(text: &str) -> bool {
    let numbers = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    text.strip_prefix("KO")
        .and_then(|rest| rest.split_once('-'))
        .is_some_and(|(phase, row)| numbers(phase) && numbers(row))
}

/// `input.setup`, when given: at least one statement, none empty, as the
/// schema's `statements` says (`minItems`, `minLength`).
fn some_statements<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<String>>, D::Error> {
    let statements = Vec::<String>::deserialize(deserializer)?;
    if statements.is_empty() || statements.iter().any(String::is_empty) {
        return Err(D::Error::custom(
            "input.setup is empty or holds an empty statement",
        ));
    }
    Ok(Some(statements))
}

/// `input.from_source`, when given, names at least one argument
/// (`minProperties`).
fn some_from_source<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<FromSource>, D::Error> {
    let from_source = FromSource::deserialize(deserializer)?;
    if from_source.tables.is_none()
        && from_source.primary_keys.is_none()
        && from_source.time_columns.is_none()
        && from_source.unique_columns.is_none()
        && from_source.relationships.is_none()
    {
        return Err(D::Error::custom("input.from_source names no argument"));
    }
    Ok(Some(from_source))
}

/// `core`, when given, names at least one operation (`minProperties`).
fn some_core<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<CoreInputs>, D::Error> {
    let core = CoreInputs::deserialize(deserializer)?;
    if core.validate_query.is_none()
        && core.describe_source.is_none()
        && core.materialize.is_none()
        && core.predict.is_none()
    {
        return Err(D::Error::custom("core names no operation"));
    }
    Ok(Some(core))
}

/// A field the case schema requires and lets be null: absent is refused,
/// null is `None` (no `serde(default)`, so serde does not take a missing
/// `Option` for `None`).
fn nullable<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    Option::<T>::deserialize(deserializer)
}

/// `input.edits`, when given, holds at least one edit, as the case schema's
/// `minItems` says.
fn some_edits<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Vec<Edit>>, D::Error> {
    let edits = Vec::<Edit>::deserialize(deserializer)?;
    if edits.is_empty() {
        return Err(D::Error::custom("input.edits is empty"));
    }
    Ok(Some(edits))
}

/// `materialize.inference_config`, when given, is an object of at least one
/// key, as the case schema's `minProperties` says; what it holds is free.
fn some_options<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<serde_json::Map<String, Value>>, D::Error> {
    let options = serde_json::Map::<String, Value>::deserialize(deserializer)?;
    if options.is_empty() {
        return Err(D::Error::custom("inference_config is empty"));
    }
    Ok(Some(options))
}

/// `from_source`'s tables: a list of names, or names by alias.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Tables {
    List(Vec<Value>),
    Named(serde_json::Map<String, Value>),
}

/// Keyword arguments to `materialize`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Materialize {
    pub indices: Vec<Index>,
    #[serde(default, deserialize_with = "present")]
    pub indices_as: Option<IndicesAs>,
    /// An ISO timestamp, or `entity`: each entity at its own time.
    #[serde(default, deserialize_with = "present")]
    pub anchor_time: Option<String>,
    /// The context's anchor time, written as `anchor_time` is.
    #[serde(default, deserialize_with = "present")]
    pub context_anchor_time: Option<String>,
    /// The inference options passed, kept as written, free-form.
    #[serde(default, deserialize_with = "some_options")]
    pub inference_config: Option<serde_json::Map<String, Value>>,
    /// The rows a ranking is over, each read as an index is.
    #[serde(default, deserialize_with = "present")]
    pub candidates: Option<Vec<Index>>,
    /// A JSON integer of any size, written as one, as the case schema's
    /// `integer` and the Python loader take it; `0`, which the reference
    /// refuses, is a case's input.
    #[serde(default, deserialize_with = "present")]
    pub top_k: Option<Integer>,
    /// How many entities one call scores (`main`'s 1fc5a686), kept
    /// as written, whatever JSON scalar it is, so a value the reference
    /// refuses is the case's input.
    #[serde(default, deserialize_with = "present")]
    pub rows_per_call: Option<Written>,
    /// The most groups a request for each value of a column predicts
    /// for, kept as written as `rows_per_call` is.
    #[serde(default, deserialize_with = "present")]
    pub max_groups: Option<Written>,
    /// How many past steps of the target are added as lagged features
    ///, kept as written, whatever JSON scalar it is, as
    /// `rows_per_call` is, so a value the reference refuses is the case's
    /// input.
    #[serde(default, deserialize_with = "present")]
    pub lag_timesteps: Option<Written>,
    /// The sampling options, each kept as the text the case wrote,
    /// any JSON value, `null` included (`Some(AsWritten("null"))`, the
    /// public call's `None`: an unseeded sample for `random_seed`), so a
    /// value the reference refuses is the case's input and no number of
    /// any size passes through a double; absent, `None`.
    #[serde(default, deserialize_with = "present")]
    pub random_seed: Option<AsWritten>,
    #[serde(default, deserialize_with = "present")]
    pub num_hops: Option<AsWritten>,
    #[serde(default, deserialize_with = "present")]
    pub num_neighbors: Option<AsWritten>,
    #[serde(default, deserialize_with = "present")]
    pub max_pq_iterations: Option<AsWritten>,
    #[serde(default, deserialize_with = "present")]
    pub use_prediction_time: Option<AsWritten>,
    #[serde(default, deserialize_with = "present")]
    pub return_embeddings: Option<AsWritten>,
    #[serde(default, deserialize_with = "present")]
    pub exclude_cols_dict: Option<AsWritten>,
    /// The most context examples materialize takes, kept as written as `rows_per_call` is: any JSON scalar but
    /// `null`.
    #[serde(default, deserialize_with = "present")]
    pub num_context_samples: Option<Written>,
    /// Option values the case format writes none of, passed as given: a
    /// test gives them here.
    #[serde(skip)]
    pub values: serde_json::Map<String, Value>,
}

/// Any JSON value, `null`, a list and an object included, kept as the
/// exact text the case wrote (whitespace around it trimmed): a number of
/// any size or form, nested or not, passes through nothing that would
/// change it (sampling options).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsWritten(pub String);

impl<'de> Deserialize<'de> for AsWritten {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<AsWritten, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        Ok(AsWritten(raw.get().trim().to_owned()))
    }
}

/// A JSON scalar other than `null` (a number, a bool or a string), kept as
/// the text the case wrote: a number of any size or form passes through
/// nothing that would change it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written(pub String);

impl<'de> Deserialize<'de> for Written {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Written, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        let text = raw.get().trim();
        match text.as_bytes().first() {
            Some(b'"' | b'-' | b'0'..=b'9') => Ok(Written(text.to_owned())),
            _ if text == "true" || text == "false" => Ok(Written(text.to_owned())),
            _ => Err(D::Error::custom("not a number, a bool or a string")),
        }
    }
}

/// One entity key: a JSON integer literal of any size, kept as its
/// digits, or text. A number with a fraction or an exponent, `1.0`
/// included, is refused, as the Python loader refuses it; nothing passes
/// through a double.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Index {
    Integer(String),
    Text(String),
}

/// Whether `text` is a JSON integer literal: `-?(0|[1-9][0-9]*)`.
fn is_integer_literal(text: &str) -> bool {
    let digits = text.strip_prefix('-').unwrap_or(text);
    !digits.is_empty()
        && digits.bytes().all(|byte| byte.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'))
}

impl<'de> Deserialize<'de> for Index {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Index, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        let text = raw.get().trim();
        if text.starts_with('"') {
            serde_json::from_str(text)
                .map(Index::Text)
                .map_err(D::Error::custom)
        } else if is_integer_literal(text) {
            Ok(Index::Integer(text.to_string()))
        } else {
            Err(D::Error::custom(
                "an index is a JSON integer literal or a string",
            ))
        }
    }
}

/// A JSON integer literal of any size, kept as its digits: a number with a
/// fraction or an exponent, `3.0` included, is refused, and nothing passes
/// through a fixed width.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Integer(pub String);

impl<'de> Deserialize<'de> for Integer {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Integer, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        let text = raw.get().trim();
        if is_integer_literal(text) {
            Ok(Integer(text.to_owned()))
        } else {
            Err(D::Error::custom("not a JSON integer literal"))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndicesAs {
    Decimal,
}

/// The core operations a case's call starts, with what the host passes.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoreInputs {
    #[serde(default, deserialize_with = "present")]
    pub validate_query: Option<ValidateQueryInput>,
    #[serde(default, deserialize_with = "present")]
    pub describe_source: Option<DescribeSourceInput>,
    #[serde(default, deserialize_with = "present")]
    pub materialize: Option<MaterializeInput>,
    #[serde(default, deserialize_with = "present")]
    pub predict: Option<PredictInput>,
}

/// `predict`'s input beside the request state, which is `materialize`'s
/// answer, handed back as the host held it: the model the call goes to.
/// The request id is the host's to draw .
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictInput {
    pub model: String,
}

/// `materialize`'s inputs beside the query text, which is `input.pql`,
/// kept as written: the provider, the entities to predict for (each a
/// contract scalar, one Arrow column), the anchor time (a contract `ts`
/// scalar or null) and the seed (the contract's signed hexadecimal text, or
/// null for the default). Not the schema it samples: that is the
/// description `describe_source` answered, with `input.edits` made, and a
/// case naming one is refused (`deny_unknown_fields`; the
/// rust-host journey guard).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterializeInput {
    pub provider: Value,
    /// None at all is a call the core refuses, as the reference does
    /// (`empty.indices`), which this host carries.
    pub indices: Vec<Value>,
    pub anchor_time: Value,
    /// Required, and null for the default.
    #[serde(deserialize_with = "nullable")]
    pub seed: Option<String>,
    /// The indices as tuples, for an entity of several columns: the case
    /// format writes none, so a test gives them here, in place of
    /// `indices`.
    #[serde(skip)]
    pub tuples: Option<arrow_array::ArrayRef>,
}

/// `describe_source`'s inputs, kept as written: the provider, the source's
/// tables and overrides (the contract's `SourceSpec`) and whether keys are
/// checked. The data are the case's base and setup.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescribeSourceInput {
    pub provider: Value,
    pub source: Value,
    pub check_keys: bool,
}

/// `validate_query`'s inputs beside the query text, which is `input.pql`:
/// kept as written, so an observation records exactly what the case gave.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValidateQueryInput {
    pub profile: Value,
    pub schema: Value,
}

/// The reference's outcome. As the schema's `if`/`then`/`else` says, a
/// refusal names its error and its code (null for an error without one),
/// and a success names none of error, code and message.
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "ExpectFields")]
pub struct Expect {
    pub outcome: String,
    pub stage: String,
    pub error: Option<String>,
    pub code: Option<String>,
    pub message: Option<String>,
    pub today: Option<String>,
}

/// [`Expect`]'s fields as written: `code` is `None` when absent and
/// `Some(None)` when null, which the schema tells apart.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpectFields {
    outcome: String,
    stage: String,
    #[serde(default, deserialize_with = "present")]
    error: Option<String>,
    #[serde(default, deserialize_with = "present")]
    code: Option<Option<String>>,
    #[serde(default, deserialize_with = "present")]
    message: Option<String>,
    #[serde(default, deserialize_with = "present")]
    today: Option<String>,
}

impl TryFrom<ExpectFields> for Expect {
    type Error = String;
    fn try_from(fields: ExpectFields) -> Result<Expect, String> {
        if fields.outcome == "refusal" {
            if fields.error.is_none() || fields.code.is_none() {
                return Err("a refusal names its error and its code".into());
            }
        } else if fields.error.is_some() || fields.code.is_some() || fields.message.is_some() {
            return Err("a success names no error, code or message".into());
        }
        Ok(Expect {
            outcome: fields.outcome,
            stage: fields.stage,
            error: fields.error,
            code: fields.code.flatten(),
            message: fields.message,
            today: fields.today,
        })
    }
}

/// What the case format holds of a case's warehouse fields beyond each
/// field's own reading, as `run_python.py`'s
/// schema and `warehouse_problem` hold it: `warehouses` only on an S2 case,
/// which must name them, and never beside `databases`; `input.view` and
/// `input.connect` only beside `warehouses`; a view's kind kept on every
/// leg named; a connect path's case naming exactly its leg.
fn warehouse_problem(case: &Case) -> Option<String> {
    let s2 = case.slice == "S2";
    match &case.warehouses {
        Some(_) if !s2 => return Some("warehouses on a case that is not S2".into()),
        Some(_) if case.databases.is_some() || case.exclusion.is_some() => {
            return Some("warehouses beside databases".into());
        }
        None if s2 => return Some("an S2 case names no warehouses".into()),
        _ => {}
    }
    let legs = case.warehouses.as_deref();
    let input = &case.input;
    if (input.view.is_some() || input.connect.is_some()) && legs.is_none() {
        return Some("input.view and input.connect need warehouses".into());
    }
    if let (Some(view), Some(legs)) = (&input.view, legs)
        && legs.iter().any(|leg| !view.kind.legs().contains(leg))
    {
        return Some("input.view's kind is not kept on every leg named".into());
    }
    if let (Some(connect), Some(legs)) = (input.connect, legs)
        && legs != [connect.leg()]
    {
        return Some(format!(
            "input.connect runs on {} alone",
            connect.leg().name()
        ));
    }
    if input.warehouse_setup.is_some() && legs.is_none() {
        return Some("input.warehouse_setup needs warehouses".into());
    }
    if input.named_part.is_some() {
        match legs {
            None => return Some("input.named_part needs warehouses".into()),
            Some(_) if input.connect.is_some() => {
                return Some("input.named_part beside input.connect".into());
            }
            Some(legs) if legs.contains(&Warehouse::Lakebase) => {
                return Some("input.named_part on lakebase, whose source names one part".into());
            }
            Some(_) => {}
        }
    }
    None
}

/// A case with the SHA-256 of its file's bytes.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub case: Case,
    pub digest: String,
}

/// The SHA-256 of `bytes`, as lowercase hexadecimal.
pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn json_files(directory: &Path, found: &mut Vec<PathBuf>) -> Result<()> {
    let entries =
        std::fs::read_dir(directory).with_context(|| format!("reading {}", directory.display()))?;
    for entry in entries {
        let path = entry?.path();
        if path.is_dir() {
            json_files(&path, found)?;
        } else if path
            .extension()
            .is_some_and(|extension| extension == "json")
        {
            found.push(path);
        }
    }
    Ok(())
}

/// The cases named that run on `database`, each read whole as [`load`]
/// reads it (a malformed case still fails the load): a case naming only
/// warehouse legs (`warehouses`) is simply not one
/// of a database's cases, so a walker over every case on DuckDB selects
/// with this rather than skipping.
pub fn load_for(paths: &[PathBuf], database: Database) -> Result<Vec<Loaded>> {
    Ok(load(paths)?
        .into_iter()
        .filter(|each| each.case.databases().contains(&database))
        .collect())
}

/// The case files named, a directory standing for every `*.json` under it,
/// in path order.
pub fn case_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut found = Vec::new();
            json_files(path, &mut found)?;
            found.sort();
            files.extend(found);
        } else {
            files.push(path.clone());
        }
    }
    Ok(files)
}

/// Every case named, each read whole, its ids unique. The error names the
/// file and the position, never a value read.
pub fn load(paths: &[PathBuf]) -> Result<Vec<Loaded>> {
    let mut loaded = Vec::new();
    let mut ids = BTreeSet::new();
    for path in case_files(paths)? {
        let name = path.display().to_string();
        let bytes = std::fs::read(&path).with_context(|| format!("reading {name}"))?;
        let mut case: Case = serde_json::from_slice(&bytes).map_err(|error| {
            anyhow::anyhow!(
                "{name}: not a case (line {}, column {})",
                error.line(),
                error.column()
            )
        })?;
        expand_input_factory(&mut case).with_context(|| format!("{name}: not a case"))?;
        if case.format != FORMAT {
            bail!("{name}: not {FORMAT}");
        }
        // `dependentRequired`: a case leaves a database out only under the
        // owner's exclusion, and an exclusion only leaves one out.
        if case.databases.is_some() != case.exclusion.is_some() {
            bail!("{name}: not a case: databases and exclusion come together");
        }
        if case
            .exclusion
            .as_deref()
            .is_some_and(|row| !is_decision_row(row))
        {
            bail!("{name}: not a case: exclusion is not a decision row");
        }
        if let Some(problem) = warehouse_problem(&case) {
            bail!("{name}: not a case: {problem}");
        }
        if !ids.insert(case.id.clone()) {
            bail!("{name}: case id {} repeats", case.id);
        }
        loaded.push(Loaded {
            case,
            digest: sha256(&bytes),
        });
    }
    Ok(loaded)
}

#[cfg(test)]
mod load_for_tests {
    use super::*;

    #[test]
    fn large_query_factory_preserves_attachment_input() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../contract/cases/s0/s0.boundary.start-past-64kb.json");
        let bytes = std::fs::read(&path).unwrap();
        let loaded = load(&[path]).unwrap().remove(0);
        assert_eq!(loaded.digest, sha256(&bytes));
        assert!(loaded.case.input_factory.is_none());
        assert_eq!(loaded.case.input.pql.len(), 72_082);
        assert_eq!(
            sha256(loaded.case.input.pql.as_bytes()),
            "0e3bf299f1381fdd40d7bd7701fe49120c30da2a8f64933b7ab2567786424e8d"
        );
        for field in ["id", "pql"] {
            let mut case: Case = serde_json::from_slice(&bytes).unwrap();
            if field == "id" {
                case.id = "other".into();
            } else {
                case.input.pql = "supplied query".into();
            }
            assert!(expand_input_factory(&mut case).is_err());
        }
    }

    #[test]
    fn entity_limit_factories_expand_exact_public_and_core_keys() {
        let contract = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../contract");
        for (id, count) in [
            ("multicall.entities.100000", 100_000),
            ("multicall.calls.100", 100),
            ("multicall.calls.101", 101),
            ("rank.entities-by-candidates.at", 500),
            ("rank.entities-by-candidates.over", 501),
            ("multicall.entities.100001", 100_001),
            ("rank.batched", 10_001),
            ("multicall.entities-per-call.10001", 10_001),
        ] {
            let path = contract.join(format!("cases/s1/{id}.json"));
            let bytes = std::fs::read(&path).unwrap();
            let loaded = load(&[path]).unwrap().remove(0);
            assert_eq!(loaded.digest, sha256(&bytes));
            assert!(loaded.case.input_factory.is_none());
            let core = loaded.case.core.unwrap().materialize.unwrap();
            assert_eq!(core.indices.len(), count);
            assert_eq!(loaded.case.input.materialize.indices.len(), count);
            for (i, (public, core)) in loaded
                .case
                .input
                .materialize
                .indices
                .iter()
                .zip(core.indices)
                .enumerate()
            {
                assert_eq!(*public, Index::Integer(i.to_string()));
                assert_eq!(core, serde_json::json!({"t": "i64", "v": i.to_string()}));
            }
        }
    }

    #[test]
    fn entity_limit_factories_reject_unknown_names_ids_and_supplied_indices() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../contract/cases/s1/multicall.entities.100000.json");
        let original = std::fs::read_to_string(path).unwrap();
        let unknown = original.replace("entity_limit_100000", "unknown");
        assert!(serde_json::from_str::<Case>(&unknown).is_err());
        let mut case: Case = serde_json::from_str(&original).unwrap();
        case.id = "other".into();
        assert!(expand_input_factory(&mut case).is_err());
        let mut case: Case = serde_json::from_str(&original).unwrap();
        case.input
            .materialize
            .indices
            .push(Index::Integer("0".into()));
        assert!(expand_input_factory(&mut case).is_err());
        let mut case: Case = serde_json::from_str(&original).unwrap();
        case.core
            .as_mut()
            .unwrap()
            .materialize
            .as_mut()
            .unwrap()
            .indices
            .push(serde_json::json!({"t": "i64", "v": "0"}));
        assert!(expand_input_factory(&mut case).is_err());
    }

    #[test]
    fn a_warehouse_only_case_is_no_duckdb_case_and_still_loads() {
        let contract = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../contract");
        let vectors: Value = serde_json::from_slice(
            &std::fs::read(contract.join("tests/case-format-vectors.json")).unwrap(),
        )
        .unwrap();
        let directory =
            std::env::temp_dir().join(format!("warehouse-case-load-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let s2 = directory.join("s2.json");
        std::fs::write(&s2, serde_json::to_vec(&vectors["case"]).unwrap()).unwrap();
        let s1 = contract.join("cases/s1/base.binary.json");
        let paths = [s2.clone(), s1];
        let all: Vec<String> = load(&paths)
            .unwrap()
            .into_iter()
            .map(|each| each.case.id)
            .collect();
        let duckdb: Vec<String> = load_for(&paths, Database::Duckdb)
            .unwrap()
            .into_iter()
            .map(|each| each.case.id)
            .collect();
        std::fs::remove_file(&s2).unwrap();
        std::fs::remove_dir(&directory).unwrap();
        assert_eq!(all, ["t32.format.s2", "base.binary"]);
        assert_eq!(duckdb, ["base.binary"]);
    }
}
