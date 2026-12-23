// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one SQL builder (design fix E): every statement shape the
//! dialects share, written once over [`SqlDialect`], and the one lookup of
//! a dialect by its name ([`dialect`]).
//!
//! A dialect (`duckdb.rs`, `sqlite.rs`, `postgres.rs`) implements the
//! trait, and holds only what differs: its name and capabilities, its
//! quoting, the name parts a relation takes and whether its source reads
//! under a namespace, how a key set is named, bound and joined (written as
//! JSON text where the statement reads it so, [`crate::key_text`]), how a
//! time is cast, the seeded sample, the per-seed neighbor read and the key
//! lookup, its catalog statements and the reading of their answers, and
//! the quirks the core asks of a provider. A warehouse dialect (
//! onward) plugs in the same way: one more `impl SqlDialect` and one more
//! entry in [`DIALECTS`].
//!
//! Everything here renders text the dialects rendered before the trait,
//! byte for byte: the goldens and `tests/dialect_matrix.rs` hold it.

use std::collections::BTreeSet;

use crate::plan::{
    Dialect, SqlParam, SqlPlan, SqlResultConversion, SqlStatement, SqlTimestampKind,
};
use arrow_array::RecordBatch;
use sdm_contract::catalog::CatalogAnswer;
use sdm_contract::data::{
    BATCH_COLUMN, Columns, DataRequest, DerivedTimeColumn, DescribePart, ExpectedSchema,
    FailureFacts, Filter, Grouped, KeySet, Masked, Membership, MembershipStep, OptionalRequest,
    ProviderCapabilities, ProviderError, Relation, RelationColumn, SEED_BATCH, TableColumn,
    TableKey, TieBreak, TieTerm, TimeReading, Window, refuse_derived, refuse_relation, refused,
    seed_key_columns,
};

use sdm_contract::ops::Dtype;
use sdm_contract::{CoreError, Detail, Scalar, Sentence};

use crate::{databricks, duckdb, postgres, quote, snowflake, sqlite};

/// Renders only the explicit caller-authored bound variant as query code.
/// Numeric variants are validated by DataRequest::check before rendering.
pub(crate) fn neighbor_limit(
    limit: &sdm_contract::data::NeighborLimit,
) -> std::borrow::Cow<'_, str> {
    use sdm_contract::data::NeighborLimit;
    match limit {
        NeighborLimit::Unsigned(value) => value.to_string().into(),
        NeighborLimit::Negative { value } => value.as_str().into(),
        NeighborLimit::Expression { text } => text.as_str().into(),
    }
}

/// The dialects this build renders, in the order `PROVIDERS` names them.
pub(crate) static DIALECTS: &[&dyn SqlDialect] = &[
    &duckdb::Duckdb,
    &sqlite::Sqlite,
    &postgres::Postgres,
    &databricks::Databricks,
    &snowflake::Snowflake,
];

/// How a dialect's source compares the names of its namespace and
/// relations (design fix C): as written, or without regard to case (Unity
/// Catalog's, which stores them in lower case). Snowflake compares a
/// quoted name as written, and every name is quoted; which spellings of a
/// name its catalog read tries is [`SqlDialect::spellings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NameCase {
    AsWritten,
    Insensitive,
}

/// The dialect of `name`, if this build renders it.
pub(crate) fn dialect(name: &str) -> Option<&'static dyn SqlDialect> {
    DIALECTS.iter().copied().find(|d| d.name() == name)
}

/// The optional requests the shared builder renders, each a dialect's
/// capability.
const RENDERED: &[OptionalRequest] = &[
    OptionalRequest::CountRows,
    OptionalRequest::Preview,
    OptionalRequest::KeyCounts,
    OptionalRequest::TimeBounds,
    OptionalRequest::ColumnRanges,
    OptionalRequest::RepeatedKey,
    OptionalRequest::SampleEntities,
    OptionalRequest::Neighbors,
    OptionalRequest::Lookup,
];

/// [`RENDERED`], as a dialect declares it.
pub(crate) fn rendered() -> BTreeSet<OptionalRequest> {
    RENDERED.iter().copied().collect()
}

/// What a SQL dialect says for itself: the hooks the shared builder
/// ([`plan`]) renders each statement through. The required ones are what
/// no two dialects write alike; each provided one is what most write
/// alike, overridden where one does not.
pub(crate) trait SqlDialect: Sync {
    // --- name and capabilities -------------------------------------------

    /// The dialect's name on the wire.
    fn name(&self) -> &'static str;

    /// A lossless integer encoding of the timestamp meaning selected
    /// from warehouse metadata; only supporting dialects supply one.
    fn timestamp_micros(&self, _value: &str, _kind: SqlTimestampKind) -> Option<String> {
        None
    }

    /// What a source of this dialect answers through this layer.
    fn capabilities(&self) -> ProviderCapabilities;

    /// `value` as a literal a value filter compares with, or none where
    /// the dialect does not write it (the comparison is then left out,
    /// [`value_condition`]): by default [`plain_literal`] with text quoted
    /// as DuckDB and SQLite read it ([`quote::text`]).
    fn value_literal(&self, value: &Scalar) -> Option<String> {
        plain_literal(value, quote::text)
    }

    /// A time bound a `has_rows` filter compares a time column with, or
    /// none where the dialect writes none (the filter is then left out):
    /// by default a `TIMESTAMP` literal ([`timestamp_literal`]).
    fn time_literal(&self, value: &Scalar) -> Option<String> {
        timestamp_literal(value)
    }

    // --- quoting, depths and namespace -------------------------------------

    /// The most name parts a relation takes.
    fn most_parts(&self) -> usize;

    /// `name` as an identifier: in double quotes, each one in it doubled.
    fn identifier(&self, name: &str) -> String {
        quote::identifier(name)
    }

    /// How many namespace parts a source of this dialect takes, outermost
    /// first (design fix C), apart from the parts a relation may have
    /// ([`SqlDialect::most_parts`]): DuckDB and SQLite none, Postgres a
    /// schema, Databricks a catalog and a schema. Each relation of one part
    /// is read under the provider's namespace (contract v28), and the
    /// namespace handed to [`SqlDialect::describe`]; a namespace of more
    /// parts is refused by name.
    fn namespace_depth(&self) -> usize {
        0
    }

    /// Whether the source's every namespace part is read before any table
    /// (design fix C): the parts the provider leaves to the connection, a
    /// leading one included, read once as the session's current ones, so
    /// each relation is read under the full namespace, as the reference
    /// reads a Databricks source (`current_catalog`, `current_schema`)
    /// and as its catalog names a table a foreign key refers to. `false`,
    /// the default: a relation of fewer parts is read in the connection's
    /// current ones.
    fn settles_namespace(&self) -> bool {
        false
    }

    /// Settle a namespace from the catalog answer. Most namespace reads
    /// already resolve and align all supplied parts, so their full answer
    /// is retained. A dialect returning raw session parts overlays its
    /// supplied parts here instead.
    fn settled_namespace(&self, _given: &[Option<String>], resolved: Vec<String>) -> Vec<String> {
        resolved
    }

    /// The refusal of `relation` where it names fewer parts than the
    /// dialect reads every relation in: none by default, a relation of
    /// fewer parts read where the connection finds it.
    fn unqualified(&self, _relation: &Relation) -> Option<CoreError> {
        None
    }

    /// How the source compares names (design fix C): as written.
    fn name_case(&self) -> NameCase {
        NameCase::AsWritten
    }

    /// The dialect a semantic model's expressions are checked in, where
    /// this dialect reads semantic models; `None`, the default: it
    /// reads none, and each question of one is refused by name.
    fn expr_dialect(&self) -> Option<crate::view_expr::ExprDialect> {
        None
    }

    /// The semantic model kind this dialect reads, before its definition.
    fn view_kind(&self) -> Option<sdm_contract::view::ViewKind> {
        None
    }

    /// A semantic model's declared column type read by the dialect's type
    /// map; unknown, the default, left to the sampled values.
    fn declared_type(&self, _data_type: &str) -> sdm_contract::view::DeclaredType {
        sdm_contract::view::DeclaredType::Unknown
    }

    /// A semantic model's definition read (`DescribePart::ViewDefinition`),
    /// its text read by `spaces`; refused by name, the default, by a
    /// dialect that reads none.
    fn read_view(
        &self,
        _request: &DataRequest,
        _batches: &[RecordBatch],
        _spaces: &crate::view_expr::Spaces,
    ) -> Result<CatalogAnswer, CoreError> {
        Err(sdm_contract::data::views_unread())
    }

    /// A subquery as a `FROM` names it where nothing aliases it: as it is,
    /// unless the dialect needs an alias for it.
    fn subquery(&self, _request: &DataRequest, text: String) -> String {
        text
    }

    /// A value column, `column` (rendered), as a draw of values orders it:
    /// by its bytes where `text`, as the engine's row format orders text.
    fn binary_order(&self, column: &str, _text: bool) -> String {
        column.to_owned()
    }

    /// The latest time a grouped relation's size counts, `nanos`, as a
    /// literal its time column compares with; `stored`, one value of that
    /// column as the source stores it, for a source comparing stored text.
    fn cutoff_literal(&self, nanos: i64, _stored: Option<&str>) -> Option<String> {
        self.time_literal(&Scalar::Timestamp {
            unit: sdm_contract::Unit::Ns,
            zone: None,
            value: nanos,
        })
    }

    /// Provider-specific projection constraints, before rendering any SQL.
    fn validate_projection(&self, _relation: &Relation) -> Result<(), CoreError> {
        Ok(())
    }

    /// A derived relation's `FROM` (contract v28), `source` the rendering
    /// of the relation it reads; `None` for a dialect that reads none, where
    /// a derived relation is refused by name (`derived_relations` is false
    /// in its capabilities).
    fn derived(
        &self,
        _request: &DataRequest,
        _relation: &Relation,
        _source: &str,
    ) -> Option<String> {
        None
    }

    /// A physical-source SQL projection, used by dialects with ordinary subqueries.
    /// Expressions stay in the provider dialect; names are always quoted.
    fn projected(&self, relation: &Relation, source: &str) -> String {
        if relation.found {
            return source.to_owned();
        }
        let columns = if relation.columns.is_empty() {
            "*".to_owned()
        } else {
            relation
                .columns
                .iter()
                .map(|column| {
                    let value = match (&column.column, &column.expression) {
                        (Some(name), _) => self.identifier(name),
                        (_, Some(expression)) => format!("({expression})"),
                        _ => String::new(), // contract validation rejects this shape
                    };
                    format!("{value} AS {}", self.identifier(&column.name))
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let filter = relation
            .filter
            .as_ref()
            .map(|value| format!(" WHERE ({value})"))
            .unwrap_or_default();
        format!("(SELECT {columns} FROM {source}{filter})")
    }

    // --- key sets: names, binding and joins --------------------------------

    /// The name a statement answering `request`, which joins `table`,
    /// reads its key set by, never one `table`'s own name would meet in
    /// the dialect's case rules.
    fn seeds_for(&self, request: &DataRequest, table: &Relation) -> String;

    /// The key set's relation as a statement's `FROM` names it.
    fn seeds_relation(&self, name: &str) -> String {
        self.identifier(name)
    }

    /// What the statement opens with to bind its key set, with its trailing
    /// line break; nothing where the provider binds the key set as a
    /// relation of its own.
    fn seeds_prelude(&self, _read: &SeedRead<'_>) -> Result<String, CoreError> {
        Ok(String::new())
    }

    /// The condition of one key column, `key` (rendered), on its seed
    /// column, `seed` (rendered, the column `seed_column` of the key set),
    /// compared by `op`.
    fn key_equals(
        &self,
        _read: &SeedRead<'_>,
        key: &str,
        _seed_column: &str,
        seed: &str,
        op: &str,
    ) -> String {
        format!("{key} {op} {seed}")
    }

    /// A window bound, the key set's column `seed_column`, as the window's
    /// column is compared with it.
    fn window_bound(&self, _seeds: &KeySet, seed_column: &str) -> String {
        format!("s.{}", self.identifier(seed_column))
    }

    // --- casts ----------------------------------------------------------------

    /// `value`, a rendered column, as the dialect compares and orders a
    /// time: the column itself, unless the dialect casts it.
    fn as_time(&self, value: &str) -> String {
        value.to_owned()
    }

    // --- derived times (`Relation::derived_time`) -------------------------------

    /// `a` divided by `b`, both whole numbers of no sign, as a whole number.
    fn whole_div(&self, a: &str, b: &str) -> String {
        format!("({a} / {b})")
    }

    /// The date of year `year`, month `month` (both integers naming
    /// one), day 1.
    fn first_of_month(&self, year: &str, month: &str) -> String {
        format!("make_date({year}, {month}, 1)")
    }

    /// `date` plus `days`, an integer, a date.
    fn plus_days(&self, date: &str, days: &str) -> String {
        format!("({date} + {days})")
    }

    /// How many days `date`'s month has.
    fn month_days(&self, date: &str) -> String {
        format!("EXTRACT(DAY FROM ({date} + INTERVAL '1 month' - INTERVAL '1 day'))")
    }

    /// `value`, a whole number written `YYYYMMDD` within 10101 and
    /// 99991231, as the date it names, null where it names none, where the
    /// dialect writes it more cheaply than [`yyyymmdd_date`] does; none, the
    /// default, reads it so.
    fn named_date(&self, _value: &str) -> Option<String> {
        None
    }

    // --- statement shapes that differ -------------------------------------------

    /// The row count of `table` (rendered) where `filtered` holds (the
    /// `WHERE` clause, opened by a space, or nothing): its one column named
    /// `rows`, unless the dialect writes the reference's own statement.
    fn count_rows(&self, table: &str, filtered: &str) -> String {
        format!(
            "SELECT COUNT(*) AS {} FROM {table}{filtered}",
            self.identifier("rows")
        )
    }

    /// What follows a preview's `FROM` before its `LIMIT`: nothing, unless
    /// the dialect reads the first rows in an order of its own.
    fn preview_order(&self) -> &'static str {
        ""
    }

    /// The distinct values of a key of several columns, `quoted`, among the
    /// rows of `table` holding all of it: a row of several values counted
    /// distinct where every part is present.
    fn distinct_keys(&self, quoted: &[String], _table: &str) -> String {
        format!(
            "COUNT(DISTINCT ({})) FILTER (WHERE {})",
            quoted.join(", "),
            present(quoted)
        )
    }

    /// One `SELECT` of the time bounds: the quoted column `time` of `table`, labelled by its `position`.
    fn time_bounds_select(&self, position: usize, time: &str, table: &str) -> String {
        let time = self.as_time(time);
        format!(
            "SELECT\n  {position} as table_index,\n  MIN({time}) as min_date,\n  MAX({time}) as max_date\nFROM {table}"
        )
    }

    /// One term of a neighbor order, its column under `alias`; `windowed`
    /// names the window's column, if any. Its null order written out.
    fn order_term(&self, term: &TieTerm, alias: &str, _windowed: Option<&str>) -> String {
        let column = format!("{alias}{}", self.identifier(&term.column));
        let value = if term.as_timestamp {
            self.as_time(&column)
        } else {
            column
        };
        format!(
            "{value} {} {}",
            if term.descending { "DESC" } else { "ASC" },
            if term.nulls_last {
                "NULLS LAST"
            } else {
                "NULLS FIRST"
            }
        )
    }

    /// A sample's seed as the dialect takes it, or its refusal.
    fn sample_seed(&self, request: &DataRequest, seed: &Scalar) -> Result<i128, CoreError>;

    /// The seeded sample's statements, the sample last.
    fn sample(&self, sample: &Sample<'_>) -> Vec<String>;

    /// A total order independent of storage order. The original keys break hash ties.
    fn inference_order(&self, keys: &str, seed: u64) -> String {
        format!("HASH({seed}, {keys}), {keys}")
    }

    /// Whether an accepted negative LIMIT leaves the row count unbounded.
    /// Its validity is still checked by the database executing the read.
    fn negative_neighbors_unbounded(&self) -> bool {
        false
    }

    /// A neighbor read keeping the first `limit` rows of each seed in the
    /// order of `terms`, the result in `(batch, order)`.
    fn neighbors_per_seed(
        &self,
        read: &SeedRead<'_>,
        limit: &sdm_contract::data::NeighborLimit,
        terms: &[TieTerm],
    ) -> String;

    /// A neighbor read given a limit per seed without an order, or the
    /// reverse, which the core never asks (`DataRequest::check`): read as
    /// one with neither, unless the dialect refuses it.
    fn neighbors_unpaired(&self, read: &SeedRead<'_>) -> Result<String, CoreError> {
        Ok(read.joined())
    }

    /// A neighbor read with neither a limit per seed nor an order: every
    /// row each seed's key and window hold, as every dialect but one that
    /// writes the reference's own statement writes it.
    fn neighbors_all(&self, read: &SeedRead<'_>) -> String {
        read.joined()
    }

    /// The key lookup: one row per seed whose key the table holds.
    fn lookup(&self, read: &SeedRead<'_>) -> String;

    // --- the catalog ---------------------------------------------------------------

    /// One part of the catalog for `tables`, each already read through
    /// the dialect's depth; `namespace` the provider's, where the dialect
    /// takes one. The statement's text and the parameters it binds, in its
    /// placeholders' order: none for a dialect that writes each name in
    /// place, as DuckDB, SQLite and Postgres do; a warehouse's catalog read
    /// binds the names it looks for (Databricks's `lower(?)`).
    fn describe(
        &self,
        request: &DataRequest,
        tables: &[Relation],
        part: DescribePart,
        namespace: &[String],
    ) -> Result<(String, Vec<SqlParam>), CoreError>;

    /// The read of the source's namespace, `request` a `describe` of it,
    /// where the provider's `namespace` leaves a part to the connection
    /// inside one it gives (a Databricks source naming its catalog and not
    /// its schema): each part given, or the session's current one, so the
    /// core can read every later relation under the parts it answers. The
    /// default refuses it by name, as no relation could be read under it.
    fn current_namespace(
        &self,
        request: &DataRequest,
        namespace: &[Option<String>],
    ) -> Result<(String, Vec<SqlParam>), CoreError> {
        let _ = namespace;
        Err(not_taken(
            request,
            "namespace",
            "a namespace part left to the connection inside one given cannot qualify a relation",
        ))
    }

    /// The schema the dialect's answer to `request` has.
    fn expected(&self, request: &DataRequest) -> ExpectedSchema;

    /// The dialect's answer to a `describe` of `part`, asked by `request`,
    /// read into the contract's catalog answer.
    fn read(
        &self,
        request: &DataRequest,
        part: DescribePart,
        batches: &[RecordBatch],
    ) -> Result<CatalogAnswer, CoreError>;

    // --- what the kit asks of a source ([`crate::Sql`]) -----------------------

    /// What a provider's failure says ([`crate::Sql::failure`]): no fact, the
    /// default, so every failure stays the provider's error.
    fn failure(&self, _error: &ProviderError) -> FailureFacts {
        FailureFacts::default()
    }

    /// The name forms the catalog read of `relation` tries, in order
    /// ([`crate::Sql::spellings`]): as given alone, the default.
    fn spellings(&self, relation: &Relation) -> Vec<Relation> {
        vec![relation.clone()]
    }

    /// The answer's values conformed to the reference's reading, if the
    /// dialect changes any ([`crate::Sql::conform`]).
    fn conform(
        &self,
        _schema: &arrow_schema::SchemaRef,
        _batches: &[RecordBatch],
        _float_text: fn(f64) -> String,
    ) -> Result<Option<Batches>, CoreError> {
        Ok(None)
    }

    /// Whether the source holds a type per column that a caller's type
    /// must match: `true`, the default; SQLite's columns hold affinities
    /// only ([`crate::Sql::holds_column_types`]).
    fn holds_column_types(&self) -> bool {
        true
    }

    // --- a key set bound as text ([`crate::key_text`]) -------------------

    /// Each seed of the key set `request` reads, `schema` and `batches` as
    /// the core made it, as the JSON its statement reads, in order, a
    /// double written as `float_text` writes it, where the dialect binds
    /// its key sets as JSON text the statement unpacks; `None`, the
    /// default, where its provider binds the core's Arrow key set as a
    /// relation (DuckDB, SQLite).
    fn key_rows(
        &self,
        _request: &DataRequest,
        _schema: &arrow_schema::SchemaRef,
        _batches: &[RecordBatch],
        _float_text: fn(f64) -> String,
    ) -> Result<Option<Vec<String>>, CoreError> {
        Ok(None)
    }

    /// What separates two seeds in the key set's JSON array, as the old
    /// client's `json.dumps` writes it: `,` (its compact form), unless the
    /// dialect's reference writes its default `, ` (Snowflake's).
    fn key_separator(&self) -> &'static str {
        ","
    }

    /// The parameters a key set's statement binds after its text, read
    /// from the whole key set as the core made it: none, the default;
    /// Snowflake's window bounds over every seed (`WHERE t <= ? AND t > ?`).
    fn key_bounds(
        &self,
        _request: &DataRequest,
        _schema: &arrow_schema::SchemaRef,
        _batches: &[RecordBatch],
    ) -> Result<Vec<SqlParam>, CoreError> {
        Ok(vec![])
    }

    /// The bytes one statement's key set text may hold before the key set
    /// is split into chunks, one fetch each; `None`, the default: never
    /// split.
    fn key_budget(&self) -> Option<usize> {
        None
    }

    // --- a join path in one statement ([`crate::path`]) --------------------

    /// The seeds' key under `alias`, as a join path compares it with a
    /// table's column: the seed column itself, unless the dialect casts it
    /// as its key reads do ([`SqlDialect::key_equals`]).
    fn path_seed_key(&self, _read: &SeedRead<'_>, alias: &str) -> String {
        format!("{alias}.{}", self.identifier(sdm_contract::data::SEED_KEY))
    }

    /// The seeds' batch under `alias`.
    fn path_seed_batch(&self, _read: &SeedRead<'_>, alias: &str) -> String {
        format!("{alias}.{}", self.identifier(SEED_BATCH))
    }

    /// The window bound in the seeds' column `seed_column`, the seeds read
    /// as `s`, as the window's column is compared with it.
    fn path_seed_bound(&self, read: &SeedRead<'_>, seed_column: &str) -> String {
        self.window_bound(read.seeds, seed_column)
    }

    /// The window's column of the table read as `alias` (with its dot), as
    /// the dialect compares it with a bound.
    fn path_time(&self, read: &SeedRead<'_>, alias: &str) -> String {
        let column = read.window.map(|w| w.column.as_str()).unwrap_or_default();
        self.as_time(&format!("{alias}{}", self.identifier(column)))
    }

    /// The quotient of the integer `dividend` by the integer `divisor`,
    /// which divides it exactly, as an integer.
    fn exact_quotient(&self, dividend: &str, divisor: &str) -> String {
        format!("({dividend}) / {divisor}")
    }
}

/// A schema and its batches.
pub(crate) type Batches = (arrow_schema::SchemaRef, Vec<RecordBatch>);

/// A request field a rendering does not take, refused by name.
pub(crate) fn not_taken(request: &DataRequest, field: &str, message: &str) -> CoreError {
    CoreError::new(Sentence::RenderingRefused, message)
        .with_field("request", Detail::text(request.name()))
        .with_field("field", Detail::text(field))
}

/// The one rendering of a relation every dialect's `FROM` goes through
///: each part of `relation` quoted alone by the
/// dialect, never split on a dot, joined by dots. A relation of no part,
/// or of more than the dialect's [`SqlDialect::most_parts`], is refused by
/// name (rule `relation`, [`refuse_relation`]) as `field` of `request`, and
/// one of fewer parts than the dialect reads as the dialect says
/// ([`SqlDialect::unqualified`]).
pub(crate) fn from(
    dialect: &dyn SqlDialect,
    request: &DataRequest,
    field: &str,
    relation: &Relation,
) -> Result<String, CoreError> {
    // The core's own relations: a grouping of rows by value, and a column
    // read only where a member filter holds (`per-value-entities.md`).
    if relation.is_the_cores() && !dialect.capabilities().grouped_relations {
        return Err(CoreError::new(
            Sentence::Internal,
            "a grouped or masked relation reached a dialect that reads none",
        )
        .with_field("request", Detail::text(request.name()))
        .with_field("field", Detail::text(field)));
    }
    if let Some(time) = &relation.derived_time {
        if !dialect.capabilities().derived_times {
            return Err(CoreError::new(
                Sentence::Internal,
                "a derived time reached a dialect that reads none",
            )
            .with_field("request", Detail::text(request.name()))
            .with_field("field", Detail::text(field)));
        }
        let text = with_derived_time(dialect, request, field, relation, time)?;
        return Ok(dialect.subquery(request, text));
    }
    if let Some(group) = &relation.group {
        let text = grouped(dialect, request, group)?;
        return Ok(dialect.subquery(request, text));
    }
    if let Some(mask) = &relation.mask {
        return from(
            dialect,
            request,
            field,
            &masked(dialect, request, relation, mask)?,
        );
    }
    if let Some(membership) = &relation.membership {
        if !dialect.capabilities().group_memberships {
            return Err(CoreError::new(
                Sentence::Internal,
                "a membership relation reached a dialect that reads none",
            )
            .with_field("request", Detail::text(request.name()))
            .with_field("field", Detail::text(field)));
        }
        let text = members(dialect, request, membership)?;
        return Ok(dialect.subquery(request, text));
    }
    if let Some(refusal) = refuse_relation(request, field, relation, dialect.most_parts()) {
        return Err(refusal);
    }
    if let Some(refusal) = dialect.unqualified(relation) {
        return Err(refusal);
    }
    let renders = dialect.capabilities().derived_relations;
    if let Some(refusal) = refuse_derived(request, field, relation, renders) {
        return Err(refusal);
    }
    dialect.validate_projection(relation)?;
    let source = relation
        .source
        .iter()
        .map(|part| dialect.identifier(part))
        .collect::<Vec<_>>()
        .join(".");
    if !relation.is_derived() {
        return Ok(source);
    }
    // A dialect declaring derived relations renders them (contract v28);
    // one that declares them and renders none is this build's fault, never
    // a read of the source with the relation's columns or filter dropped.
    dialect.derived(request, relation, &source).ok_or_else(|| {
        CoreError::new(
            Sentence::Internal,
            "a dialect declaring derived relations rendered none",
        )
        .with_field("request", Detail::text(request.name()))
        .with_field("field", Detail::text(field))
    })
}

/// `relation`'s rows with its derived time, `time`, after its own columns:
/// each link up joined, left, to its table's rows grouped by key, so no
/// row is read twice where a key repeats, and the value read as `time`
/// says.
fn with_derived_time(
    d: &dyn SqlDialect,
    request: &DataRequest,
    field: &str,
    relation: &Relation,
    time: &DerivedTimeColumn,
) -> Result<String, CoreError> {
    // Aliases local to this statement, never a column the core reads or a
    // name a caller is shown.
    let alias = |at: usize| d.identifier(&format!("__kumo_d{at}"));
    let key = d.identifier("__kumo_k");
    let value = d.identifier("__kumo_v");
    let base = Relation {
        derived_time: None,
        ..relation.clone()
    };
    let mut joined = format!(
        "FROM {}",
        aliased(&from(d, request, field, &base)?, &alias(0))
    );
    let mut read = format!("{}.{}", alias(0), d.identifier(&time.read));
    for (at, step) in time.steps.iter().enumerate() {
        let next = time
            .steps
            .get(at + 1)
            .map_or(time.read.as_str(), |s| s.link.as_str());
        let link = if at == 0 {
            d.identifier(&step.link)
        } else {
            value.clone()
        };
        let table = from(d, request, field, &step.table)?;
        joined.push_str(&format!(
            "\nLEFT JOIN (SELECT {} AS {key}, MIN({}) AS {value} FROM {} GROUP BY {}) AS {} \
             ON {}.{key} = {}.{link}",
            d.identifier(&step.key),
            d.identifier(next),
            aliased(&table, &d.identifier("__kumo_p")),
            d.identifier(&step.key),
            alias(at + 1),
            alias(at + 1),
            alias(at),
        ));
        read = format!("{}.{value}", alias(at + 1));
    }
    let time_value = match time.reading {
        TimeReading::Time => read,
        TimeReading::Yyyymmdd => yyyymmdd_date(d, &read),
    };
    Ok(format!(
        "(SELECT {}.*, {time_value} AS {}\n{joined})",
        alias(0),
        d.identifier(&time.column)
    ))
}

/// `text`, a rendered `FROM` item, under `alias`: a subquery the dialect
/// already aliased read through one more.
fn aliased(text: &str, alias: &str) -> String {
    if text.starts_with('(') && !text.ends_with(')') {
        format!("(SELECT * FROM {text}) AS {alias}")
    } else {
        format!("{text} AS {alias}")
    }
}

/// `value`, a rendered whole number written `YYYYMMDD`, as the date it
/// names, null where it names none (`TimeReading::Yyyymmdd`). Every part
/// is computed from the number held within the dates such numbers name,
/// so no part fails on any value, whichever parts the database computes
/// first; the condition then keeps only a number naming a date.
pub(crate) fn yyyymmdd_date(d: &dyn SqlDialect, value: &str) -> String {
    if let Some(date) = d.named_date(value) {
        return format!("(CASE WHEN {value} BETWEEN 10101 AND 99991231 THEN {date} END)");
    }
    let held = format!("CAST(LEAST(GREATEST({value}, 10101), 99991231) AS BIGINT)");
    let year = d.whole_div(&held, "10000");
    let month = format!("({} % 100)", d.whole_div(&held, "100"));
    let day = format!("({held} % 100)");
    let first = d.first_of_month(
        &format!("CAST({year} AS INTEGER)"),
        &format!("CAST(LEAST(GREATEST({month}, 1), 12) AS INTEGER)"),
    );
    let date = d.plus_days(
        &first,
        &format!("CAST(LEAST(GREATEST({day}, 1), 31) - 1 AS INTEGER)"),
    );
    format!(
        "(CASE WHEN {value} BETWEEN 10101 AND 99991231 AND {month} BETWEEN 1 AND 12 \
         AND {day} BETWEEN 1 AND {} THEN {date} END)",
        d.month_days(&first)
    )
}

/// The internal error of a grouped or masked relation the rendering cannot
/// write.
fn unwritten(request: &DataRequest, message: &str) -> CoreError {
    CoreError::new(Sentence::Internal, message.to_owned())
        .with_field("request", Detail::text(request.name()))
}

/// `relation` with its masked column read as `CASE WHEN <filter> THEN
/// column END`: a derived relation of its columns, every other read as it
/// stands.
fn masked(
    d: &dyn SqlDialect,
    request: &DataRequest,
    relation: &Relation,
    mask: &Masked,
) -> Result<Relation, CoreError> {
    let mut plain = relation.plain();
    let names: Vec<String> = if plain.columns.is_empty() {
        mask.columns.clone()
    } else if plain
        .columns
        .iter()
        .all(|c| c.column.as_deref() == Some(c.name.as_str()))
    {
        plain.columns.iter().map(|c| c.name.clone()).collect()
    } else {
        return Err(unwritten(request, "a masked relation computes its columns"));
    };
    let condition = value_condition(d, request, &mask.filter.0)
        .ok_or_else(|| unwritten(request, "a member filter the dialect cannot write"))?;
    plain.found = false;
    plain.columns = names
        .into_iter()
        .map(|name| {
            if name == mask.column {
                RelationColumn {
                    expression: Some(format!(
                        "CASE WHEN {condition} THEN {} END",
                        d.identifier(&name)
                    )),
                    column: None,
                    name,
                }
            } else {
                RelationColumn {
                    column: Some(name.clone()),
                    expression: None,
                    name,
                }
            }
        })
        .collect();
    Ok(plain)
}

/// The rows of a grouped relation as one `GROUP BY` subquery: each side's
/// non-null values, `UNION ALL`, grouped by value; the size counting the
/// member side's rows, up to the cutoff where given, and the earliest of
/// their times where asked. A grouping of several columns
/// ([`Grouped::parts`]) reads and groups each combination with no part
/// missing.
pub(crate) fn grouped(
    d: &dyn SqlDialect,
    request: &DataRequest,
    group: &Grouped,
) -> Result<String, CoreError> {
    let parts = group.parts.len().max(1);
    if !group.parts.is_empty() && !d.capabilities().grouped_parts {
        return Err(unwritten(
            request,
            "a grouping of several columns reached a dialect that reads none",
        ));
    }
    let (keys, rest) = group.columns.split_at(parts.min(group.columns.len()));
    let [rows, rest @ ..] = rest else {
        return Err(unwritten(
            request,
            "a grouped relation names no key and size",
        ));
    };
    let first = rest.first();
    let timed = group.sides.iter().any(|side| side.columns.len() > parts);
    // Aliases local to this statement, never a column the core reads or a
    // name a caller is shown: one per part of a key of several columns.
    let k: Vec<String> = if group.parts.is_empty() {
        vec![d.identifier("__kumo_k")]
    } else {
        (0..parts)
            .map(|at| d.identifier(&format!("__kumo_k{at}")))
            .collect()
    };
    let floats: Vec<bool> = if group.parts.is_empty() {
        vec![group.floats]
    } else {
        group.parts.iter().map(|p| p.floats).collect()
    };
    let m = d.identifier("__kumo_m");
    let t = d.identifier("__kumo_t");
    let mut sides = Vec::with_capacity(group.sides.len());
    for (at, side) in group.sides.iter().enumerate() {
        if side.columns.len() < parts {
            return Err(unwritten(
                request,
                "a grouped relation's side names no column",
            ));
        }
        // A side read as a subquery is aliased, as every dialect takes it.
        let mut table = from(d, request, "table", &side.table)?;
        if table.ends_with(')') {
            table = format!("{table} AS {}", d.identifier(&format!("__kumo_s{at}")));
        }
        let columns: Vec<String> = side.columns[..parts]
            .iter()
            .map(|c| d.identifier(c))
            .collect();
        let mut read: Vec<String> = columns
            .iter()
            .zip(&k)
            .zip(&floats)
            .map(|((column, k), floats)| {
                if *floats {
                    format!("({column} + 0.0) AS {k}")
                } else {
                    format!("{column} AS {k}")
                }
            })
            .collect();
        read.push(format!("{} AS {m}", u8::from(side.members)));
        if timed {
            read.push(match side.columns.get(parts) {
                Some(time) => format!("{} AS {t}", d.identifier(time)),
                None => format!("NULL AS {t}"),
            });
        }
        let present: Vec<String> = columns.iter().map(|c| format!("{c} IS NOT NULL")).collect();
        sides.push(format!(
            "SELECT {} FROM {table} WHERE {}",
            read.join(", "),
            present.join(" AND ")
        ));
    }
    let counted = match group.cutoff {
        Some(cutoff) if timed => {
            let stored = group.stored.as_ref().and_then(|s| match &s.0 {
                Scalar::Utf8(text) => Some(text.as_str()),
                _ => None,
            });
            let at = d
                .cutoff_literal(cutoff, stored)
                .ok_or_else(|| unwritten(request, "a grouped relation's cutoff is unwritten"))?;
            format!("{m} = 1 AND {} <= {at}", d.as_time(&t))
        }
        _ => format!("{m} = 1"),
    };
    let mut selects: Vec<String> = k
        .iter()
        .zip(keys)
        .map(|(k, key)| format!("{k} AS {}", d.identifier(key)))
        .collect();
    selects.push(format!(
        "CAST(SUM(CASE WHEN {counted} THEN 1 ELSE 0 END) AS BIGINT) AS {}",
        d.identifier(rows)
    ));
    if let (Some(first), true) = (first, timed) {
        // A source comparing times as their stored text compares them as
        // times, at UTC.
        let earliest = match d.capabilities().compares_stored_times {
            true => d.as_time(&t),
            false => t.clone(),
        };
        selects.push(format!("MIN({earliest}) AS {}", d.identifier(first)));
    }
    Ok(format!(
        "(SELECT {}\nFROM ({}) {}\nGROUP BY {})",
        selects.join(", "),
        sides.join("\nUNION ALL\n"),
        d.identifier("__kumo_u"),
        k.join(", ")
    ))
}

/// The rows of a group's membership relation as one `SELECT DISTINCT`
/// subquery: each row of the summed table joined along each part's steps,
/// parts sharing first steps joined along them once, so read on the same
/// rows; one row for each row and the part values it reaches; none where
/// its key or a part's value is null or a step's link names no row.
pub(crate) fn members(
    d: &dyn SqlDialect,
    request: &DataRequest,
    membership: &Membership,
) -> Result<String, CoreError> {
    let timed = usize::from(membership.time.is_some());
    if membership.columns.len() != 1 + membership.parts.len() + timed {
        return Err(unwritten(
            request,
            "a membership relation names other than its columns",
        ));
    }
    // Aliases local to this statement, never a column the core reads or a
    // name a caller is shown.
    let summed = d.identifier("__kumo_m");
    let mut joined = format!(
        "FROM {}",
        aliased(&from(d, request, "summed", &membership.summed)?, &summed)
    );
    // A key or a link of several columns is asked only of a provider
    // declaring it; no dialect here does.
    let one = |columns: &Columns| -> Result<String, CoreError> {
        columns
            .single()
            .map(str::to_owned)
            .ok_or_else(|| unwritten(request, "a membership relation names several columns"))
    };
    let named = |at: usize| d.identifier(&membership.columns[at]);
    let key = format!("{summed}.{}", d.identifier(&one(&membership.key)?));
    let mut selects = vec![format!("{key} AS {}", named(0))];
    let mut held = vec![format!("{key} IS NOT NULL")];
    // The joins each part's first steps made: a part whose first steps are
    // another's reads its value on the same rows of them.
    let mut walked: Vec<(&[MembershipStep], String)> = Vec::new();
    for (part, read) in membership.parts.iter().enumerate() {
        let mut rows = summed.clone();
        for (step, link) in read.steps.iter().enumerate() {
            let prefix = &read.steps[..=step];
            if let Some((_, alias)) = walked.iter().find(|(steps, _)| *steps == prefix) {
                rows = alias.clone();
                continue;
            }
            let alias = d.identifier(&format!("__kumo_m{part}_{step}"));
            joined.push_str(&format!(
                "\nJOIN {} ON {alias}.{} = {rows}.{}",
                aliased(&from(d, request, "table", &link.table)?, &alias),
                d.identifier(&one(&link.to)?),
                d.identifier(&one(&link.from)?),
            ));
            walked.push((prefix, alias.clone()));
            rows = alias;
        }
        let value = format!("{rows}.{}", d.identifier(&read.column));
        selects.push(format!("{value} AS {}", named(part + 1)));
        held.push(format!("{value} IS NOT NULL"));
    }
    // A summed row with no date makes no membership row, as frames leave
    // an undated row of a dated table out.
    if let Some(time) = &membership.time {
        let date = format!("{summed}.{}", d.identifier(time));
        selects.push(format!("{date} AS {}", named(membership.columns.len() - 1)));
        held.push(format!("{date} IS NOT NULL"));
    }
    Ok(format!(
        "(SELECT DISTINCT {}\n{joined}\nWHERE {})",
        selects.join(", "),
        held.join(" AND ")
    ))
}

/// The seeded hash of `reference`, an integer expression, under the
/// coefficients of `seed` (register RS-2, the reference's `_seeded_hash`):
/// a cubic polynomial modulo 2**31 - 1, written as the reference writes it.
///
/// `reference` is widened to 64 bits first: every step stays below 2**62,
/// but a 32-bit input (Databricks' `ROW_NUMBER()`) overflows at its first
/// `+ p`, and a database checking overflow refuses the query. The width is
/// the hash's to fix, not each caller's.
pub(crate) fn seeded_hash(seed: u128, reference: &str) -> String {
    use crate::mt19937::{HASH_PRIME, coefficients};
    let p = HASH_PRIME;
    let [c0, c1, c2, c3] = coefficients(seed);
    let x = format!("((CAST({reference} AS BIGINT) % {p} + {p}) % {p})");
    format!("(((({c3} * {x} + {c2}) % {p}) * {x} + {c1}) % {p} * {x} + {c0}) % {p}")
}

/// A seeded draw of at most `n` values of a grouped relation meeting the
/// filters (`filtered`, its `WHERE` clause): each value's rank, from 1, in
/// the values' order, ordered by RS-2's seeded hash of the rank, then the
/// rank; the first `n` kept, in the values' order. The engine draws a
/// table of values it holds in memory alike.
fn drawn_values(
    d: &dyn SqlDialect,
    request: &DataRequest,
    group: &Grouped,
    seed: i128,
    n: u64,
    projected: &str,
    filtered: &str,
) -> Result<String, CoreError> {
    let rows = grouped(d, request, group)?;
    let rank = d.identifier("__kumo_rank");
    // The values' order: a key of several columns' part by part.
    let order = if group.parts.is_empty() {
        let key = group
            .columns
            .first()
            .ok_or_else(|| unwritten(request, "a grouped relation names no key"))?;
        d.binary_order(&d.identifier(key), group.binary_order)
    } else {
        group
            .parts
            .iter()
            .zip(&group.columns)
            .map(|(part, key)| d.binary_order(&d.identifier(key), part.binary_order))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let seed = u128::try_from(seed).map_err(|_| unwritten(request, "a negative seed"))?;
    let hash = seeded_hash(seed, &rank);
    let (q, r, a) = (
        d.identifier("__kumo_q"),
        d.identifier("__kumo_r"),
        d.identifier("__kumo_a"),
    );
    Ok(format!(
        "SELECT {projected}
FROM (
  SELECT *
  FROM (
    SELECT {q}.*, ROW_NUMBER() OVER (ORDER BY {order}) AS {rank}
    FROM {rows} {q}{filtered}
  ) {r}
  ORDER BY {hash}, {rank}
  LIMIT {n}
) {a}
ORDER BY {rank}"
    ))
}

/// The one table a part of the catalog read one table at a time names, or
/// its refusal.
pub(crate) fn one_table<'a>(
    request: &DataRequest,
    tables: &'a [Relation],
) -> Result<&'a Relation, CoreError> {
    match tables {
        [table] => Ok(table),
        _ => Err(not_taken(
            request,
            "tables",
            "this part of the catalog is read for one table at a time",
        )),
    }
}

/// Refuses tables named to a part of the catalog read whole.
pub(crate) fn whole(request: &DataRequest, tables: &[Relation]) -> Result<(), CoreError> {
    if tables.is_empty() {
        Ok(())
    } else {
        Err(not_taken(
            request,
            "tables",
            "this part of the catalog is read whole",
        ))
    }
}

/// `quoted`, each present, joined by `AND`.
fn present(quoted: &[String]) -> String {
    quoted
        .iter()
        .map(|c| format!("{c} IS NOT NULL"))
        .collect::<Vec<_>>()
        .join(" AND ")
}

/// A seeded sample, as the shared builder hands it to its dialect: the
/// request's relation and its rendering, the key, the count, the seed the
/// dialect took, the columns projected and the `WHERE` clause of the
/// filters (opened by a line break, or nothing for none), each rendered.
pub(crate) struct Sample<'a> {
    pub relation: &'a Relation,
    pub table: String,
    pub key: &'a [String],
    pub n: u64,
    pub seed: i128,
    pub projected: String,
    pub filtered: String,
    pub key_dtype: Option<Dtype>,
    /// The table's rows, where the core counted them for a dialect sizing
    /// its draw by them (`ProviderCapabilities::sample_rows`).
    pub rows: Option<u64>,
}

/// A read of a table against a key set (`neighbors`, `lookup`), as the
/// shared builder hands it to its dialect, with the shapes they share.
pub(crate) struct SeedRead<'a> {
    pub dialect: &'a dyn SqlDialect,
    pub request: &'a DataRequest,
    /// The table read, rendered.
    pub table: String,
    /// The table read, as the request names it.
    pub relation: &'a Relation,
    /// The relation whose key column the seeds' key is typed by: the
    /// table read, but for a join path's, the first table its seeds' keys
    /// meet.
    pub key_relation: &'a Relation,
    /// The name the key set is read by ([`SqlDialect::seeds_for`]).
    pub seeds_name: String,
    pub key: &'a [String],
    pub columns: &'a [String],
    pub seeds: &'a KeySet,
    pub window: Option<&'a Window>,
    /// The seeds of the chunks before this statement's own: the
    /// batch of its key set's first seed, which a dialect numbering seeds
    /// by their position in the key set's JSON counts from.
    pub offset: usize,
    pub result_conversions: &'a [SqlResultConversion],
}

impl SeedRead<'_> {
    /// The key set's relation, as the `FROM` names it.
    pub fn seeds(&self) -> String {
        self.dialect.seeds_relation(&self.seeds_name)
    }

    /// The seed's batch position, under the reference's name.
    pub fn batch(&self) -> String {
        format!(
            "s.{} AS {}",
            self.dialect.identifier(SEED_BATCH),
            self.dialect.identifier(BATCH_COLUMN)
        )
    }

    /// The table's columns asked for, read from its alias.
    pub fn projected(&self) -> String {
        self.columns
            .iter()
            .enumerate()
            .map(|(at, c)| {
                transferred(
                    self.dialect,
                    &format!("t.{}", self.dialect.identifier(c)),
                    at + 1,
                    self.result_conversions,
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The condition joining the table's key (under `alias`, or unqualified
    /// for `""`) to the seeds' key columns ([`seed_key_columns`]), each by
    /// `op` ([`SqlDialect::key_equals`]), joined by `AND`.
    pub fn seed_join(&self, alias: &str, op: &str) -> String {
        let d = self.dialect;
        self.key
            .iter()
            .zip(seed_key_columns(self.key.len()))
            .map(|(column, seed)| {
                d.key_equals(
                    self,
                    &format!("{alias}{}", d.identifier(column)),
                    &seed,
                    &format!("s.{}", d.identifier(&seed)),
                    op,
                )
            })
            .collect::<Vec<_>>()
            .join(" AND ")
    }

    /// The conditions on a row of the table (under `alias`): its key a
    /// seed's, then its window column, cast as the dialect compares a time,
    /// not after the upper bound and after the lower one.
    pub fn within(&self, alias: &str) -> Vec<String> {
        let d = self.dialect;
        let mut found = vec![self.seed_join(alias, "=")];
        if let Some(window) = self.window {
            let time = d.as_time(&format!("{alias}{}", d.identifier(&window.column)));
            if let Some(upper) = &window.upper {
                let op = if upper.inclusive { "<=" } else { "<" };
                found.push(format!(
                    "{time} {op} {}",
                    d.window_bound(self.seeds, &upper.seed_column)
                ));
            }
            if let Some(lower) = &window.lower {
                let op = if lower.inclusive { ">=" } else { ">" };
                found.push(format!(
                    "{time} {op} {}",
                    d.window_bound(self.seeds, &lower.seed_column)
                ));
            }
        }
        found
    }

    /// The rows of the table each seed's key and window hold, joined to
    /// their seed: the read every dialect writes alike.
    pub fn joined(&self) -> String {
        format!(
            "SELECT {}, {}\nFROM {} s\nJOIN {} t\n  ON {}",
            self.batch(),
            self.projected(),
            self.seeds(),
            self.table,
            self.within("t.").join("\n AND ")
        )
    }
}

/// The statements answering `request` in `dialect`, with the schema its
/// answer has; `namespace` the provider's, for a dialect that takes one; a
/// key set's seeds numbered from `offset`, a later chunk's (
/// [`crate::key_text`]), else 0.
pub(crate) fn plan(
    dialect: &dyn SqlDialect,
    request: &DataRequest,
    namespace: &[String],
    offset: usize,
) -> Result<SqlPlan, CoreError> {
    plan_projected(dialect, request, namespace, offset, &[])
}

/// The same builder with explicit output-position conversions, selected
/// from the warehouse's result metadata rather than inferred by a host.
pub(crate) fn plan_projected(
    dialect: &dyn SqlDialect,
    request: &DataRequest,
    namespace: &[String],
    offset: usize,
    conversions: &[SqlResultConversion],
) -> Result<SqlPlan, CoreError> {
    let d = dialect;
    if conversions
        .iter()
        .any(|conversion| matches!(conversion, SqlResultConversion::TimestampMicros { .. }))
        && d.timestamp_micros("value", SqlTimestampKind::WallTime)
            .is_none()
    {
        return Err(refused(
            request,
            "timestamp_encoding",
            "the dialect does not support this result encoding",
        ));
    }
    let mut before = Vec::new();
    let mut params = Vec::new();
    let text = match request {
        DataRequest::Describe { tables, part } => {
            for table in tables {
                if *part == DescribePart::ViewDefinition
                    && d.view_kind() == Some(sdm_contract::view::ViewKind::Semantic)
                {
                    // A semantic definition lookup binds its name as text;
                    // it does not render a physical FROM relation. Retain
                    // the structural rule, leaving namespace resolution to
                    // the warehouse function the dialect calls.
                    if let Some(refusal) = refuse_relation(request, "tables", table, d.most_parts())
                    {
                        return Err(refusal);
                    }
                } else {
                    from(d, request, "tables", table)?;
                }
            }
            let (text, bound) = d.describe(request, tables, *part, namespace)?;
            params = bound;
            text
        }
        DataRequest::Preview {
            table,
            columns,
            limit,
        } => {
            let table = from(d, request, "table", table)?;
            if columns.is_empty() {
                return Err(refused(request, "columns", "a preview names no columns"));
            }
            format!(
                "SELECT {} FROM {table}{} LIMIT {limit}",
                transferred_columns(d, columns, conversions),
                d.preview_order()
            )
        }
        DataRequest::KeyCounts { keys } => key_counts(d, request, keys)?,
        DataRequest::TimeBounds { columns } => time_bounds(d, request, columns)?,
        DataRequest::ColumnRanges { table, columns } => {
            let table = from(d, request, "table", table)?;
            if columns.is_empty() {
                return Err(refused(
                    request,
                    "columns",
                    "the column ranges name no columns",
                ));
            }
            let mut selects = vec!["COUNT(*)".to_owned()];
            for (at, column) in columns.iter().enumerate() {
                let quoted = d.identifier(column);
                selects.push(format!(
                    "{}, {}, COUNT({quoted})",
                    transferred(d, &format!("MIN({quoted})"), 1 + 3 * at, conversions),
                    transferred(d, &format!("MAX({quoted})"), 2 + 3 * at, conversions)
                ));
            }
            format!("SELECT {}\nFROM {table}", selects.join(", "))
        }
        DataRequest::RepeatedKey { table, key } => {
            let table = from(d, request, "table", table)?;
            if key.is_empty() {
                return Err(refused(request, "key", "a repeated key names no columns"));
            }
            let quoted = transferred_columns(d, key, conversions);
            let grouped = identifiers(d, key);
            let present = present(&key.iter().map(|c| d.identifier(c)).collect::<Vec<_>>());
            format!(
                "SELECT {quoted}\nFROM {table}\nWHERE {present}\nGROUP BY {grouped}\nHAVING COUNT(*) > 1\nLIMIT 1"
            )
        }
        DataRequest::SampleEntities {
            inference,
            table,
            key,
            n,
            seed,
            columns,
            filters,
            key_dtype,
            rows,
        } => {
            if columns.is_empty() {
                return Err(refused(request, "columns", "a sample names no columns"));
            }
            if let Some(group) = &table.group {
                if !d.capabilities().grouped_relations {
                    return Err(unwritten(
                        request,
                        "a grouped relation reached a dialect that reads none",
                    ));
                }
                let seed = d.sample_seed(request, seed)?;
                return Ok(SqlPlan {
                    result_conversions: conversions.to_vec(),
                    statements: vec![SqlStatement {
                        dialect: Dialect::new(d.name()),
                        text: drawn_values(
                            d,
                            request,
                            group,
                            seed,
                            *n,
                            &transferred_columns(d, columns, conversions),
                            &conditions(d, request, filters, "\n    ")?,
                        )?,
                        params: vec![],
                    }],
                    expect: d.expected(request),
                });
            }
            let rendered = from(d, request, "table", table)?;
            if key.is_empty() || key.iter().any(|k| !columns.contains(k)) {
                return Err(refused(
                    request,
                    "key",
                    "a sample's key is not among the columns it projects",
                ));
            }
            if *inference {
                let seed = sdm_contract::data::seed_integer(seed)
                    .and_then(|s| u64::try_from(s).ok())
                    .ok_or_else(|| {
                        refused(request, "seed", "expected a nonnegative sample seed")
                    })?;
                let order = d.inference_order(&identifiers(d, key), seed);
                format!(
                    "SELECT {} FROM {rendered}{} ORDER BY {order} LIMIT {n}",
                    transferred_columns(d, columns, conversions),
                    conditions(d, request, filters, "\n")?,
                )
            } else {
                let seed = d.sample_seed(request, seed)?;
                let mut statements = d.sample(&Sample {
                    relation: table,
                    table: rendered,
                    key,
                    n: *n,
                    seed,
                    projected: transferred_columns(d, columns, conversions),
                    filtered: conditions(d, request, filters, "\n")?,
                    key_dtype: *key_dtype,
                    rows: *rows,
                });
                let sample = statements.pop().unwrap_or_default();
                before = statements;
                sample
            }
        }
        DataRequest::Neighbors {
            table,
            key,
            columns,
            seeds,
            window,
            per_seed,
            order,
        } => {
            let read = seed_read(
                d,
                request,
                table,
                key,
                columns,
                seeds,
                window.as_ref(),
                offset,
                conversions,
            )?;
            let prelude = d.seeds_prelude(&read)?;
            params.push(key_set(&read));
            no_columns(request, columns)?;
            let body = match (per_seed, order) {
                (Some(limit), Some(TieBreak(terms))) => d.neighbors_per_seed(&read, limit, terms),
                (None, None) => d.neighbors_all(&read),
                _ => d.neighbors_unpaired(&read)?,
            };
            format!("{prelude}{body}")
        }
        DataRequest::Lookup {
            table,
            key,
            columns,
            seeds,
        } => {
            let read = seed_read(
                d,
                request,
                table,
                key,
                columns,
                seeds,
                None,
                offset,
                conversions,
            )?;
            let prelude = d.seeds_prelude(&read)?;
            params.push(key_set(&read));
            no_columns(request, columns)?;
            format!("{prelude}{}", d.lookup(&read))
        }
        DataRequest::PathTotals { path, .. } => {
            let (text, keys) = crate::path::statement(d, request, path, offset, conversions)?;
            params.push(keys);
            text
        }
        DataRequest::Scan {
            table,
            columns,
            filters,
            limit,
        } => {
            let table = from(d, request, "table", table)?;
            if columns.is_empty() {
                return Err(refused(request, "columns", "a scan names no columns"));
            }
            let mut text = format!(
                "SELECT {} FROM {table}{}",
                transferred_columns(d, columns, conversions),
                conditions(d, request, filters, " ")?
            );
            if let Some(limit) = limit {
                text.push_str(&format!(" LIMIT {limit}"));
            }
            text
        }
        DataRequest::CountRows { table, filters } => d.count_rows(
            &from(d, request, "table", table)?,
            &conditions(d, request, filters, " ")?,
        ),
    };
    // Bounds are a UNION of aggregate rows. Convert its already-coerced
    // output, preserving the warehouse's own common type across branches.
    // Their table_index labels, not row order, identify each bound.
    let text = if matches!(request, DataRequest::TimeBounds { .. }) && !conversions.is_empty() {
        let columns = ["table_index", "min_date", "max_date"]
            .iter()
            .enumerate()
            .map(|(at, name)| transferred(d, &d.identifier(name), at, conversions))
            .collect::<Vec<_>>()
            .join(", ");
        format!("SELECT {columns} FROM ({text}) AS __sdm_result")
    } else {
        text
    };
    let statement = |text: String, params: Vec<SqlParam>| SqlStatement {
        dialect: Dialect::new(d.name()),
        text,
        params,
    };
    let mut statements: Vec<SqlStatement> = before
        .into_iter()
        .map(|text| statement(text, vec![]))
        .collect();
    statements.push(statement(text, params));
    Ok(SqlPlan {
        result_conversions: conversions.to_vec(),
        statements,
        expect: d.expected(request),
    })
}

fn transferred(
    d: &dyn SqlDialect,
    value: &str,
    at: usize,
    conversions: &[SqlResultConversion],
) -> String {
    for conversion in conversions {
        match conversion {
            SqlResultConversion::TimestampMicros {
                column,
                name,
                source_kind,
            } if usize::try_from(*column) == Ok(at) => {
                if let Some(value) = d.timestamp_micros(value, *source_kind) {
                    return format!("{value} AS {}", d.identifier(name));
                }
            }
            _ => {}
        }
    }
    value.to_owned()
}

fn transferred_columns(
    d: &dyn SqlDialect,
    columns: &[String],
    conversions: &[SqlResultConversion],
) -> String {
    columns
        .iter()
        .enumerate()
        .map(|(at, name)| transferred(d, &d.identifier(name), at, conversions))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `names` as identifiers, joined by commas.
fn identifiers(d: &dyn SqlDialect, names: &[String]) -> String {
    names
        .iter()
        .map(|n| d.identifier(n))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The `WHERE` clause of `filters`, opened by `lead` (a space or a line
/// break), or nothing for none: each not-null filter as the reference's
/// sampler writes one, each time range and each value filter
/// ([`value_condition`]), joined by `AND`. A key filter, which only the
/// core's in-memory fallback sends with a scan, binds no key set here: it
/// is left out, and the fallback keeps only the rows whose key a seed
/// holds.
pub(crate) fn conditions(
    d: &dyn SqlDialect,
    request: &DataRequest,
    filters: &[Filter],
    lead: &str,
) -> Result<String, CoreError> {
    let mut conditions = Vec::with_capacity(filters.len());
    for filter in filters {
        match filter {
            Filter::NotNull { column } => {
                conditions.push(format!("{} IS NOT NULL", d.identifier(column)));
            }
            Filter::KeyIn { .. } => {}
            _ => {
                if let Some(condition) = value_condition(d, request, filter) {
                    conditions.push(condition);
                }
            }
        }
    }
    if conditions.is_empty() {
        return Ok(String::new());
    }
    Ok(format!("{lead}WHERE {}", conditions.join(" AND ")))
}

/// A value filter as a SQL condition, or none where it holds for every
/// row as written here. A value the dialect cannot write as a literal
/// ([`SqlDialect::value_literal`]) leaves its comparison out, which only
/// widens what the read returns: a value filter may return more rows,
/// never fewer ([`sdm_contract::data::FilterKind`]). So an `AnyOf` with a
/// part left out is left out whole, and an `AllOf` keeps the parts it
/// writes.
pub(crate) fn value_condition(
    d: &dyn SqlDialect,
    request: &DataRequest,
    filter: &Filter,
) -> Option<String> {
    match filter {
        Filter::NotNull { column } => Some(format!("{} IS NOT NULL", d.identifier(column))),
        Filter::IsNull { column } => Some(format!("{} IS NULL", d.identifier(column))),
        Filter::Compare { column, op, value } => Some(format!(
            "{} {} {}",
            d.identifier(column),
            op.sql(),
            d.value_literal(value)?
        )),
        Filter::In { column, values } => {
            if values.is_empty() {
                // Equal to none of no values: no row.
                return Some("1 = 0".to_owned());
            }
            let literals = values
                .iter()
                .map(|v| d.value_literal(v))
                .collect::<Option<Vec<_>>>()?;
            Some(format!(
                "{} IN ({})",
                d.identifier(column),
                literals.join(", ")
            ))
        }
        Filter::AnyOf { filters } => {
            if filters.is_empty() {
                return Some("1 = 0".to_owned());
            }
            let parts = filters
                .iter()
                .map(|f| value_condition(d, request, f))
                .collect::<Option<Vec<_>>>()?;
            Some(format!("({})", parts.join(" OR ")))
        }
        Filter::AllOf { filters } => {
            let parts: Vec<String> = filters
                .iter()
                .filter_map(|f| value_condition(d, request, f))
                .collect();
            if parts.is_empty() {
                return None;
            }
            Some(format!("({})", parts.join(" AND ")))
        }
        Filter::HasRows {
            column,
            table,
            key,
            filters,
            at_least,
        } => {
            // Referred to by no row is no condition: every row meets it.
            if *at_least == 0 {
                return None;
            }
            let referring = d.identifier(key);
            let mut within = vec![format!("{referring} IS NOT NULL")];
            within.extend(
                filters
                    .iter()
                    .filter_map(|f| value_condition(d, request, f)),
            );
            let counted = if *at_least > 1 {
                format!("\n  GROUP BY {referring}\n  HAVING COUNT(*) >= {at_least}")
            } else {
                String::new()
            };
            Some(format!(
                "{} IN (\n  SELECT {referring}\n  FROM {}\n  WHERE {}{counted})",
                d.identifier(column),
                from(d, request, "filters", table).ok()?,
                within.join("\n    AND "),
            ))
        }
        // A time range: each bound the dialect writes a literal of ([`SqlDialect::time_literal`]); one it
        // does not is left out, widening the range.
        Filter::TimeRange {
            column,
            lower,
            upper,
        } => {
            let at = d.as_time(&d.identifier(column));
            let mut bounds = Vec::new();
            for (bound, below) in [(lower, true), (upper, false)] {
                let Some(bound) = bound else { continue };
                let Some(literal) = d.time_literal(&bound.value) else {
                    continue;
                };
                let op = match (below, bound.inclusive) {
                    (true, true) => ">=",
                    (true, false) => ">",
                    (false, true) => "<=",
                    (false, false) => "<",
                };
                bounds.push(format!("{at} {op} {literal}"));
            }
            (!bounds.is_empty()).then(|| bounds.join(" AND "))
        }
        Filter::KeyIn { .. } => None,
    }
}

/// A zone-less timestamp, of microseconds or nanoseconds since the
/// epoch, as a `TIMESTAMP 'YYYY-MM-DD HH:MM:SS.ffffff'` literal, the
/// microsecond rounded down (a window's bounds are widened past it); none
/// for another value, or a zoned one.
pub(crate) fn timestamp_literal(value: &Scalar) -> Option<String> {
    let Scalar::Timestamp {
        unit,
        zone: None,
        value,
    } = value
    else {
        return None;
    };
    let micros = match unit {
        sdm_contract::Unit::Us => i128::from(*value),
        sdm_contract::Unit::Ns => i128::from(*value).div_euclid(1_000),
    };
    let days = micros.div_euclid(86_400_000_000);
    let of_day = micros.rem_euclid(86_400_000_000);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i128::from(month <= 2);
    if !(1..=9999).contains(&year) {
        return None;
    }
    let seconds = of_day / 1_000_000;
    Some(format!(
        "TIMESTAMP '{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}.{:06}'",
        seconds / 3_600,
        seconds / 60 % 60,
        seconds % 60,
        of_day % 1_000_000
    ))
}

/// `value` as a literal every dialect reads alike, or none: a boolean, an
/// integer, a finite double written with a fraction or an exponent so it
/// reads as a double, or text in single quotes ([`quote::text`]) holding no
/// NUL. Any other value is not written.
pub(crate) fn plain_literal(value: &Scalar, text: impl Fn(&str) -> String) -> Option<String> {
    Some(match value {
        Scalar::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_owned(),
        Scalar::Int8(v) => v.to_string(),
        Scalar::Int16(v) => v.to_string(),
        Scalar::Int32(v) => v.to_string(),
        Scalar::Int64(v) => v.to_string(),
        Scalar::UInt8(v) => v.to_string(),
        Scalar::UInt16(v) => v.to_string(),
        Scalar::UInt32(v) => v.to_string(),
        Scalar::UInt64(v) => v.to_string(),
        Scalar::Float32(v) if v.is_finite() => double_text(f64::from(*v)),
        Scalar::Float64(v) if v.is_finite() => double_text(*v),
        Scalar::Utf8(s) if !s.contains('\0') => text(s),
        _ => return None,
    })
}

/// A finite double as the shortest text that reads back as it, with a
/// fraction or an exponent so no dialect reads an integer.
fn double_text(value: f64) -> String {
    let text = format!("{value:?}");
    if text.contains(['.', 'e', 'E']) {
        text
    } else {
        format!("{text}.0")
    }
}

/// One `SELECT` per key, in order, labelled by its label or position: the
/// table's rows, the key's distinct values among the rows holding all of
/// it ([`SqlDialect::distinct_keys`] for several columns), and the rows
/// missing part of it.
fn key_counts(
    d: &dyn SqlDialect,
    request: &DataRequest,
    keys: &[TableKey],
) -> Result<String, CoreError> {
    let tables = keys
        .iter()
        .map(|key| from(d, request, "keys", &key.table))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(keys
        .iter()
        .zip(tables)
        .enumerate()
        .map(|(position, (key, table))| {
            let position = key.label_at(position);
            let quoted: Vec<String> = key.columns.iter().map(|c| d.identifier(c)).collect();
            let missing = quoted
                .iter()
                .map(|c| format!("{c} IS NULL"))
                .collect::<Vec<_>>()
                .join(" OR ");
            let nulls = format!("COUNT(CASE WHEN {missing} THEN 1 END)");
            // A key the source keeps unique has one distinct value per row
            // holding all of it, so the reference counts only its nulls
            // (`_key_count_sql`, carried row P2--3).
            let distinct = match quoted.as_slice() {
                _ if key.unique => format!("COUNT(*) - {nulls}"),
                [one] => format!("COUNT(DISTINCT {one})"),
                several => d.distinct_keys(several, &table),
            };
            format!(
                "SELECT {position} AS k, COUNT(*) AS n, {distinct} AS d, {nulls} AS z\nFROM {table}"
            )
        })
        .collect::<Vec<_>>()
        .join("\nUNION ALL\n"))
}

/// One `SELECT` per time column, in order, labelled by its position: the
/// smallest and largest values, cast to the dialect's time-bounds representation.
fn time_bounds(
    d: &dyn SqlDialect,
    request: &DataRequest,
    columns: &[TableColumn],
) -> Result<String, CoreError> {
    let mut selects = Vec::with_capacity(columns.len());
    for (position, at) in columns.iter().enumerate() {
        let table = from(d, request, "columns", &at.table)?;
        let time = d.identifier(&at.column);
        selects.push(d.time_bounds_select(position, &time, &table));
    }
    Ok(selects.join("\nUNION ALL\n"))
}

/// A read of `table` against `seeds`, its table rendered, its seeds
/// numbered from `offset`.
#[allow(clippy::too_many_arguments, reason = "each a part of the read")]
fn seed_read<'a>(
    d: &'a dyn SqlDialect,
    request: &'a DataRequest,
    table: &'a Relation,
    key: &'a [String],
    columns: &'a [String],
    seeds: &'a KeySet,
    window: Option<&'a Window>,
    offset: usize,
    result_conversions: &'a [SqlResultConversion],
) -> Result<SeedRead<'a>, CoreError> {
    let seeds_name = d.seeds_for(request, table);
    Ok(SeedRead {
        dialect: d,
        request,
        table: from(d, request, "table", table)?,
        relation: table,
        key_relation: table,
        seeds_name,
        key,
        columns,
        seeds,
        window,
        offset,
        result_conversions,
    })
}

/// The key set a read binds, under the name it reads it by.
pub(crate) fn key_set(read: &SeedRead<'_>) -> SqlParam {
    SqlParam::KeySet {
        keys: read.seeds.clone(),
        relation: read.seeds_name.clone(),
    }
}

/// Refuses a read against a key set that names no columns.
fn no_columns(request: &DataRequest, columns: &[String]) -> Result<(), CoreError> {
    if columns.is_empty() {
        return Err(refused(request, "columns", "the request names no columns"));
    }
    Ok(())
}
