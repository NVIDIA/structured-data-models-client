// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Postgres dialect. Its capabilities are the optional requests
//! it has a rendering for, every one the core asks, so none falls back.
//!
//! Each rendering is the statement the reference's Postgres engine runs for
//! the same step (`rfm/backend/postgres`), so each statement's result is
//! that statement's ( gates on results, not text): the table
//! list, a table's columns, keys and foreign keys (`information_schema`, as
//! `PostgresTable` reads them), the preview, the key counts, the column
//! ranges, the repeated key, the time bounds (`MIN` and `MAX` in the
//! column's own type, which the core reads after) and the entity sample are
//! the reference's text but for the schema and table of a catalog read,
//! which the reference binds and the core writes in place. A key lookup and
//! a neighbor read return the reference's columns (the seed's batch
//! position, the row's columns, its number among its seed's,
//! `__kumo_row__`, and for a lookup the count of rows holding the key),
//! their seeds unpacked as below.
//!
//! The catalog answers are the reference's, read by [`read`] into the
//! contract's catalog answer. Every relation is read in two parts, a schema
//! and a table, as the reference names every table it reads
//! (`"schema"."table"`): a source given its schema (the provider's
//! namespace, contract v28) has each one-part name read under it; a source
//! given none has the session's current schema read once per run
//! (`describe` of its namespace, [`SqlDialect::settles_namespace`]) and
//! every relation named under that, as the reference reads
//! `current_schema` once and names it in every statement. A relation of
//! one part reaching a plan was read under no schema, since the session
//! has none, and is refused as the reference refuses it ([`unqualified`]).
//! A name the source does not hold under its schema answers no columns,
//! which the core refuses as the reference refuses a table it cannot find.
//!
//! A key set is bound as the reference's Postgres sampler binds one: JSON
//! text in the statement's one parameter, `$1`, unpacked by a common table
//! expression named as the plan's relation ([`SEEDS`]; `P1 d:131`). The
//! dialect writes it as the reference writes it (`pg_values::key_rows`,
//! ): each seed its key alone, or an object of `id` and the window's
//! bounds `e` and `s`, its batch its position (`WITH ORDINALITY`), split
//! past the reference's budget as it splits one ([`crate::key_text`]),
//! each later chunk's statement counting its batches from the seeds before
//! it; the provider binds the text it is handed. Postgres's own input
//! functions read each value ([`seed_cte`]): an integer or decimal key as
//! `bigint` or `numeric`, so the join compares the two keys by value,
//! exactly (an integer and a `numeric` meet when their values are equal,
//! whatever their scales, and two `numeric` values float64 would merge
//! stay apart; design choice 5, lesson 19).
//! Floating seeds use `numeric` only when the destination catalog declaration
//! names an integer or numeric column; any other key (a float destined for
//! REAL/DOUBLE PRECISION, a text) uses the joined column's declared type, put in place
//! of that column in one row of the table (`jsonb_populate_record`), so a
//! `real` key compares as a `real` and a `uuid`, an enum or a `varchar` key
//! as itself (the reference casts to the type it read from the catalog);
//! the batch as `bigint`; a seed time in the window column's own type, the
//! column compared in that type and ordered by it, as the reference does
//! (a text time column by its text, the seed's time in the text pandas
//! writes it).
//!
//! The statements are built once, by the shared builder ([`crate::sql`]),
//! through [`Postgres`]'s hooks: only what is Postgres's own is
//! here.

use std::collections::BTreeMap;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{Array, Int32Array, RecordBatch, StringArray};
use sdm_contract::catalog::{CatalogAnswer, CatalogColumn, CatalogForeignKey, CatalogKey, KeyKind};
use sdm_contract::data::{
    BATCH_COLUMN, DataRequest, DescribePart, Determinism, ExpectedSchema, MATCHES_COLUMN,
    NeighborLimit, NullOrder, ProviderCapabilities, Relation, SEED_BATCH, TextTimes, TieTerm,
    catalog_columns as c, field, seed_integer, seed_key_columns, views_unread,
};
use sdm_contract::types::ColumnType;
use sdm_contract::{CoreError, Detail, Scalar, Sentence};

use crate::key_text;
use crate::pg_values;
use crate::plan::SqlParam;
use crate::quote::identifier;
use crate::sql::{self, Sample, SeedRead, SqlDialect};

/// The dialect's name on the wire.
pub(crate) const NAME: &str = "postgres";

/// The name a statement reads its seeds by: the common table expression
/// the key set's JSON is unpacked into. A CTE's name shadows a table of
/// the same name only where the statement names it unqualified, and the
/// joined table is always named by its relation, so no name is lengthened
/// here; [`seeds_for`] still steps past a one-part relation of that name,
/// which would otherwise read the seeds.
const SEEDS: &str = "__sdm_seeds__";

/// The column of a neighbor read with a limit per seed, and of a key
/// lookup, numbering each row among its seed's: the reference's own name
/// (`__KUMO_ROW__`, which Postgres folds to lower case). Local to the
/// statement: never a column the core keeps, nor a name a caller is shown.
const ROW_COLUMN: &str = "__kumo_row__";

/// The CTE a statement joining `table` reads its seeds by: [`SEEDS`],
/// lengthened by underscores until it is not `table`'s one part, so a
/// source table of any name is read, never shadowed by the seeds.
fn seeds_for(table: &Relation) -> String {
    let mut name = SEEDS.to_owned();
    if let Some(single) = table.single() {
        while name == single {
            name.push('_');
        }
    }
    name
}

/// The most name parts a Postgres relation takes: a schema and a table
///.
const MOST_PARTS: usize = 2;

/// The Postgres dialect.
pub(crate) struct Postgres;

impl SqlDialect for Postgres {
    fn derived(&self, _request: &DataRequest, relation: &Relation, source: &str) -> Option<String> {
        let projected = self.projected(relation, source);
        if relation.found
            || matches!(
                _request,
                DataRequest::Lookup { .. }
                    | DataRequest::Neighbors { .. }
                    | DataRequest::PathTotals { .. }
            )
        {
            Some(projected)
        } else {
            Some(format!(
                "{projected} AS {}",
                self.identifier("__sdm_projection")
            ))
        }
    }

    fn subquery(&self, request: &DataRequest, text: String) -> String {
        if matches!(
            request,
            DataRequest::Lookup { .. }
                | DataRequest::Neighbors { .. }
                | DataRequest::PathTotals { .. }
        ) {
            text
        } else {
            format!("{text} AS {}", self.identifier("__sdm_projection"))
        }
    }

    /// Text ordered by its bytes, whatever the database's collation.
    fn binary_order(&self, column: &str, text: bool) -> String {
        if text {
            format!("{column} COLLATE \"C\"")
        } else {
            column.to_owned()
        }
    }

    fn name(&self) -> &'static str {
        NAME
    }

    /// What a Postgres source answers through this layer.
    /// A value filter's literal, its text written as an escape string
    /// where it holds a backslash ([`text`]).
    fn value_literal(&self, value: &Scalar) -> Option<String> {
        sql::plain_literal(value, text)
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            compares_stored_times: false,
            opaque_vendor: None,
            samples_by_key_dtype: false,
            derived_relations: true,
            grouped_relations: true,
            group_memberships: true,
            group_member_reads: true,
            group_member_paths: false,
            grouped_parts: true,
            derived_times: true,
            stable_inference: true,
            join_paths: true,
            neighbor_lookback: false,
            keys_optional: false,
            key_enforcement: false,
            sample_rows: false,
            optional: sql::rendered(),
            filters: sdm_contract::data::FilterKind::ALL.into(),
            max_keys_per_request: None,
            // `setseed` before `ORDER BY random` repeats the draw on one
            // server (register entry RS-6).
            sampling: Determinism::SeededStable,
            // The reference hashes the seed's text into `setseed`'s range, so
            // it takes any integer seed (`_postgres_seed`).
            max_seed: u64::MAX,
            // The reference's engine reads a SQL source's text times one by
            // one (register DT-7).
            text_times: Some(TextTimes::ValueByValue),
            // Postgres orders a null after every value ascending, the order
            // every term the core asks with nulls among its values has: the
            // reference's neighbor order is the time column descending, then
            // the key (or each other column) ascending, and the time column's
            // nulls never reach the order, since the window that comes with a
            // time column leaves them out (register ORD-2). Each term is still
            // rendered with the null order the core writes into it.
            null_order: Some(NullOrder::Last),
            // The reference's Postgres sampler neither reads the indexes nor
            // warns of missing ones.
            index_advice: None,
            // Every optional request is rendered: none falls back.
            fallback_text_order: None,
            fallback: None,
            // Postgres's driver reads a NaN as missing.
            reads_nan_as_missing: true,
            database: None,
            column_affinities: false,
            reads_tables_as_they_stand: false,
            namespace: Vec::new(),
            tries_upper_case_names: false,
            namespace_first: false,
            view: None,
        }
    }

    /// A schema and a table, each quoted alone, never split on a dot.
    fn most_parts(&self) -> usize {
        MOST_PARTS
    }

    /// A Postgres source given its schema is read under it (contract v28):
    /// one part (design fix C).
    fn namespace_depth(&self) -> usize {
        1
    }

    /// A source given no schema has the session's current one read once
    /// per run, and every relation named under it, as the reference reads
    /// `current_schema` once and names it in every statement.
    fn settles_namespace(&self) -> bool {
        true
    }

    fn unqualified(&self, relation: &Relation) -> Option<CoreError> {
        unqualified(relation)
    }

    fn seeds_for(&self, _request: &DataRequest, table: &Relation) -> String {
        seeds_for(table)
    }

    /// The common table expression the key set's JSON is unpacked into
    /// ([`seed_cte`]).
    fn seeds_prelude(&self, read: &SeedRead<'_>) -> Result<String, CoreError> {
        seed_cte(read)
    }

    /// `MIN` and `MAX` of the column in its own type, as the reference's
    /// `_get_min_max_time_dict` writes them; the core reads each bound of
    /// whatever time type as the reference's host reads it (a `timestamptz`
    /// at its UTC instant, a date at its midnight, a text by the provider's
    /// reading), so the plan expects whatever schema the source answers
    /// ([`expected`]).
    fn time_bounds_select(&self, position: usize, time: &str, table: &str) -> String {
        format!(
            "SELECT {position} AS table_index, MIN({time}) AS min_date, MAX({time}) AS max_date\nFROM {table}"
        )
    }

    fn inference_order(&self, keys: &str, seed: u64) -> String {
        format!("hashtextextended(ROW({keys})::text, {seed}), {keys}")
    }

    /// Any integer: the reference hashes its text (`_postgres_seed`).
    fn sample_seed(&self, request: &DataRequest, seed: &Scalar) -> Result<i128, CoreError> {
        seed_integer(seed).ok_or_else(|| {
            sdm_contract::data::refused(request, "seed", "a sample's seed is an integer")
        })
    }

    /// The reference's sample of an entity table on Postgres
    /// (`_sample_entity_table`): `setseed` with the seed's place in its
    /// range ([`seed_value`]), then the columns asked for, from the rows that
    /// meet each not-null filter, in `random` order, the first `n`, in its
    /// text (register entry RS-6).
    fn sample(&self, sample: &Sample<'_>) -> Vec<String> {
        vec![
            format!("SELECT setseed({})", float_text(seed_value(sample.seed))),
            format!(
                "SELECT {}\nFROM {}{}\nORDER BY random()\nLIMIT {}",
                sample.projected, sample.table, sample.filtered, sample.n
            ),
        ]
    }

    /// The reference's `_by_time`: complete windows ordered by seed and
    /// time column. The order matters for float32 label aggregation.
    fn neighbors_all(&self, read: &SeedRead<'_>) -> String {
        let mut text = read.joined();
        if let Some(window) = read.window {
            text.push_str(&format!(
                "\nORDER BY s.{}, t.{}",
                identifier(SEED_BATCH),
                identifier(&window.column),
            ));
        }
        text
    }

    fn order_term(&self, term: &TieTerm, alias: &str, _windowed: Option<&str>) -> String {
        let column = format!("{alias}{}", self.identifier(&term.column));
        let value = if term.as_timestamp {
            self.as_time(&column)
        } else if term.string_like {
            format!("CAST({column} AS text)")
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

    /// The reference's `_by_fkey` on Postgres with a limit per seed:
    /// the first rows of each seed in
    /// `order`, read for each seed (`JOIN LATERAL`, as the reference reads
    /// them), the result in `(batch, order)`. The window's column is
    /// compared in its own type with the seed's time read in that type
    /// ([`seed_cte`]), as the reference compares them.
    fn neighbors_per_seed(
        &self,
        read: &SeedRead<'_>,
        limit: &NeighborLimit,
        terms: &[TieTerm],
    ) -> String {
        let positioned = positioned(read.columns);
        let order = terms
            .iter()
            .map(|t| self.order_term(t, "t.", None))
            .collect::<Vec<_>>()
            .join(", ");
        let inner = positioned
            .iter()
            .map(|(alias, column)| format!("t.{} AS {alias}", identifier(column)))
            .collect::<Vec<_>>()
            .join(", ");
        let outer = positioned
            .iter()
            .map(|(alias, column)| format!("n.{alias} AS {}", identifier(column)))
            .collect::<Vec<_>>()
            .join(", ");
        // A lateral read would rebuild the membership join for every seed.
        // Keep LIMIT for expressions and values outside Postgres's bigint range.
        if read.relation.membership.is_some()
            && let NeighborLimit::Unsigned(n) = limit
            && i64::try_from(*n).is_ok()
        {
            return format!(
                "SELECT n.b AS {batch}, {outer}, n.r AS {row}\nFROM (\n  \
                 SELECT s.{position} AS b, {inner},\n         \
                 ROW_NUMBER() OVER (PARTITION BY s.{position} ORDER BY {order}) AS r\n  \
                 FROM {seeds} s JOIN {table} t ON {within}\n\
                 ) AS n\nWHERE n.r <= {n}\nORDER BY n.b, n.r",
                batch = identifier(BATCH_COLUMN),
                position = identifier(SEED_BATCH),
                row = identifier(ROW_COLUMN),
                seeds = read.seeds(),
                table = read.table,
                within = read.within("t.").join("\n    AND "),
            );
        }
        let limit = crate::sql::neighbor_limit(limit);
        format!(
            "SELECT {batch}, {outer}, n.r AS {row}\nFROM {seeds} s\nCROSS JOIN LATERAL (\n  SELECT {inner}, ROW_NUMBER() OVER (ORDER BY {order}) AS r\n  FROM {table} t\n  WHERE {within}\n  ORDER BY {order}\n  LIMIT {limit}\n) AS n\nORDER BY s.{batch_column}, n.r",
            batch = read.batch(),
            seeds = read.seeds(),
            table = read.table,
            within = read.within("t.").join("\n    AND "),
            batch_column = identifier(SEED_BATCH),
            row = identifier(ROW_COLUMN),
        )
    }

    /// A limit per seed comes with an order, and an order with a limit.
    fn neighbors_unpaired(&self, read: &SeedRead<'_>) -> Result<String, CoreError> {
        Err(sdm_contract::data::refused(
            read.request,
            "order",
            "a limit per seed comes with an order, and an order with a limit",
        ))
    }

    /// The reference's key lookup (`_by_pkey` on Postgres): one row of the
    /// table per seed whose key it holds, its columns as the reference's
    /// result has them, the seed's batch position, the row's columns, its
    /// number among the rows holding the key (1) and their count, the result
    /// in batch order.
    fn lookup(&self, read: &SeedRead<'_>) -> String {
        let positioned = positioned(read.columns);
        let batch = identifier(SEED_BATCH);
        let inner = positioned
            .iter()
            .map(|(alias, column)| format!("t.{} AS {alias}", identifier(column)))
            .collect::<Vec<_>>()
            .join(", ");
        let outer = positioned
            .iter()
            .map(|(alias, column)| format!("l.{alias} AS {}", identifier(column)))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "SELECT l.b AS {helper}, {outer}, l.r AS {row}, l.m AS {matches}\nFROM (\n  SELECT s.{batch} AS b, {inner},\n         ROW_NUMBER() OVER (PARTITION BY s.{batch}\n           ORDER BY {keyed}) AS r,\n         COUNT(*) OVER (PARTITION BY s.{batch}) AS m\n  FROM {seeds} s\n  JOIN {table} t\n    ON {on}\n) AS l\nWHERE l.r = 1\nORDER BY l.b",
            helper = identifier(BATCH_COLUMN),
            matches = identifier(MATCHES_COLUMN),
            row = identifier(ROW_COLUMN),
            keyed = read
                .key
                .iter()
                .map(|k| format!("t.{}", identifier(k)))
                .collect::<Vec<_>>()
                .join(", "),
            seeds = read.seeds(),
            table = read.table,
            on = read.seed_join("t.", "="),
        )
    }

    fn describe(
        &self,
        request: &DataRequest,
        tables: &[Relation],
        part: DescribePart,
        namespace: &[String],
    ) -> Result<(String, Vec<SqlParam>), CoreError> {
        Ok((describe(request, tables, part, namespace)?, vec![]))
    }

    fn expected(&self, request: &DataRequest) -> ExpectedSchema {
        expected(request)
    }

    fn read(
        &self,
        _request: &DataRequest,
        part: DescribePart,
        batches: &[RecordBatch],
    ) -> Result<CatalogAnswer, CoreError> {
        read(part, batches)
    }

    fn conform(
        &self,
        schema: &arrow_schema::SchemaRef,
        batches: &[RecordBatch],
        float_text: fn(f64) -> String,
    ) -> Result<Option<sql::Batches>, CoreError> {
        pg_values::conform(schema, batches, float_text)
    }

    fn key_rows(
        &self,
        request: &DataRequest,
        schema: &arrow_schema::SchemaRef,
        batches: &[RecordBatch],
        float_text: fn(f64) -> String,
    ) -> Result<Option<Vec<String>>, CoreError> {
        pg_values::key_rows(request, schema, batches, float_text).map(Some)
    }

    /// The reference's budget of a key set's JSON text (`_chunk_rows`,
    /// `PG/sampler.py:125-182`).
    fn key_budget(&self) -> Option<usize> {
        Some(key_text::BUDGET)
    }
}

/// The refusal of a relation of one part: every relation is read under a
/// schema, the source's or the session's current one, so one of one part
/// reaching a plan was read under none, which the reference refuses before
/// it reads a table (`Graph.from_postgres`).
fn unqualified(relation: &Relation) -> Option<CoreError> {
    (relation.source.len() < MOST_PARTS).then(no_current_schema)
}

/// The reference's refusal of a source given no schema whose session has
/// none (`current_schema` null): `No current 'schema' set. Please
/// specify the PostgreSQL schema manually`.
fn no_current_schema() -> CoreError {
    CoreError::new(
        Sentence::NoCurrentSchema,
        "the source names no schema and the session has no current one",
    )
    .with_field("database", Detail::text(NAME))
}

/// The schema a source's tables are listed in: the provider's namespace,
/// the source's schema or the session's current one the core read (a
/// namespace deeper than the schema is refused before, by `deeper`), as a
/// literal; refused where the session has none.
fn listed_in(namespace: &[String]) -> Result<String, CoreError> {
    namespace
        .first()
        .map(|schema| text(schema))
        .ok_or_else(no_current_schema)
}

/// The schema and table a relation names, each a literal for a catalog
/// read by name, as the reference binds them.
fn schema_and_name(relation: &Relation) -> Result<(String, String), CoreError> {
    match relation.source.as_slice() {
        [schema, table] => Ok((text(schema), text(table))),
        _ => Err(unqualified(relation).unwrap_or_else(|| {
            CoreError::new(
                Sentence::Internal,
                "a relation past the parts the dialect takes reached its catalog read",
            )
        })),
    }
}

/// The catalog's object id of the relation `schema` and `table` name, each
/// compared as written, as the reference finds a table; null where the
/// source holds none.
fn oid(schema: &str, table: &str) -> String {
    format!(
        "(SELECT c.oid FROM pg_catalog.pg_class c\n         JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace\n         WHERE n.nspname = {schema} AND c.relname = {table})"
    )
}

/// The reference's catalog answers' columns, by name.
mod catalog {
    pub const TABLE_NAME: &str = "table_name";
    pub const COLUMN_NAME: &str = "column_name";
    pub const DATA_TYPE: &str = "data_type";
    pub const UDT_NAME: &str = "udt_name";
    pub const NUMERIC_SCALE: &str = "numeric_scale";
    pub const IS_NULLABLE: &str = "is_nullable";
    pub const TABLE_SCHEMA: &str = "table_schema";
    pub const FORMAT_TYPE: &str = "format_type";
    pub const CONSTRAINT_TYPE: &str = "constraint_type";
    pub const CONSTRAINT_NAME: &str = "constraint_name";
    pub const ORDINAL_POSITION: &str = "ordinal_position";
    pub const CURRENT_SCHEMA: &str = "current_schema";
}

/// The schema a Postgres answer to `request` has: the reference's catalog
/// reads' own for the table list, a table's columns, keys and foreign keys
/// ([`describe`]), what the contract fixes for every other request
/// (`DataRequest::expected`).
fn expected(request: &DataRequest) -> ExpectedSchema {
    use ColumnType::{Int32, Utf8};
    use catalog as k;
    let part = match request {
        DataRequest::Describe { part, .. } => part,
        // The bounds in the column's own type (time_bounds).
        DataRequest::TimeBounds { .. } => return ExpectedSchema::Discover {},
        _ => return request.expected(),
    };
    let fields = match part {
        // No view is read here: only a dialect that reads views answers it.
        DescribePart::KeyEnforcement | DescribePart::ViewDefinition => {
            return ExpectedSchema::Discover {};
        }
        DescribePart::Tables => vec![field(k::TABLE_NAME, Utf8, false)],
        DescribePart::Columns => vec![
            field(k::COLUMN_NAME, Utf8, false),
            field(k::DATA_TYPE, Utf8, false),
            field(k::UDT_NAME, Utf8, false),
            field(k::NUMERIC_SCALE, Int32, true),
            field(k::IS_NULLABLE, Utf8, false),
            field(k::TABLE_SCHEMA, Utf8, false),
            field(k::TABLE_NAME, Utf8, false),
            field(k::FORMAT_TYPE, Utf8, false),
        ],
        DescribePart::Keys => vec![
            field(k::CONSTRAINT_TYPE, Utf8, false),
            field(k::CONSTRAINT_NAME, Utf8, false),
            field(k::COLUMN_NAME, Utf8, false),
            field(k::ORDINAL_POSITION, Int32, false),
        ],
        DescribePart::ForeignKeys => vec![
            field(k::CONSTRAINT_NAME, Utf8, false),
            field(k::COLUMN_NAME, Utf8, false),
            field(k::TABLE_SCHEMA, Utf8, false),
            field(k::TABLE_NAME, Utf8, false),
            field(k::COLUMN_NAME, Utf8, false),
            field(k::ORDINAL_POSITION, Int32, false),
        ],
        // The old client's read of the session's schema, null where the
        // search path holds none.
        DescribePart::Namespace => vec![field(k::CURRENT_SCHEMA, Utf8, true)],
        DescribePart::Indexes | DescribePart::IndexColumns => {
            return request.expected();
        }
    };
    ExpectedSchema::Schema {
        fields,
        optional: Vec::new(),
    }
}

/// A Postgres answer to a `describe` of `part`, which holds [`expected`]'s
/// schema, read into the contract's catalog answer as the reference reads
/// its own (`PostgresTable`): a column's declared type its `format_type`,
/// declared `NOT NULL` where `is_nullable` is `NO`; a key's columns by
/// their position in it, each constraint once, by its name; a foreign key's
/// columns and the columns it refers to the same way, numbered by name.
/// The indexes, which the reference never reads, are in the contract's own
/// shape ([`sdm_contract::catalog_read::standard`]).
fn read(part: DescribePart, batches: &[RecordBatch]) -> Result<CatalogAnswer, CoreError> {
    use catalog as k;
    match part {
        // No view is read here: only a dialect that reads views answers it.
        DescribePart::KeyEnforcement | DescribePart::ViewDefinition => Err(views_unread()),
        DescribePart::Tables => sdm_contract::catalog_read::tables(batches, k::TABLE_NAME),
        DescribePart::Columns => {
            let mut found = Vec::new();
            for batch in batches {
                let names = sdm_contract::catalog_read::strings(batch, k::COLUMN_NAME)?;
                let nullable = sdm_contract::catalog_read::strings(batch, k::IS_NULLABLE)?;
                let declared = sdm_contract::catalog_read::strings(batch, k::FORMAT_TYPE)?;
                for row in 0..batch.num_rows() {
                    found.push(CatalogColumn {
                        name: sdm_contract::catalog_read::text(names, row).unwrap_or_default(),
                        declared_type: sdm_contract::catalog_read::text(declared, row)
                            .unwrap_or_default(),
                        not_null: sdm_contract::catalog_read::text(nullable, row).as_deref()
                            == Some("NO"),
                        primary_key: false,
                        key_nullable: false,
                        unique: false,
                        dtype: None,
                    });
                }
            }
            Ok(CatalogAnswer::Columns(found))
        }
        DescribePart::Keys => {
            let mut keys: BTreeMap<(String, String), Vec<(i32, String)>> = BTreeMap::new();
            for batch in batches {
                let kinds = sdm_contract::catalog_read::strings(batch, k::CONSTRAINT_TYPE)?;
                let names = sdm_contract::catalog_read::strings(batch, k::CONSTRAINT_NAME)?;
                let columns = sdm_contract::catalog_read::strings(batch, k::COLUMN_NAME)?;
                let positions = int32s(batch, 3)?;
                for row in 0..batch.num_rows() {
                    keys.entry((
                        sdm_contract::catalog_read::text(names, row).unwrap_or_default(),
                        sdm_contract::catalog_read::text(kinds, row).unwrap_or_default(),
                    ))
                    .or_default()
                    .push((
                        positions.value(row),
                        sdm_contract::catalog_read::text(columns, row).unwrap_or_default(),
                    ));
                }
            }
            let keys: Vec<CatalogKey> = keys
                .into_iter()
                .map(|((_, kind), mut columns)| {
                    columns.sort();
                    CatalogKey {
                        kind: match kind.as_str() {
                            "PRIMARY KEY" => KeyKind::Primary,
                            "UNIQUE" => KeyKind::Unique,
                            "FOREIGN KEY" => KeyKind::Foreign,
                            _ => KeyKind::Other,
                        },
                        columns: columns.into_iter().map(|(_, c)| c).collect(),
                        index: None,
                        enforced: true,
                    }
                })
                .collect();
            // A key of several columns is read as it is declared; the
            // core makes no table's key of one, as DuckDB's and SQLite's
            // references do not (the reference's Postgres graph discovery
            // fails on one, `_get_source_columns`; E-4).
            Ok(CatalogAnswer::Keys(keys))
        }
        DescribePart::ForeignKeys => {
            // By position: the answer names two columns `column_name`.
            let mut keys: BTreeMap<String, (String, Vec<ColumnPair>)> = BTreeMap::new();
            for batch in batches {
                let names = strings_at(batch, 0)?;
                let columns = strings_at(batch, 1)?;
                let tables = strings_at(batch, 3)?;
                let referenced = strings_at(batch, 4)?;
                let positions = int32s(batch, 5)?;
                for row in 0..batch.num_rows() {
                    let entry = keys
                        .entry(sdm_contract::catalog_read::text(names, row).unwrap_or_default())
                        .or_insert_with(|| {
                            (
                                sdm_contract::catalog_read::text(tables, row).unwrap_or_default(),
                                vec![],
                            )
                        });
                    entry.1.push((
                        positions.value(row),
                        sdm_contract::catalog_read::text(columns, row).unwrap_or_default(),
                        sdm_contract::catalog_read::text(referenced, row).unwrap_or_default(),
                    ));
                }
            }
            // A foreign key of several columns is read as it is declared;
            // the core links by none, as DuckDB's and SQLite's references
            // do not (the reference's Postgres graph discovery fails on
            // one, `_get_source_foreign_keys`; E-4).
            Ok(CatalogAnswer::ForeignKeys(
                keys.into_values()
                    .zip(0_i64..)
                    .map(|((table, mut pairs), key)| {
                        pairs.sort();
                        CatalogForeignKey {
                            key,
                            referenced_table: table,
                            columns: pairs.iter().map(|(_, c, _)| c.clone()).collect(),
                            referenced_columns: pairs.into_iter().map(|(_, _, r)| r).collect(),
                        }
                    })
                    .collect(),
            ))
        }
        // The schema, none where the session has none.
        DescribePart::Namespace => {
            sdm_contract::catalog_read::namespace(batches, k::CURRENT_SCHEMA)
        }
        DescribePart::Indexes | DescribePart::IndexColumns => {
            sdm_contract::catalog_read::standard(part, batches)
        }
    }
}

/// One column pair of a foreign key: its position, its column and the
/// column it refers to.
type ColumnPair = (i32, String, String);

fn unread(at: usize, message: &str) -> CoreError {
    CoreError::new(Sentence::Internal, message).with_field("position", Detail::text(at.to_string()))
}

/// The text column at `at` of `batch`.
fn strings_at(batch: &RecordBatch, at: usize) -> Result<&StringArray, CoreError> {
    batch
        .columns()
        .get(at)
        .and_then(|c| c.as_string_opt::<i32>())
        .ok_or_else(|| unread(at, "a catalog answer's column is not of its checked type"))
}

/// The `int32` column at `at` of `batch`, holding no null.
fn int32s(batch: &RecordBatch, at: usize) -> Result<&Int32Array, CoreError> {
    batch
        .columns()
        .get(at)
        .and_then(|c| c.as_primitive_opt::<Int32Type>())
        .filter(|c| c.null_count() == 0)
        .ok_or_else(|| unread(at, "a catalog answer's column is not of its checked type"))
}

/// One part of the catalog, in the contract's shape. The table list and
/// the indexes are read whole, as the reference reads the table list, and
/// a table list naming tables answers each the source holds (asked when a
/// named table's columns could not be read); the columns, keys and foreign
/// keys are read one table at a time, as the reference reads them.
fn describe(
    request: &DataRequest,
    tables: &[Relation],
    part: DescribePart,
    namespace: &[String],
) -> Result<String, CoreError> {
    let one = || schema_and_name(sql::one_table(request, tables)?);
    Ok(match part {
        // No view is read here: only a dialect that reads views answers it.
        DescribePart::KeyEnforcement | DescribePart::ViewDefinition => return Err(views_unread()),
        // The reference's listing (`Graph.from_postgres`'s,
        // `information_schema` the base tables of the schema, by name), as
        // it writes it but for the schema, which it binds and the core
        // writes in place.
        DescribePart::Tables if tables.is_empty() => {
            format!(
                "SELECT table_name\nFROM information_schema.tables\nWHERE table_schema = {}\n  AND table_type = 'BASE TABLE'\nORDER BY table_name",
                listed_in(namespace)?,
            )
        }
        // Each named relation the source holds under its schema.
        DescribePart::Tables => {
            let mut selects = Vec::with_capacity(tables.len());
            for table in tables {
                let (schema, name) = schema_and_name(table)?;
                selects.push(format!(
                    "SELECT relname AS table_name\nFROM pg_catalog.pg_class\nWHERE oid = {}",
                    oid(&schema, &name)
                ));
            }
            selects.join("\nUNION ALL\n")
        }
        // The reference's three reads of one table (`_get_source_columns`
        // and `_get_source_foreign_keys`), as it writes them but for the
        // schema and table, which it binds and the core writes in place.
        DescribePart::Columns => {
            let (schema, name) = one()?;
            format!(
                "SELECT c.column_name, c.data_type, c.udt_name,\n       c.numeric_scale, c.is_nullable, c.table_schema,\n       c.table_name,\n       pg_catalog.format_type(a.atttypid, a.atttypmod)\nFROM information_schema.columns c\nJOIN pg_catalog.pg_namespace n\n  ON n.nspname = c.table_schema\nJOIN pg_catalog.pg_class rel\n  ON rel.relnamespace = n.oid AND rel.relname = c.table_name\nJOIN pg_catalog.pg_attribute a\n  ON a.attrelid = rel.oid AND a.attname = c.column_name\n AND a.attnum > 0 AND NOT a.attisdropped\nWHERE c.table_schema = {schema} AND c.table_name = {name}\nORDER BY c.ordinal_position",
            )
        }
        DescribePart::Keys => {
            let (schema, name) = one()?;
            format!(
                "SELECT tc.constraint_type, tc.constraint_name,\n       kcu.column_name, kcu.ordinal_position\nFROM information_schema.table_constraints tc\nJOIN information_schema.key_column_usage kcu\n  ON tc.constraint_catalog = kcu.constraint_catalog\n AND tc.constraint_schema = kcu.constraint_schema\n AND tc.constraint_name = kcu.constraint_name\nWHERE tc.table_schema = {schema} AND tc.table_name = {name}\n  AND tc.constraint_type IN ('PRIMARY KEY', 'UNIQUE', 'FOREIGN KEY')"
            )
        }
        DescribePart::ForeignKeys => {
            let (schema, name) = one()?;
            format!(
                "SELECT tc.constraint_name, kcu.column_name,\n       target_kcu.table_schema, target_kcu.table_name,\n       target_kcu.column_name, kcu.ordinal_position\nFROM information_schema.table_constraints tc\nJOIN information_schema.referential_constraints rc\n  ON tc.constraint_catalog = rc.constraint_catalog\n AND tc.constraint_schema = rc.constraint_schema\n AND tc.constraint_name = rc.constraint_name\nJOIN information_schema.key_column_usage kcu\n  ON tc.constraint_catalog = kcu.constraint_catalog\n AND tc.constraint_schema = kcu.constraint_schema\n AND tc.constraint_name = kcu.constraint_name\nJOIN information_schema.key_column_usage target_kcu\n  ON rc.unique_constraint_catalog = target_kcu.constraint_catalog\n AND rc.unique_constraint_schema = target_kcu.constraint_schema\n AND rc.unique_constraint_name = target_kcu.constraint_name\n AND target_kcu.ordinal_position = kcu.position_in_unique_constraint\nWHERE tc.constraint_type = 'FOREIGN KEY'\n  AND tc.table_schema = {schema} AND tc.table_name = {name}\nORDER BY tc.constraint_name, kcu.ordinal_position"
            )
        }
        // The schema every relation of one part is read in: the source's,
        // else the session's current one, which the core reads once per run
        // with the old client's statement (`Graph.from_postgres`), null
        // where the search path holds no schema.
        DescribePart::Namespace => match namespace.first() {
            Some(schema) => format!("SELECT {} AS current_schema", text(schema)),
            None => "SELECT current_schema()".to_owned(),
        },
        // Never asked (no index advice is declared), and rendered: the
        // index's columns in order, an expression's position a null name.
        DescribePart::IndexColumns => {
            let (schema, name) = one()?;
            let index = oid(&schema, &name);
            format!(
                "SELECT a.attname::text AS {name}\nFROM pg_catalog.pg_index i\nCROSS JOIN LATERAL unnest(i.indkey::int2[]) WITH ORDINALITY AS n(attnum, position)\nLEFT JOIN pg_catalog.pg_attribute a\n  ON a.attrelid = i.indrelid AND a.attnum = n.attnum\nWHERE i.indexrelid = {index}\nORDER BY n.position",
                name = identifier(c::NAME),
            )
        }
        DescribePart::Indexes => {
            sql::whole(request, tables)?;
            // Each index of a table of the source's schema, its columns in
            // order, an expression's position a null name (unresolved).
            let within = format!(
                "(SELECT n.oid FROM pg_catalog.pg_namespace n WHERE n.nspname = {})",
                listed_in(namespace)?
            );
            format!(
                "SELECT t.relname::text AS {table},\n       {columns} AS {names}\nFROM pg_catalog.pg_index i\nJOIN pg_catalog.pg_class t ON t.oid = i.indrelid\nWHERE t.relnamespace = {within}\nORDER BY t.relname, i.indexrelid",
                table = identifier(c::TABLE),
                columns = attribute_names("i.indrelid", "i.indkey::int2[]"),
                names = identifier(c::COLUMNS),
            )
        }
    })
}

/// The names of `relation`'s attributes numbered in `numbers`, in their
/// order, as a `text[]`; a number naming no attribute (an index's
/// expression) a null.
fn attribute_names(relation: &str, numbers: &str) -> String {
    format!(
        "ARRAY(SELECT a.attname::text\n             FROM unnest({numbers}) WITH ORDINALITY AS n(attnum, position)\n             LEFT JOIN pg_catalog.pg_attribute a\n               ON a.attrelid = {relation} AND a.attnum = n.attnum\n             ORDER BY n.position)"
    )
}

/// The reference's map of an integer seed into `setseed`'s `[-1, 1]`
/// (`_postgres_seed`): the first eight bytes of BLAKE2b-64 of the seed's
/// decimal text, read big-endian, scaled as Python's floats scale it
/// (`2.0 * value / (2**64 - 1) - 1.0`, each step rounded to a double).
pub(crate) fn seed_value(seed: i128) -> f64 {
    let digest = crate::blake2b::digest8(seed.to_string().as_bytes());
    let value = u64::from_be_bytes(digest);
    #[allow(
        clippy::cast_precision_loss,
        reason = "an integer to the nearest double, as the reference computes it"
    )]
    let (value, most) = (value as f64, u64::MAX as f64);
    2.0 * value / most - 1.0
}

/// A finite double as the shortest text that reads back as it, with a
/// fraction or an exponent so Postgres reads a `double precision`.
fn float_text(value: f64) -> String {
    let text = format!("{value:?}");
    if text.contains(['.', 'e', 'E']) {
        text
    } else {
        format!("{text}.0")
    }
}

/// Whether `window`'s column holds instants (`timestamp with time zone`),
/// by the catalog's declaration of it.
fn zoned(window: &sdm_contract::data::Window) -> bool {
    window.source_type.as_deref().is_some_and(|t| {
        let kind = t.trim().to_lowercase();
        kind.starts_with("timestamptz")
            || (kind.starts_with("timestamp") && kind.ends_with("with time zone"))
    })
}

/// The common table expression, named as `read`'s key set, that unpacks
/// the key set bound as `$1` (the module's binding): one row per JSON row,
/// each key column read as [`key_type`] says, else in the type the table
/// declares for the key column it joins, put in place of that column in one
/// row of the table (`jsonb_populate_record` over it); a seed time a bound
/// of the window names in the type the table declares for the window's
/// column, the same way, as the reference casts its seeds to the column's
/// type; the batch as `bigint`; with its trailing line break.
fn seed_cte(read: &SeedRead<'_>) -> Result<String, CoreError> {
    if read.relation.membership.is_some() {
        return member_seed_cte(read);
    }
    let (request, key, seeds, window) = (read.request, read.key, read.seeds, read.window);
    // The key columns, then the window's, as a table of the source holds
    // them, whose row type gives each its declared type.
    // A join path's key is typed by the first table its seeds meet, its
    // window by the aggregated table: each by its own row.
    let separate = read.key_relation != read.relation;
    let mut typed: Vec<String> = if separate { Vec::new() } else { key.to_vec() };
    // A derived time is no column of a table: its bounds are read as
    // timestamps of no zone, which a date compares with at its midnight.
    let derived = window.is_some_and(|w| {
        read.relation
            .derived_time
            .as_ref()
            .is_some_and(|time| time.column == w.column)
    });
    typed.extend(window.filter(|_| !derived).map(|w| w.column.clone()));
    let unread = || {
        sql::not_taken(
            request,
            "table",
            "a key or window column of a relation that reads no column of a table",
        )
    };
    let (row_relation, typed) = typed_row(read.relation, typed).ok_or_else(unread)?;
    let row_type = sql::from(read.dialect, request, "table", &row_relation)?;
    let (key_row_type, key_columns, window_column) = if separate {
        let (key_relation, key_columns) =
            typed_row(read.key_relation, key.to_vec()).ok_or_else(unread)?;
        (
            Some(sql::from(read.dialect, request, "table", &key_relation)?),
            key_columns,
            typed,
        )
    } else {
        let (key_columns, window_column) = typed.split_at(key.len());
        (None, key_columns.to_vec(), window_column.to_vec())
    };
    let seed_keys = seed_key_columns(key.len());
    let carried = seeds
        .columns
        .iter()
        .filter(|c| seed_keys.contains(&c.name))
        .count();
    if carried != key.len() {
        return Err(sdm_contract::data::refused(
            request,
            "seeds",
            "the seeds do not carry every key column",
        ));
    }
    // Each seed as the old client writes it (`pg_values::key_rows`): its
    // key alone, or an object of `id` and the window's bounds.
    let others: Vec<&str> = seeds
        .columns
        .iter()
        .map(|c| c.name.as_str())
        .filter(|name| !seed_keys.iter().any(|k| k == name) && *name != SEED_BATCH)
        .collect();
    let fields: BTreeMap<&str, String> = key_text::fields(others.iter().copied(), request)
        .into_iter()
        .collect();
    let id = if others.is_empty() {
        Path::root()
    } else {
        Path::root().field("id")
    };
    let mut selects = Vec::with_capacity(seeds.columns.len());
    let mut built = Vec::with_capacity(key.len());
    let mut timed = Vec::new();
    for (position, column) in seeds.columns.iter().enumerate() {
        let read = if let Some(at) = seed_keys.iter().position(|k| *k == column.name) {
            let path = if key.len() == 1 {
                id.clone()
            } else {
                id.at(at)
            };
            match key_type(column) {
                Some(kind) => format!("({})::{kind}", path.text),
                None => {
                    built.push(format!("{}, {}", text(&key_columns[at]), path.json));
                    format!("k.{}", identifier(&key_columns[at]))
                }
            }
        } else if column.name == SEED_BATCH {
            batch_select(read.offset)
        } else {
            let path = Path::root().field(&fields[column.name.as_str()]);
            if !derived
                && window.is_some_and(|w| {
                    [&w.lower, &w.upper]
                        .into_iter()
                        .flatten()
                        .any(|bound| bound.seed_column == column.name)
                })
            {
                let alias = format!("w{position}");
                // A seed time is a UTC instant written with no zone; a
                // column holding instants (`timestamptz`) would read it in
                // the session's zone, so it is read as UTC. A column of no
                // zone or a date ignores the offset and keeps its wall clock.
                let value = if window.is_some_and(zoned) {
                    format!("to_jsonb(({}) || '+00:00')", path.text)
                } else {
                    path.json.clone()
                };
                timed.push(format!(
                    "\n  CROSS JOIN LATERAL jsonb_populate_record(b.base, jsonb_build_object({}, {})) AS {alias}",
                    text(&window_column[0]),
                    value
                ));
                format!("{alias}.{}", identifier(&window_column[0]))
            } else {
                match &column.column_type {
                    sdm_contract::ColumnType::Timestamp { zone: None, .. } => {
                        format!("({})::timestamp", path.text)
                    }
                    _ => {
                        return Err(sql::not_taken(
                            request,
                            "seeds",
                            "a seed column past the key, the batch and zone-less times",
                        ));
                    }
                }
            }
        };
        selects.push(format!("{read} AS {}", identifier(&column.name)));
    }
    // A value is read in its column's own type by putting it in place of
    // that column in one row of the table (`b.base`, the row built from the
    // alias's columns, `ROW(t.*)`, which no column's name can stand for),
    // whose other fields hold the table's own values, so a NOT NULL domain
    // elsewhere in the row is never checked on a null; a table of no row
    // gives no seeds, and so no rows.
    let mut typed = String::new();
    let keyed_apart = key_row_type.is_some() && !built.is_empty();
    if (!built.is_empty() && !keyed_apart) || !timed.is_empty() {
        typed.push_str(&format!(
            "\n  CROSS JOIN (SELECT ROW(t.*)::{row_type} AS base FROM {row_type} AS t LIMIT 1) AS b"
        ));
    }
    if let Some(key_row) = key_row_type.as_ref().filter(|_| keyed_apart) {
        typed.push_str(&format!(
            "\n  CROSS JOIN (SELECT ROW(t.*)::{key_row} AS base FROM {key_row} AS t LIMIT 1) AS bk"
        ));
    }
    if !built.is_empty() {
        typed.push_str(&format!(
            "\n  CROSS JOIN LATERAL jsonb_populate_record({}.base, jsonb_build_object({})) AS k",
            if keyed_apart { "bk" } else { "b" },
            built.join(", ")
        ));
    }
    typed.push_str(&timed.concat());
    Ok(format!(
        "WITH {name} AS (\n  SELECT {selects}\n  FROM jsonb_array_elements($1::jsonb) WITH ORDINALITY AS r(value, ordinality){typed}\n)\n",
        name = identifier(&read.seeds_name),
        selects = selects.join(", "),
    ))
}

/// [`seed_cte`] for a membership relation (`Relation::membership`), a
/// subquery with no row type: each key column and the window's column read
/// in the type of the table column it comes from ([`member_column`]), each
/// put in place of that column in one row of its table; a date read through
/// a link ([`linked_date`]) read as a time of no zone.
fn member_seed_cte(read: &SeedRead<'_>) -> Result<String, CoreError> {
    let (request, key, seeds, window) = (read.request, read.key, read.seeds, read.window);
    let unread = || {
        sql::not_taken(
            request,
            "table",
            "a key or window column of a membership relation that reads no column of a table",
        )
    };
    let seed_keys = seed_key_columns(key.len());
    let others: Vec<&str> = seeds
        .columns
        .iter()
        .map(|c| c.name.as_str())
        .filter(|name| !seed_keys.iter().any(|k| k == name) && *name != SEED_BATCH)
        .collect();
    let fields: BTreeMap<&str, String> = key_text::fields(others.iter().copied(), request)
        .into_iter()
        .collect();
    let id = if others.is_empty() {
        Path::root()
    } else {
        Path::root().field("id")
    };
    // One row of each table a typed value comes from, and the value put in
    // place of its column in that row.
    let mut tables: Vec<String> = Vec::new();
    let mut typed = Vec::new();
    let mut put = |column: &str, value: String, alias: &str| -> Result<String, CoreError> {
        let (table, read_as) = member_column(read.relation, column).ok_or_else(unread)?;
        let row_type = sql::from(read.dialect, request, "table", &table)?;
        let at = match tables.iter().position(|t| *t == row_type) {
            Some(at) => at,
            None => {
                tables.push(row_type);
                tables.len() - 1
            }
        };
        typed.push(format!(
            "\n  CROSS JOIN LATERAL jsonb_populate_record(b{at}.base, jsonb_build_object({}, {value})) AS {alias}",
            text(&read_as)
        ));
        Ok(format!("{alias}.{}", identifier(&read_as)))
    };
    let mut selects = Vec::with_capacity(seeds.columns.len());
    for (position, column) in seeds.columns.iter().enumerate() {
        let alias = format!("k{position}");
        let value = if let Some(at) = seed_keys.iter().position(|k| *k == column.name) {
            let path = if key.len() == 1 {
                id.clone()
            } else {
                id.at(at)
            };
            match key_type(column) {
                Some(kind) => format!("({})::{kind}", path.text),
                None => put(&key[at], path.json, &alias)?,
            }
        } else if column.name == SEED_BATCH {
            batch_select(read.offset)
        } else {
            let path = Path::root().field(&fields[column.name.as_str()]);
            // A date read through a link is no column of a table: its
            // bounds are read as times of no zone below, as [`seed_cte`]
            // reads a derived time's.
            let bound = window.filter(|w| {
                !linked_date(read.relation, &w.column)
                    && [&w.lower, &w.upper]
                        .into_iter()
                        .flatten()
                        .any(|bound| bound.seed_column == column.name)
            });
            match (bound, &column.column_type) {
                (Some(window), _) => {
                    // As [`seed_cte`] reads a seed time: as UTC where the
                    // column holds instants.
                    let value = if zoned(window) {
                        format!("to_jsonb(({}) || '+00:00')", path.text)
                    } else {
                        path.json.clone()
                    };
                    put(&window.column, value, &alias)?
                }
                (None, sdm_contract::ColumnType::Timestamp { zone: None, .. }) => {
                    format!("({})::timestamp", path.text)
                }
                (None, _) => {
                    return Err(sql::not_taken(
                        request,
                        "seeds",
                        "a seed column past the key, the batch and zone-less times",
                    ));
                }
            }
        };
        selects.push(format!("{value} AS {}", identifier(&column.name)));
    }
    let bases: String = tables
        .iter()
        .enumerate()
        .map(|(at, row_type)| {
            format!(
                "\n  CROSS JOIN (SELECT ROW(t.*)::{row_type} AS base FROM {row_type} AS t LIMIT 1) AS b{at}"
            )
        })
        .collect();
    Ok(format!(
        "WITH {name} AS (\n  SELECT {selects}\n  FROM jsonb_array_elements($1::jsonb) WITH ORDINALITY AS r(value, ordinality){bases}{typed}\n)\n",
        name = identifier(&read.seeds_name),
        selects = selects.join(", "),
        typed = typed.concat(),
    ))
}

/// Whether `column` of the membership relation `relation` is its date read
/// through a link (the summed table's `derived_time`), which no table holds.
fn linked_date(relation: &Relation, column: &str) -> bool {
    relation.membership.as_ref().is_some_and(|membership| {
        membership.columns.last().is_some_and(|last| last == column)
            && membership.time.as_ref().is_some_and(|time| {
                membership
                    .summed
                    .derived_time
                    .as_ref()
                    .is_some_and(|derived| derived.column == *time)
            })
    })
}

/// The plain table, and its column, that a membership relation's column
/// `column` reads: the summed table's key or date, or a part's column on
/// the last table of its steps (the summed table where it has none).
fn member_column(relation: &Relation, column: &str) -> Option<(Relation, String)> {
    let membership = relation.membership.as_ref()?;
    let at = membership.columns.iter().position(|c| c == column)?;
    let (table, read) = if at == 0 {
        (
            membership.summed.clone(),
            membership.key.single()?.to_owned(),
        )
    } else if membership.time.is_some() && at == membership.columns.len() - 1 {
        (membership.summed.clone(), membership.time.clone()?)
    } else {
        let part = membership.parts.get(at - 1)?;
        let table = part
            .steps
            .last()
            .map_or_else(|| membership.summed.clone(), |step| step.table.clone());
        (table, part.column.clone())
    };
    let (table, mut columns) = typed_row(&table, vec![read])?;
    Some((table, columns.pop()?))
}

/// The plain table whose row type gives `columns` of `relation` their
/// declared types, and the name of each there: the relation itself where
/// it is a table of the source; a derived or masked relation's source
/// table, each column by the source column it reads; a grouping of values
/// (`per-value-entities.md`), its first side's, each value column by the
/// side's column it holds; a membership relation's one table its columns
/// read ([`member_column`]). None where a column reads no column of a
/// table, or a membership relation's columns read several tables.
fn typed_row(relation: &Relation, columns: Vec<String>) -> Option<(Relation, Vec<String>)> {
    if relation.membership.is_some() {
        let read = columns
            .iter()
            .map(|column| member_column(relation, column))
            .collect::<Option<Vec<_>>>()?;
        let table = read.first()?.0.clone();
        return read
            .iter()
            .all(|(other, _)| *other == table)
            .then(|| (table, read.into_iter().map(|(_, column)| column).collect()));
    }
    if relation.derived_time.is_some() {
        let table = Relation {
            derived_time: None,
            ..relation.clone()
        };
        return typed_row(&table, columns);
    }
    if let Some(group) = &relation.group {
        let side = group.sides.first()?;
        let named = columns
            .iter()
            .map(|name| {
                let at = group.columns.iter().position(|c| c == name)?;
                side.columns.get(at).cloned()
            })
            .collect::<Option<Vec<_>>>()?;
        return typed_row(&side.table, named);
    }
    if !relation.is_derived() && relation.mask.is_none() {
        return Some((relation.clone(), columns));
    }
    let named = if relation.columns.is_empty() {
        columns
    } else {
        columns
            .iter()
            .map(|name| {
                relation
                    .columns
                    .iter()
                    .find(|c| &c.name == name)?
                    .column
                    .clone()
            })
            .collect::<Option<Vec<_>>>()?
    };
    Some((Relation::of(relation.source.clone()), named))
}

/// The seed's batch, its position in the JSON array (from 1, as `WITH
/// ORDINALITY` counts) moved to count from `offset`, the seeds of the
/// chunks before its own, as the reference's `_json_cte` and `_flatten`
/// number it.
fn batch_select(offset: usize) -> String {
    if offset == 0 {
        "(r.ordinality - 1)::bigint".to_owned()
    } else {
        format!("(r.ordinality - 1 + {offset})::bigint")
    }
}

/// Where a seed's value is in its JSON row, as `jsonb` and as text.
#[derive(Clone)]
struct Path {
    json: String,
    text: String,
}

impl Path {
    /// The row itself, a bare value.
    fn root() -> Path {
        Path {
            json: "r.value".to_owned(),
            text: "r.value #>> '{}'".to_owned(),
        }
    }

    /// The field `name` of an object.
    fn field(&self, name: &str) -> Path {
        Path {
            json: format!("{}->{}", self.json, text(name)),
            text: format!("{}->>{}", self.json, text(name)),
        }
    }

    /// The element `at` of an array.
    fn at(&self, at: usize) -> Path {
        Path {
            json: format!("{}->{at}", self.json),
            text: format!("{}->>{at}", self.json),
        }
    }
}

/// The Postgres type a seed key is read as, or `None` to use the destination
/// column's own input function (`jsonb_populate_record` in [`seed_cte`]).
/// Integer/decimal seeds compare exactly as `bigint`/`numeric`.
/// Floating seeds use `numeric` only for integer/numeric destinations, whose
/// catalog declaration the core carries opaquely via [`sdm_contract::data::SEED_KEY_TYPE`].
/// This avoids truncating fractions or rounding nearby large integer keys.
/// REAL/DOUBLE PRECISION destinations and legacy callers with no declaration
/// retain their original declared-type coercion, so REAL 0.1 finds itself.
fn key_type(column: &sdm_contract::Field) -> Option<&'static str> {
    use sdm_contract::ColumnType as T;
    Some(match column.column_type {
        T::Int8 | T::Int16 | T::Int32 | T::Int64 | T::Uint8 | T::Uint16 | T::Uint32 => "bigint",
        T::Uint64 | T::Decimal128 { .. } | T::Decimal256 { .. } => "numeric",
        T::Float32 | T::Float64
            if column
                .metadata
                .get(sdm_contract::data::SEED_KEY_TYPE)
                .is_some_and(|declared| exact_numeric_type(declared)) =>
        {
            "numeric"
        }
        _ => return None,
    })
}

/// Whether the catalog declaration names a built-in exact numeric type.
/// Only this dialect reads the declaration; no catalog text is pasted into SQL.
/// A domain or any unrecognized declaration retains native record conversion.
fn exact_numeric_type(declared: &str) -> bool {
    let declared = declared.trim();
    let name = declared
        .split_once('(')
        .map_or(declared, |(name, _)| name)
        .trim();
    ["smallint", "integer", "bigint", "numeric", "decimal"]
        .iter()
        .any(|kind| name.eq_ignore_ascii_case(kind))
}

/// The table's columns asked for, each read from its alias and renamed to a
/// position of its own (`c0`, `c1`,...), so no source column's name meets
/// a helper's inside the statement; the outer select names them back.
fn positioned(columns: &[String]) -> Vec<(String, String)> {
    columns
        .iter()
        .enumerate()
        .map(|(i, c)| (format!("c{i}"), c.clone()))
        .collect()
}

/// `value` as a text literal: in single quotes, each one in it doubled,
/// and, where it holds a backslash, as an escape string with each
/// backslash doubled, so it reads as written whatever
/// `standard_conforming_strings` says.
fn text(value: &str) -> String {
    let quoted = value.replace('\'', "''");
    if value.contains('\\') {
        format!("E'{}'", quoted.replace('\\', "\\\\"))
    } else {
        format!("'{quoted}'")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_seed_maps_as_the_reference_maps_it() {
        // `_postgres_seed(42)` and `_postgres_seed(0)` as the reference's
        // Python computes them.
        assert_eq!(seed_value(42), -0.314_812_071_551_568_76);
        assert_eq!(
            float_text(-0.314_812_071_551_568_76),
            "-0.31481207155156876"
        );
        assert_eq!(float_text(1.0), "1.0");
    }

    #[test]
    fn a_text_with_a_backslash_is_an_escape_string() {
        assert_eq!(text("a'b"), "'a''b'");
        assert_eq!(text("a\\b'"), "E'a\\\\b'''");
    }

    #[test]
    fn a_table_named_as_the_seeds_is_stepped_past() {
        assert_eq!(seeds_for(&Relation::named("t")), SEEDS);
        assert_eq!(seeds_for(&Relation::named(SEEDS)), format!("{SEEDS}_"));
    }
}
