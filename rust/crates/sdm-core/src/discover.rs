// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The source's facts of a table's columns, read once for `describe_source`
//! and `materialize` alike (fix A): the catalog's columns and keys
//! (one step, then any index's columns), the preview, each big integer's
//! tier over the whole column ([`whole_column_tiers`]) and each exact
//! number's type by its role ([`exact_number::settle`]), limited to the
//! columns asked, with no inference, links or key counting.
//!
//! `describe_source` infers each table from what [`table`] reads;
//! `materialize` reads by it every table of a source as it stands at each
//! run (`describe::initialize`), and a host provider's
//! columns that hold no facts ([`facts`]), taking each column's facts from
//! that read ([`facts_read`]), as `describe_source` would have read them.
//! The cost, per table read: the `columns` and
//! `keys` catalog requests (with any `index_columns` read), one preview,
//! and one `column_ranges` read only where the preview may have left rows
//! unread and a big integer needs widening; requests of one table are
//! asked together in one step.

use std::collections::BTreeMap;
use std::sync::Arc;

use sdm_contract::catalog::{CatalogAnswer, CatalogColumn, CatalogKey, KeyKind};
use sdm_contract::data::{DataRequest, DescribePart, ProviderError, Relation};
use sdm_contract::ops::{HeldSchema, NamedTable, SourceFacts};
use sdm_contract::{CoreError, Detail, ErrorCode, Scalar, Sentence};
use sdm_schema::held::ColumnAt;
use sdm_schema::infer::PREVIEW_ROWS;

use crate::describe::{another_part, ask, attempt, describe, table_names};
use crate::run::{ArrowData, Asker, FetchResult, Reply, schema_mismatch};
use crate::{big_integer, exact_number};

/// Require a change of numeric storage to preserve every value and null.
pub(crate) fn cast_number(
    name: &str,
    array: &arrow_array::ArrayRef,
    target: &arrow_schema::DataType,
) -> Result<arrow_array::ArrayRef, CoreError> {
    let invalid = || {
        sdm_schema::inputs::invalid(format!(
            "Column {name} cannot be converted to {} without losing values. Check its declared type and describe the table again.",
            target.to_string().to_lowercase()
        ))
    };
    let converted = arrow_cast::cast(array, target).map_err(|_| invalid())?;
    let restored = arrow_cast::cast(&converted, array.data_type()).map_err(|_| invalid())?;
    if restored.to_data() != array.to_data() {
        return Err(invalid());
    }
    Ok(converted)
}

/// What [`table`] read of one table.
pub(crate) struct Discovered {
    /// Physical catalog names before applying a derived projection.
    pub physical_names: Vec<String>,
    pub empty: BTreeMap<String, bool>,
    /// The catalog's columns read, in its order, as the preview holds them.
    pub declared: Vec<CatalogColumn>,
    /// The table's keys over the columns the schema keeps, each index's
    /// columns read.
    pub constraints: Vec<CatalogKey>,
    /// The first rows of the columns read, each big integer in its whole
    /// column's tier and each exact number in its role's type.
    pub preview: ArrowData,
    /// Each numeric and temporal column's catalog type ([`retained_source_types`]).
    pub source_types: Vec<(String, String)>,
}

/// The facts of each column of `held` that carries none, read from the
/// source as `describe_source` reads them ([`table`]), by table and column
///, for a host provider's tables: none asked for a schema whose
/// columns all carry theirs. A column the source does not hold has none,
/// and the schema read without it ([`sdm_schema::held::read`]); a table
/// the source does not hold is refused as describing it refuses one
/// (`no_such_table`).
pub(crate) async fn facts(
    asker: &Asker,
    held: &HeldSchema,
) -> Result<BTreeMap<ColumnAt, SourceFacts>, CoreError> {
    let mut found = BTreeMap::new();
    for (table, lacking) in sdm_schema::held::lacking_facts(held) {
        let named = NamedTable {
            name: table.name.clone(),
            source: table.source.clone(),
            columns: Some(table.columns.iter().map(|c| c.name.clone()).collect()),
        };
        let asked: Vec<String> = lacking.iter().map(|c| (*c).to_owned()).collect();
        let read = self::table(asker, &named, true, Some(&asked)).await?;
        found.extend(facts_read(&table.name, &table.source, read)?);
    }
    Ok(found)
}

/// The facts of each column [`table`] read of `relation`, the table
/// `name`, by table and column.
pub(crate) fn facts_read(
    name: &str,
    relation: &Relation,
    read: Discovered,
) -> Result<Vec<(ColumnAt, SourceFacts)>, CoreError> {
    let types = read.source_types;
    sdm_schema::infer::source_facts(
        relation,
        &read.declared,
        &read.constraints,
        &read.preview.schema,
    )?
    .into_iter()
    .map(|(column, mut facts)| {
        facts.declared_type = types
            .iter()
            .find(|(named, _)| *named == column)
            .map(|(_, declared)| declared.clone());
        Ok(((name.to_owned(), column), facts))
    })
    .collect()
}

/// The catalog's columns of `source`, a relation the caller named that
/// projects nothing, read and refused as [`table`] reads and refuses them
/// first, and nothing else of the table.
pub(crate) async fn catalog(
    asker: &Asker,
    source: &Relation,
) -> Result<Vec<CatalogColumn>, CoreError> {
    let columns = DataRequest::Describe {
        tables: vec![source.clone()],
        part: DescribePart::Columns,
    };
    let [columns] = match spelled(asker, source, [columns]).await {
        Ok(answers) => answers,
        Err(failed) if failed.code == ErrorCode::ProviderError => {
            return Err(match holds(asker, source).await {
                Ok(false) => not_held(asker, source).await,
                Ok(true) | Err(_) => failed,
            });
        }
        Err(failed) => return Err(failed),
    };
    let declared = declared_columns(columns)?;
    if declared.is_empty() {
        return Err(not_held(asker, source).await);
    }
    Ok(declared)
}

/// One table read as `describe_source` reads it, under the name and source
/// `table` gives: its catalog's columns and keys over the columns it keeps
/// (`table.columns`; every column when none), and the preview of those
/// `previewed` names (every one kept when none), each big integer in its whole
/// column's tier and each exact number in its role's type. A table the
/// source does not hold, or holds with no columns, is refused by name
/// (`no_such_table`); where the caller named it (`caller_named`), a
/// provider's failure reading its columns is asked of first.
pub(crate) async fn table(
    asker: &Asker,
    table: &NamedTable,
    caller_named: bool,
    previewed: Option<&[String]>,
) -> Result<Discovered, CoreError> {
    let catalog = inspect(asker, table, caller_named).await?;
    read(asker, table, catalog, previewed).await
}

pub(crate) struct TableCatalog {
    pub declared: Vec<CatalogColumn>,
    pub keys: Vec<CatalogKey>,
    physical_names: Vec<String>,
    source: Relation,
}

pub(crate) async fn inspect(
    asker: &Asker,
    table: &NamedTable,
    caller_named: bool,
) -> Result<TableCatalog, CoreError> {
    // Catalog facts belong to physical columns; computed fields come from the
    // projection's Arrow preview. Never send SQL expressions to catalog readers.
    let mut catalog_source = table.source.clone();
    if table.source.is_derived() && !table.source.found {
        catalog_source.columns.clear();
        catalog_source.filter = None;
        catalog_source.found = false;
    }
    let one = || vec![catalog_source.clone()];
    let columns = DataRequest::Describe {
        tables: one(),
        part: DescribePart::Columns,
    };
    let keys = DataRequest::Describe {
        tables: one(),
        part: DescribePart::Keys,
    };
    // Whether a failed read of the table's keys is read as none, as the
    // reference reads Unity Catalog's informational constraints
    // (`DatabricksTable`, DB/table.py:271-303): the columns first, then the
    // keys, a failure of which is read as no keys.
    let asked = if asker.capabilities()?.keys_optional {
        match spelled(asker, &table.source, [columns]).await {
            Ok([columns]) => {
                let keys = match describe(asker, keys).await {
                    Err(failed) if failed.code == ErrorCode::ProviderError => {
                        CatalogAnswer::Keys(Vec::new())
                    }
                    other => other?,
                };
                Ok([columns, keys])
            }
            Err(failed) => Err(failed),
        }
    } else {
        spelled(asker, &table.source, [columns, keys]).await
    };
    let [columns, keys] = match asked {
        Ok(answers) => answers,
        // A table the caller named that the source does not hold: a
        // dialect may fail reading its columns rather than answer none
        // (DuckDB's pragma does). The source, asked only then whether
        // it holds a relation of that name, says which, so the caller's
        // naming is refused as the reference refuses it, and any other
        // failure stays the provider's.
        Err(failed) if caller_named && failed.code == ErrorCode::ProviderError => {
            // Absence only where the source says so; the provider's
            // first error stands otherwise, and where the question
            // itself fails, whatever its error (a provider's, or an
            // answer that does not read), since that says nothing of
            // the table.
            return Err(match holds(asker, &table.source).await {
                Ok(false) => not_held(asker, &table.source).await,
                Ok(true) | Err(_) => failed,
            });
        }
        Err(failed) => return Err(failed),
    };
    let mut declared = declared_columns(columns)?;
    let physical_names = declared.iter().map(|c| c.name.clone()).collect();
    if declared.is_empty() {
        // A table the source answers with no columns, as the reference
        // refuses one it cannot read.
        return Err(not_held(asker, &table.source).await);
    }
    if table.source.is_derived() && !table.source.found && !table.source.columns.is_empty() {
        let physical = declared;
        declared = table
            .source
            .columns
            .iter()
            .map(|column| {
                if let Some(name) = &column.column {
                    let mut read = physical
                        .iter()
                        .find(|c| &c.name == name)
                        .cloned()
                        .ok_or_else(|| {
                            CoreError::new(
                                Sentence::SchemaRefinement,
                                "a projected source column is absent",
                            )
                            .with_field(
                                "reason",
                                Detail::text("a projected source column is absent"),
                            )
                        })?;
                    read.name.clone_from(&column.name);
                    Ok(read)
                } else {
                    Ok(CatalogColumn {
                        name: column.name.clone(),
                        declared_type: String::new(),
                        not_null: false,
                        primary_key: false,
                        key_nullable: true,
                        unique: false,
                        dtype: None,
                    })
                }
            })
            .collect::<Result<Vec<_>, CoreError>>()?;
    }
    // Every later read of the table reads the columns its catalog found
    // (`Asker::guard`).
    asker.guard(
        &table.source,
        declared.iter().map(|column| column.name.clone()).collect(),
    );
    let mut keys = declared_keys(keys)?;
    if table.source.is_derived() && !table.source.found && !table.source.columns.is_empty() {
        keys = key_columns(asker, &catalog_source, keys).await?;
        keys = keys
            .into_iter()
            .filter_map(|mut key| {
                let names: Option<Vec<String>> = key
                    .columns
                    .iter()
                    .map(|physical| {
                        table
                            .source
                            .columns
                            .iter()
                            .find(|column| column.column.as_ref() == Some(physical))
                            .map(|column| column.name.clone())
                    })
                    .collect();
                key.columns = names?;
                Some(key)
            })
            .collect();
    }

    Ok(TableCatalog {
        declared,
        keys,
        physical_names,
        source: catalog_source,
    })
}

pub(crate) async fn read(
    asker: &Asker,
    table: &NamedTable,
    catalog: TableCatalog,
    previewed: Option<&[String]>,
) -> Result<Discovered, CoreError> {
    let TableCatalog {
        mut declared,
        mut keys,
        physical_names,
        source: catalog_source,
    } = catalog;
    if let Some(kept) = &table.columns {
        // Only the columns the schema keeps are read, and only the keys
        // over them, so a column it leaves out is never inferred, as the
        // reference reads only the columns a schema describes; one it
        // keeps that the source lacks is the description's to lack. A
        // key dropped for a column left out takes its marks off the
        // columns kept, so what the catalog says of a column and of its
        // keys agree (a primary key of `ts` and a column left out is no
        // primary key of `ts`).
        declared.retain(|c| kept.contains(&c.name));
        let (held, dropped): (Vec<_>, Vec<_>) = keys
            .into_iter()
            .partition(|k| k.columns.iter().all(|c| kept.contains(c)));
        keys = held;
        for key in dropped.iter().filter(|k| k.kind == KeyKind::Primary) {
            for column in declared
                .iter_mut()
                .filter(|c| key.columns.contains(&c.name))
            {
                column.primary_key = false;
            }
        }
    }
    let constraints =
        if table.source.is_derived() && !table.source.found && !table.source.columns.is_empty() {
            keys
        } else {
            key_columns(asker, &catalog_source, keys).await?
        };
    if previewed.is_none() && declared.is_empty() {
        // None of the columns kept is the source's: nothing to preview, and
        // the caller says which it lacks (plan B's read of a table as it
        // stands, `describe::as_it_stands`, refuses the first by name).
        return Ok(Discovered {
            empty: BTreeMap::new(),
            physical_names,
            declared,
            constraints,
            preview: ArrowData::new(Arc::new(arrow_schema::Schema::empty()), Vec::new()),
            source_types: Vec::new(),
        });
    }
    if let Some(previewed) = previewed {
        // Only the columns asked are previewed, once their keys are read
        // over every column the schema keeps.
        declared.retain(|c| previewed.contains(&c.name));
        if declared.is_empty() {
            // None of them is the source's: nothing to preview.
            return Ok(Discovered {
                empty: BTreeMap::new(),
                physical_names,
                declared,
                constraints,
                preview: ArrowData::new(Arc::new(arrow_schema::Schema::empty()), Vec::new()),
                source_types: Vec::new(),
            });
        }
    }
    let column_names: Vec<String> = declared.iter().map(|c| c.name.clone()).collect();
    let preview = ask(
        asker,
        DataRequest::Preview {
            table: table.source.clone(),
            columns: column_names.clone(),
            limit: PREVIEW_ROWS,
        },
    )
    .await?;
    let returned: Vec<&String> = preview.schema.fields().iter().map(|f| f.name()).collect();
    if returned.len() != column_names.len()
        || returned.iter().zip(&column_names).any(|(a, b)| *a != b)
    {
        return Err(schema_mismatch(
            "expected",
            None,
            "a preview's columns are not the ones it asked for",
        ));
    }
    // A big integer's tier, the whole column's (P1B-43).
    let mut empty = BTreeMap::new();
    let preview = whole_column_tiers(asker, &table.source, preview, &mut empty).await?;
    // A column of numbers handed over as their text, by its role: a
    // key's text, any other's doubles (crate::exact_number).
    let preview = exact_number::settle(preview, &constraints)?;
    let source_types = retained_source_types(&preview, &declared);
    Ok(Discovered {
        empty,
        physical_names,
        declared,
        constraints,
        preview,
        source_types,
    })
}

/// What the source's catalog declares of one table: its columns, in the
/// catalog's order. Its keys are read with them, as the old client reads
/// them, and a semantic model's conversion keys its tables by the view's
/// joins and keys alone.
#[derive(Debug, Clone)]
pub(crate) struct Catalog {
    pub columns: Vec<CatalogColumn>,
}

/// One table's catalog alone, as a semantic model's conversion reads a base
/// table before any of its rows: its columns, then its
/// keys, asked as [`table`] asks them, never its rows. `Ok(None)` where the
/// source answers no column, as for a table it does not hold; the
/// provider's failure, whole, for the caller to read by what it asked
/// (`DataAccess::failure`). Every later read of the table reads the columns
/// found ([`Asker::guard`]).
pub(crate) async fn columns(
    asker: &Asker,
    source: &Relation,
) -> Result<Result<Option<Catalog>, ProviderError>, CoreError> {
    let asked = |part| DataRequest::Describe {
        tables: vec![source.clone()],
        part,
    };
    let read = |request: DataRequest, data: ArrowData| asker.read(&request, &data);
    let (columns, keys) = if asker.capabilities()?.keys_optional {
        let request = asked(DescribePart::Columns);
        let columns = match attempt(asker, request.clone()).await? {
            Ok(data) => read(request, data)?,
            Err(failed) => return Ok(Err(failed)),
        };
        let request = asked(DescribePart::Keys);
        // A failed read of the keys is read as none.
        let keys = match attempt(asker, request.clone()).await? {
            Ok(data) => read(request, data)?,
            Err(_) => CatalogAnswer::Keys(Vec::new()),
        };
        (columns, keys)
    } else {
        let requests = [asked(DescribePart::Columns), asked(DescribePart::Keys)];
        let replies = crate::describe::replies(asker, requests.to_vec()).await?;
        if let Some(error) = replies.iter().find_map(|reply| match reply {
            Reply::Fetch(FetchResult::Error(error)) => Some(error.clone()),
            _ => None,
        }) {
            return Ok(Err(error));
        }
        let mut read_all = requests.into_iter().zip(replies).map(|(request, reply)| {
            let data = crate::describe::data(reply, request.name())?;
            read(request, data)
        });
        let (Some(columns), Some(keys)) = (read_all.next(), read_all.next()) else {
            return Err(another_part());
        };
        (columns?, keys?)
    };
    let declared = declared_columns(columns)?;
    if declared.is_empty() {
        return Ok(Ok(None));
    }
    sdm_schema::inputs::check_view(&source.dotted(), declared.iter().map(|c| c.name.as_str()))?;
    asker.guard(source, declared.iter().map(|c| c.name.clone()).collect());
    key_columns(asker, source, declared_keys(keys)?).await?;
    Ok(Ok(Some(Catalog { columns: declared })))
}

/// The answers to `requests`, each a catalog read of the one table
/// `source` names, asked together in one step under each spelling the
/// source's catalog tries in turn (`ProviderCapabilities::spellings`; Snowflake's as
/// given, then upper-cased), the next asked only where one of the step's
/// reads failed with what the source says is a name it does not hold
/// (`FailureFacts::not_found`, Snowflake's errno 2003). The spelling that
/// resolves is the table's for every later read of the run
/// ([`Asker::pin`]); none resolving, the table is refused as one the source
/// does not hold, named as the caller named it (`SNOW/table.py:154-158`).
/// Any other failure stays the provider's, and no other spelling is tried.
async fn spelled<const N: usize>(
    asker: &Asker,
    source: &Relation,
    requests: [DataRequest; N],
) -> Result<[CatalogAnswer; N], CoreError> {
    let forms = asker.spellings(source);
    for (at, form) in forms.iter().enumerate() {
        // The first as the run names the table, read where the run reads
        // it; another by the spelling in full.
        let asked: Vec<DataRequest> = requests
            .iter()
            .map(|request| {
                let mut request = request.clone();
                if at > 0 {
                    for relation in request.relations_mut() {
                        relation.clone_from(form);
                    }
                }
                request
            })
            .collect();
        let replies = crate::describe::replies(asker, asked.clone()).await?;
        let missing = replies.iter().any(|reply| {
            matches!(reply, Reply::Fetch(FetchResult::Error(error)) if asker.failure(error).not_found)
        });
        if missing {
            if at + 1 < forms.len() {
                continue;
            }
            return Err(not_held(asker, source).await);
        }
        if at > 0 {
            asker.pin(source, form.clone());
        }
        // Every answer's data first, then each read, as the step's answers
        // are read whatever the dialect.
        let data = asked
            .iter()
            .zip(replies)
            .map(|(request, reply)| crate::describe::data(reply, request.name()))
            .collect::<Result<Vec<_>, _>>()?;
        let answers = asked
            .iter()
            .zip(&data)
            .map(|(request, data)| asker.read(request, data))
            .collect::<Result<Vec<_>, _>>()?;
        return answers
            .try_into()
            .map_err(|_| crate::run::internal("a step answered another number of requests"));
    }
    Err(crate::run::internal(
        "a table's catalog read tried no spelling",
    ))
}

/// Only provider failures and undeclared range reads allow a preview.
/// An incomplete scan that hit a fallback limit must report that limit.
pub(crate) fn falls_back(failed: &CoreError) -> bool {
    failed.code == ErrorCode::ProviderError
        || (failed.sentence == Sentence::Undeclared
            && failed.fields.get("request") == Some(&Detail::text("column_ranges")))
}

/// The catalog declaration of each numeric, marked big-integer and temporal
/// column, by name (`DescribedColumn::declared_type`).
/// The core keeps this fact opaque: a dialect uses it to compare seed keys
/// without losing exact integer identity or the destination float's rounding,
/// and to distinguish zoned instants from wall clocks in time windows.
/// No additional catalog statement is needed.
pub(crate) fn retained_source_types(
    preview: &ArrowData,
    declared: &[CatalogColumn],
) -> Vec<(String, String)> {
    preview
        .schema
        .fields()
        .iter()
        .filter_map(|field| {
            let column = declared.iter().find(|c| &c.name == field.name())?;
            retained_source_type(field, &column.declared_type)
                .map(|kind| (column.name.clone(), kind.to_owned()))
        })
        .collect()
}

/// The catalog declaration carried by a typed or marked source field.
/// View conversion uses the same retention policy as ordinary discovery.
pub(crate) fn retained_source_type<'a>(
    field: &arrow_schema::Field,
    declared: &'a str,
) -> Option<&'a str> {
    (big_integer::is_marked(field)
        || field.data_type().is_numeric()
        || matches!(
            field.data_type(),
            arrow_schema::DataType::Timestamp(..)
                | arrow_schema::DataType::Date32
                | arrow_schema::DataType::Date64
        ))
    .then_some(declared)
}

/// `preview` with each big-integer column the host layer read
/// ([`crate::big_integer`]) in the tier of its values over the whole
/// table, so the column is described in one tier every fetch is held to:
/// where the preview may have left rows unread, the column's smallest and
/// largest values are asked of the source (`column_ranges`, one request for
/// every such column), and the column takes the widest tier of the preview
/// and those two (a column already read as text, the widest tier, is not
/// asked). The request is the time column's own kind, but asked apart,
/// before inference: a big integer's tier decides its inference (an int or
/// a string, and so whether it may be the key), which the time column's
/// candidates follow. Where the source fails that request or does not take it,
/// as [`falls_back`] reads it, the preview's tier stands, and a later fetch
/// past it is refused by name.
async fn whole_column_tiers(
    asker: &Asker,
    source: &Relation,
    preview: ArrowData,
    empty: &mut BTreeMap<String, bool>,
) -> Result<ArrowData, CoreError> {
    let big: Vec<(String, arrow_schema::DataType)> = preview
        .schema
        .fields()
        .iter()
        .filter_map(|f| big_integer::tier(f).map(|t| (f.name().clone(), t)))
        // Text is the widest tier: no range widens it.
        .filter(|(_, tier)| *tier != arrow_schema::DataType::Utf8)
        .collect();
    let rows: usize = preview.batches.iter().map(|b| b.num_rows()).sum();
    if big.is_empty() || (rows as u64) < PREVIEW_ROWS {
        return Ok(preview);
    }
    let asked: Vec<String> = big.iter().map(|(name, _)| name.clone()).collect();
    let read = match ask(
        asker,
        DataRequest::ColumnRanges {
            table: source.clone(),
            columns: asked.clone(),
        },
    )
    .await
    {
        Ok(read) => read,
        Err(failed) if falls_back(&failed) => return Ok(preview),
        Err(failed) => return Err(failed),
    };
    let fields = read.schema.fields();
    if fields.len() != 1 + 3 * asked.len() {
        return Err(schema_mismatch(
            "expected",
            None,
            "the column ranges hold another number of columns than asked",
        ));
    }
    let mut tiers = Vec::new();
    for (at, (name, previewed)) in big.iter().enumerate() {
        if let Some(batch) = read.batches.iter().find(|batch| batch.num_rows() == 1)
            && let Some(count) = batch
                .column(3 + 3 * at)
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
            && let Some(value) = count.iter().next().flatten()
        {
            empty.insert(name.clone(), value == 0);
        }
        let mut tier = previewed.clone();
        for index in [1 + 3 * at, 2 + 3 * at] {
            tier = big_integer::tier(&fields[index])
                .and_then(|range| big_integer::wider(&tier, &range))
                .ok_or_else(|| {
                    schema_mismatch(
                        "expected",
                        Some(name),
                        "a big integer's range is not of a big integer's type",
                    )
                })?;
        }
        if &tier != previewed {
            tiers.push((name.clone(), tier));
        }
    }
    if tiers.is_empty() {
        return Ok(preview);
    }
    big_integer::widen_data(&preview, &tiers)
}

/// The refusal of a table to describe that the source does not hold, or
/// holds with no columns: `INVALID_REQUEST`, as the reference refuses a
/// table it cannot read (its `TableNotFoundError`), naming the table as
/// the source reads it (`source`): under the provider's namespace, or, for
/// a name of one part, under the namespace the source reads it in, which
/// the source says (`describe` of its namespace: a Postgres source's
/// current schema, as the reference names the table under it); and the
/// database the source is (`database`), which the host words.
pub(crate) async fn not_held(asker: &Asker, table: &Relation) -> CoreError {
    let mut read = asker.read_as(table);
    if read.source.len() == 1 {
        let asked = DataRequest::Describe {
            tables: vec![],
            part: DescribePart::Namespace,
        };
        // Only to name the table: a source that cannot say leaves it alone.
        if let Ok(CatalogAnswer::Namespace(parts)) = describe(asker, asked).await {
            read.source.splice(0..0, parts);
        }
    }
    let source = Detail::List(read.source.into_iter().map(Scalar::Utf8).collect());
    let refused = |sentence| {
        CoreError::new(
            sentence,
            "a table to describe is not one the source holds, or has no columns there",
        )
        .with_field("field", Detail::text("tables"))
        .with_field("source", source)
    };
    match asker.source_database() {
        Some(database) => {
            refused(Sentence::NoSuchTable).with_field("database", Detail::text(database))
        }
        None => refused(Sentence::NoSuchTableInSource),
    }
}

/// Whether the source holds a relation, a table or a view, under `source`,
/// as the source itself resolves the name: `describe` of the tables with
/// `source` named, whose answer is empty when it holds none (sdm-sql's
/// rendering decides how the dialect matches a name; the core matches
/// none).
async fn holds(asker: &Asker, source: &Relation) -> Result<bool, CoreError> {
    let held = table_names(
        describe(
            asker,
            DataRequest::Describe {
                tables: vec![source.clone()],
                part: DescribePart::Tables,
            },
        )
        .await?,
    )?;
    Ok(!held.is_empty())
}

fn declared_columns(answer: CatalogAnswer) -> Result<Vec<CatalogColumn>, CoreError> {
    match answer {
        CatalogAnswer::Columns(columns) => Ok(columns),
        _ => Err(another_part()),
    }
}

fn declared_keys(answer: CatalogAnswer) -> Result<Vec<CatalogKey>, CoreError> {
    match answer {
        CatalogAnswer::Keys(keys) => Ok(keys),
        _ => Err(another_part()),
    }
}

/// `keys`, each one the catalog lists as an index by its name (SQLite's
/// unique indexes) with its columns read by that name, one index after
/// another in the catalog's order, as the reference reads each
/// (`PRAGMA index_info`); the index is its table's schema's object, so its
/// relation is `source`'s with the index's name last.
async fn key_columns(
    asker: &Asker,
    source: &Relation,
    keys: Vec<CatalogKey>,
) -> Result<Vec<CatalogKey>, CoreError> {
    let mut read = Vec::with_capacity(keys.len());
    for mut key in keys {
        if let Some(index) = &key.index {
            let mut relation = source.clone();
            if let Some(last) = relation.source.last_mut() {
                last.clone_from(index);
            }
            let answer = describe(
                asker,
                DataRequest::Describe {
                    tables: vec![relation],
                    part: DescribePart::IndexColumns,
                },
            )
            .await?;
            let CatalogAnswer::IndexColumns(columns) = answer else {
                return Err(another_part());
            };
            // An index over an expression names no column, and keys none
            // the core can read.
            match columns.into_iter().collect::<Option<Vec<String>>>() {
                Some(columns) if !columns.is_empty() => key.columns = columns,
                _ => key.kind = KeyKind::Other,
            }
        }
        read.push(key);
    }
    Ok(read)
}

#[cfg(test)]
mod source_type_tests {
    use super::retained_source_type;
    use arrow_schema::{DataType, Field, TimeUnit};

    #[test]
    fn numeric_and_temporal_fields_retain_the_opaque_catalog_declaration() {
        for kind in [
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt64,
            DataType::Float32,
            DataType::Float64,
            DataType::Decimal128(20, 4),
            DataType::Decimal256(76, 0),
            DataType::Timestamp(TimeUnit::Microsecond, None),
        ] {
            assert_eq!(
                retained_source_type(&Field::new("k", kind, true), "opaque_domain_name"),
                Some("opaque_domain_name")
            );
        }
        assert_eq!(
            retained_source_type(&Field::new("k", DataType::Utf8, true), "text"),
            None
        );
    }
}
