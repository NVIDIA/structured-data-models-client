// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Turns a parsed query into a validated one: every schema-dependent check
//! and every inferred type and join (`validator/predictive_query_validator.py`).

use crate::ast::{self, HopKey, Kind, Location, NodeRef};
use crate::codes;
use crate::profiles::{Mode, Permits};
use crate::query::{Group, GroupPart, ParsedQuery, ValidatedQuery};
use crate::response::{Span, ValidationError, ValidationResponse, ValidationWarning};
use crate::routes::Routes;
use crate::schema::{ColumnKey, SchemaDefinition};
use crate::types::{AggregationType, ProblemType, Stype, TaskType};

use super::get_rhs_lp_table;
use super::join::{JoinFailure, JoinValidator};
use super::model::ModelValidator;
use super::problem_type;
use super::time_range::TimeRangeValidator;
use super::type_validator::TypeValidator;

pub struct PredictiveQueryValidator<'a> {
    pub schema: &'a SchemaDefinition,
    /// The routes between the schema's tables, as the caller finds them.
    pub routes: &'a dyn Routes,
    pub allow_array_targets: bool,
    pub mode: Mode,
    pub permits: Permits,
    /// The columns `FOR EACH` names, where the entity is a table of their
    /// values: an aggregation's route leaves their table by its key.
    pub value_entity: Option<HopKey>,
}

/// Validation stopped where Python raises rather than reports.
#[derive(Debug)]
pub struct Raised(pub String);

impl From<JoinFailure> for Raised {
    fn from(failure: JoinFailure) -> Self {
        Raised(failure.0)
    }
}

fn loc_start(node: &NodeRef) -> String {
    ast::get_location(node).message_start()
}

fn span(node: &NodeRef) -> Option<Span> {
    Span::at(ast::get_location(node))
}

impl<'a> PredictiveQueryValidator<'a> {
    pub fn new(
        schema: &'a SchemaDefinition,
        routes: &'a dyn Routes,
        mode: Mode,
        permits: Permits,
    ) -> Self {
        PredictiveQueryValidator {
            schema,
            routes,
            allow_array_targets: false,
            mode,
            permits,
            value_entity: None,
        }
    }

    /// Infers and checks types, windows, joins and what the model needs, in
    /// that order, stopping at the first stage that finds an error.
    pub fn validate_predictive_query(
        &self,
        mut query: ParsedQuery,
    ) -> Result<(Option<ValidatedQuery>, ValidationResponse), Raised> {
        let model = ModelValidator {
            schema: self.schema,
            mode: self.mode,
            permits: self.permits,
            values: query
                .group
                .iter()
                .flat_map(|g| g.parts.iter().map(|p| p.column.clone()))
                .collect(),
        };
        model.update_location_interval(&query);
        let mut response = ValidationResponse::default()
            .merge(self.validate_columns(&query))
            .merge(self.validate_wildcard(&query));
        if !response.ok() {
            return Ok((None, response));
        }
        if query.group.is_some() {
            response = response.merge(self.validate_parts(&mut query));
        } else {
            self.declared_entity(&mut query);
            response = response.merge(self.validate_group(&query));
        }
        if !response.ok() {
            return Ok((None, response));
        }
        let types = TypeValidator {
            schema: self.schema,
            allow_array_targets: self.allow_array_targets,
        };
        types.infer_dtypes(&query);
        types.infer_stypes(&query);
        response = response.merge(types.validate_dtypes(&query));
        if !response.ok() {
            return Ok((None, response));
        }
        response = response.merge(types.validate_stypes(&query));
        if !response.ok() {
            return Ok((None, response));
        }
        response = response.merge(problem_type::validate(&query, self.mode));
        if !response.ok() {
            return Ok((None, response));
        }
        let times = TimeRangeValidator {
            schema: self.schema,
            mode: self.mode,
            entity_table: query.entity_table(),
        };
        response = response.merge(times.validate_time_ranges(&query));
        if !response.ok() {
            return Ok((None, response));
        }
        response = response.merge(self.validate_target_filters(&query));
        if !response.ok() {
            return Ok((None, response));
        }
        let mut joins = JoinValidator::new(self.schema, self.routes, self.value_entity.clone());
        response = response.merge(joins.infer_and_validate_joins(&mut query)?);
        if !response.ok() {
            return Ok((None, response));
        }
        response = response.merge(self.validate_list_distinct(&query));
        if !response.ok() {
            return Ok((None, response));
        }
        response = response.merge(model.validate(&query));
        if !response.ok() {
            return Ok((None, response));
        }
        response = response.merge(self.target_not_entity_pkey(&query));
        if !response.ok() {
            return Ok((None, response));
        }
        Ok((
            Some(ValidatedQuery {
                query,
                validation_response: response.clone(),
                values: Vec::new(),
                asked: None,
            }),
            response,
        ))
    }

    /// Every table and column the query names is in the schema, and the
    /// entity is its table's primary key, its columns in any order.
    pub fn validate_columns(&self, query: &ParsedQuery) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let mut unknown_tables = Vec::new();
        let mut unknown_columns = Vec::new();
        let mut columns = query.all_query_columns_with_locations();
        // The entity's other key columns, where the entity is written.
        let entity_at = ast::get_location(&query.entity_column_obj());
        for column in query.entity_key.column_keys() {
            let item = (column, entity_at);
            if !columns.contains(&item) {
                columns.push(item);
            }
        }
        let parts = [&query.entity_ast, &query.target_ast];
        for part in parts.into_iter().chain(query.whatif_ast.as_ref()) {
            path_columns(part, &mut columns);
        }
        // A group's other parts, its first in the entity.
        for part in query.group.iter().flat_map(|g| g.parts.iter().skip(1)) {
            let at = part.location.unwrap_or(entity_at);
            for written in part.path.iter().flat_map(|item| item.key.column_keys()) {
                columns.push((written, at));
            }
            columns.push((part.column.clone(), at));
        }
        for (name, location) in columns {
            let Some(definition) = self.schema.table(&name.table_name) else {
                unknown_tables.push((name.table_name, location));
                continue;
            };
            if !name.is_wildcard() && !definition.cols.iter().any(|c| c.name == name.col_name) {
                unknown_columns.push((name.table_name, name.col_name, location));
            }
        }
        for (table, location) in unknown_tables {
            response.errors.push(ValidationError::new(
                "Unknown table name",
                format!(
                    "{}: Table '{table}' does not exist in the schema. Please be mindful of case \
                     sensitivity and ensure that the name is spelled correctly.",
                    location.message_start()
                ),
                codes::SCHEMA_UNKNOWN_TABLE,
                Span::at(location),
            ));
        }
        for (table, column, location) in unknown_columns {
            response.errors.push(ValidationError::new(
                "Unknown column name",
                format!(
                    "{}: {}",
                    location.message_start(),
                    self.schema.absent_column(&table, &column)
                ),
                codes::SCHEMA_UNKNOWN_COLUMN,
                Span::at(location),
            ));
        }
        let entity = &query.entity_key;
        if response.ok() && query.group.is_none() && !self.schema.key_of(&entity.table).same(entity)
        {
            let should = if entity.columns.len() > 1 {
                "The columns used in 'FOR EACH' have to be its table's primary key."
            } else {
                "The column used in 'FOR EACH' has to be a primary key."
            };
            response.errors.push(ValidationError::new(
                "Invalid entity",
                format!(
                    "{}: Entity '{entity}' is not a primary key. {should}",
                    entity_at.message_start()
                ),
                codes::SCHEMA_ENTITY_NOT_PRIMARY_KEY,
                Span::at(entity_at),
            ));
        }
        response
    }

    /// The entity's key in its declared order, whatever order the query
    /// wrote, its column the key's first.
    fn declared_entity(&self, query: &mut ParsedQuery) {
        query.entity_key = self.schema.key_of(&query.entity_key.table);
        if let (Kind::Column { name, .. }, Some(first)) = (
            &mut query.entity_column_obj().borrow_mut().kind,
            query.entity_key.columns.first(),
        ) {
            name.col_name.clone_from(first);
        }
    }

    /// What a query for each value of a column, or each combination of
    /// values of several (`value_entity`), needs: columns of semantic type
    /// ID, categorical or timestamp, none declared unique, and a target that
    /// aggregates.
    pub fn validate_group(&self, query: &ParsedQuery) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let (Some(group), Some(table)) = (
            &self.value_entity,
            self.value_entity
                .as_ref()
                .and_then(|g| self.schema.table(&g.table)),
        ) else {
            return response;
        };
        let at = ast::get_location(&query.entity_column_obj());
        let several = group.columns.len() > 1;
        let (values, needs) = if several {
            ("combinations of values", "columns")
        } else {
            ("values", "a column")
        };
        for column in group.column_keys() {
            if table.unique_cols.contains(&column.col_name) {
                let key = self.schema.key_of(&group.table);
                let instead = if key.columns.is_empty() {
                    String::new()
                } else {
                    format!(" FOR EACH {} predicts for each row.", key.written())
                };
                response.errors.push(ValidationError::new(
                    "Invalid entity",
                    format!(
                        "{}: {column} is declared unique, so each of its values is one row of \
                         {} and no group of rows.{instead}",
                        at.message_start(),
                        group.table
                    ),
                    codes::SCHEMA_GROUP_UNIQUE_COLUMN,
                    Span::at(at),
                ));
            }
            if let Some(stype) = table
                .cols
                .iter()
                .find(|c| c.name == column.col_name)
                .map(|c| c.stype)
                && !matches!(stype, Stype::Id | Stype::Categorical | Stype::Timestamp)
            {
                let each = if several {
                    "combination of values"
                } else {
                    "value"
                };
                response.errors.push(ValidationError::new(
                    "Invalid entity",
                    format!(
                        "{}: FOR EACH {group} predicts for each {each} of {group}, which needs \
                         {needs} of semantic type ID, categorical or timestamp, but {column} is \
                         {stype}. Declare its semantic type as one of these where its values \
                         name groups.",
                        at.message_start()
                    ),
                    codes::SCHEMA_GROUP_COLUMN_TYPE,
                    Span::at(at),
                ));
            }
        }
        if let Some(read) = plain_column(&query.target_ast) {
            response.errors.push(ValidationError::new(
                "Target not aggregated",
                format!(
                    "{}: '{}' is a column, not an aggregation. FOR EACH {group} predicts for \
                     each of the {values} of {group}, which many rows hold, so the target must \
                     aggregate them, such as with COUNT, SUM or LAST over a window.",
                    loc_start(&read),
                    ast::to_string(&read)
                ),
                codes::TARGET_GROUP_NOT_AGGREGATED,
                span(&read),
            ));
        }
        response
    }

    /// What a group across tables needs: one summed table, where every
    /// written path starts, else the one the target counts; every aggregation
    /// the group asks counting it; a key on it; each part's hops from it;
    /// parts of semantic type ID, categorical or timestamp, none on the summed
    /// table unique; and a target that aggregates. Sets the summed table and
    /// each part's hops.
    pub fn validate_parts(&self, query: &mut ParsedQuery) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let Some(group) = query.group.clone() else {
            return response;
        };
        let mut asked = Vec::new();
        top_aggregations(&query.target_ast, &mut asked);
        if let Kind::Filter { condition, .. } = &query.entity_ast.borrow().kind {
            top_aggregations(condition, &mut asked);
        }
        if let Some(whatif) = &query.whatif_ast {
            top_aggregations(whatif, &mut asked);
        }
        let first_path = group.parts.iter().find(|p| !p.path.is_empty());
        let summed = match first_path {
            Some(part) => part.path[0].key.table.clone(),
            None => asked
                .first()
                .and_then(ast::get_target_column_name)
                .map(|c| c.table_name)
                .unwrap_or_default(),
        };
        if let Some(first) = first_path {
            for part in &group.parts {
                let Some(start) = part.path.first() else {
                    continue;
                };
                if start.key.table != summed {
                    let at = start.location.or(part.location);
                    response.errors.push(ValidationError::new(
                        "Group paths start apart",
                        format!(
                            "{}: The path of '{}' starts at table {}, and the path of '{}' at \
                             table {summed}. Every path of a group starts at the table its \
                             aggregations count: start this one at a column of table {summed}.",
                            at.map(|l| l.message_start()).unwrap_or_default(),
                            part.written(),
                            start.key.table,
                            first.written()
                        ),
                        codes::SCHEMA_GROUP_PATHS_START,
                        at.and_then(Span::at),
                    ));
                }
            }
        }
        for node in &asked {
            let Some(counted) = ast::get_target_column_name(node) else {
                continue;
            };
            if counted.table_name != summed {
                response.errors.push(ValidationError::new(
                    "Aggregation of another table",
                    format!(
                        "{}: '{}' counts table {}, and the group's paths start at table \
                         {summed}. Every aggregation of a group counts the rows its paths start \
                         from: aggregate table {summed}.",
                        loc_start(node),
                        ast::to_string(node),
                        counted.table_name
                    ),
                    codes::TARGET_GROUP_OTHER_TABLE,
                    span(node),
                ));
            }
        }
        if let Some(read) = plain_column(&query.target_ast) {
            let rows = if summed.is_empty() {
                "many rows".to_owned()
            } else {
                format!("many rows of table {summed}")
            };
            response.errors.push(ValidationError::new(
                "Target not aggregated",
                format!(
                    "{}: '{}' is a column, not an aggregation. Each group holds {rows}, so the \
                     target must aggregate them, such as with COUNT, SUM or LAST over a window.",
                    loc_start(&read),
                    ast::to_string(&read)
                ),
                codes::TARGET_GROUP_NOT_AGGREGATED,
                span(&read),
            ));
        }
        if !response.ok() {
            return response;
        }
        let at = group.parts[0].location;
        let key = self.schema.key_of(&summed);
        if key.columns.is_empty() {
            response.errors.push(ValidationError::new(
                "Invalid entity",
                format!(
                    "{}: Table {summed}, which the group counts, has no primary key. Each of \
                     its rows counts once for each group it reaches, which needs its key: \
                     declare one.",
                    at.map(|l| l.message_start()).unwrap_or_default()
                ),
                codes::SCHEMA_ENTITY_NOT_PRIMARY_KEY,
                at.and_then(Span::at),
            ));
            return response;
        }
        let joins = JoinValidator::new(self.schema, self.routes, None);
        let mut parts = Vec::new();
        for part in group.parts {
            let at = part.location;
            let column = &part.column;
            let declared = self
                .schema
                .table(&column.table_name)
                .and_then(|t| t.cols.iter().find(|c| c.name == column.col_name))
                .map(|c| c.stype);
            if let Some(stype) = declared
                && !matches!(stype, Stype::Id | Stype::Categorical | Stype::Timestamp)
            {
                response.errors.push(ValidationError::new(
                    "Invalid entity",
                    format!(
                        "{}: The group's part {column} is {stype}, and each part of a group \
                         names groups by its values, which needs a column of semantic type ID, \
                         categorical or timestamp. Declare its semantic type as one of these \
                         where its values name groups.",
                        at.map(|l| l.message_start()).unwrap_or_default()
                    ),
                    codes::SCHEMA_GROUP_COLUMN_TYPE,
                    at.and_then(Span::at),
                ));
            }
            let unique = self
                .schema
                .table(&summed)
                .is_some_and(|t| t.unique_cols.contains(&column.col_name));
            if column.table_name == summed && (unique || key.single().as_ref() == Some(column)) {
                response.errors.push(ValidationError::new(
                    "Invalid entity",
                    format!(
                        "{}: {column} is unique on table {summed}, which the group counts, so \
                         each of its values is one row and no group of rows. Group by another \
                         column, or predict for each row with FOR EACH {}.",
                        at.map(|l| l.message_start()).unwrap_or_default(),
                        key.written()
                    ),
                    codes::SCHEMA_GROUP_UNIQUE_COLUMN,
                    at.and_then(Span::at),
                ));
            }
            match joins.group_hops(&summed, &part) {
                Ok(hops) => parts.push(GroupPart { hops, ..part }),
                Err(refused) => response = response.merge(refused),
            }
        }
        if response.ok() {
            query.group = Some(Group { summed, parts });
        }
        response
    }

    /// A wildcard column only inside `COUNT`.
    pub fn validate_wildcard(&self, query: &ParsedQuery) -> ValidationResponse {
        let mut response = validate_wildcard_col(&query.entity_ast);
        response = response.merge(validate_wildcard_col(&query.target_ast));
        if let Some(whatif) = &query.whatif_ast {
            response = response.merge(validate_wildcard_col(whatif));
        }
        response
    }

    /// Warns of a target filter that reads only the entity's table.
    pub fn validate_target_filters(&self, query: &ParsedQuery) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let entity_table = query.entity_table();
        let mut filters = Vec::new();
        find_filters(&query.target_ast, &mut filters);
        let mut entity_filters = Vec::new();
        for filter in &filters {
            let Kind::Filter { condition, .. } = &filter.borrow().kind else {
                continue;
            };
            let tables: Vec<String> = ast::all_query_columns(condition)
                .into_iter()
                .map(|c| c.table_name)
                .collect();
            if !tables.is_empty() && tables.iter().all(|t| *t == entity_table) {
                entity_filters.push(ast::to_string(condition));
            }
        }
        if !entity_filters.is_empty() {
            let mut distinct: Vec<String> = Vec::new();
            for f in &entity_filters {
                if !distinct.contains(f) {
                    distinct.push(f.clone());
                }
            }
            let listed: Vec<String> = entity_filters.iter().map(|f| format!("'{f}'")).collect();
            let location = ast::get_location(&query.target_ast);
            response.warnings.push(ValidationWarning::new(
                "Entity filter in the target definition",
                format!(
                    "{}: WHERE conditions [{}] in the target aggregation only contains references \
                     to entity table {entity_table}. It can likely be moved into the entity \
                     definition as follows: \"FOR EACH {} WHERE {}\". Leaving it in the target \
                     definition may result in unnecessary slowdowns or even incorrect labels.",
                    location.message_start(),
                    listed.join(", "),
                    query.entity_key,
                    distinct.join(" AND ")
                ),
                codes::TARGET_FILTER_ONLY_ENTITY_COLUMNS,
                Span::at(location),
            ));
        }
        response
    }

    /// The checks particular to a `LIST_DISTINCT` target: link prediction
    /// and multilabel tasks.
    pub fn validate_list_distinct(&self, query: &ParsedQuery) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let mut target = query.target_ast.clone();
        if ast::is_join(&target)
            && let Some(rhs) = ast::target(&target)
        {
            target = rhs;
        }
        let Some(aggr) = ast::aggr(&target) else {
            return response;
        };
        let target_key =
            ast::get_target_column_name(&target).unwrap_or_else(|| ColumnKey::new("", ""));
        if target_key.is_wildcard() {
            return response;
        }
        let (fqn_table, fqn_col) = (&target_key.table_name, &target_key.col_name);
        if aggr == AggregationType::ListDistinct
            && query.problem_type == Some(ProblemType::Classify)
            && ast::is_static(&target)
        {
            response.errors.push(ValidationError::new(
                "Unsupported syntax",
                format!(
                    "{}: The combination of LIST_DISTINCT and CLASSIFY is not supported right \
                     now when there is no time range in LIST_DISTINCT.",
                    loc_start(&target)
                ),
                codes::TARGET_LIST_DISTINCT_CLASSIFY_STATIC,
                span(&target),
            ));
        }
        let table = self.schema.table_or_empty(fqn_table);
        let is_pkey = table.key_column() == Some(fqn_col.as_str());
        // A unique column a link points at is its table's key for that link.
        let pointed_at = self.schema.is_pointed_at(&target_key);
        if (is_pkey || pointed_at) && aggr == AggregationType::ListDistinct {
            let message = if is_pkey {
                format!(
                    "{}: LIST_DISTINCT target aggregations are not supported onprimary key \
                     columns like {target_key}.",
                    loc_start(&target)
                )
            } else {
                format!(
                    "{}: LIST_DISTINCT target aggregations are not supported on {target_key}: \
                     a link points at it, so it is a key of table {fqn_table}.",
                    loc_start(&target)
                )
            };
            response.errors.push(ValidationError::new(
                "Aggregation not supported on primary key columns",
                message,
                codes::TARGET_AGGREGATION_ON_PRIMARY_KEY,
                span(&target),
            ));
            return response;
        }
        if !self.schema.all_keys().contains(&target_key) {
            return response;
        }
        if aggr != AggregationType::ListDistinct {
            return response;
        }
        // The first hop ends at the key that points at the entity.
        let pointing = match &query.target_ast.borrow().kind {
            Kind::Join { hops, .. } => hops.first().and_then(|hop| hop.end.single()),
            _ => None,
        };
        if pointing.as_ref() == Some(&target_key) {
            let mut valid_entities = Vec::new();
            for group in &self.schema.col_groups() {
                if group.columns.contains(&target_key) {
                    continue;
                }
                if !group.columns.iter().any(|c| &c.table_name == fqn_table) {
                    continue;
                }
                for col in &group.columns {
                    if self
                        .schema
                        .table(&col.table_name)
                        .and_then(|t| t.key_column())
                        != Some(col.col_name.as_str())
                    {
                        continue;
                    }
                    valid_entities.push(format!("FOR EACH {}.{}", col.table_name, col.col_name));
                }
            }
            let mut message = format!(
                "{}: Target {target_key} creates a loop by pointing to the entity table. A foreign \
                 key used in the target expression must not point to the entity table to define \
                 a valid predictive problem.",
                loc_start(&target)
            );
            if !valid_entities.is_empty() {
                message.push_str(&format!(
                    " To fix this, you can change the entity to one of the following: {}.",
                    valid_entities.join(" ")
                ));
            }
            response.errors.push(ValidationError::new(
                "Nothing to predict",
                message,
                codes::TARGET_EMPTY,
                None,
            ));
        }
        if query.problem_type == Some(ProblemType::Classify) {
            return response;
        }
        let filter_condition = match &ast::target(&target).map(|t| t.borrow().kind_condition()) {
            Some(Some(condition)) => Some(condition.clone()),
            _ => None,
        };
        if let Some(condition) = filter_condition {
            let entity_table = query.entity_table();
            for (name, location) in ast::all_query_columns_with_locations(&condition) {
                if name.table_name == entity_table {
                    response.errors.push(ValidationError::new(
                        "Invalid target filter",
                        format!(
                            "{}: Entity table {entity_table} appears inside of the target filter \
                             {}. References to the entity table are only supported in the entity \
                             definition.",
                            location.message_start(),
                            ast::to_string(&condition)
                        ),
                        codes::TARGET_FILTER_REFERENCES_ENTITY,
                        None,
                    ));
                    break;
                }
            }
        }
        let target_col_name = &target_key;
        let target_table = &target_key.table_name;
        if query.target_timeframe().is_none() {
            let location_msg = loc_start(&query.target_ast);
            if let Some(time_col) = &self.schema.table_or_empty(target_table).time_col {
                response.errors.push(ValidationError::new(
                    "Time range required for LIST_DISTINCT with time column",
                    format!(
                        "{location_msg}: When using LIST_DISTINCT on a table with a time column \
                         ({time_col}), you must specify a time range. For example, use \
                         LIST_DISTINCT({target_col_name}, 0, 30, days) instead of \
                         LIST_DISTINCT({target_col_name}). Alternatively, you can remove \
                         {time_col} from {target_table} if time is not relevant."
                    ),
                    codes::TARGET_LIST_DISTINCT_NEEDS_TIME_RANGE,
                    None,
                ));
            }
            let time_cols: Vec<String> = self
                .schema
                .tables
                .iter()
                .filter(|(name, _)| name != target_table)
                .filter_map(|(name, t)| t.time_col.as_ref().map(|c| format!("{name}.{c}")))
                .collect();
            if !time_cols.is_empty() {
                let listed = time_cols.join(" ");
                response.errors.push(ValidationError::new(
                    "Unexpected time columns in tables.",
                    format!(
                        "{location_msg}: Cannot perform LIST_DISTINCT query without temporal \
                         aggregation when the following time columns {listed} are observed in \
                         schema. Since LIST_DISTINCT and the columns do not contain any time \
                         information, this is likely to result in an incorrect data split and \
                         information leakage. To fix this, you can add the time interval in \
                         LIST_DISTINCT command or drop the columns {listed} from the schema."
                    ),
                    codes::TARGET_LIST_DISTINCT_TIME_COLUMNS,
                    None,
                ));
            }
        }
        response
    }

    /// The target does not predict the entity's key column
    /// ([`crate::schema::TableDefinition::key_column`]), or a column of the
    /// entity's table declared unique.
    pub fn target_not_entity_pkey(&self, query: &ParsedQuery) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let table = &query.entity_key.table;
        let definition = self.schema.table(table);
        let entity = definition
            .and_then(|t| t.key_column())
            .map(|column| ColumnKey::new(table, column));
        let mut keys: Vec<ColumnKey> = entity.iter().cloned().collect();
        if let Some(definition) = definition {
            keys.extend(
                definition
                    .unique_cols
                    .iter()
                    .map(|column| ColumnKey::new(table, column)),
            );
        }
        let mut columns = Vec::new();
        entity_pkey_columns(&query.target_ast, &keys, &mut columns);
        for column in columns {
            let message = if ast::column_name(&column) == entity {
                "Predicting the entity primary key column is not allowed.".to_string()
            } else {
                format!(
                    "Predicting {}, a column of the entity's table declared unique, is not \
                     allowed.",
                    ast::fqn(&column)
                )
            };
            response.errors.push(ValidationError::new(
                "Predicting entity primary key column",
                format!("{}: {message}", loc_start(&column)),
                codes::TARGET_IS_ENTITY_KEY,
                span(&column),
            ));
        }
        response
    }

    /// `validate_bp_filter_overrides`: during batch prediction, a link
    /// prediction's target filter may only read the table it ranks.
    pub fn validate_bp_filter_overrides(
        &self,
        query: &ValidatedQuery,
        task_type: TaskType,
    ) -> Result<ValidationResponse, String> {
        let mut response = ValidationResponse::default();
        if !task_type.is_link_pred() {
            return Ok(response);
        }
        let rhs_table = get_rhs_lp_table(query, self.schema)?;
        let mut aggr = query.query.target_ast.clone();
        if ast::is_join(&aggr)
            && let Some(rhs) = ast::target(&aggr)
        {
            aggr = rhs;
        }
        let condition = ast::target(&aggr).and_then(|t| t.borrow().kind_condition());
        if let Some(condition) = condition {
            for (column, location) in ast::all_query_columns_with_locations(&condition) {
                if column.table_name != rhs_table {
                    response.errors.push(ValidationError::new(
                        "Invalid target filter",
                        format!(
                            "{}: Table {} appears in the target filter edit {}. During batch \
                             prediction, only conditions that refer to {rhs_table} table can be \
                             added.",
                            location.message_start(),
                            column.table_name,
                            ast::to_string(&condition)
                        ),
                        codes::REWRITE_TABLE_NOT_AVAILABLE,
                        None,
                    ));
                    break;
                }
            }
        }
        Ok(response)
    }
}

impl ast::Node {
    /// A filter's condition.
    pub fn kind_condition(&self) -> Option<NodeRef> {
        match &self.kind {
            Kind::Filter { condition, .. } => Some(condition.clone()),
            _ => None,
        }
    }
}

/// `_set_count_cols`: marks the column each `COUNT` counts.
pub(crate) fn set_count_cols(node: &NodeRef) {
    for child in ast::children(node) {
        set_count_cols(&child);
    }
    if ast::aggr(node) == Some(AggregationType::Count)
        && let Some(target) = ast::target(node)
    {
        let column = if ast::is_column(&target) {
            Some(target)
        } else {
            ast::target(&target)
        };
        if let Some(column) = column
            && let Kind::Column { count_col, .. } = &mut column.borrow_mut().kind
        {
            *count_col = true;
        }
    }
}

fn validate_wildcard_col(node: &NodeRef) -> ValidationResponse {
    set_count_cols(node);
    let mut response = ValidationResponse::default();
    for child in ast::children(node) {
        response = response.merge(validate_wildcard_col(&child));
    }
    if let Kind::Column {
        name, count_col, ..
    } = &node.borrow().kind
        && name.is_wildcard()
        && !count_col
    {
        response.errors.push(ValidationError::new(
            "Invalid wildcard column",
            format!(
                "{}: Wildcard column {name} appeared in an invalid position. It can only be used \
                 in a `COUNT` aggregation.",
                loc_start(node)
            ),
            codes::SCHEMA_WILDCARD_POSITION,
            span(node),
        ));
    }
    response
}

/// The columns each aggregation or column under `node` writes in its path
/// or its `ON`, with where: no children of the node, so collected apart.
fn path_columns(node: &NodeRef, out: &mut Vec<(ColumnKey, Location)>) {
    let written = match &node.borrow().kind {
        Kind::Aggregation { path, on, .. } => path.iter().chain(on).cloned().collect(),
        Kind::Column { path, .. } => path.clone(),
        _ => Vec::new(),
    };
    for item in written {
        if let Some(location) = item.location {
            out.extend(item.key.column_keys().into_iter().map(|c| (c, location)));
        }
    }
    for child in ast::children(node) {
        path_columns(&child, out);
    }
}

/// The first column `node`, a target, reads itself rather than through an
/// aggregation: the target, or the left side of one of its conditions.
fn plain_column(node: &NodeRef) -> Option<NodeRef> {
    match &node.borrow().kind {
        Kind::Column { .. } => Some(node.clone()),
        Kind::Condition { target, .. } => plain_column(target),
        Kind::Logical { left, right, .. } => {
            plain_column(left).or_else(|| right.as_ref().and_then(plain_column))
        }
        _ => None,
    }
}

/// The aggregations under `node` that no other aggregation holds.
fn top_aggregations(node: &NodeRef, out: &mut Vec<NodeRef>) {
    if ast::is_aggregation(node) {
        out.push(node.clone());
        return;
    }
    for child in ast::children(node) {
        top_aggregations(&child, out);
    }
}

fn find_filters(node: &NodeRef, out: &mut Vec<NodeRef>) {
    if ast::is_filter(node) {
        out.push(node.clone());
        return;
    }
    for child in ast::children(node) {
        find_filters(&child, out);
    }
}

/// `_target_not_entity_pkey`: the target's columns that are one of `keys`,
/// outside conditions' values, filters and aggregations.
fn entity_pkey_columns(node: &NodeRef, keys: &[ColumnKey], out: &mut Vec<NodeRef>) {
    match &node.borrow().kind {
        Kind::Column { name, .. } => {
            if keys.contains(name) {
                out.push(node.clone());
            }
        }
        Kind::Condition { target, .. } => entity_pkey_columns(target, keys, out),
        Kind::Filter { .. } | Kind::Aggregation { .. } => {}
        _ => {
            for child in ast::children(node) {
                entity_pkey_columns(&child, keys, out);
            }
        }
    }
}
