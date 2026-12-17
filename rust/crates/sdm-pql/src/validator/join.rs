// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joins: the route each aggregation across tables follows, inserted into
//! the tree as `Join` nodes (`validator/join_validator.py`), and each
//! column of another table a query reads, checked to be reached by a
//! route the caller chooses (`data-model-design.md`, 2.5).

use std::collections::BTreeSet;

use crate::ast::{self, HopKey, JoinHop, Kind, Location, NodeRef, PathItem};
use crate::codes;
use crate::exists::{self, Formula, Scoped};
use crate::names;
use crate::query::ParsedQuery;
use crate::response::{Counted, Span, ValidationError, ValidationResponse};
use crate::routes::{Reached, Routes};
use crate::schema::{ColumnKey, SchemaDefinition};
use crate::types::BoolOp;

/// A join could not be built: the merge of two windows overflowed, which
/// Python raises rather than reports.
#[derive(Debug)]
pub struct JoinFailure(pub String);

pub struct JoinValidator<'a> {
    pub schema: &'a SchemaDefinition,
    /// The routes between the schema's tables, as the caller finds them.
    routes: &'a dyn Routes,
    /// The column `FOR EACH` names, where the entity is a table of its
    /// values: a route for each value leaves that column's table by its key.
    value_entity: Option<ColumnKey>,
    /// The entity filter, as the query writes it, and what its refusal of
    /// a column many rows hold offers instead: the filter moved into the
    /// target's aggregation, where that means the same; and whether a
    /// count of the rows meeting it, before the anchor, can stand for it.
    entity_filter: Option<String>,
    target_filter_example: Option<String>,
    entity_filter_tables: BTreeSet<String>,
    entity_filter_is_row_level: bool,
    allow_temporal_entity_filter: bool,
    /// The target, where it is a condition, as the query writes it.
    target_condition: Option<String>,
}

/// Where a column of another table is read, one value for each row: on
/// the entity's row, for the target or `ASSUMING`; on the entity's row,
/// in the entity filter; or in an aggregation's `WHERE`, on the rows it
/// aggregates. Each refuses a column many rows hold in words of its own.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Context {
    Target,
    Assuming,
    EntityFilter,
    Aggregation,
}

type Joined = Result<(NodeRef, ValidationResponse), JoinFailure>;

fn loc_start(node: &NodeRef) -> String {
    ast::get_location(node).message_start()
}

fn span(node: &NodeRef) -> Option<Span> {
    Span::at(ast::get_location(node))
}

impl<'a> JoinValidator<'a> {
    /// A validator whose routes `routes` finds, for an entity that is the
    /// table of `value_entity`'s values where that is given.
    pub fn new(
        schema: &'a SchemaDefinition,
        routes: &'a dyn Routes,
        value_entity: Option<ColumnKey>,
    ) -> Self {
        JoinValidator {
            schema,
            routes,
            value_entity,
            entity_filter: None,
            target_filter_example: None,
            entity_filter_tables: BTreeSet::new(),
            entity_filter_is_row_level: false,
            allow_temporal_entity_filter: false,
            target_condition: None,
        }
    }

    /// Puts a `Join` wherever an aggregation reaches across a foreign key,
    /// and reports the references no route resolves.
    pub fn infer_and_validate_joins(
        &mut self,
        query: &mut ParsedQuery,
    ) -> Result<ValidationResponse, JoinFailure> {
        let entity_table = query.entity_table();
        let entity_condition = match &query.entity_ast.borrow().kind {
            Kind::Filter { condition, .. } => Some(condition.clone()),
            _ => None,
        };
        self.entity_filter = entity_condition.as_ref().map(ast::to_string);
        self.entity_filter_tables = entity_condition
            .as_ref()
            .map(|c| {
                ast::all_query_columns(c)
                    .into_iter()
                    .map(|c| c.table_name)
                    .collect()
            })
            .unwrap_or_default();
        self.entity_filter_is_row_level = entity_condition
            .as_ref()
            .is_some_and(|c| !contains_aggregation(c));
        self.allow_temporal_entity_filter = query.target_timeframe().is_some();
        self.target_filter_example = self.get_target_filter_example(query);
        self.target_condition = matches!(query.target_ast.borrow().kind, Kind::Condition { .. })
            .then(|| ast::to_string(&query.target_ast));
        let (entity_ast, mut entity_response) =
            self.infer_joins(&query.entity_ast, &entity_table, Context::EntityFilter)?;
        if let Kind::Filter { condition, .. } = &entity_ast.borrow().kind {
            entity_response = entity_response.merge(self.counted(condition, &entity_table));
        }
        query.entity_ast = entity_ast;
        let (target_ast, target_response) =
            self.infer_joins(&query.target_ast, &entity_table, Context::Target)?;
        query.target_ast = target_ast;
        let mut response = entity_response.merge(target_response);
        if let Some(whatif) = query.whatif_ast.clone() {
            let (whatif_ast, whatif_response) =
                self.infer_joins(&whatif, &entity_table, Context::Assuming)?;
            query.whatif_ast = Some(whatif_ast);
            response = response.merge(whatif_response);
        }
        Ok(response)
    }

    /// The entity filter moved into the target's aggregation, when that
    /// means the same.
    fn get_target_filter_example(&self, query: &ParsedQuery) -> Option<String> {
        let condition = match &query.entity_ast.borrow().kind {
            Kind::Filter { condition, .. } => condition.clone(),
            _ => return None,
        };
        let target_column = match &query.target_ast.borrow().kind {
            Kind::Aggregation { target, .. } => ast::column_name(target)?,
            _ => return None,
        };
        if contains_aggregation(&condition) {
            return None;
        }
        let tables: BTreeSet<String> = ast::all_query_columns(&condition)
            .into_iter()
            .map(|c| c.table_name)
            .collect();
        if tables != BTreeSet::from([target_column.table_name.clone()]) {
            return None;
        }
        // The column as the query's text writes it, quoted where it must be.
        let target_column = crate::names::fqn(&target_column);
        let filtered = format!("{target_column} WHERE {}", ast::to_string(&condition));
        Some(ast::to_string(&query.target_ast).replacen(&target_column, &filtered, 1))
    }

    /// Where `target`, the column a condition of the entity filter on the
    /// entity's rows of `home` tests, is of a table that holds many rows
    /// for each entity, and the target has a window: the table whose rows
    /// the condition is counted on (owner decision D5, 3 Dec), that one
    /// where it has a time column, else the table the route to it turns at
    /// going down and then up ([`Routes::turn`]), where that one has, each
    /// reading the column up its links. None otherwise, where the column is
    /// one value or is refused.
    fn counted_on(&self, target: &NodeRef, home: &str) -> Option<String> {
        let table = ast::column_name(target)?.table_name;
        if table == home
            || !self.allow_temporal_entity_filter
            || self.routes.reference(home, &table) != Reached::Exists
        {
            return None;
        }
        let timed = |name: &str| {
            self.schema
                .table(name)
                .is_some_and(|t| t.time_col.is_some())
        };
        if timed(&table) {
            Some(table)
        } else {
            self.routes.turn(home, &table).filter(|turn| timed(turn))
        }
    }

    /// The counts `condition`, the entity filter on the rows of `home`,
    /// is read as: one for each comparison of a table many of whose rows
    /// an entity reaches, the comparisons of one table side by side in one
    /// `AND` held by some one of its rows together ([`exists::scope`]),
    /// each as [`Counted`]. Refused where it repeats such a table in any
    /// other way ([`exists::repeated`]).
    fn counted(&self, condition: &NodeRef, home: &str) -> ValidationResponse {
        let key = |leaf: &NodeRef| match &leaf.borrow().kind {
            Kind::Condition { target, .. } => self.counted_on(target, home),
            _ => None,
        };
        let formula = formula(condition);
        if let Some((outer, inner)) = ambiguous_chain(&formula, &key, self.routes, home) {
            return ValidationResponse::error(ValidationError::new(
                "Ambiguous related-row filter",
                format!(
                    "{}: Conditions on '{outer}' and '{inner}' do not specify whether they must match within the same '{outer}' row. Use nested COUNT for the same-row condition, or separate explicit COUNT expressions for independent matches.",
                    loc_start(condition)
                ),
                codes::JOIN_EVENT_COLUMN_IN_ENTITY_FILTER,
                span(condition),
            ));
        }
        if let Some(table) = exists::repeated(&formula, &key).into_iter().next() {
            return repeated_table(condition, &formula, &table, home, &|leaf| {
                key(leaf).as_ref() == Some(&table)
            });
        }
        let mut found = Vec::new();
        each_existence(
            &exists::scope(&formula, &key),
            false,
            &mut |table, met, negated| {
                let written = written(met);
                let counted = counted_text(table, &written);
                found.push(Counted {
                    counted: if negated {
                        format!("NOT ({counted})")
                    } else {
                        counted
                    },
                    condition: if negated {
                        format!("NOT ({written})")
                    } else {
                        written
                    },
                    table: table.to_owned(),
                    home: home.to_owned(),
                });
            },
        );
        ValidationResponse {
            counted: found,
            ..ValidationResponse::default()
        }
    }

    /// The refusal of `node`, a column of `table`, which holds many rows
    /// for each row of `home`, in the entity filter: no one value to
    /// compare for each entity, as before. It offers the
    /// filter moved into the target's aggregation, where that means the
    /// same, and a count of the rows meeting it before the anchor.
    fn event_column(&self, node: &NodeRef, table: &str, home: &str) -> ValidationResponse {
        let node_fqn = ast::fqn(node);
        let condition = self
            .entity_filter
            .clone()
            .unwrap_or_else(|| ast::to_string(node));
        let mut fixes = Vec::new();
        if let Some(example) = &self.target_filter_example {
            fixes.push(format!(
                "To filter events used by the prediction target, use '{example}'."
            ));
        }
        if self.allow_temporal_entity_filter
            && self.entity_filter.is_some()
            && self.entity_filter_is_row_level
            && self.entity_filter_tables == BTreeSet::from([table.to_string()])
            && self
                .schema
                .table(table)
                .is_some_and(|t| t.time_col.is_some())
        {
            fixes.push(format!(
                "To select entities that have matching events, use \
                 'COUNT({table}.* WHERE {condition}, -INF, 0) > 0'."
            ));
        }
        let mut message = format!(
            "{}: The entity filter condition '{condition}' references event column \
             '{node_fqn}' directly. Table '{table}' can contain multiple rows for each \
             '{home}', so there is no single value to compare for each entity. Move this \
             condition inside an aggregation.",
            loc_start(node)
        );
        if !fixes.is_empty() {
            message.push(' ');
            message.push_str(&fixes.join(" "));
        }
        ValidationResponse::error(ValidationError::new(
            "Invalid entity filter",
            message,
            codes::JOIN_EVENT_COLUMN_IN_ENTITY_FILTER,
            None,
        ))
    }

    /// A column `node` of `table` read on the rows of `home`, by the path
    /// the caller chooses (`data-model-design.md`, 2.5): one value where
    /// every step goes up. Refused where no path within the links a query
    /// follows reaches it; and, as before, where one row may reach many.
    fn reference(
        &self,
        node: &NodeRef,
        home: &str,
        table: &str,
        context: Context,
    ) -> ValidationResponse {
        match (self.routes.reference(home, table), context) {
            (Reached::Read, _) => ValidationResponse::default(),
            (Reached::Exists, Context::EntityFilter) => self.event_column(node, table, home),
            (Reached::Exists, Context::Target | Context::Assuming)
                if crate::names::is_value_table(home)
                    && let Some(turn) = self.routes.turn(home, table) =>
            {
                self.value_target(node, home, table, &turn)
            }
            // A filter of an aggregation's rows holds where some reached
            // row meets it (SQL `EXISTS`, owner decision B2;
            // `one-row-links.md`).
            (Reached::Exists, Context::Aggregation) => ValidationResponse::default(),
            (Reached::Exists, Context::Target | Context::Assuming) => {
                let column = ast::column_name(node)
                    .map(|c| c.col_name)
                    .unwrap_or_default();
                let node_fqn = ast::fqn(node);
                ValidationResponse::error(ValidationError::new(
                    format!("Couldn't pick a unique {node_fqn} for each {home}"),
                    format!(
                        "{}: Encountered an error, we have found multiple '{column}' values in \
                         the '{table}' table for a single '{home}'. To fix this, you have two \
                         options:\n1. Aggregate the values: If your '{table}' table has a \
                         'created at' column, use an aggregation function to reduce them to one \
                         value. For example: PREDICT LAST({node_fqn}, 0, 30, days).\n2. Rewrite \
                         your query: If you are writing a static node prediction predictive \
                         query, make sure that you either use the same table to define your \
                         target and entity, or you have a foreign key from the entity pointing \
                         to the target table, not the other way around.",
                        loc_start(node)
                    ),
                    codes::JOIN_AMBIGUOUS_TARGET_VALUE,
                    span(node),
                ))
            }
            (Reached::Missing, _) => {
                let most = self.routes.most_links();
                let through = self.routes.up_path(home, table);
                let mut explanation = format!(
                    "Table {home} reaches table {table} by no route of foreign keys within \
                     {most} links."
                );
                if !through.is_empty() {
                    explanation.push_str(&format!(
                        " It reaches it only through {}. Carry {table}'s key on {home} as \
                         well, or a column of {} instead.",
                        through.join(" -> "),
                        through[1]
                    ));
                }
                missing(node, &explanation)
            }
        }
    }

    /// The refusal of `node`, a column of `table` as the target of a
    /// query over the values of a column (`home`), each of which reaches
    /// many rows of `table` through the rows of `turn`: no one value to
    /// predict for each. It names the count of those rows to write instead.
    fn value_target(
        &self,
        node: &NodeRef,
        home: &str,
        table: &str,
        turn: &str,
    ) -> ValidationResponse {
        let node_fqn = ast::fqn(node);
        let column = ast::column_name(node)
            .map(|c| c.col_name)
            .unwrap_or_default();
        let turn = crate::names::quote_name(turn);
        let example = match &self.target_condition {
            Some(condition) => {
                format!("PREDICT COUNT({turn}.* WHERE {condition}, 0, 30, days) > 0")
            }
            None => format!("PREDICT COUNT({turn}.* WHERE {node_fqn} = <value>, 0, 30, days) > 0"),
        };
        ValidationResponse::error(ValidationError::new(
            format!("Couldn't pick a unique {node_fqn} for each {home}"),
            format!(
                "{}: Encountered an error, we have found multiple '{column}' values in the \
                 '{table}' table for a single '{home}': each reaches many rows of '{table}' \
                 through its rows of {turn}. Predict over those rows instead, for example: \
                 {example}.",
                loc_start(node)
            ),
            codes::JOIN_AMBIGUOUS_TARGET_VALUE,
            span(node),
        ))
    }

    /// The hops `node`, aggregating `table` for `source_table`'s rows, follows:
    /// its written path, else its one key; a table of values' step comes first.
    fn hops(
        &self,
        node: &NodeRef,
        source_table: &str,
        table: &str,
    ) -> Result<Vec<JoinHop>, ValidationResponse> {
        let path = match &node.borrow().kind {
            Kind::Aggregation { path, .. } => path.clone(),
            _ => Vec::new(),
        };
        let mut hops = Vec::new();
        let mut home = source_table.to_owned();
        if self.schema.is_value_table(source_table)
            && let Some(entity) = &self.value_entity
        {
            hops.push(JoinHop {
                start: hop_key(&self.key_of(source_table)),
                end: hop_key(entity),
            });
            // No hop joins the column's table to itself.
            if path.is_empty() && table == entity.table_name {
                return Ok(hops);
            }
            home.clone_from(&entity.table_name);
        }
        let key = self.key_of(&home);
        if path.is_empty() {
            hops.push(self.one_key(node, &key, table)?);
        } else {
            hops.extend(self.written(node, &key, &path, table)?);
        }
        Ok(hops)
    }

    /// `table`'s key, as a column.
    fn key_of(&self, table: &str) -> ColumnKey {
        let key = self.schema.table(table).and_then(|t| t.pkey.clone());
        ColumnKey::new(table, &key.unwrap_or_default())
    }

    /// The hop from `key` to the one foreign key of `table` that points at
    /// it; refused where there are several, or none.
    fn one_key(
        &self,
        node: &NodeRef,
        key: &ColumnKey,
        table: &str,
    ) -> Result<JoinHop, ValidationResponse> {
        let keys: Vec<&ColumnKey> = self
            .schema
            .links
            .iter()
            .filter(|l| l.to == *key && l.from.table_name == table)
            .map(|l| &l.from)
            .collect();
        match keys.as_slice() {
            [one] => Ok(JoinHop {
                start: hop_key(key),
                end: hop_key(one),
            }),
            [] => Err(self.no_key(node, key, table)),
            several => Err(self.several_keys(node, key, table, several)),
        }
    }

    /// The refusal of `node`, whose `table` has several foreign keys to
    /// `key`: each one the query can write is listed as a path, sorted by key.
    fn several_keys(
        &self,
        node: &NodeRef,
        key: &ColumnKey,
        table: &str,
        keys: &[&ColumnKey],
    ) -> ValidationResponse {
        let aggregated = aggregated_text(node);
        // The order the schema declares its links in must not show.
        let mut sorted = keys.to_vec();
        sorted.sort_by_cached_key(|from| from.to_string());
        let written: Vec<String> = sorted
            .iter()
            .filter_map(|from| {
                let hop = JoinHop {
                    start: hop_key(key),
                    end: hop_key(from),
                };
                let items = self.path_items(&[hop], key)?;
                Some(format!("'{}'", path_text(&items, &aggregated)))
            })
            .collect();
        let mut message = format!(
            "{}: Encountered an error when processing '{}'. Table {table} has {} foreign keys \
             to {key}, so the query must write the one it follows.",
            loc_start(node),
            ast::to_string(node),
            keys.len()
        );
        if !written.is_empty() {
            message.push_str(&format!(
                " Write one of these in place of '{aggregated}': {}.",
                written.join(", ")
            ));
        }
        ValidationResponse::error(ValidationError::new(
            "Ambiguous link between tables",
            message,
            codes::JOIN_AMBIGUOUS_FOREIGN_KEY,
            span(node),
        ))
    }

    /// The refusal of `node`, whose `table` has no foreign key to `key`,
    /// listing the caller's routes from `key` that the query can write.
    fn no_key(&self, node: &NodeRef, key: &ColumnKey, table: &str) -> ValidationResponse {
        let aggregated = aggregated_text(node);
        let written: Vec<String> = self
            .routes
            .candidates(&key.table_name, table)
            .iter()
            .filter_map(|hops| self.path_items(hops, key))
            .map(|items| format!("'{}'", path_text(&items, &aggregated)))
            .collect();
        let explanation = if written.is_empty() {
            format!(
                "No foreign key of table {table} points at {key}, and no path from it to table \
                 {table} within {} links can be written.",
                self.routes.most_links()
            )
        } else {
            format!(
                "No foreign key of table {table} points at {key}, so the query must write the \
                 path it follows. Write one of these in place of '{aggregated}': {}.",
                written.join(", ")
            )
        };
        missing(node, &explanation)
    }

    /// `hops` as written: each hop's end, its start only where not the column
    /// just reached; none where it leaves by another column than `key`, or a side can't be written.
    fn path_items(&self, hops: &[JoinHop], key: &ColumnKey) -> Option<Vec<ColumnKey>> {
        let mut items = Vec::new();
        let mut at = key.clone();
        for (index, hop) in hops.iter().enumerate() {
            let (start, end) = (self.one_column(&hop.start)?, self.one_column(&hop.end)?);
            if start != at {
                if index == 0 {
                    return None;
                }
                items.push(start);
            }
            items.push(end.clone());
            at = end;
        }
        (!items.is_empty()).then_some(items)
    }

    /// The one column of `side`; none for several columns, folded into one
    /// or not, or for a table of values, which a query cannot name.
    fn one_column(&self, side: &HopKey) -> Option<ColumnKey> {
        match side.columns.as_slice() {
            [column] if !names::is_folded(column) && !self.schema.is_value_table(&side.table) => {
                Some(ColumnKey::new(&side.table, column))
            }
            _ => None,
        }
    }

    /// The hops `path` follows from `key` to `table`: the first item ends hop 1;
    /// an item on the table just reached starts a hop, the next item ends it.
    fn written(
        &self,
        node: &NodeRef,
        key: &ColumnKey,
        path: &[PathItem],
        table: &str,
    ) -> Result<Vec<JoinHop>, ValidationResponse> {
        let mut hops = Vec::new();
        let mut at = key.clone();
        let mut items = path.iter();
        while let Some(item) = items.next() {
            let start =
                (!hops.is_empty() && item.column.table_name == at.table_name).then_some(item);
            let end = match start {
                Some(start) => items.next().ok_or_else(|| {
                    invalid_path(
                        start.location,
                        codes::JOIN_PATH_INCOMPLETE,
                        format!(
                            "The hop starting at {} has no end. Write the column it links to \
                             after it.",
                            start.column
                        ),
                    )
                })?,
                None => item,
            };
            let from = start.map_or_else(|| at.clone(), |s| s.column.clone());
            if !self.is_link(&from, &end.column) {
                let location = match (start.and_then(|s| s.location), end.location) {
                    (Some(s), Some(e)) => Some(Location::merge(s, e)),
                    (s, e) => e.or(s),
                };
                return Err(invalid_path(
                    location,
                    codes::JOIN_PATH_NOT_A_LINK,
                    format!(
                        "No link of the schema joins {from} and {}. Each hop names the two \
                         columns of one link, either way round.",
                        end.column
                    ),
                ));
            }
            hops.push(JoinHop {
                start: hop_key(&from),
                end: hop_key(&end.column),
            });
            at.clone_from(&end.column);
        }
        if table != at.table_name {
            let column = aggregated_column(node);
            return Err(invalid_path(
                column.as_ref().map(ast::get_location),
                codes::JOIN_PATH_DISCONNECTED,
                format!(
                    "{} is not on table {}, where the last hop ends.",
                    column.as_ref().map(ast::fqn).unwrap_or_default(),
                    at.table_name
                ),
            ));
        }
        Ok(hops)
    }

    /// Whether one link of the schema joins `a` and `b`, either way round.
    fn is_link(&self, a: &ColumnKey, b: &ColumnKey) -> bool {
        self.schema
            .links
            .iter()
            .any(|l| (l.from == *a && l.to == *b) || (l.from == *b && l.to == *a))
    }

    /// `_infer_joins`: makes `node` reachable from `source_table`, the
    /// table whose rows it is read on: an aggregation by the `Join` of its
    /// route; a column of another table by a route the caller chooses,
    /// read as `context` allows ([`Self::reference`]).
    fn infer_joins(&self, node: &NodeRef, source_table: &str, context: Context) -> Joined {
        enum Shape {
            Column,
            Aggregation(NodeRef),
            Condition(NodeRef),
            Filter(NodeRef, NodeRef),
            Other,
        }
        let shape = match &node.borrow().kind {
            Kind::Column { .. } => Shape::Column,
            Kind::Aggregation { target, .. } => Shape::Aggregation(target.clone()),
            Kind::Condition { target, .. } => Shape::Condition(target.clone()),
            Kind::Filter { target, condition } => Shape::Filter(target.clone(), condition.clone()),
            _ => Shape::Other,
        };
        let mut response = ValidationResponse::default();
        match shape {
            Shape::Column => {
                let col_table = ast::column_name(node)
                    .map(|c| c.table_name)
                    .unwrap_or_default();
                if source_table != col_table {
                    let response = self.reference(node, source_table, &col_table, context);
                    return Ok((node.clone(), response));
                }
            }
            Shape::Aggregation(target) => {
                let target_table = ast::get_target_column_name(node)
                    .map(|c| c.table_name)
                    .unwrap_or_default();
                // The route is known before the filter: a window may count
                // the rows of another table on it.
                let hops = self.hops(node, source_table, &target_table);
                // An aggregation's own column is of its table; its filter's
                // columns are read on the rows it aggregates.
                let counted = match &hops {
                    Ok(hops)
                        if context == Context::Target
                            && ast::is_filter(&target)
                            && ast::aggr_time_range(node).is_some() =>
                    {
                        self.routes.window_rows(hops)
                    }
                    _ => None,
                };
                let (new_target, target_response) = self.infer_joins(
                    &target,
                    counted.as_deref().unwrap_or(&target_table),
                    Context::Aggregation,
                )?;
                if let Kind::Aggregation { target, .. } = &mut node.borrow_mut().kind {
                    *target = new_target;
                }
                response = response.merge(target_response);
                let hops = match hops {
                    Ok(hops) if response.ok() => hops,
                    Ok(_) => return Ok((node.clone(), response)),
                    Err(refused) => return Ok((node.clone(), response.merge(refused))),
                };
                let joined = ast::join(node.clone(), hops)
                    .map_err(|e| JoinFailure(e.message().to_string()))?;
                return Ok((joined, response));
            }
            Shape::Condition(target) => {
                // Read as a count, each with the comparisons of its rows
                // beside it ([`Self::counted`]).
                if context == Context::EntityFilter
                    && self.counted_on(&target, source_table).is_some()
                {
                    return Ok((node.clone(), response));
                }
                let (new_target, target_response) =
                    self.infer_joins(&target, source_table, context)?;
                if let Kind::Condition { target, .. } = &mut node.borrow_mut().kind {
                    *target = new_target;
                }
                response = response.merge(target_response);
            }
            Shape::Filter(target, condition) => {
                let target_table = ast::column_name(&target)
                    .map(|c| c.table_name)
                    .unwrap_or_default();
                if context == Context::Aggregation
                    && contains_aggregation(&condition)
                    && self
                        .schema
                        .table(&target_table)
                        .is_none_or(|t| t.pkey.is_none())
                {
                    return Ok((
                        node.clone(),
                        ValidationResponse::error(ValidationError::new(
                            "Nested count needs row identity",
                            format!(
                                "{}: Nested COUNT needs a primary key on '{target_table}' to match each row to its own related rows. Configure that table's primary key before asking this query.",
                                loc_start(node)
                            ),
                            codes::JOIN_AMBIGUOUS_TARGET_VALUE,
                            span(node),
                        )),
                    ));
                }
                let (new_target, target_response) =
                    self.infer_joins(&target, source_table, context)?;
                if !ast::is_column(&new_target) {
                    return Err(JoinFailure(
                        "a filter's column must be on the table it filters".to_string(),
                    ));
                }
                if let Kind::Filter { target, .. } = &mut node.borrow_mut().kind {
                    *target = new_target;
                }
                response = response.merge(target_response);
                // Comparisons of one table many of whose rows an aggregated
                // row reaches are met by one row only side by side in one
                // AND or one OR with no NOT on them.
                let filter_home = if context == Context::Aggregation {
                    source_table
                } else {
                    &target_table
                };
                let key = |leaf: &NodeRef| match &leaf.borrow().kind {
                    Kind::Condition { target, .. } => ast::column_name(target)
                        .map(|c| c.table_name)
                        .filter(|table| {
                            table != filter_home
                                && self.routes.reference(filter_home, table) == Reached::Exists
                        }),
                    _ => None,
                };
                let shaped = formula(&condition);
                if context == Context::Aggregation
                    && let Some(table) = exists::repeated(&shaped, &key).into_iter().next()
                {
                    return Ok((
                        node.clone(),
                        repeated_in_filter(&condition, &table, filter_home),
                    ));
                }
                let (new_condition, condition_response) =
                    self.infer_joins(&condition, filter_home, context)?;
                if let Kind::Filter { condition, .. } = &mut node.borrow_mut().kind {
                    *condition = new_condition;
                }
                response = response.merge(condition_response);
            }
            Shape::Other => {
                for child in ast::children(node) {
                    let (_, child_response) = self.infer_joins(&child, source_table, context)?;
                    response = response.merge(child_response);
                }
            }
        }
        Ok((node.clone(), response))
    }
}

/// `column` as one side of a hop.
fn hop_key(column: &ColumnKey) -> HopKey {
    HopKey {
        table: column.table_name.clone(),
        columns: vec![column.col_name.clone()],
    }
}

/// The column `node`, an aggregation, aggregates, through its filter.
fn aggregated_column(node: &NodeRef) -> Option<NodeRef> {
    let target = ast::target(node)?;
    if ast::is_column(&target) {
        Some(target)
    } else {
        ast::target(&target)
    }
}

/// The column `node`, an aggregation, aggregates, as the query writes it.
fn aggregated_text(node: &NodeRef) -> String {
    ast::get_target_column_name(node)
        .map(|c| names::fqn(&c))
        .unwrap_or_default()
}

/// `items`, then `aggregated`, written as a path.
fn path_text(items: &[ColumnKey], aggregated: &str) -> String {
    let mut written: Vec<String> = items.iter().map(names::fqn).collect();
    written.push(aggregated.to_owned());
    written.join(" -> ")
}

/// A refusal of a written path, `code`, at `location`.
fn invalid_path(
    location: Option<Location>,
    code: &'static str,
    message: String,
) -> ValidationResponse {
    let at = location.map(|l| l.message_start()).unwrap_or_default();
    ValidationResponse::error(ValidationError::new(
        "Invalid path",
        format!("{at}: {message}"),
        code,
        location.and_then(Span::at),
    ))
}

/// A `PQL_JOIN_MISSING_FOREIGN_KEY` refusal of `node`, saying why.
fn missing(node: &NodeRef, explanation: &str) -> ValidationResponse {
    ValidationResponse::error(ValidationError::new(
        "Missing foreign key",
        format!(
            "{}: Encountered an error when processing '{}'. {explanation}",
            loc_start(node),
            ast::to_string(node)
        ),
        codes::JOIN_MISSING_FOREIGN_KEY,
        span(node),
    ))
}

/// Implicit comparisons along one event chain do not bind to one shared row.
fn ambiguous_chain(
    formula: &Formula<NodeRef>,
    key: &dyn Fn(&NodeRef) -> Option<String>,
    routes: &dyn Routes,
    home: &str,
) -> Option<(String, String)> {
    fn tables(
        formula: &Formula<NodeRef>,
        key: &dyn Fn(&NodeRef) -> Option<String>,
        out: &mut BTreeSet<String>,
    ) {
        match formula {
            Formula::Leaf(node) => {
                out.extend(key(node));
            }
            Formula::Not(inner) => tables(inner, key, out),
            Formula::Both(_, left, right) => {
                tables(left, key, out);
                tables(right, key, out);
            }
        }
    }
    match formula {
        Formula::Leaf(_) => None,
        Formula::Not(inner) => ambiguous_chain(inner, key, routes, home),
        Formula::Both(op, left, right) => {
            if *op == exists::Op::And {
                let mut a = BTreeSet::new();
                let mut b = BTreeSet::new();
                tables(left, key, &mut a);
                tables(right, key, &mut b);
                for left in &a {
                    for right in &b {
                        if left != right {
                            if routes.up_path(right, home).contains(left) {
                                return Some((left.clone(), right.clone()));
                            }
                            if routes.up_path(left, home).contains(right) {
                                return Some((right.clone(), left.clone()));
                            }
                        }
                    }
                }
            }
            ambiguous_chain(left, key, routes, home)
                .or_else(|| ambiguous_chain(right, key, routes, home))
        }
    }
}

/// Whether the subtree holds an aggregation.
pub fn contains_aggregation(node: &NodeRef) -> bool {
    ast::is_aggregation(node) || ast::children(node).iter().any(contains_aggregation)
}

/// `condition` as a [`Formula`] of its comparisons and whatever else it
/// joins by `AND`, `OR` and `NOT`.
fn formula(condition: &NodeRef) -> Formula<NodeRef> {
    match &condition.borrow().kind {
        Kind::Logical {
            left,
            op: BoolOp::Not,
            right: None,
        } => Formula::Not(Box::new(formula(left))),
        Kind::Logical {
            left,
            op,
            right: Some(right),
        } if *op != BoolOp::Not => Formula::Both(
            if *op == BoolOp::And {
                exists::Op::And
            } else {
                exists::Op::Or
            },
            Box::new(formula(left)),
            Box::new(formula(right)),
        ),
        _ => Formula::Leaf(condition.clone()),
    }
}

/// Each existence of `scoped`, in order, with the table it counts.
fn each_existence(
    scoped: &Scoped<NodeRef, String>,
    negated: bool,
    found: &mut dyn FnMut(&str, &Formula<NodeRef>, bool),
) {
    match scoped {
        Scoped::Leaf(_) => {}
        Scoped::Some(table, met) => found(table, met, negated),
        Scoped::Not(inner) => each_existence(inner, !negated, found),
        Scoped::Both(_, left, right) => {
            each_existence(left, negated, found);
            each_existence(right, negated, found);
        }
    }
}

/// The `PQL_JOIN_REPEATED_TABLE_NEEDS_COUNT` refusal of `condition`, an
/// aggregation's filter on the rows of `home`, which compares `table`'s
/// rows, many for each row of `home`, other than side by side in one `AND`
/// or one `OR` with no `NOT` on them.
fn repeated_in_filter(condition: &NodeRef, table: &str, home: &str) -> ValidationResponse {
    let shown = crate::names::quote_name(table);
    ValidationResponse::error(ValidationError::new(
        "Invalid filter",
        format!(
            "{}: The filter '{}' compares rows of table '{shown}' more than once, other than \
             side by side in one AND or one OR with no NOT on them. Table '{shown}' can hold \
             many rows for each '{home}' row, so it is not plain whether one row must meet \
             these comparisons together or each may be met by a row of its own. Write the \
             comparisons one row must meet together side by side in one AND.",
            loc_start(condition),
            ast::to_string(condition)
        ),
        codes::JOIN_REPEATED_TABLE_NEEDS_COUNT,
        span(condition),
    ))
}

/// `formula` as the query's text writes it ([`ast::to_string`]).
fn written(formula: &Formula<NodeRef>) -> String {
    written_with(formula, &|node| ast::to_string(node))
}

/// `formula` as the query's text writes it, each leaf written by `leaf`.
fn written_with(formula: &Formula<NodeRef>, leaf: &dyn Fn(&NodeRef) -> String) -> String {
    match formula {
        Formula::Leaf(node) => leaf(node),
        Formula::Not(inner) => format!("NOT ({})", written_with(inner, leaf)),
        Formula::Both(op, left, right) => format!(
            "({}) {} ({})",
            written_with(left, leaf),
            match op {
                exists::Op::And => "AND",
                exists::Op::Or => "OR",
            },
            written_with(right, leaf)
        ),
    }
}

/// `COUNT(<table>.* WHERE <condition>, -INF, 0, days) > 0`.
fn counted_text(table: &str, condition: &str) -> String {
    format!(
        "COUNT({}.* WHERE {condition}, -INF, 0, days) > 0",
        crate::names::quote_name(table)
    )
}

/// The `PQL_JOIN_REPEATED_TABLE_NEEDS_COUNT` refusal of `condition`, the
/// entity filter, which compares `table`'s rows, many for each row of
/// `home`, at the leaves `mine` names, other than side by side in one
/// `AND` or one `OR` with no `NOT` on them: whether one row meets them
/// together or each its own is not plain. It shows both rewrites: the
/// smallest part holding them all as one count, and each as a count.
fn repeated_table(
    condition: &NodeRef,
    formula: &Formula<NodeRef>,
    table: &str,
    home: &str,
    mine: &dyn Fn(&NodeRef) -> bool,
) -> ValidationResponse {
    fn holds(formula: &Formula<NodeRef>, mine: &dyn Fn(&NodeRef) -> bool) -> usize {
        match formula {
            Formula::Leaf(node) => usize::from(mine(node)),
            Formula::Not(inner) => holds(inner, mine),
            Formula::Both(_, left, right) => holds(left, mine) + holds(right, mine),
        }
    }
    /// `formula` with the smallest part holding all `all` of the leaves
    /// `mine` names written as one count.
    fn one_row(
        formula: &Formula<NodeRef>,
        all: usize,
        table: &str,
        mine: &dyn Fn(&NodeRef) -> bool,
    ) -> String {
        match formula {
            Formula::Not(inner) if holds(inner, mine) == all => {
                format!("NOT ({})", one_row(inner, all, table, mine))
            }
            Formula::Both(op, left, right)
                if holds(left, mine) == all || holds(right, mine) == all =>
            {
                let side = |part: &Formula<NodeRef>| {
                    if holds(part, mine) == all {
                        one_row(part, all, table, mine)
                    } else {
                        written(part)
                    }
                };
                format!(
                    "({}) {} ({})",
                    side(left),
                    match op {
                        exists::Op::And => "AND",
                        exists::Op::Or => "OR",
                    },
                    side(right)
                )
            }
            _ if holds(formula, mine) == all => counted_text(table, &written(formula)),
            _ => written(formula),
        }
    }
    let together = one_row(formula, holds(formula, mine), table, mine);
    let apart = written_with(formula, &|node| {
        let text = ast::to_string(node);
        if mine(node) {
            counted_text(table, &text)
        } else {
            text
        }
    });
    let shown = crate::names::quote_name(table);
    ValidationResponse::error(ValidationError::new(
        "Invalid entity filter",
        format!(
            "{}: The entity filter condition '{}' compares rows of table '{shown}' more than \
             once, other than side by side in one AND or one OR with no NOT on them. Table \
             '{shown}' can hold many rows for each '{home}', so it is not plain whether one \
             row must meet these comparisons together or each may be met by a row of its own. \
             For one row meeting them together, use '{together}'. For each met by any row, \
             use '{apart}'.",
            loc_start(condition),
            ast::to_string(condition)
        ),
        codes::JOIN_REPEATED_TABLE_NEEDS_COUNT,
        span(condition),
    ))
}
