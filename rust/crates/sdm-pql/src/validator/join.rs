// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joins: the route each aggregation across tables follows, and each column
//! of another table a query reads, inserted into the tree as `Join` nodes
//! (`validator/join_validator.py`).

use crate::ast::{self, Dated, HopKey, JoinHop, Kind, Location, NodeRef, PathItem};
use crate::codes;
use crate::dor::DateOffsetRange;
use crate::names;
use crate::query::{GroupPart, ParsedQuery};
use crate::response::{Span, ValidationError, ValidationResponse};
use crate::routes::Routes;
use crate::schema::{ColumnKey, Link, SchemaDefinition};

use super::time_range::{adds, dates, listed};

/// The most routes a refusal of a group's part lists.
const SHOWN_ROUTES: usize = 5;

/// A join could not be built: the merge of two windows overflowed, which
/// Python raises rather than reports.
#[derive(Debug)]
pub struct JoinFailure(pub String);

pub struct JoinValidator<'a> {
    pub schema: &'a SchemaDefinition,
    /// The routes between the schema's tables, as the caller finds them.
    routes: &'a dyn Routes,
    /// The columns `FOR EACH` names, where the entity is a table of their
    /// values: a route for each value leaves their table by its key.
    value_entity: Option<HopKey>,
    /// The group across tables the query predicts for, where it is one.
    group: Option<GroupHome>,
}

/// A group across tables as the joins read it: the entity's home, which
/// names no table; the summed table its aggregations count, whose rows for
/// each group the caller joins; and the parts, each its column and the
/// keys of its written path, the column read as its part's value.
struct GroupHome {
    home: String,
    summed: String,
    parts: Vec<(ColumnKey, Vec<HopKey>)>,
}

/// Where a column of another table is read, one value for each row: on
/// the entity's row, for the target or `ASSUMING`; on the entity's row,
/// in the entity filter; or in an aggregation's `WHERE`, on the rows it
/// aggregates, with that aggregation's window as written. Each refuses a
/// column many rows hold in words of its own.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Context {
    Target,
    Assuming,
    EntityFilter,
    Aggregation(Option<DateOffsetRange>),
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
        value_entity: Option<HopKey>,
    ) -> Self {
        JoinValidator {
            schema,
            routes,
            value_entity,
            group: None,
        }
    }

    /// The group across tables whose home `home` is.
    fn group_home(&self, home: &str) -> Option<&GroupHome> {
        self.group.as_ref().filter(|group| group.home == home)
    }

    /// Puts a `Join` wherever an aggregation, or a column of another table,
    /// is read across links, and reports what no route resolves.
    pub fn infer_and_validate_joins(
        &mut self,
        query: &mut ParsedQuery,
    ) -> Result<ValidationResponse, JoinFailure> {
        let entity_table = query.entity_table();
        self.group = query.group.as_ref().map(|group| GroupHome {
            home: entity_table.clone(),
            summed: group.summed.clone(),
            parts: group
                .parts
                .iter()
                .map(|p| {
                    let keys = p.path.iter().map(|item| item.key.clone()).collect();
                    (p.column.clone(), keys)
                })
                .collect(),
        });
        let (entity_ast, entity_response) =
            self.infer_joins(&query.entity_ast, &entity_table, Context::EntityFilter)?;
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

    /// `column`, read on the rows of `home`, joined by the hops of its written
    /// path, else by the one link reaching its table; bare where it is home's.
    fn column_join(
        &self,
        column: &NodeRef,
        home: &str,
        context: Context,
        condition: Option<&NodeRef>,
    ) -> Joined {
        let (name, path) = match &column.borrow().kind {
            Kind::Column { name, path, .. } => (name.clone(), path.clone()),
            _ => return Ok((column.clone(), ValidationResponse::default())),
        };
        if path.is_empty() && name.table_name == home {
            return Ok((column.clone(), ValidationResponse::default()));
        }
        if let Some(group) = self.group_home(home) {
            // A part's column, bare or by the part's own path, is the part's
            // value; any other is many rows'.
            let written: Vec<HopKey> = path.iter().map(|item| item.key.clone()).collect();
            if group
                .parts
                .iter()
                .any(|(part, keys)| *part == name && (path.is_empty() || *keys == written))
            {
                return Ok((column.clone(), ValidationResponse::default()));
            }
            let refused = self.many_rows(column, &name, home, context, condition);
            return Ok((column.clone(), refused));
        }
        let hops = if path.is_empty() {
            self.column_key(column, &name, home, context, condition)
        } else {
            self.column_path(column, &name, &path, home, context, condition)
        };
        match hops {
            Ok(hops) => {
                let joined = ast::join(column.clone(), hops)
                    .map_err(|e| JoinFailure(e.message().to_string()))?;
                Ok((joined, ValidationResponse::default()))
            }
            Err(refused) => Ok((column.clone(), refused)),
        }
    }

    /// The one hop from `home` that reaches `name`'s table in one row;
    /// refused where there are several, or none.
    fn column_key(
        &self,
        column: &NodeRef,
        name: &ColumnKey,
        home: &str,
        context: Context,
        condition: Option<&NodeRef>,
    ) -> Result<Vec<JoinHop>, ValidationResponse> {
        let hops = self.direct(home, &name.table_name);
        match hops.len() {
            1 => Ok(hops),
            0 => self
                .one_column_route(column, name, home, context, condition)
                .ok_or_else(|| self.no_column_key(column, name, home, context, condition)),
            _ => Err(self.several_column_keys(column, name, home, &hops)),
        }
    }

    /// The hops of the one route from `home` the caller finds that `column`'s
    /// path can follow, each hop to one row, as if written, kept on the
    /// column as the path it followed; none where there are several or none.
    fn one_column_route(
        &self,
        column: &NodeRef,
        name: &ColumnKey,
        home: &str,
        context: Context,
        condition: Option<&NodeRef>,
    ) -> Option<Vec<JoinHop>> {
        let routes = self.routes.candidates(home, &name.table_name);
        let hops = only(routes.iter().filter_map(|hops| {
            let path = written_path(self.column_items(hops)?);
            self.column_path(column, name, &path, home, context, condition)
                .ok()
        }))?;
        if let Some(items) = self.column_items(&hops)
            && let Kind::Column { followed, .. } = &mut column.borrow_mut().kind
        {
            *followed = written_path(items);
        }
        Some(hops)
    }

    /// The hops from `home` to `table` that reach one row, sorted by foreign key:
    /// links to `table`'s key or unique columns, and a one-to-one key pointing back.
    fn direct(&self, home: &str, table: &str) -> Vec<JoinHop> {
        let key = self.schema.key_of(table);
        let mut links: Vec<&Link> = self
            .schema
            .links
            .iter()
            .filter(|l| {
                (l.from.table == home && l.to.table == table)
                    || (l.from.same(&key) && l.to.table == home)
            })
            .collect();
        links.sort_by_cached_key(|l| l.from.to_string());
        links
            .into_iter()
            .map(|l| {
                let (start, end) = if l.from.table == home {
                    (&l.from, &l.to)
                } else {
                    (&l.to, &l.from)
                };
                JoinHop {
                    start: start.clone(),
                    end: end.clone(),
                }
            })
            .collect()
    }

    /// The refusal of `column`, whose table `home` reaches in one row by
    /// several links: each is listed as a path to write.
    fn several_column_keys(
        &self,
        column: &NodeRef,
        name: &ColumnKey,
        home: &str,
        hops: &[JoinHop],
    ) -> ValidationResponse {
        let read = names::fqn(name);
        let written: Vec<String> = hops
            .iter()
            .filter_map(|hop| self.column_items(std::slice::from_ref(hop)))
            .map(|items| format!("'{}'", path_text(&items, &read)))
            .collect();
        let mut message = format!(
            "{}: Encountered an error when processing '{}'. Table {home} reaches table {} by \
             {} links, so the query must write the one it follows.",
            loc_start(column),
            ast::to_string(column),
            name.table_name,
            hops.len()
        );
        if !written.is_empty() {
            message.push_str(&format!(
                " Write one of these in place of '{read}': {}.",
                written.join(", ")
            ));
        }
        ValidationResponse::error(ValidationError::new(
            "Ambiguous link between tables",
            message,
            codes::JOIN_AMBIGUOUS_FOREIGN_KEY,
            span(column),
        ))
    }

    /// No one-row link from `home` reaches `column`'s table: list the routes
    /// the query can write, else refuse as many rows or as no route.
    fn no_column_key(
        &self,
        column: &NodeRef,
        name: &ColumnKey,
        home: &str,
        context: Context,
        condition: Option<&NodeRef>,
    ) -> ValidationResponse {
        let table = &name.table_name;
        let read = names::fqn(name);
        let routes = self.routes.candidates(home, table);
        let written: Vec<String> = routes
            .iter()
            .filter_map(|hops| self.column_items(hops))
            .map(|items| format!("'{}'", path_text(&items, &read)))
            .collect();
        if !written.is_empty() {
            return missing(
                column,
                &format!(
                    "No foreign key of table {home} points at table {table}'s key, so the query \
                     must write the path it follows. Write one of these in place of '{read}': {}.",
                    written.join(", ")
                ),
            );
        }
        let many = routes
            .iter()
            .flatten()
            .any(|hop| !self.one_row(&hop.start, &hop.end));
        if many {
            return self.many_rows(column, name, home, context, condition);
        }
        missing(
            column,
            &format!(
                "No foreign key of table {home} points at table {table}'s key, and no path from \
                 it to table {table} within {} links can be written.",
                self.routes.most_links()
            ),
        )
    }

    /// The refusal of `column`, of a table one row of `home` reaches many
    /// rows of, in the words of the context it is read in.
    fn many_rows(
        &self,
        column: &NodeRef,
        name: &ColumnKey,
        home: &str,
        context: Context,
        condition: Option<&NodeRef>,
    ) -> ValidationResponse {
        let table = &name.table_name;
        let fqn = ast::fqn(column);
        let rewrite = self.rewrite(name, &[], home, context, condition);
        match context {
            Context::EntityFilter => {
                let text = condition.map_or_else(|| ast::to_string(column), ast::to_string);
                let mut message = format!(
                    "{}: The entity filter condition '{text}' references event column '{fqn}' \
                     directly. Table '{table}' can contain multiple rows for each '{home}', so \
                     there is no single value to compare for each entity. Move this condition \
                     inside an aggregation.",
                    loc_start(column)
                );
                if let Some(rewrite) = rewrite {
                    message.push_str(&format!(
                        " To select entities that have matching events, use '{rewrite}'."
                    ));
                }
                ValidationResponse::error(ValidationError::new(
                    "Invalid entity filter",
                    message,
                    codes::JOIN_EVENT_COLUMN_IN_ENTITY_FILTER,
                    span(column),
                ))
            }
            Context::Target | Context::Assuming => {
                let fix = match rewrite {
                    Some(rewrite) => format!(
                        "To fix this, you have two options:\n1. Aggregate the values: If your \
                         '{table}' table has a 'created at' column, use an aggregation function \
                         to reduce them to one value. For example: {rewrite}.\n2. Rewrite your \
                         query: "
                    ),
                    None => "To fix this, rewrite your query: ".to_string(),
                };
                ValidationResponse::error(ValidationError::new(
                    format!("Couldn't pick a unique {fqn} for each {home}"),
                    format!(
                        "{}: Encountered an error, we have found multiple '{}' values in the \
                         '{table}' table for a single '{home}'. {fix}If you are writing a static \
                         node prediction predictive query, make sure that you either use the same \
                         table to define your target and entity, or you have a foreign key from \
                         the entity pointing to the target table, not the other way around.",
                        loc_start(column),
                        name.col_name
                    ),
                    codes::JOIN_AMBIGUOUS_TARGET_VALUE,
                    span(column),
                ))
            }
            Context::Aggregation(_) => {
                let mut explanation = format!(
                    "Table {table} holds many rows for one row of table {home}, so '{fqn}' has no \
                     single value there."
                );
                if let (Some(rewrite), Some(condition)) = (rewrite, condition) {
                    explanation.push_str(&format!(
                        " To keep the {home} rows that have a matching {table} row, write \
                         '{rewrite}' in place of '{}'.",
                        ast::to_string(condition)
                    ));
                }
                missing(column, &explanation)
            }
        }
    }

    /// The hops of `column`'s written `path` from `home`: its first item starts
    /// hop 1, and each hop must reach one row.
    fn column_path(
        &self,
        column: &NodeRef,
        name: &ColumnKey,
        path: &[PathItem],
        home: &str,
        context: Context,
        condition: Option<&NodeRef>,
    ) -> Result<Vec<JoinHop>, ValidationResponse> {
        let first = &path[0];
        if first.key.table != home {
            return Err(invalid_path(
                first.location,
                codes::JOIN_PATH_DISCONNECTED,
                format!(
                    "{} is not on table {home}, where the column is read.",
                    first.key
                ),
            ));
        }
        if path.len() == 1 {
            return Err(incomplete(first));
        }
        let hops = self.written(Some(column), first, &path[1..], &name.table_name)?;
        for (hop, location) in &hops {
            let (start, end) = (&hop.start, &hop.end);
            if self.one_row(start, end) {
                continue;
            }
            let mut message = format!(
                "The hop from {start} to {end} reaches many rows of table {} for one row of \
                 table {}.",
                end.table, start.table
            );
            match self.rewrite(name, path, home, context, condition) {
                Some(rewrite)
                    if matches!(context, Context::EntityFilter | Context::Aggregation(_)) =>
                {
                    message.push_str(&format!(
                        " Write the condition as a count over those rows instead, for example \
                         '{rewrite}'."
                    ));
                }
                Some(rewrite) => message.push_str(&format!(
                    " Aggregate the values instead, for example '{rewrite}'."
                )),
                None => {}
            }
            return Err(invalid_path(*location, codes::JOIN_PATH_MANY_ROWS, message));
        }
        Ok(hops.into_iter().map(|(hop, _)| hop).collect())
    }

    /// What runs in place of `name`, many rows away from `home`: a count of
    /// the rows meeting `condition` in the entity filter, or over the window
    /// of the aggregation whose filter holds it; else their last value.
    fn rewrite(
        &self,
        name: &ColumnKey,
        path: &[PathItem],
        home: &str,
        context: Context,
        condition: Option<&NodeRef>,
    ) -> Option<String> {
        let table = &name.table_name;
        // An aggregation leaves `home` by its key, written or not.
        let route: String = match path.split_first() {
            None if self.counts(home, table) => String::new(),
            Some((first, rest))
                if first.key.same(&self.schema.key_of(home)) && self.timed(table) =>
            {
                rest.iter()
                    .map(|item| format!("{} -> ", item.key.written()))
                    .collect()
            }
            _ => return None,
        };
        match (context, condition) {
            (Context::EntityFilter, Some(condition)) => Some(format!(
                "COUNT({route}{}.* WHERE {}, -INF, 0) > 0",
                names::quote_name(table),
                without_path(condition, path)
            )),
            (Context::Aggregation(Some(window)), Some(condition)) => Some(format!(
                "COUNT({route}{}.* WHERE {}, {window}) > 0",
                names::quote_name(table),
                without_path(condition, path)
            )),
            (Context::Target | Context::Assuming, _) => Some(format!(
                "PREDICT LAST({route}{}, 0, 30, days)",
                names::fqn(name)
            )),
            _ => None,
        }
    }

    /// Whether an aggregation of `table` for the rows of `home`, with no path,
    /// runs: `table` has a time column, and one key reaches it.
    fn counts(&self, home: &str, table: &str) -> bool {
        if !self.timed(table) {
            return false;
        }
        if let Some(group) = self.group_home(home) {
            return table == group.summed;
        }
        let home = match &self.value_entity {
            // A table of values reaches its column's table with no key.
            Some(entity) if self.schema.is_value_table(home) => {
                if table == entity.table {
                    return true;
                }
                entity.table.as_str()
            }
            _ => home,
        };
        self.keys_to(&self.schema.key_of(home), table).len() == 1
    }

    /// Whether `table` has one date, which a window counts by with no `ON`.
    fn timed(&self, table: &str) -> bool {
        self.schema
            .table(table)
            .is_some_and(|t| t.time_col.is_some() && t.later_time_cols.is_empty())
    }

    /// Whether the hop from `start` to `end` reaches at most one row: from a
    /// foreign key to its key, or down to a one-to-one table's whole key.
    fn one_row(&self, start: &HopKey, end: &HopKey) -> bool {
        self.schema.links.iter().any(|l| {
            (l.from.same(start) && l.to.same(end))
                || (l.from.same(end)
                    && l.to.same(start)
                    && self.schema.key_of(&end.table).same(end))
        })
    }

    /// `hops` as a column's path: each start not just reached, and each end;
    /// none where a hop reaches many rows or a side can't be written.
    fn column_items(&self, hops: &[JoinHop]) -> Option<Vec<HopKey>> {
        if !hops.iter().all(|hop| self.one_row(&hop.start, &hop.end)) {
            return None;
        }
        self.route_items(hops)
    }

    /// `hops` as a path written from their first start: each start not just
    /// reached, and each end; none where a side can't be written.
    fn route_items(&self, hops: &[JoinHop]) -> Option<Vec<HopKey>> {
        let mut items: Vec<HopKey> = Vec::new();
        for hop in hops {
            if !(self.writable(&hop.start) && self.writable(&hop.end)) {
                return None;
            }
            if !items.last().is_some_and(|last| last.same(&hop.start)) {
                items.push(hop.start.clone());
            }
            items.push(hop.end.clone());
        }
        (!items.is_empty()).then_some(items)
    }

    /// The hops from `summed` to `part`'s column, in order: its written path,
    /// whose first item is on `summed` and whose last hop the column may
    /// end; else the one route from `summed` the caller lists that can be
    /// written, refused where it lists none or several; none for a column
    /// of `summed`.
    pub(super) fn group_hops(
        &self,
        summed: &str,
        part: &GroupPart,
    ) -> Result<Vec<JoinHop>, ValidationResponse> {
        let table = &part.column.table_name;
        let column = ast::column(part.column.clone(), part.path.clone(), part.location)
            .map_err(|e| missing_part(part, e.message()))?;
        if let Some((first, rest)) = part.path.split_first() {
            // The column may itself end the last hop, as the far side of the
            // link the path's last item leaves by:
            // `order_lines.promotion_id -> promotions.promotion_id`.
            let reached = HopKey::column(&part.column);
            let last = rest.last().unwrap_or(first);
            let mut path = rest.to_vec();
            if last.key.table != *table && self.link_between(&last.key, &reached).is_some() {
                path.push(PathItem {
                    key: reached,
                    location: None,
                });
            } else if rest.is_empty() {
                return Err(incomplete(first));
            }
            let hops = self.written(Some(&column), first, &path, table)?;
            return Ok(hops.into_iter().map(|(hop, _)| hop).collect());
        }
        if table == summed {
            return Ok(Vec::new());
        }
        let read = names::fqn(&part.column);
        let mut found: Vec<(Vec<JoinHop>, String)> = Vec::new();
        for route in self.routes.candidates(summed, table) {
            let Some(items) = self.route_items(&route) else {
                continue;
            };
            let path = written_path(items.clone());
            let Some((first, rest)) = path.split_first() else {
                continue;
            };
            let Ok(hops) = self.written(Some(&column), first, rest, table) else {
                continue;
            };
            let hops: Vec<JoinHop> = hops.into_iter().map(|(hop, _)| hop).collect();
            if !found.iter().any(|(known, _)| *known == hops) {
                found.push((hops, format!("'{}'", path_text(&items, &read))));
            }
        }
        match found.len() {
            1 => Ok(found.remove(0).0),
            0 => Err(missing_part(
                part,
                &format!(
                    "No path from table {summed}, which the group counts, to table {table} \
                     within {} links can be written. Write the path from a column of table \
                     {summed} to '{read}'.",
                    self.routes.most_links()
                ),
            )),
            several => {
                // Past five routes, the five shortest, ties in the order
                // found, and how many more.
                if several > SHOWN_ROUTES {
                    found.sort_by_key(|(hops, _)| hops.len());
                }
                let written: Vec<String> = found
                    .into_iter()
                    .take(SHOWN_ROUTES)
                    .map(|(_, text)| text)
                    .collect();
                let more = match several - written.len() {
                    0 => String::new(),
                    more => format!(", and {more} more"),
                };
                Err(ValidationResponse::error(ValidationError::new(
                    "Ambiguous link between tables",
                    format!(
                        "{}: Table {summed}, which the group counts, reaches table {table} by \
                         {several} routes, so the query must write the one each of its rows \
                         follows. Write one of these in place of '{read}': {}{more}.",
                        part.location.map(|l| l.message_start()).unwrap_or_default(),
                        written.join(", ")
                    ),
                    codes::JOIN_AMBIGUOUS_FOREIGN_KEY,
                    part.location.and_then(Span::at),
                )))
            }
        }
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
        // A group's rows are the summed rows its parts reach: the caller
        // joins them, so its aggregations of the summed table join nothing.
        if self.group_home(source_table).is_some() {
            return Ok(Vec::new());
        }
        let mut hops = Vec::new();
        let mut home = source_table.to_owned();
        if self.schema.is_value_table(source_table)
            && let Some(entity) = &self.value_entity
        {
            hops.push(JoinHop {
                start: self.schema.key_of(source_table),
                end: entity.clone(),
            });
            // No hop joins the column's table to itself.
            if path.is_empty() && table == entity.table {
                return Ok(hops);
            }
            home.clone_from(&entity.table);
        }
        let key = self.schema.key_of(&home);
        if path.is_empty() {
            hops.extend(self.one_key(node, &key, table)?);
        } else {
            hops.extend(self.route(node, &key, &path, table)?);
        }
        Ok(hops)
    }

    /// The hops `path`, written for `node`, follows from `key` to `table`: a
    /// first item hop 1 leaves by is its start; any other first item ends it.
    fn route(
        &self,
        node: &NodeRef,
        key: &HopKey,
        path: &[PathItem],
        table: &str,
    ) -> Result<Vec<JoinHop>, ValidationResponse> {
        let (start, rest) = match path.split_first() {
            Some((first, rest)) if self.leaves_by(key, &first.key) => {
                if rest.is_empty() {
                    return Err(incomplete(first));
                }
                (first.clone(), rest)
            }
            _ => (
                PathItem {
                    key: key.clone(),
                    location: None,
                },
                path,
            ),
        };
        let written = self.written(aggregated_column(node).as_ref(), &start, rest, table)?;
        Ok(written.into_iter().map(|(hop, _)| hop).collect())
    }

    /// How each row of `table` reaches the date `node`'s `ON` names on another
    /// table, along `hops`, its route.
    fn dated(
        &self,
        node: &NodeRef,
        hops: &[JoinHop],
        table: &str,
    ) -> Result<Result<Dated, ValidationResponse>, JoinFailure> {
        let (on, date) = match &node.borrow().kind {
            Kind::Aggregation {
                on,
                time_col: Some(date),
                ..
            } if date.table_name != table => (on.clone(), date.clone()),
            _ => return Ok(Ok(Dated::Own)),
        };
        let Some((named, path)) = on.split_last() else {
            return Ok(Ok(Dated::Own));
        };
        // The date as a column where `ON` writes it, which refusals name.
        let column = ast::column(date.clone(), Vec::new(), named.location)
            .map_err(|e| JoinFailure(e.message().to_string()))?;
        Ok(self.date_reach(node, hops, table, &date, path, &column))
    }

    /// How each row of `table` reaches `date`, written after `path`: from the
    /// aggregated row where one row away, else from the rows of the route's turn.
    fn date_reach(
        &self,
        node: &NodeRef,
        hops: &[JoinHop],
        table: &str,
        date: &ColumnKey,
        path: &[PathItem],
        column: &NodeRef,
    ) -> Result<Dated, ValidationResponse> {
        if path.first().is_some_and(|first| first.key.table == table) {
            return self
                .column_path(column, date, path, table, Context::Aggregation(None), None)
                .map(Dated::Row);
        }
        // The route table the date's chain starts at: the path's first, else
        // the date's own; neither the route's start nor the aggregated table.
        let from = path
            .first()
            .map_or(&date.table_name, |first| &first.key.table);
        let Some(at) = hops[..hops.len().saturating_sub(1)]
            .iter()
            .position(|hop| hop.end.table == *from)
            .map(|hop| hop + 1)
        else {
            return match path.first() {
                Some(first) => Err(invalid_path(
                    first.location,
                    codes::JOIN_PATH_DISCONNECTED,
                    format!(
                        "{} is not on table {table} or on a table its route passes, where an ON \
                         path starts.",
                        first.key
                    ),
                )),
                None => self.date_off_route(node, hops, table, date, column),
            };
        };
        let written = column.borrow().base.location;
        let tail = match path.first() {
            Some(first) => {
                let then = "ON names one of its dates, with no path";
                if let Some(refused) = self.own_date(from, first.location, then) {
                    return Err(refused);
                }
                self.column_path(column, date, path, from, Context::Aggregation(None), None)?
            }
            None => Vec::new(),
        };
        // One row from each aggregated row, which the window then counts.
        let back = reversed(&hops[at..]);
        if self.one_row_each(&back) {
            return Ok(Dated::Row([back, tail].concat()));
        }
        let turn = self.turn(hops);
        let segment = if at >= turn {
            hops[turn..at].to_vec()
        } else {
            reversed(&hops[at..turn])
        };
        let counted = route_table(hops, turn);
        if turn == hops.len() || !self.one_row_each(&segment) {
            return Err(invalid_path(
                written,
                codes::JOIN_PATH_MANY_ROWS,
                format!(
                    "Each row of table {counted} reaches many rows of table {from} along the \
                     route, so ON cannot read {date} on one of them."
                ),
            ));
        }
        let hops_to_date = [segment, tail].concat();
        if !hops_to_date.is_empty()
            && let Some(refused) =
                self.own_date(&counted, written, "the window counts its rows by it")
        {
            return Err(refused);
        }
        Ok(Dated::Route(turn, hops_to_date))
    }

    /// How each row of `table` reaches `date`, off its route with no path:
    /// by one link from the aggregated table, else from the route's turn.
    fn date_off_route(
        &self,
        node: &NodeRef,
        hops: &[JoinHop],
        table: &str,
        date: &ColumnKey,
        column: &NodeRef,
    ) -> Result<Dated, ValidationResponse> {
        match self.direct(table, &date.table_name).as_slice() {
            [one] => return Ok(Dated::Row(vec![one.clone()])),
            [] => {}
            several => return Err(self.several_column_keys(column, date, table, several)),
        }
        let turn = self.turn(hops);
        if turn == hops.len() {
            return self
                .one_date_route(node, hops, table, date, column, &[table])
                .ok_or_else(|| self.date_not_reached(node, column, date, &[table]));
        }
        let counted = route_table(hops, turn);
        let written = column.borrow().base.location;
        if let Some(refused) = self.own_date(&counted, written, "the window counts its rows by it")
        {
            return Err(refused);
        }
        let homes = [table, counted.as_str()];
        match self.direct(&counted, &date.table_name).as_slice() {
            [one] => Ok(Dated::Route(turn, vec![one.clone()])),
            [] => self
                .one_date_route(node, hops, table, date, column, &homes)
                .ok_or_else(|| self.date_not_reached(node, column, date, &homes)),
            several => Err(self.several_column_keys(column, date, &counted, several)),
        }
    }

    /// How each row of `table` reaches `date` along the one route the caller
    /// finds from one of `homes` that `ON` can follow, as if written, kept
    /// on `node` as the path to its date it followed; none where there are
    /// several or none.
    fn one_date_route(
        &self,
        node: &NodeRef,
        hops: &[JoinHop],
        table: &str,
        date: &ColumnKey,
        column: &NodeRef,
        homes: &[&str],
    ) -> Option<Dated> {
        let routes: Vec<Vec<JoinHop>> = homes
            .iter()
            .flat_map(|home| self.routes.candidates(home, &date.table_name))
            .collect();
        let reached: Vec<(Dated, Vec<PathItem>)> = routes
            .iter()
            .filter_map(|route| {
                let path = written_path(self.column_items(route)?);
                let dated = self
                    .date_reach(node, hops, table, date, &path, column)
                    .ok()?;
                Some((dated, path))
            })
            .collect();
        let dated = only(reached.iter().map(|(dated, _)| dated))?.clone();
        if let Some((_, path)) = reached.into_iter().find(|(each, _)| *each == dated)
            && let Kind::Aggregation { followed_on, .. } = &mut node.borrow_mut().kind
        {
            *followed_on = path;
        }
        Some(dated)
    }

    /// The index, among the route's tables, of its turn: the end of its last
    /// hop to many rows; the aggregated table where that is the last or none.
    fn turn(&self, hops: &[JoinHop]) -> usize {
        hops.iter()
            .rposition(|hop| !self.one_row_each(std::slice::from_ref(hop)))
            .map_or(hops.len(), |last| last + 1)
    }

    /// Whether each of `hops` reaches one row.
    fn one_row_each(&self, hops: &[JoinHop]) -> bool {
        hops.iter().all(|hop| self.one_row(&hop.start, &hop.end))
    }

    /// The refusal of a date read off `table` where it has a date of its own,
    /// which `then` says what to do with.
    fn own_date(
        &self,
        table: &str,
        location: Option<Location>,
        then: &str,
    ) -> Option<ValidationResponse> {
        let own = dates(table, self.schema.table(table)?);
        if own.is_empty() {
            return None;
        }
        let at = location.map(|l| l.message_start()).unwrap_or_default();
        Some(ValidationResponse::error(ValidationError::new(
            "Window date of another table",
            format!(
                "{at}: Table {table} has a date of its own, so {then}: {}.",
                listed(&own)
            ),
            codes::TIME_WINDOW_ON_NOT_A_CANDIDATE,
            location.and_then(Span::at),
        )))
    }

    /// A date `ON` can name with no path for `node`, which aggregates `table`
    /// for `home`'s rows: the first `date_reach` resolves, of the route first.
    pub(super) fn date_to_name(
        &self,
        node: &NodeRef,
        home: &str,
        table: &str,
        entity: &str,
    ) -> Option<ColumnKey> {
        let hops = self.hops(node, home, table).ok()?;
        let mut named: Vec<ColumnKey> = self
            .schema
            .tables
            .iter()
            .filter(|(name, _)| name != table && name != entity)
            .filter_map(|(name, t)| Some(ColumnKey::new(name, t.time_col.as_ref()?)))
            .collect();
        named.sort_by_key(|date| !hops.iter().any(|hop| hop.end.table == date.table_name));
        named.into_iter().find(|date| {
            let Ok(column) = ast::column(date.clone(), Vec::new(), None) else {
                return false;
            };
            match self.date_reach(node, &hops, table, date, &[], &column) {
                Ok(Dated::Route(..)) => !adds(node),
                Ok(_) => true,
                Err(_) => false,
            }
        })
    }

    /// The refusal of `ON`'s `date`, written at `column`, whose table is not
    /// on `node`'s route and holds no one row for each row of `homes`.
    fn date_not_reached(
        &self,
        node: &NodeRef,
        column: &NodeRef,
        date: &ColumnKey,
        homes: &[&str],
    ) -> ValidationResponse {
        let read = names::fqn(date);
        let mut written: Vec<String> = Vec::new();
        for home in homes {
            for hops in self.routes.candidates(home, &date.table_name) {
                if let Some(items) = self.column_items(&hops) {
                    let text = format!("'{}'", path_text(&items, &read));
                    if !written.contains(&text) {
                        written.push(text);
                    }
                }
            }
        }
        let mut message = format!(
            "{}: Table {} is not on the route of {}, and no link leads from a row of table \
             {} to one row of it, so ON cannot read {date}.",
            loc_start(column),
            date.table_name,
            ast::to_string(node),
            homes.join(" or of table ")
        );
        if !written.is_empty() {
            message.push_str(&format!(
                " Write one of these in place of '{read}': {}.",
                written.join(", ")
            ));
        }
        ValidationResponse::error(ValidationError::new(
            "Window date not reached",
            message,
            codes::TIME_WINDOW_ON_NOT_A_CANDIDATE,
            span(column),
        ))
    }

    /// The links of `table` to `key`'s table: to its key, or to a column of
    /// it declared unique.
    fn keys_to(&self, key: &HopKey, table: &str) -> Vec<&Link> {
        self.schema
            .links
            .iter()
            .filter(|l| l.to.table == key.table && l.from.table == table)
            .collect()
    }

    /// The hop from the key the one link of `table` to `key`'s table points
    /// at, else the hops of the one route the caller finds that can be
    /// written, kept on `node` as the path it followed; refused where there
    /// are several links or routes, or none.
    fn one_key(
        &self,
        node: &NodeRef,
        key: &HopKey,
        table: &str,
    ) -> Result<Vec<JoinHop>, ValidationResponse> {
        match self.keys_to(key, table).as_slice() {
            [one] => Ok(vec![JoinHop {
                start: one.to.clone(),
                end: one.from.clone(),
            }]),
            [] => {
                let routes = self.routes.candidates(&key.table, table);
                let hops = only(routes.iter().filter_map(|hops| {
                    let path = written_path(self.path_items(hops, key)?);
                    self.route(node, key, &path, table).ok()
                }))
                .ok_or_else(|| self.no_key(node, key, table))?;
                if let Some(items) = self.path_items(&hops, key)
                    && let Kind::Aggregation { followed, .. } = &mut node.borrow_mut().kind
                {
                    *followed = written_path(items);
                }
                Ok(hops)
            }
            several => Err(self.several_keys(node, key, table, several)),
        }
    }

    /// The refusal of `node`, whose `table` has several links to `key`'s
    /// table: each one the query can write is listed as a path, sorted by key.
    fn several_keys(
        &self,
        node: &NodeRef,
        key: &HopKey,
        table: &str,
        links: &[&Link],
    ) -> ValidationResponse {
        let aggregated = aggregated_text(node);
        // The order the schema declares its links in must not show.
        let mut sorted = links.to_vec();
        sorted.sort_by_cached_key(|link| link.from.to_string());
        let written: Vec<String> = sorted
            .iter()
            .filter_map(|link| {
                let hop = JoinHop {
                    start: link.to.clone(),
                    end: link.from.clone(),
                };
                let items = self.path_items(&[hop], key)?;
                Some(format!("'{}'", path_text(&items, &aggregated)))
            })
            .collect();
        let mut message = format!(
            "{}: Encountered an error when processing '{}'. Table {table} has {} links to table \
             {}, so the query must write the one it follows.",
            loc_start(node),
            ast::to_string(node),
            links.len(),
            key.table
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

    /// The refusal of `node`, whose `table` has no link to `key`'s table,
    /// listing the caller's routes from `key` that the query can write.
    fn no_key(&self, node: &NodeRef, key: &HopKey, table: &str) -> ValidationResponse {
        let aggregated = aggregated_text(node);
        let written: Vec<String> = self
            .routes
            .candidates(&key.table, table)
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

    /// `hops` as written, each start only where not the key just reached; none
    /// where hop 1 leaves by a key `leaves_by` refuses, or a side can't be written.
    fn path_items(&self, hops: &[JoinHop], key: &HopKey) -> Option<Vec<HopKey>> {
        let mut items = Vec::new();
        let mut at = key;
        for (index, hop) in hops.iter().enumerate() {
            if !(self.writable(&hop.start) && self.writable(&hop.end)) {
                return None;
            }
            if !hop.start.same(at) {
                if index == 0 && !self.leaves_by(key, &hop.start) {
                    return None;
                }
                items.push(hop.start.clone());
            }
            items.push(hop.end.clone());
            at = &hop.end;
        }
        (!items.is_empty()).then_some(items)
    }

    /// Whether a query can write `side`: not of a table of values.
    fn writable(&self, side: &HopKey) -> bool {
        !self.schema.is_value_table(&side.table)
    }

    /// The hops `path` follows from `key` to `table`: the first item ends hop 1;
    /// an item on the table just reached starts a hop, the next item ends it.
    fn written(
        &self,
        last: Option<&NodeRef>,
        key: &PathItem,
        path: &[PathItem],
        table: &str,
    ) -> Result<Vec<(JoinHop, Option<Location>)>, ValidationResponse> {
        let mut hops = Vec::new();
        let mut at = key.key.clone();
        let mut items = path.iter();
        while let Some(item) = items.next() {
            let start = (!hops.is_empty() && item.key.table == at.table).then_some(item);
            let end = match start {
                Some(start) => items.next().ok_or_else(|| incomplete(start))?,
                None => item,
            };
            let from = start.map_or_else(|| at.clone(), |s| s.key.clone());
            // A start is written where it begins a hop, or as a column's first item.
            let written_start = match start {
                Some(start) => start.location,
                None if hops.is_empty() => key.location,
                None => None,
            };
            let location = match (written_start, end.location) {
                (Some(s), Some(e)) => Some(Location::merge(s, e)),
                (s, e) => e.or(s),
            };
            let Some(hop) = self.link_between(&from, &end.key) else {
                return Err(invalid_path(
                    location,
                    codes::JOIN_PATH_NOT_A_LINK,
                    format!(
                        "No link of the schema joins {from} and {}. Each hop names both \
                         sides of one link, either way round.",
                        end.key
                    ),
                ));
            };
            at.clone_from(&hop.end);
            hops.push((hop, location));
        }
        if table != at.table {
            return Err(invalid_path(
                last.map(ast::get_location),
                codes::JOIN_PATH_DISCONNECTED,
                format!(
                    "{} is not on table {}, where the last hop ends.",
                    last.map(ast::fqn).unwrap_or_default(),
                    at.table
                ),
            ));
        }
        Ok(hops)
    }

    /// The hop from `a` to `b` by the link joining them, either way round,
    /// each side's columns in the link's pair order.
    fn link_between(&self, a: &HopKey, b: &HopKey) -> Option<JoinHop> {
        self.schema.links.iter().find_map(|l| {
            let (start, end) = if l.from.same(a) && l.to.same(b) {
                (&l.from, &l.to)
            } else if l.from.same(b) && l.to.same(a) {
                (&l.to, &l.from)
            } else {
                return None;
            };
            Some(JoinHop {
                start: start.clone(),
                end: end.clone(),
            })
        })
    }

    /// Whether a route from `key` leaves its table by `side`: a key of it a
    /// link points at, that no link joins to `key`.
    fn leaves_by(&self, key: &HopKey, side: &HopKey) -> bool {
        side.table == key.table
            && self.link_between(key, side).is_none()
            && self.schema.links.iter().any(|l| l.to.same(side))
    }

    /// `_infer_joins`: makes `node` reachable from `source_table`, the
    /// table whose rows it is read on: an aggregation or a column of another
    /// table by the `Join` of its route, refused as `context` words it.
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
            Shape::Column => return self.column_join(node, source_table, context, None),
            Shape::Aggregation(target) => {
                let target_table = ast::get_target_column_name(node)
                    .map(|c| c.table_name)
                    .unwrap_or_default();
                // The route is known before the filter: a window may count
                // the rows of another table on it.
                let hops = self.hops(node, source_table, &target_table);
                let dated = match &hops {
                    Ok(hops) => self.dated(node, hops, &target_table)?,
                    Err(_) => Ok(Dated::Own),
                };
                // An aggregation's own column is of its table; its filter's
                // columns are read on the rows it counts.
                let counted = match (&hops, &dated) {
                    (Ok(hops), Ok(Dated::Route(n, _))) if ast::is_filter(&target) => {
                        Some(hops[n - 1].end.table.clone())
                    }
                    _ => None,
                };
                let (new_target, target_response) = self.infer_joins(
                    &target,
                    counted.as_deref().unwrap_or(&target_table),
                    Context::Aggregation(ast::written_range(node)),
                )?;
                if let Kind::Aggregation { target, .. } = &mut node.borrow_mut().kind {
                    *target = new_target;
                }
                response = response.merge(target_response);
                let dated = match dated {
                    Ok(Dated::Route(n, _)) if adds(node) => {
                        let counted = hops.as_ref().map_or("", |hops| &hops[n - 1].end.table);
                        return Ok((node.clone(), response.merge(unsupported(node, counted))));
                    }
                    Ok(dated) => dated,
                    Err(refused) => return Ok((node.clone(), response.merge(refused))),
                };
                if let Kind::Aggregation { dated: slot, .. } = &mut node.borrow_mut().kind {
                    *slot = dated;
                }
                let hops = match hops {
                    Ok(hops) if response.ok() && !hops.is_empty() => hops,
                    Ok(_) => return Ok((node.clone(), response)),
                    Err(refused) => return Ok((node.clone(), response.merge(refused))),
                };
                let joined = ast::join(node.clone(), hops)
                    .map_err(|e| JoinFailure(e.message().to_string()))?;
                return Ok((joined, response));
            }
            Shape::Condition(target) => {
                let (new_target, target_response) = if ast::is_column(&target) {
                    self.column_join(&target, source_table, context, Some(node))?
                } else {
                    self.infer_joins(&target, source_table, context)?
                };
                if let Kind::Condition { target, .. } = &mut node.borrow_mut().kind {
                    *target = new_target;
                }
                response = response.merge(target_response);
            }
            Shape::Filter(target, condition) => {
                let target_table = ast::column_name(&target)
                    .map(|c| c.table_name)
                    .unwrap_or_default();
                let in_aggregation = matches!(context, Context::Aggregation(_));
                let in_group = self.group_home(source_table).is_some();
                if in_aggregation
                    && contains_aggregation(&condition)
                    && self
                        .schema
                        .table(&target_table)
                        .is_none_or(|t| t.key.is_empty())
                {
                    return Ok((
                        node.clone(),
                        ValidationResponse::error(ValidationError::new(
                            "Nested aggregation needs row identity",
                            format!(
                                "{}: The filter '{}' holds an aggregation, which is read for each \
                                 row of table {target_table} through a link to its primary key. \
                                 Table {target_table} has no primary key. Declare its primary \
                                 key, and link the inner aggregation's table to it.",
                                loc_start(node),
                                ast::to_string(&condition)
                            ),
                            codes::JOIN_AMBIGUOUS_TARGET_VALUE,
                            span(node),
                        )),
                    ));
                }
                // The filter's own column, the aggregated or the entity's, is
                // read as it stands, where a window counts another table's rows too.
                let filter_home = if in_aggregation || in_group {
                    source_table
                } else {
                    &target_table
                };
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

/// `items` as a path written with no location.
fn written_path(items: Vec<HopKey>) -> Vec<PathItem> {
    items
        .into_iter()
        .map(|key| PathItem {
            key,
            location: None,
        })
        .collect()
}

/// The one value `values` gives, however often; none where it gives none,
/// or several that differ.
fn only<T: PartialEq>(values: impl Iterator<Item = T>) -> Option<T> {
    let mut found = None;
    for value in values {
        match &found {
            None => found = Some(value),
            Some(one) if *one == value => {}
            Some(_) => return None,
        }
    }
    found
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
fn path_text(items: &[HopKey], aggregated: &str) -> String {
    let mut written: Vec<String> = items.iter().map(HopKey::written).collect();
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

/// A `PQL_JOIN_MISSING_FOREIGN_KEY` refusal of a group's `part`, saying why.
fn missing_part(part: &GroupPart, explanation: &str) -> ValidationResponse {
    ValidationResponse::error(ValidationError::new(
        "Missing foreign key",
        format!(
            "{}: Encountered an error when processing '{}'. {explanation}",
            part.location.map(|l| l.message_start()).unwrap_or_default(),
            part.written()
        ),
        codes::JOIN_MISSING_FOREIGN_KEY,
        part.location.and_then(Span::at),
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

/// The refusal of `node`, which adds up values, where its window counts
/// the rows of `counted`, a table on its route.
fn unsupported(node: &NodeRef, counted: &str) -> ValidationResponse {
    let (date, aggregated) = match &node.borrow().kind {
        Kind::Aggregation { time_col, .. } => (
            time_col
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_default(),
            ast::get_target_column_name(node).unwrap_or_else(|| ColumnKey::new("", "")),
        ),
        _ => return ValidationResponse::default(),
    };
    let table = &aggregated.table_name;
    let mut message = format!(
        "{}: The window of {} counts the rows of table {counted} by {date}, and a sum, an \
         average or a count of a column over table {table} read that way is not supported.",
        loc_start(node),
        ast::to_string(node)
    );
    if let Some(count) = count_text(node, &aggregated) {
        message.push_str(&format!(
            " Count the rows of table {table} instead, as in '{count}'."
        ));
    }
    ValidationResponse::error(ValidationError::new(
        "Unsupported aggregation",
        message,
        codes::TIME_AGGREGATION_UNSUPPORTED,
        span(node),
    ))
}

/// `node`, which aggregates `aggregated`, written as a count of its table's
/// rows, the rest as written.
fn count_text(node: &NodeRef, aggregated: &ColumnKey) -> Option<String> {
    let (aggr, path) = match &node.borrow().kind {
        Kind::Aggregation { aggr, path, .. } => (*aggr, path.clone()),
        _ => return None,
    };
    let route: String = path
        .iter()
        .map(|item| format!("{} -> ", item.key.written()))
        .collect();
    let text = ast::to_string(node);
    let rest = text.strip_prefix(&format!(
        "{}({route}{}",
        aggr.value(),
        names::fqn(aggregated)
    ))?;
    Some(format!(
        "COUNT({route}{}.*{rest}",
        names::quote_name(&aggregated.table_name)
    ))
}

/// Whether the subtree holds an aggregation.
pub fn contains_aggregation(node: &NodeRef) -> bool {
    ast::is_aggregation(node) || ast::children(node).iter().any(contains_aggregation)
}

/// The table the route `hops` reaches after `index` of them.
fn route_table(hops: &[JoinHop], index: usize) -> String {
    match index.checked_sub(1) {
        Some(last) => hops[last].end.table.clone(),
        None => hops
            .first()
            .map(|hop| hop.start.table.clone())
            .unwrap_or_default(),
    }
}

/// `hops` walked back, last first.
fn reversed(hops: &[JoinHop]) -> Vec<JoinHop> {
    hops.iter()
        .rev()
        .map(|hop| JoinHop {
            start: hop.end.clone(),
            end: hop.start.clone(),
        })
        .collect()
}

/// The refusal of a hop starting at `start` with nothing written to end it.
fn incomplete(start: &PathItem) -> ValidationResponse {
    let columns = if start.key.columns.len() > 1 {
        "columns"
    } else {
        "column"
    };
    invalid_path(
        start.location,
        codes::JOIN_PATH_INCOMPLETE,
        format!(
            "The hop starting at {} has no end. Write the {columns} it links to after it.",
            start.key
        ),
    )
}

/// `condition` as the query writes it, its column's `path` left out.
fn without_path(condition: &NodeRef, path: &[PathItem]) -> String {
    let text = ast::to_string(condition);
    let prefix: String = path
        .iter()
        .map(|item| format!("{} -> ", item.key.written()))
        .collect();
    text.strip_prefix(&prefix)
        .map_or_else(|| text.clone(), str::to_owned)
}
