// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joins: the foreign key each reference across tables follows, inserted
//! into the tree as `Join` nodes (`validator/join_validator.py`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ast::{self, Kind, NodeRef};
use crate::codes;
use crate::query::ParsedQuery;
use crate::response::{Span, ValidationError, ValidationResponse};
use crate::schema::{ColumnKey, ColumnKeyGroup, Link, SchemaDefinition};

/// A join could not be built: the merge of two windows overflowed, which
/// Python raises rather than reports.
#[derive(Debug)]
pub struct JoinFailure(pub String);

/// The most links a route of an aggregation follows: the client's hop
/// limit (`num_hops` is at most 6), so a route is never longer than the
/// graph a model is shown. A route ending with the link to a table of
/// values does not count that link, so it may follow one more: the model
/// is shown one hop more for a table of values
/// (`per-value-entities.md`, Decision 6).
const MOST_LINKS: usize = 6;

pub struct JoinValidator<'a> {
    pub schema: &'a SchemaDefinition,
    /// The schema's links as groups of linked columns, read once.
    groups: Vec<ColumnKeyGroup>,
    /// The schema's tables of values, by name.
    values: BTreeSet<String>,
    /// The link the entity names, if it names one
    /// ([`super::links`]): an aggregation reaching the table it points
    /// at follows it last.
    named: Option<Link>,
    target_filter_example: Option<String>,
    entity_filter_tables: BTreeSet<String>,
    entity_filter_is_row_level: bool,
    allow_temporal_entity_filter: bool,
}

type Joined = Result<(NodeRef, ValidationResponse), JoinFailure>;

fn loc_start(node: &NodeRef) -> String {
    ast::get_location(node).message_start()
}

fn span(node: &NodeRef) -> Option<Span> {
    Span::at(ast::get_location(node))
}

impl<'a> JoinValidator<'a> {
    pub fn new(schema: &'a SchemaDefinition) -> Self {
        Self::with_link(schema, None)
    }

    /// A validator whose entity names `named`, if anything.
    pub fn with_link(schema: &'a SchemaDefinition, named: Option<Link>) -> Self {
        JoinValidator {
            schema,
            groups: schema.col_groups(),
            values: schema
                .tables
                .iter()
                .filter(|(_, t)| t.values_of.is_some())
                .map(|(name, _)| name.clone())
                .collect(),
            named,
            target_filter_example: None,
            entity_filter_tables: BTreeSet::new(),
            entity_filter_is_row_level: false,
            allow_temporal_entity_filter: false,
        }
    }

    /// Puts a `Join` wherever the tree reaches across a foreign key, and
    /// reports the references no single key resolves.
    pub fn infer_and_validate_joins(
        &mut self,
        query: &mut ParsedQuery,
    ) -> Result<ValidationResponse, JoinFailure> {
        let entity_table = query.entity_table();
        let mut entity_filter_condition = None;
        self.entity_filter_tables = BTreeSet::new();
        self.entity_filter_is_row_level = false;
        let entity_condition = match &query.entity_ast.borrow().kind {
            Kind::Filter { condition, .. } => Some(condition.clone()),
            _ => None,
        };
        if let Some(condition) = &entity_condition {
            entity_filter_condition = Some(ast::to_string(condition));
            self.entity_filter_tables = ast::all_query_columns(condition)
                .into_iter()
                .map(|c| c.table_name)
                .collect();
            self.entity_filter_is_row_level = !contains_aggregation(condition);
        }
        self.allow_temporal_entity_filter = query.target_timeframe().is_some();
        self.target_filter_example = self.get_target_filter_example(query);
        let in_filter = entity_condition.is_some();
        let (entity_ast, entity_response) = self.infer_joins(
            &query.entity_ast,
            &entity_table,
            in_filter,
            entity_filter_condition.clone(),
        )?;
        query.entity_ast = entity_ast;
        let (target_ast, target_response) =
            self.infer_joins(&query.target_ast, &entity_table, false, None)?;
        query.target_ast = target_ast;
        let mut response = entity_response.merge(target_response);
        if let Some(whatif) = query.whatif_ast.clone() {
            let (whatif_ast, whatif_response) =
                self.infer_joins(&whatif, &entity_table, false, None)?;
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

    /// `_route_between`: the shortest route of foreign keys, child to
    /// parent, from one table to another.
    pub fn route_between(&self, start: &str, goal: &str) -> Vec<String> {
        let mut points_at: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for group in &self.groups {
            let tables: BTreeSet<String> =
                group.columns.iter().map(|c| c.table_name.clone()).collect();
            let parents: Vec<&String> = tables
                .iter()
                .filter(|t| {
                    self.schema
                        .table(t)
                        .and_then(|d| d.pkey.as_ref())
                        .is_some_and(|pkey| group.columns.contains(&ColumnKey::new(t, pkey)))
                })
                .collect();
            if parents.len() != 1 {
                continue;
            }
            let parent = parents[0].clone();
            for child in tables.iter().filter(|t| **t != parent) {
                points_at
                    .entry(child.clone())
                    .or_default()
                    .insert(parent.clone());
            }
        }
        let mut seen = BTreeSet::from([start.to_string()]);
        let mut queue = VecDeque::from([vec![start.to_string()]]);
        while let Some(route) = queue.pop_front() {
            let last = route.last().cloned().unwrap_or_default();
            for parent in points_at.get(&last).cloned().unwrap_or_default() {
                if parent == goal {
                    let mut found = route.clone();
                    found.push(parent);
                    return found;
                }
                if seen.insert(parent.clone()) {
                    let mut next = route.clone();
                    next.push(parent);
                    queue.push_back(next);
                }
            }
        }
        Vec::new()
    }

    /// Every link a query may follow, child to parent: each column of a
    /// group whose one primary key is the parent's, other than that key;
    /// and, from `start` to `goal`, each column `_find_keys` takes for a
    /// key, a group holding more than one primary key included.
    fn links(&self, start: &str, goal: &str) -> Vec<Link> {
        let pkey_of = |t: &str| self.schema.table(t).and_then(|d| d.pkey.clone());
        let mut links: Vec<Link> = Vec::new();
        for group in &self.groups {
            let parents: Vec<ColumnKey> = group
                .columns
                .iter()
                .filter(|c| pkey_of(&c.table_name).as_ref() == Some(&c.col_name))
                .cloned()
                .collect();
            if let [parent] = parents.as_slice() {
                for column in group.columns.iter().filter(|c| *c != parent) {
                    links.push(Link {
                        from: column.clone(),
                        to: parent.clone(),
                    });
                }
            } else if let [from, to] = group.columns.as_slice()
                && parents.len() == 2
            {
                // Both ends are keys, a one-to-one extension table: the
                // link as declared, its foreign key first, says which table
                // extends which.
                links.push(Link {
                    from: from.clone(),
                    to: to.clone(),
                });
            }
            let Some(goal_key) = pkey_of(goal).map(|k| ColumnKey::new(goal, &k)) else {
                continue;
            };
            if !group.columns.contains(&goal_key) {
                continue;
            }
            for column in group
                .columns
                .iter()
                .filter(|c| c.table_name == start && **c != goal_key)
            {
                let link = Link {
                    from: column.clone(),
                    to: goal_key.clone(),
                };
                if !links.contains(&link) {
                    links.push(link);
                }
            }
        }
        links
    }

    /// Every route by which the rows of `start` reach those of `goal`, of
    /// the first kind that has one ([`RouteKind`], `routes-in-any-direction.md`),
    /// in the order the rules that need no data choose among them: fewest
    /// links; then fewest role links, a link whose column is not named as
    /// the key it points to (`return_order_id` to `orders.order_id`); then
    /// by the columns its links follow (`table.column`, in the route's
    /// order from `start`), and their directions, compared as text. Never
    /// in the order the schema gives the links. What a run reads of the
    /// data may choose among the shortest first.
    pub fn routes(&self, start: &str, goal: &str) -> Vec<Route> {
        let most = MOST_LINKS + usize::from(self.values.contains(goal));
        let links = self.links(start, goal);
        first_kind(walks(&links, start, goal, most, &self.values))
    }

    /// The routes by which the rows of `start` reach those of `goal`, the
    /// entity's table, and how the link the entity names was used.
    ///
    /// Where the entity names a link `L` from `T` to `goal`, each route
    /// runs to `T`, by a route of any kind, and then takes `L`; where
    /// `start` is `T` itself, `L` alone, so a link from `T` to itself is
    /// followed once. Where `start` is `goal` itself, `L` does not apply;
    /// where no route reaches `T`, `L` cannot be followed: both take the
    /// routes to `goal` as if the entity named no link.
    pub fn entity_routes(&self, start: &str, goal: &str) -> (Vec<Route>, Followed) {
        let Some(link) = self.named.as_ref().filter(|l| l.to.table_name == goal) else {
            return (self.routes(start, goal), Followed::Unnamed);
        };
        let linking = link.from.table_name.as_str();
        let prefixes: Vec<Route> = if start == linking {
            vec![Route::new(start, Vec::new(), &self.values)]
        } else if start == goal {
            return (self.routes(start, goal), Followed::NotUsed);
        } else {
            let links = self.links(start, linking);
            // A route to `T` must not pass the entity's table on its way,
            // which `L` reaches last; `T` may be it, for a link from a
            // table to itself.
            walks(&links, start, linking, MOST_LINKS - 1, &self.values)
                .into_iter()
                .filter(|r| !r.passed(start).contains(goal))
                .collect()
        };
        if prefixes.is_empty() {
            return (self.routes(start, goal), Followed::NotFollowed);
        }
        let routes = prefixes
            .into_iter()
            .map(|prefix| {
                let mut links = prefix.links;
                links.push(link.clone());
                Route::new(start, links, &self.values)
            })
            .collect();
        (first_kind(routes), Followed::Named)
    }

    /// The route an aggregation of `fkey_table` follows up to
    /// `pkey_table`: the first of [`JoinValidator::entity_routes`], which
    /// a run may replace by another as short where the data decides; with
    /// none, the error `_find_keys` reports, or, where the entity names a
    /// link, an error naming the link and both tables.
    fn find_route(
        &self,
        node: &NodeRef,
        fkey_table: &str,
        pkey_table: &str,
    ) -> (Option<Route>, ValidationResponse) {
        let (routes, followed) = self.entity_routes(fkey_table, pkey_table);
        match routes.into_iter().next() {
            Some(route) => (Some(route), ValidationResponse::default()),
            None if followed == Followed::NotFollowed => {
                let link = self
                    .named
                    .as_ref()
                    .map(|l| (l.from.table_name.as_str(), l.from.to_string()))
                    .unwrap_or_default();
                let error = ValidationError::new(
                    "Missing foreign key",
                    format!(
                        "{}: Encountered an error when processing '{}'. Table {fkey_table} \
                         reaches neither table {}, whose link {} the entity names, nor table \
                         {pkey_table}, which the link points to, by a route of foreign keys \
                         within {MOST_LINKS} links.",
                        loc_start(node),
                        ast::to_string(node),
                        link.0,
                        link.1,
                    ),
                    codes::JOIN_MISSING_FOREIGN_KEY,
                    span(node),
                );
                (None, ValidationResponse::error(error))
            }
            None => {
                let (_, response) =
                    self.find_keys(node, fkey_table, pkey_table, false, false, None);
                (None, response)
            }
        }
    }

    /// `_find_keys`: the foreign keys from `fkey_table` to `pkey_table`,
    /// and an error unless there is exactly one.
    fn find_keys(
        &self,
        node: &NodeRef,
        fkey_table: &str,
        pkey_table: &str,
        is_target_entity: bool,
        in_entity_filter: bool,
        entity_filter_condition: Option<&str>,
    ) -> (Vec<ColumnKey>, ValidationResponse) {
        let mut response = ValidationResponse::default();
        let mut keys: Vec<ColumnKey> = Vec::new();
        let mut reverse_keys: Vec<ColumnKey> = Vec::new();
        let pkey_of = |t: &str| self.schema.table(t).and_then(|d| d.pkey.clone());
        let pkey_of_pkey_table = pkey_of(pkey_table);
        let pkey_of_fkey_table = pkey_of(fkey_table);
        for group in &self.groups {
            let in_group = |t: &str, k: &Option<String>| {
                k.as_ref()
                    .is_some_and(|k| group.columns.contains(&ColumnKey::new(t, k)))
            };
            let (is_keys_group, table_of_interest) = if in_group(pkey_table, &pkey_of_pkey_table) {
                (true, fkey_table)
            } else if in_group(fkey_table, &pkey_of_fkey_table) {
                (false, pkey_table)
            } else {
                continue;
            };
            let pkey_col = pkey_of_pkey_table.clone();
            let current: Vec<ColumnKey> = group
                .columns
                .iter()
                .filter(|c| {
                    c.table_name == table_of_interest
                        && !(fkey_table == pkey_table && Some(&c.col_name) == pkey_col.as_ref())
                })
                .cloned()
                .collect();
            let into = if is_keys_group {
                &mut keys
            } else {
                &mut reverse_keys
            };
            for key in current {
                if !into.contains(&key) {
                    into.push(key);
                }
            }
        }
        let node_text = ast::to_string(node);
        let is_aggr = ast::is_aggregation(node);
        let node_fqn = ast::fqn(node);
        let mut additional = if is_aggr {
            let pkey_name = pkey_of_pkey_table
                .clone()
                .unwrap_or_else(|| "None".to_string());
            format!(
                "To unambiguously link each row in '{fkey_table}' to a \
                 '{pkey_table}.{pkey_name}', exactly one foreign key should point from \
                 '{fkey_table}' to '{pkey_table}.{pkey_name}'."
            )
        } else {
            format!(
                "To unambiguously link each row in '{fkey_table}' to a '{node_text}', exactly \
                 one foreign key should point from '{fkey_table}' to '{pkey_table}'."
            )
        };
        if !is_aggr && is_target_entity {
            additional.push_str(&format!(
                " This may also mean there is an incorrect target column specification. Column \
                 {node_fqn} is not reachable through a foreign key in table {fkey_table}."
            ));
        }
        if keys.is_empty() {
            let mut is_aggregation = false;
            if !reverse_keys.is_empty() {
                if is_aggr {
                    is_aggregation = true;
                }
                if !is_aggr && in_entity_filter {
                    let condition = entity_filter_condition
                        .map(str::to_string)
                        .unwrap_or_else(|| node_text.clone());
                    let mut fixes = Vec::new();
                    if let Some(example) = &self.target_filter_example {
                        fixes.push(format!(
                            "To filter events used by the prediction target, use '{example}'."
                        ));
                    }
                    if self.allow_temporal_entity_filter
                        && entity_filter_condition.is_some()
                        && self.entity_filter_is_row_level
                        && self.entity_filter_tables == BTreeSet::from([pkey_table.to_string()])
                        && self
                            .schema
                            .table(pkey_table)
                            .is_some_and(|t| t.time_col.is_some())
                    {
                        fixes.push(format!(
                            "To select entities that have matching events, use \
                             'COUNT({pkey_table}.* WHERE {condition}, -INF, 0) > 0'."
                        ));
                    }
                    let mut message = format!(
                        "{}: The entity filter condition '{condition}' references event column \
                         '{node_fqn}' directly. Table '{pkey_table}' can contain multiple rows \
                         for each '{fkey_table}', so there is no single value to compare for each \
                         entity. Move this condition inside an aggregation.",
                        loc_start(node)
                    );
                    if !fixes.is_empty() {
                        message.push(' ');
                        message.push_str(&fixes.join(" "));
                    }
                    response.errors.push(ValidationError::new(
                        "Invalid entity filter",
                        message,
                        codes::JOIN_EVENT_COLUMN_IN_ENTITY_FILTER,
                        None,
                    ));
                    return (keys, response);
                }
                if !is_aggr {
                    let column_name = ast::column_name(node)
                        .map(|c| c.col_name)
                        .unwrap_or_default();
                    response.errors.push(ValidationError::new(
                        format!("Couldn't pick a unique {node_fqn} for each {fkey_table}"),
                        format!(
                            "{}: Encountered an error, we have found multiple '{column_name}' \
                             values in the '{pkey_table}' table for a single '{fkey_table}'. To \
                             fix this, you have two options:\n1. Aggregate the values: If your \
                             '{pkey_table}' table has a 'created at' column, use an aggregation \
                             function to reduce them to one value. For example: PREDICT \
                             LAST({node_fqn}, 0, 30, days).\n2. Rewrite your query: If you are \
                             writing a static node prediction predictive query, make sure that \
                             you either use the same table to define your target and entity, or \
                             you have a foreign key from the entity pointing to the target table, \
                             not the other way around.",
                            loc_start(node)
                        ),
                        codes::JOIN_AMBIGUOUS_TARGET_VALUE,
                        span(node),
                    ));
                }
            }
            if is_aggregation || reverse_keys.is_empty() {
                let through = self.route_between(fkey_table, pkey_table);
                let explanation = if !through.is_empty() && is_aggr {
                    format!(
                        "{fkey_table} reaches {pkey_table} only through {}, more than the \
                         {MOST_LINKS} links an aggregation follows. Aggregate {fkey_table} for \
                         each {} instead, or carry {pkey_table}'s key on {fkey_table} as well.",
                        through.join(" -> "),
                        through[1]
                    )
                } else if !through.is_empty() {
                    format!(
                        "{node_fqn} is on {pkey_table}, which {fkey_table} reaches through {}, \
                         and a query follows one foreign key rather than a path. Ask for a \
                         column of {} instead, or carry {pkey_table}'s key on {fkey_table} as \
                         well.",
                        through.join(" -> "),
                        through[1]
                    )
                } else {
                    format!(
                        "There is no foreign key from table {fkey_table} to table {pkey_table}. \
                         {additional}"
                    )
                };
                response.errors.push(ValidationError::new(
                    "Missing foreign key",
                    format!(
                        "{}: Encountered an error when processing '{node_text}'. {explanation}",
                        loc_start(node)
                    ),
                    codes::JOIN_MISSING_FOREIGN_KEY,
                    span(node),
                ));
            }
        } else if keys.len() > 1 {
            let drops: Vec<String> = keys[1..]
                .iter()
                .map(|key| {
                    format!(
                        "schema.unlink('{fkey_table}', '{}', '{pkey_table}')",
                        key.col_name
                    )
                })
                .collect();
            let listed: Vec<String> = keys.iter().map(|k| format!("'{k}'")).collect();
            response.errors.push(ValidationError::new(
                "Ambiguous link between tables",
                format!(
                    "{}: Encountered an error when processing '{node_text}'. The foreign key from \
                     table {fkey_table} to table {pkey_table} is not unique (got [{}]). \
                     {additional} Keep the one this query means and drop the rest, for example: \
                     {}",
                    loc_start(node),
                    listed.join(", "),
                    drops.join("; ")
                ),
                codes::JOIN_AMBIGUOUS_FOREIGN_KEY,
                span(node),
            ));
        }
        (keys, response)
    }

    /// `_infer_joins`: makes `node` reachable from `source_table`.
    fn infer_joins(
        &self,
        node: &NodeRef,
        source_table: &str,
        in_entity_filter: bool,
        entity_filter_condition: Option<String>,
    ) -> Joined {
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
                    let (keys, found) = self.find_keys(
                        node,
                        source_table,
                        &col_table,
                        true,
                        in_entity_filter,
                        entity_filter_condition.as_deref(),
                    );
                    if !found.ok() {
                        return Ok((node.clone(), found));
                    }
                    let rhs_pkey = self
                        .schema
                        .table(&col_table)
                        .and_then(|t| t.pkey.clone())
                        .unwrap_or_default();
                    let joined = ast::join(
                        node.clone(),
                        keys[0].clone(),
                        ColumnKey::new(&col_table, &rhs_pkey),
                    )
                    .map_err(|e| JoinFailure(e.message().to_string()))?;
                    return Ok((joined, found));
                }
            }
            Shape::Aggregation(target) => {
                let target_table = ast::get_target_column_name(node)
                    .map(|c| c.table_name)
                    .unwrap_or_default();
                let (new_target, target_response) =
                    self.infer_joins(&target, &target_table, false, None)?;
                if let Kind::Aggregation { target, .. } = &mut node.borrow_mut().kind {
                    *target = new_target;
                }
                response = response.merge(target_response);
                let (route, join_response) = self.find_route(node, &target_table, source_table);
                response = response.merge(join_response);
                if !response.ok() {
                    return Ok((node.clone(), response));
                }
                let route = route
                    .ok_or_else(|| JoinFailure("an aggregation joined by no route".to_string()))?;
                let last = route
                    .links
                    .last()
                    .map(|link| link.from.clone())
                    .ok_or_else(|| JoinFailure("an aggregation joined by no link".to_string()))?;
                if let Kind::Aggregation { route: slot, .. } = &mut node.borrow_mut().kind {
                    *slot = route.links;
                }
                let lhs_pkey = self
                    .schema
                    .table(source_table)
                    .and_then(|t| t.pkey.clone())
                    .unwrap_or_default();
                let joined = ast::join(node.clone(), ColumnKey::new(source_table, &lhs_pkey), last)
                    .map_err(|e| JoinFailure(e.message().to_string()))?;
                return Ok((joined, response));
            }
            Shape::Condition(target) => {
                let mut filter_condition = entity_filter_condition;
                if in_entity_filter && filter_condition.is_none() {
                    filter_condition = Some(ast::to_string(node));
                }
                let (new_target, target_response) =
                    self.infer_joins(&target, source_table, in_entity_filter, filter_condition)?;
                if let Kind::Condition { target, .. } = &mut node.borrow_mut().kind {
                    *target = new_target;
                }
                response = response.merge(target_response);
            }
            Shape::Filter(target, condition) => {
                let target_table = ast::column_name(&target)
                    .map(|c| c.table_name)
                    .unwrap_or_default();
                let (new_target, target_response) =
                    self.infer_joins(&target, source_table, false, None)?;
                if !ast::is_column(&new_target) {
                    return Err(JoinFailure(
                        "a filter's column must be on the table it filters".to_string(),
                    ));
                }
                if let Kind::Filter { target, .. } = &mut node.borrow_mut().kind {
                    *target = new_target;
                }
                response = response.merge(target_response);
                let (new_condition, condition_response) = self.infer_joins(
                    &condition,
                    &target_table,
                    in_entity_filter,
                    entity_filter_condition,
                )?;
                if let Kind::Filter { condition, .. } = &mut node.borrow_mut().kind {
                    *condition = new_condition;
                }
                response = response.merge(condition_response);
            }
            Shape::Other => {
                for child in ast::children(node) {
                    let (_, child_response) = self.infer_joins(
                        &child,
                        source_table,
                        in_entity_filter,
                        entity_filter_condition.clone(),
                    )?;
                    response = response.merge(child_response);
                }
            }
        }
        Ok((node.clone(), response))
    }
}

/// How the link the entity names was used for one aggregation
/// ([`JoinValidator::entity_routes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Followed {
    /// The entity names no link, or names one pointing elsewhere.
    Unnamed,
    /// Every route ends with the link.
    Named,
    /// The aggregated table is the one the link points to, so the link
    /// does not apply.
    NotUsed,
    /// No route reaches the link's own table, so the routes reach the
    /// table it points to without it.
    NotFollowed,
}

/// The kind of a route, by the directions its links are walked from the
/// aggregated table, searched in this order: up only; down only; one turn
/// (up then down, meeting at a shared parent; or down then up, through a
/// bridge); two turns (up, down, up).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RouteKind {
    Up,
    Down,
    OneTurn,
    TwoTurns,
}

/// A route by which an aggregated table's rows reach the entity's: its
/// links in the order walked from the aggregated table, each up (from the
/// table its column is in to the table it points at) or down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    /// The links in the order walked from the aggregated table.
    pub links: Vec<Link>,
    /// Whether each link is walked up.
    pub up: Vec<bool>,
    /// Whether each link points at a table of values.
    pub into_values: Vec<bool>,
}

impl Route {
    /// The route `links` walked from `start`, the tables of values among
    /// the tables it reaches named by `values`.
    pub fn new(start: &str, links: Vec<Link>, values: &BTreeSet<String>) -> Self {
        let up = directions(start, &links);
        let into_values = links
            .iter()
            .map(|l| values.contains(&l.to.table_name))
            .collect();
        Route {
            links,
            up,
            into_values,
        }
    }

    /// How many links the whole route follows.
    pub fn len(&self) -> usize {
        self.links.len()
    }

    /// Whether the route follows no link.
    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    /// The directions the route turns by: each link's, but a pass through
    /// a table of values, up into it and straight down out of it, is one
    /// step up, as the link to a repeated column it stands for is one link
    /// (`routes-in-any-direction.md`, point 2).
    fn steps(&self) -> Vec<bool> {
        let mut steps = Vec::with_capacity(self.up.len());
        let mut at = 0;
        while at < self.up.len() {
            let through = self.up[at]
                && self.into_values[at]
                && self.up.get(at + 1) == Some(&false)
                && self.links[at + 1].to.table_name == self.links[at].to.table_name;
            steps.push(self.up[at]);
            at += if through { 2 } else { 1 };
        }
        steps
    }

    /// How many steps the route takes, a pass through a table of values
    /// counted as one.
    pub fn steps_len(&self) -> usize {
        self.steps().len()
    }

    /// The route's kind; none for a shape no kind holds.
    pub fn kind(&self) -> Option<RouteKind> {
        let mut runs: Vec<bool> = Vec::new();
        for up in self.steps() {
            if runs.last() != Some(&up) {
                runs.push(up);
            }
        }
        match runs.as_slice() {
            [] | [true] => Some(RouteKind::Up),
            [false] => Some(RouteKind::Down),
            [true, false] | [false, true] => Some(RouteKind::OneTurn),
            [true, false, true] => Some(RouteKind::TwoTurns),
            _ => None,
        }
    }

    /// The tables the route passes before the one it ends at, walked from
    /// `start`, `start` included.
    pub fn passed(&self, start: &str) -> BTreeSet<String> {
        let mut at = start.to_string();
        let mut passed = BTreeSet::new();
        for (link, up) in self.links.iter().zip(&self.up) {
            passed.insert(at.clone());
            at = if *up {
                link.to.table_name.clone()
            } else {
                link.from.table_name.clone()
            };
        }
        passed
    }

    /// The table the route turns down at, going up then down: the parent
    /// the aggregated rows and the entity's share; none otherwise.
    pub fn shared_parent(&self) -> Option<&str> {
        (self.kind() == Some(RouteKind::OneTurn) && self.up.first() == Some(&true)).then(|| {
            let turn = self.up.iter().position(|up| !up).unwrap_or(0);
            self.links[turn].to.table_name.as_str()
        })
    }
}

/// Whether each of `links` is walked up, walked from `start`: a link
/// leaving the table reached is walked up, one arriving at it down; a link
/// from a table to itself is walked up.
pub fn directions(start: &str, links: &[Link]) -> Vec<bool> {
    let mut at = start.to_string();
    let mut up = Vec::with_capacity(links.len());
    for link in links {
        if link.from.table_name == at {
            up.push(true);
            at.clone_from(&link.to.table_name);
        } else {
            up.push(false);
            at.clone_from(&link.from.table_name);
        }
    }
    up
}

/// Every route of `links` from `start` to `goal`, each link walked up or
/// down, no table twice, at most `most` long, of a shape a [`RouteKind`] holds.
/// A link from `start` to itself is a route of its own where `start` is
/// `goal`.
fn walks(
    links: &[Link],
    start: &str,
    goal: &str,
    most: usize,
    values: &BTreeSet<String>,
) -> Vec<Route> {
    /// A search under way: what it searches, and what it holds so far.
    struct Search<'a> {
        links: &'a [Link],
        values: &'a BTreeSet<String>,
        goal: &'a str,
        most: usize,
        route: Vec<Link>,
        up: Vec<bool>,
        seen: BTreeSet<String>,
        found: Vec<Route>,
    }
    impl Search<'_> {
        fn route(&self) -> Route {
            Route {
                links: self.route.clone(),
                up: self.up.clone(),
                into_values: self
                    .route
                    .iter()
                    .map(|l| self.values.contains(&l.to.table_name))
                    .collect(),
            }
        }

        fn walk(&mut self, at: &str) {
            let taken = self.route();
            if taken.steps_len() >= self.most {
                return;
            }
            for link in self.links {
                let (next, going_up) = if link.from.table_name == at {
                    (link.to.table_name.clone(), true)
                } else if link.to.table_name == at {
                    (link.from.table_name.clone(), false)
                } else {
                    continue;
                };
                if next == at {
                    continue;
                }
                self.route.push(link.clone());
                self.up.push(going_up);
                let shaped = self.route().kind().is_some();
                if shaped {
                    if next == self.goal {
                        let found = self.route();
                        self.found.push(found);
                    } else if self.seen.insert(next.clone()) {
                        self.walk(&next);
                        self.seen.remove(&next);
                    }
                }
                self.route.pop();
                self.up.pop();
            }
        }
    }
    if start == goal {
        return links
            .iter()
            .filter(|l| l.from.table_name == start && l.to.table_name == start)
            .map(|link| Route::new(start, vec![link.clone()], values))
            .collect();
    }
    let mut search = Search {
        links,
        values,
        goal,
        most,
        route: Vec::new(),
        up: Vec::new(),
        seen: BTreeSet::from([start.to_string()]),
        found: Vec::new(),
    };
    search.walk(start);
    search.found
}

/// The routes of the first kind any of `routes` is, in the order the rules
/// that need no data choose among them.
fn first_kind(routes: Vec<Route>) -> Vec<Route> {
    let Some(kind) = routes.iter().filter_map(Route::kind).min() else {
        return Vec::new();
    };
    let mut found: Vec<Route> = routes
        .into_iter()
        .filter(|r| r.kind() == Some(kind))
        .collect();
    found.sort_by_cached_key(|route| {
        let steps: Vec<(String, bool)> = route
            .links
            .iter()
            .zip(&route.up)
            .map(|(l, up)| (l.from.to_string(), !*up))
            .collect();
        (route.steps_len(), role_links(&route.links), steps)
    });
    found
}

/// How many links of `route` are role links: a column not named as the
/// key it points to.
pub fn role_links(route: &[Link]) -> usize {
    route
        .iter()
        .filter(|l| l.from.col_name != l.to.col_name)
        .count()
}

/// A route as a message names it: its tables in order, then the column
/// each link follows, `details -> orders -> territories (details.oid,
/// orders.tid)`.
pub fn route_text(route: &[Link]) -> String {
    let mut tables: Vec<&str> = route.iter().map(|l| l.from.table_name.as_str()).collect();
    if let Some(last) = route.last() {
        tables.push(&last.to.table_name);
    }
    let columns: Vec<String> = route.iter().map(|l| l.from.to_string()).collect();
    format!("{} ({})", tables.join(" -> "), columns.join(", "))
}

/// Whether the subtree holds an aggregation.
pub fn contains_aggregation(node: &NodeRef) -> bool {
    ast::is_aggregation(node) || ast::children(node).iter().any(contains_aggregation)
}
