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
use crate::schema::{ColumnKey, Link, SchemaDefinition};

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
    fn route_between(&self, start: &str, goal: &str) -> Vec<String> {
        let mut points_at: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for group in &self.schema.col_groups {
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
        for group in &self.schema.col_groups {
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

    /// Every route by which the rows of `start` reach those of `goal`, in
    /// the order the rules that need no data choose among them. A route
    /// going only upward, child to parent, from `start` to `goal`
    /// ([`JoinValidator::upward`]) always beats one meeting `goal` at a
    /// shared parent ([`JoinValidator::shared`]), which are listed only
    /// where there is no upward route. Then: fewest links over the whole
    /// route; then fewest role links, a link whose column is not named as
    /// the key it points to (`return_order_id` to `orders.order_id`); then
    /// by the columns its links follow (`table.column`, in the route's
    /// order, the side leaving `start` first), compared as text. Never in
    /// the order the schema gives the links. What a run reads of the data
    /// may choose among the shortest first.
    pub fn routes(&self, start: &str, goal: &str) -> Vec<Route> {
        fn walk(
            links: &[Link],
            at: &str,
            goal: &str,
            route: &mut Vec<Link>,
            seen: &mut BTreeSet<String>,
            found: &mut Vec<Vec<Link>>,
        ) {
            let most = MOST_LINKS + usize::from(super::values::is_value_table(goal));
            if route.len() == most {
                return;
            }
            for link in links.iter().filter(|l| l.from.table_name == at) {
                let parent = &link.to.table_name;
                if parent == goal {
                    let mut whole = route.clone();
                    whole.push(link.clone());
                    found.push(whole);
                } else if seen.insert(parent.clone()) {
                    route.push(link.clone());
                    walk(links, parent, goal, route, seen, found);
                    route.pop();
                    seen.remove(parent);
                }
            }
        }
        let links = self.links(start, goal);
        let mut paths = Vec::new();
        let mut seen = BTreeSet::from([start.to_string()]);
        walk(&links, start, goal, &mut Vec::new(), &mut seen, &mut paths);
        let mut found: Vec<Route> = paths
            .into_iter()
            .map(|target_side| Route {
                target_side,
                entity_side: Vec::new(),
            })
            .collect();
        if found.is_empty() && start != goal {
            found = shared(&links, start, goal);
        }
        found.sort_by_cached_key(|route| {
            let columns = |side: &[Link]| -> Vec<String> {
                side.iter().map(|l| l.from.to_string()).collect()
            };
            (
                route.len(),
                role_links(&route.target_side) + role_links(&route.entity_side),
                columns(&route.target_side),
                columns(&route.entity_side),
            )
        });
        found
    }

    /// The routes by which the rows of `start` reach those of `goal`, the
    /// entity's table, and how the link the entity names was used.
    ///
    /// Where the entity names a link `L` from `T` to `goal`, each route
    /// runs up to `T` and then takes `L`: the routes up to `T`
    /// ([`JoinValidator::routes`], going only upward and leaving room for
    /// `L`), in their order, each followed by `L`; where `start` is `T`
    /// itself, `L` alone, so a link from `T` to itself is followed once.
    /// Where `start` is `goal` itself, `L` does not apply; where no route
    /// reaches `T`, `L` cannot be followed: both take the routes to `goal`
    /// as if the entity named no link.
    pub fn entity_routes(&self, start: &str, goal: &str) -> (Vec<Route>, Followed) {
        let Some(link) = self.named.as_ref().filter(|l| l.to.table_name == goal) else {
            return (self.routes(start, goal), Followed::Unnamed);
        };
        let linking = link.from.table_name.as_str();
        let prefixes: Vec<Vec<Link>> = if start == linking {
            vec![Vec::new()]
        } else if start == goal {
            return (self.routes(start, goal), Followed::NotUsed);
        } else {
            self.routes(start, linking)
                .into_iter()
                .filter(|r| r.entity_side.is_empty() && r.target_side.len() < MOST_LINKS)
                .map(|r| r.target_side)
                .collect()
        };
        if prefixes.is_empty() {
            return (self.routes(start, goal), Followed::NotFollowed);
        }
        let routes = prefixes
            .into_iter()
            .map(|mut target_side| {
                target_side.push(link.clone());
                Route {
                    target_side,
                    entity_side: Vec::new(),
                }
            })
            .collect();
        (routes, Followed::Named)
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
        for group in &self.schema.col_groups {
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
                    .target_side
                    .last()
                    .map(|link| link.from.clone())
                    .ok_or_else(|| JoinFailure("an aggregation joined by no link".to_string()))?;
                if let Kind::Aggregation {
                    route: slot,
                    entity_route,
                    ..
                } = &mut node.borrow_mut().kind
                {
                    *slot = route.target_side;
                    *entity_route = route.entity_side;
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

/// A route by which an aggregated table's rows reach the entity's: up
/// from the aggregated table, and, where the two meet at a shared parent
/// rather than at the entity's table, up from the entity's table too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    /// The links from the aggregated table up to the entity's table, or up
    /// to the shared parent, in order.
    pub target_side: Vec<Link>,
    /// The links from the entity's table up to the shared parent, in
    /// order; empty for a route going only upward.
    pub entity_side: Vec<Link>,
}

impl Route {
    /// How many links the whole route follows.
    pub fn len(&self) -> usize {
        self.target_side.len() + self.entity_side.len()
    }

    /// Whether the route follows no link.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The parent the two sides meet at; none for a route going only
    /// upward.
    pub fn shared_parent(&self) -> Option<&str> {
        self.entity_side.last().map(|l| l.to.table_name.as_str())
    }
}

/// Every route of `links`, child to parent, up from `start`, each table on
/// it once and at most `most` long: one for every table reached, by every
/// way of reaching it, in no particular order.
fn upward(links: &[Link], start: &str, most: usize) -> Vec<Vec<Link>> {
    fn walk(
        links: &[Link],
        at: &str,
        most: usize,
        route: &mut Vec<Link>,
        seen: &mut BTreeSet<String>,
        found: &mut Vec<Vec<Link>>,
    ) {
        if route.len() == most {
            return;
        }
        for link in links.iter().filter(|l| l.from.table_name == at) {
            let parent = &link.to.table_name;
            if !seen.insert(parent.clone()) {
                continue;
            }
            route.push(link.clone());
            found.push(route.clone());
            walk(links, parent, most, route, seen, found);
            route.pop();
            seen.remove(parent);
        }
    }
    let mut found = Vec::new();
    let mut seen = BTreeSet::from([start.to_string()]);
    walk(links, start, most, &mut Vec::new(), &mut seen, &mut found);
    found
}

/// Every route by which `start`'s rows meet `goal`'s at a shared parent:
/// a route up from each to the same table, neither through the other's
/// table, the two sharing no table but the parent, and at most
/// [`MOST_LINKS`] long together.
fn shared(links: &[Link], start: &str, goal: &str) -> Vec<Route> {
    let tables = |side: &[Link]| -> BTreeSet<String> {
        side.iter()
            .flat_map(|l| [l.from.table_name.clone(), l.to.table_name.clone()])
            .collect()
    };
    let from_goal = upward(links, goal, MOST_LINKS - 1);
    let mut found = Vec::new();
    for target_side in upward(links, start, MOST_LINKS - 1) {
        let on_target = tables(&target_side);
        if on_target.contains(goal) {
            continue;
        }
        let parent = target_side
            .last()
            .map(|l| l.to.table_name.clone())
            .unwrap_or_default();
        for entity_side in &from_goal {
            if target_side.len() + entity_side.len() > MOST_LINKS
                || entity_side.last().is_none_or(|l| l.to.table_name != parent)
            {
                continue;
            }
            let on_entity = tables(entity_side);
            if on_entity.intersection(&on_target).any(|t| *t != parent) {
                continue;
            }
            found.push(Route {
                target_side: target_side.clone(),
                entity_side: entity_side.clone(),
            });
        }
    }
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
