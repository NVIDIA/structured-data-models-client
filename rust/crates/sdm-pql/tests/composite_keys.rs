// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keys of several columns, written `T.(a, b)`: as the entity and as items of
//! a path, matched to links as sets and held in each link's pair order.

use sdm_pql::ast::{self, Dated, JoinHop, Kind};
use sdm_pql::{Mode, Permits, Resolved, Unparsed, ValidatedQuery, parse};

mod fixtures;
#[path = "fixtures/paths.rs"]
mod paths;
#[path = "fixtures/stores.rs"]
mod stores;
use fixtures::{Stated, key};
use paths::{READER, Refusal, column, hop, join_of, with_values};

/// `text`, accepted against the stores' schema.
fn accepted(text: &str) -> ValidatedQuery {
    accepted_with(text, Vec::new())
}

/// `text`, accepted against the stores' schema, the caller listing
/// `candidates` as its routes.
fn accepted_with(text: &str, candidates: Vec<Vec<JoinHop>>) -> ValidatedQuery {
    let schema = stores::schema();
    let routes = Stated { candidates };
    let resolved = paths::resolved(text, &schema, &schema, Vec::new(), &routes);
    paths::accepted(resolved, text)
}

/// What `text` is refused with against the stores' schema, the caller
/// listing `candidates` as its routes.
fn refused_with(text: &str, candidates: Vec<Vec<JoinHop>>) -> Vec<Refusal> {
    let schema = stores::schema();
    let mut routes = Stated::new();
    routes.candidates = candidates;
    paths::refusals(
        paths::resolved(text, &schema, &schema, Vec::new(), &routes),
        text,
    )
}

/// The code and message `text` is refused with as text.
fn unparsed(text: &str) -> Vec<(&'static str, String)> {
    let Err(Unparsed::Refused(response)) = parse(text, Mode::Training, READER).outcome else {
        panic!("{text} was not refused as text");
    };
    response
        .errors
        .into_iter()
        .map(|e| (e.code, e.message))
        .collect()
}

/// Where `item` is written in `text`: its first column and its last
/// token's.
fn span_of(text: &str, item: &str) -> Option<(usize, usize)> {
    let start = text.find(item).unwrap();
    let last = if item.ends_with(')') {
        item.len() - 1
    } else {
        0
    };
    Some((start, start + last))
}

/// A path item of several columns ends one hop over its link of pairs. The
/// join's keys hold every column, each side in the link's pair order, as
/// with no path written.
///
/// Assumptions:
/// - `Sales.(StoreKey, Month)` is sales' one link to budgets, to their key.
#[test]
fn a_key_of_several_columns_is_one_hop() {
    let expected = (
        key("Budget.(StoreKey, Month)"),
        key("Sales.(StoreKey, Month)"),
        vec![hop("Budget.(StoreKey, Month)", "Sales.(StoreKey, Month)")],
    );
    for text in [
        "PREDICT SUM(Sales.(StoreKey, Month) -> Sales.Amount, 0, 30, days) \
         FOR EACH Budget.(StoreKey, Month)",
        "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Budget.(StoreKey, Month)",
    ] {
        assert_eq!(
            join_of(&accepted(text).query.target_ast),
            expected,
            "{text}"
        );
    }
}

/// The columns inside `(...)` come in any order, in the entity and in path
/// items, the entity's key among them. Parsed, the query keeps the written
/// order; validated, its entity and hops are the same for every order, in
/// the key's declared order.
///
/// Assumptions:
/// - Budgets' key is declared `(StoreKey, Month)`.
#[test]
fn the_order_inside_a_key_does_not_matter() {
    let shuffled = "PREDICT SUM(Sales.(Month, StoreKey) -> Sales.Amount, 0, 30, days) \
                    FOR EACH Budget.(Month, StoreKey)";
    let parsed = parse(shuffled, Mode::Training, READER).outcome.unwrap();
    assert_eq!(parsed.query.entity_key, key("Budget.(Month, StoreKey)"));
    assert_eq!(parsed.query.to_string_with(false, false), shuffled);
    let declared = accepted(
        "PREDICT SUM(Sales.(StoreKey, Month) -> Sales.Amount, 0, 30, days) \
         FOR EACH Budget.(StoreKey, Month)",
    );
    for text in [
        shuffled,
        "PREDICT SUM(Budget.(Month, StoreKey) -> Sales.(Month, StoreKey) -> Sales.Amount, 0, \
         30, days) FOR EACH Budget.(StoreKey, Month)",
    ] {
        let validated = accepted(text);
        assert_eq!(validated.query.entity_key, key("Budget.(StoreKey, Month)"));
        assert_eq!(validated.query.entity_column(), column("Budget.StoreKey"));
        assert_eq!(
            validated.query.render_entity(false),
            "FOR EACH Budget.(StoreKey, Month)"
        );
        assert_eq!(
            join_of(&validated.query.target_ast),
            join_of(&declared.query.target_ast),
            "{text}"
        );
    }
}

/// An item on the table just reached starts a hop, a key of several
/// columns as a column does: stores reach sales through their budgets in
/// two hops.
///
/// Assumptions:
/// - Budgets link to stores by `StoreKey`, sales to budgets by pairs; no
///   link joins sales and stores.
#[test]
fn a_key_starts_a_hop_in_the_middle_of_a_path() {
    let validated = accepted(
        "PREDICT SUM(Budget.StoreKey -> Budget.(StoreKey, Month) -> Sales.(StoreKey, Month) \
         -> Sales.Amount, 0, 30, days) FOR EACH Stores.StoreKey",
    );
    assert_eq!(
        join_of(&validated.query.target_ast),
        (
            key("Stores.StoreKey"),
            key("Sales.(StoreKey, Month)"),
            vec![
                hop("Stores.StoreKey", "Budget.StoreKey"),
                hop("Budget.(StoreKey, Month)", "Sales.(StoreKey, Month)"),
            ],
        )
    );
}

/// A key of several columns that starts a hop with nothing after it is
/// refused as a hop with no end.
///
/// Assumptions:
/// - `Budget.(StoreKey, Month)` is on budgets, the table the first hop
///   reaches, so it starts the second.
#[test]
fn a_key_starting_a_hop_needs_its_end() {
    let item = "Budget.(StoreKey, Month)";
    let text = format!(
        "PREDICT SUM(Budget.StoreKey -> {item} -> Sales.Amount, 0, 30, days) \
         FOR EACH Stores.StoreKey"
    );
    let got = refused_with(&text, Vec::new());
    assert_eq!(
        got,
        [(
            "PQL_JOIN_PATH_INCOMPLETE",
            format!(
                "row 1, column {}: The hop starting at Budget.(StoreKey, Month) has no end. \
                 Write the columns it links to after it.",
                text.find(item).unwrap()
            ),
            span_of(&text, item),
        )]
    );
}

/// `ON` reads the date of an undated table's rows on the one budget each
/// links to by pairs, with the path written, its key in any order, or not.
///
/// Assumptions:
/// - Visits have no date and link to one budget by `(StoreKey, Month)`;
///   budgets are dated by `Month`.
#[test]
fn on_reads_a_date_over_a_link_of_several_columns() {
    for on in [
        "Budget.Month",
        "Visits.(Month, StoreKey) -> Budget.(StoreKey, Month) -> Budget.Month",
    ] {
        let text = format!("PREDICT COUNT(Visits.*, 0, 30, days ON {on}) FOR EACH Stores.StoreKey");
        let validated = accepted(&text);
        let aggregation = ast::target(&validated.query.target_ast).unwrap();
        let Kind::Aggregation { dated, .. } = &aggregation.borrow().kind else {
            panic!("{text} counts no aggregation");
        };
        assert_eq!(
            *dated,
            Dated::Row(vec![hop(
                "Visits.(StoreKey, Month)",
                "Budget.(StoreKey, Month)"
            )]),
            "{text}"
        );
    }
}

/// A column path holds a key of several columns, in the target and in a
/// filter. Its hop is in the link's pair order, as with no path written.
///
/// Assumptions:
/// - Sales link to one budget by pairs, so its target is read on one row.
#[test]
fn a_column_path_reads_over_a_key_of_several_columns() {
    let expected = (
        key("Sales.(StoreKey, Month)"),
        key("Budget.(StoreKey, Month)"),
        vec![hop("Sales.(StoreKey, Month)", "Budget.(StoreKey, Month)")],
    );
    for text in [
        "PREDICT Sales.(Month, StoreKey) -> Budget.(StoreKey, Month) -> Budget.Target \
         FOR EACH Sales.SaleKey",
        "PREDICT Budget.Target FOR EACH Sales.SaleKey",
    ] {
        assert_eq!(
            join_of(&accepted(text).query.target_ast),
            expected,
            "{text}"
        );
    }
    let filtered = accepted(
        "PREDICT Sales.Amount FOR EACH Sales.SaleKey WHERE Sales.(Month, StoreKey) -> \
         Budget.(StoreKey, Month) -> Budget.Target > 10",
    );
    assert_eq!(
        ast::all_join_columns(&filtered.query.entity_ast),
        [
            column("Sales.StoreKey"),
            column("Sales.Month"),
            column("Budget.StoreKey"),
            column("Budget.Month"),
        ]
    );
}

/// A hop whose sides are not both sides of one link is refused where it is
/// written: a key of several columns that is no link's side, and one column
/// where the link has two.
///
/// Assumptions:
/// - Sales link to budgets by `(StoreKey, Month)` alone.
#[test]
fn a_hop_must_name_both_sides_of_one_link() {
    for item in ["Sales.(SaleKey, Month)", "Sales.StoreKey"] {
        let text = format!(
            "PREDICT SUM({item} -> Sales.Amount, 0, 30, days) FOR EACH Budget.(StoreKey, Month)"
        );
        let got = refused_with(&text, Vec::new());
        assert_eq!(
            got,
            [(
                "PQL_JOIN_PATH_NOT_A_LINK",
                format!(
                    "row 1, column {}: No link of the schema joins Budget.(StoreKey, Month) and \
                     {item}. Each hop names both sides of one link, either way round.",
                    text.find(item).unwrap()
                ),
                span_of(&text, item),
            )],
            "{text}"
        );
    }
}

/// A hop down a link of several columns to a table holding many rows for
/// each is refused, and the count it suggests instead, written with the
/// key, runs.
///
/// Assumptions:
/// - Sales are keyed by `SaleKey`, so many sales link to one budget.
#[test]
fn a_hop_down_a_key_to_many_rows_is_refused() {
    let text = "PREDICT Budget.(StoreKey, Month) -> Sales.(StoreKey, Month) -> Sales.Amount \
                FOR EACH Budget.(StoreKey, Month)";
    let got = refused_with(text, Vec::new());
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_JOIN_PATH_MANY_ROWS");
    let suggested = "PREDICT LAST(Sales.(StoreKey, Month) -> Sales.Amount, 0, 30, days)";
    assert!(
        got[0].1.ends_with(&format!(
            "The hop from Budget.(StoreKey, Month) to Sales.(StoreKey, Month) reaches many \
             rows of table Sales for one row of table Budget. Aggregate the values instead, \
             for example '{suggested}'."
        )),
        "{}",
        got[0].1
    );
    accepted(&format!("{suggested} FOR EACH Budget.(StoreKey, Month)"));
}

/// A hop down to a table keyed by the link's columns, declared in another
/// order, reaches one row.
///
/// Assumptions:
/// - Notes link to budgets by `(StoreKey, Month)` and are keyed by those
///   columns, declared `(Month, StoreKey)`.
#[test]
fn a_hop_down_to_a_table_keyed_by_the_link_is_one_row() {
    let validated = accepted(
        "PREDICT Budget.(StoreKey, Month) -> Notes.(Month, StoreKey) -> Notes.Tone \
         FOR EACH Budget.(StoreKey, Month)",
    );
    assert_eq!(
        join_of(&validated.query.target_ast).2,
        [hop("Budget.(StoreKey, Month)", "Notes.(StoreKey, Month)")]
    );
}

/// With no path written, no link to the entity's key and two routes, the
/// refusal lists both, each side of several columns written `T.(a, b)`,
/// and each listed path runs when pasted, along its route.
///
/// Assumptions:
/// - The routes are the test's, as the caller would find them: through
///   budgets, and through visits then budgets; no link joins sales and
///   stores.
#[test]
fn listed_routes_write_keys_of_several_columns() {
    let routes = [
        vec![
            hop("Stores.StoreKey", "Budget.StoreKey"),
            hop("Budget.(StoreKey, Month)", "Sales.(StoreKey, Month)"),
        ],
        vec![
            hop("Stores.StoreKey", "Visits.StoreKey"),
            hop("Visits.(StoreKey, Month)", "Budget.(StoreKey, Month)"),
            hop("Budget.(StoreKey, Month)", "Sales.(StoreKey, Month)"),
        ],
    ];
    let paths = [
        "Budget.StoreKey -> Budget.(StoreKey, Month) -> Sales.(StoreKey, Month) -> Sales.Amount",
        "Visits.StoreKey -> Visits.(StoreKey, Month) -> Budget.(StoreKey, Month) -> \
         Sales.(StoreKey, Month) -> Sales.Amount",
    ];
    let got = refused_with(
        "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Stores.StoreKey",
        routes.to_vec(),
    );
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_JOIN_MISSING_FOREIGN_KEY");
    assert!(
        got[0].1.ends_with(&format!(
            "Write one of these in place of 'Sales.Amount': '{}', '{}'.",
            paths[0], paths[1]
        )),
        "{}",
        got[0].1
    );
    for (path, route) in paths.iter().zip(routes) {
        let pasted = accepted(&format!(
            "PREDICT SUM({path}, 0, 30, days) FOR EACH Stores.StoreKey"
        ));
        assert_eq!(join_of(&pasted.query.target_ast).2, route, "{path}");
    }
}

/// A column with no one-row link from the entity's table is read along the
/// one route the caller finds, across a link of several columns, with no
/// path written: the same join as the path written.
///
/// Assumptions:
/// - The route is the test's, as the caller would find it; no link joins
///   sales and stores.
#[test]
fn a_column_reached_by_one_route_is_read_across_a_key_of_several_columns() {
    let route = vec![
        hop("Sales.(StoreKey, Month)", "Budget.(StoreKey, Month)"),
        hop("Budget.StoreKey", "Stores.StoreKey"),
    ];
    let followed = accepted_with(
        "PREDICT Stores.Region FOR EACH Sales.SaleKey",
        vec![route.clone()],
    );
    let written = accepted(
        "PREDICT Sales.(StoreKey, Month) -> Budget.(StoreKey, Month) -> Budget.StoreKey -> \
         Stores.StoreKey -> Stores.Region FOR EACH Sales.SaleKey",
    );
    assert_eq!(
        join_of(&followed.query.target_ast),
        join_of(&written.query.target_ast)
    );
    assert_eq!(join_of(&followed.query.target_ast).2, route);
}

/// `FOR EACH` columns that are not their table's primary key are refused
/// where the entity is written: a key's column with another, and the key's
/// columns with one more.
///
/// Assumptions:
/// - Budgets' key is `(StoreKey, Month)`.
#[test]
fn an_entity_of_several_columns_must_be_the_key() {
    for entity in [
        "Budget.(StoreKey, Target)",
        "Budget.(StoreKey, Month, Target)",
    ] {
        let text = format!("PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH {entity}");
        let got = refused_with(&text, Vec::new());
        assert_eq!(
            got,
            [(
                "PQL_SCHEMA_ENTITY_NOT_PRIMARY_KEY",
                format!(
                    "row 1, column {}: Entity '{entity}' is not a primary key. The columns used \
                     in 'FOR EACH' have to be its table's primary key.",
                    text.find(entity).unwrap()
                ),
                span_of(&text, entity),
            )],
            "{text}"
        );
    }
}

/// Each column of an entity of several columns is one of its table's: one
/// that is not is refused where the entity is written.
///
/// Assumptions:
/// - Budgets hold no column `Week`.
#[test]
fn each_column_of_an_entity_key_is_checked() {
    let entity = "Budget.(StoreKey, Week)";
    let text = format!("PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH {entity}");
    let got = refused_with(&text, Vec::new());
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, "PQL_SCHEMA_UNKNOWN_COLUMN");
    assert!(
        got[0]
            .1
            .contains("Column 'Week' does not exist in table 'Budget'."),
        "{}",
        got[0].1
    );
    assert_eq!(got[0].2, span_of(&text, entity));
}

/// A key of several columns as a path's last item, with one column, or with
/// a column twice, quoted or not, is a syntax error that says what it
/// expected; so is a repeated column in the entity.
///
/// Assumptions:
/// - The queries are only parsed; no schema is read.
#[test]
fn a_misshapen_key_is_a_syntax_error() {
    let last = "Expected '->' after a key of several columns, but found";
    let twice = "Expected a column the key does not already name, but found";
    for (text, expected) in [
        (
            "PREDICT SUM(Sales.(StoreKey, Month), 0, 30, days) FOR EACH Stores.StoreKey",
            last,
        ),
        (
            "PREDICT Budget.(StoreKey, Month) FOR EACH Stores.StoreKey",
            last,
        ),
        (
            "PREDICT COUNT(Sales.* WHERE Sales.(StoreKey, Month) = 1, 0, 30, days) \
             FOR EACH Stores.StoreKey",
            last,
        ),
        (
            "PREDICT COUNT(Visits.*, 0, 30, days ON Visits.(StoreKey, Month)) \
             FOR EACH Stores.StoreKey",
            last,
        ),
        (
            "PREDICT SUM(Sales.(StoreKey) -> Sales.Amount, 0, 30, days) FOR EACH Stores.StoreKey",
            "Expected at least two key columns, but found",
        ),
        (
            "PREDICT SUM(Sales.(StoreKey, StoreKey) -> Sales.Amount, 0, 30, days) \
             FOR EACH Stores.StoreKey",
            twice,
        ),
        (
            "PREDICT SUM(Sales.(StoreKey, `StoreKey`) -> Sales.Amount, 0, 30, days) \
             FOR EACH Stores.StoreKey",
            twice,
        ),
        (
            "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Budget.(Month, Month)",
            twice,
        ),
    ] {
        let got = unparsed(text);
        assert_eq!(got.len(), 1, "{text}: {got:?}");
        assert_eq!(got[0].0, "PQL_PARSE_SYNTAX", "{text}");
        assert!(got[0].1.starts_with(expected), "{text}: {}", got[0].1);
    }
}

/// `text`, resolved for inference against the stores' schema with what a
/// model `permits`; panics with its errors where refused.
fn accepted_for_inference(text: &str, permits: Permits) -> ValidatedQuery {
    let schema = stores::schema();
    let inference = (Mode::Inference, permits);
    let resolved = paths::resolved_for(
        text,
        &schema,
        &schema,
        Vec::new(),
        &Stated::new(),
        inference,
    );
    paths::accepted(resolved, text)
}

/// The entity of several columns, though its first column links to
/// another table, is no key reference the model refuses: the query
/// resolves for a pretrained model.
///
/// Assumptions:
/// - The model permits what the default permits, which refuses references
///   to foreign keys; `Budget.StoreKey` links to stores.
#[test]
fn an_entity_of_several_columns_resolves_for_inference() {
    let validated = accepted_for_inference(
        "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Budget.(StoreKey, Month)",
        Permits::default(),
    );
    assert_eq!(validated.query.entity_key, key("Budget.(StoreKey, Month)"));
}

/// A column of a key or a link of several columns is no key column alone:
/// a model that refuses filters on keys reads a filter on it as on any
/// other column.
///
/// Assumptions:
/// - The model refuses filters on key columns; `Budget.Month` and
///   `Sales.Month` belong only to keys and links of two columns.
#[test]
fn a_column_of_a_key_of_several_is_no_key_alone() {
    let permits = Permits {
        key_columns: false,
        ..Permits::default()
    };
    accepted_for_inference(
        "PREDICT COUNT(Sales.* WHERE Sales.Month > 2026-01-01, 0, 30, days) \
         FOR EACH Budget.(StoreKey, Month) WHERE Budget.Month > 2026-01-01",
        permits,
    );
}

/// For each value of one column of a table keyed by several, an
/// aggregation's route leaves that table by its whole key.
///
/// Assumptions:
/// - The caller joined the table of `Budget.Month`'s values into the schema
///   and predicts for its values.
#[test]
fn a_value_s_route_leaves_by_the_whole_key() {
    let schema = stores::schema();
    let (joined, values) = with_values(&schema, "Budget.Month");
    let values_key = format!("{}.Month", values.name);
    let text = "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Budget.Month";
    let validated = paths::accepted(
        paths::resolved(text, &schema, &joined, vec![values], &Stated::new()),
        text,
    );
    assert_eq!(
        join_of(&validated.query.target_ast),
        (
            key(&values_key),
            key("Sales.(StoreKey, Month)"),
            vec![
                hop(&values_key, "Budget.Month"),
                hop("Budget.(StoreKey, Month)", "Sales.(StoreKey, Month)"),
            ],
        )
    );
}

/// A sum or an average of a part of a key of several columns, stored as
/// whole numbers and in no link of one column, is accepted: it adds up as
/// the numbers it holds.
///
/// Assumptions:
/// - `Stock.Day` is a whole number, part of `Stock`'s key of three columns,
///   typed as an ID as a key's parts are, and in no link.
#[test]
fn a_sum_or_an_average_of_a_number_key_part_is_accepted() {
    for aggr in ["SUM", "AVG"] {
        accepted(&format!(
            "PREDICT {aggr}(Stock.Day, 0, 30, days) FOR EACH Stores.StoreKey"
        ));
    }
}

/// A sum of a one-column key, or of a key part that also ends a link of one
/// column, is refused as an aggregation of a key; one of a key part stored
/// as text is refused as a sum of what is no number.
///
/// Assumptions:
/// - `Sales.SaleKey` is a key of one column; `Stock.StoreKey`, a part of
///   `Stock`'s key, also links it to its store; `Stock.Bin` is a text part.
#[test]
fn a_sum_of_a_key_a_linked_part_or_a_text_part_stays_refused() {
    for (column, code) in [
        ("Sales.SaleKey", "PQL_TYPE_AGGREGATION_ON_KEY_COLUMN"),
        ("Stock.StoreKey", "PQL_TYPE_AGGREGATION_ON_KEY_COLUMN"),
        ("Stock.Bin", "PQL_TYPE_AGGREGATION_NEEDS_NUMERIC"),
    ] {
        let text = format!("PREDICT SUM({column}, 0, 30, days) FOR EACH Stores.StoreKey");
        let codes: Vec<_> = refused_with(&text, Vec::new())
            .into_iter()
            .map(|(code, _, _)| code)
            .collect();
        assert_eq!(codes, [code], "{text}");
    }
}

/// A sum or an average of a number part of a key of several columns gives
/// no warning that it is meant for numerical columns: the part is an
/// ordinary column of numbers to the checks.
///
/// Assumptions:
/// - `Stock.Day` is a whole number, part of `Stock`'s key of three columns,
///   typed as an ID as a key's parts are, and in no link.
#[test]
fn a_sum_or_an_average_of_a_number_key_part_gives_no_type_warning() {
    for aggr in ["SUM", "AVG"] {
        let text = format!("PREDICT {aggr}(Stock.Day, 0, 30, days) FOR EACH Stores.StoreKey");
        let warnings: Vec<_> = accepted(&text)
            .validation_response
            .warnings
            .iter()
            .map(|w| w.code)
            .collect();
        assert_eq!(warnings, Vec::<&str>::new(), "{text}");
    }
}

/// A sum of an ID column that is no part of its table's key is still
/// refused, and still warned that a sum is meant for numerical columns.
///
/// Assumptions:
/// - `Sales.StoreKey` is an ID that `Sales`' key of one column does not
///   hold; it ends only a link of several columns.
#[test]
fn a_sum_of_an_id_column_no_key_holds_is_still_warned() {
    let text = "PREDICT SUM(Sales.StoreKey, 0, 30, days) FOR EACH Stores.StoreKey";
    let schema = stores::schema();
    let Resolved::Refused(response) =
        paths::resolved(text, &schema, &schema, Vec::new(), &Stated::new())
    else {
        panic!("{text} was accepted");
    };
    let errors: Vec<_> = response.errors.iter().map(|e| e.code).collect();
    let warnings: Vec<_> = response.warnings.iter().map(|w| w.code).collect();
    assert_eq!(errors, ["PQL_TYPE_AGGREGATION_ON_KEY_COLUMN"]);
    assert_eq!(warnings, ["PQL_TYPE_AGGREGATION_WANTS_NUMERIC"]);
}

/// The smallest or largest of a number part of a key of several columns
/// gives no warning that it is meant for numerical, text and timestamp
/// columns: the part is an ordinary column of numbers to the checks.
///
/// Assumptions:
/// - `Stock.Day` is a whole number, part of `Stock`'s key of three columns,
///   typed as an ID as a key's parts are, and in no link.
#[test]
fn the_smallest_or_largest_number_key_part_gives_no_type_warning() {
    for aggr in ["MIN", "MAX"] {
        let text = format!("PREDICT {aggr}(Stock.Day, 0, 30, days) FOR EACH Stores.StoreKey");
        let warnings: Vec<_> = accepted(&text)
            .validation_response
            .warnings
            .iter()
            .map(|w| w.code)
            .collect();
        assert_eq!(warnings, Vec::<&str>::new(), "{text}");
    }
}

/// The smallest or largest of an ID column that is no part of its table's
/// key is still warned that it is meant for numerical, text and timestamp
/// columns.
///
/// Assumptions:
/// - `Sales.StoreKey` is an ID that `Sales`' key of one column does not
///   hold; sales link to a budget by a pair, so a budget reaches them.
#[test]
fn the_smallest_or_largest_id_column_no_key_holds_is_still_warned() {
    for aggr in ["MIN", "MAX"] {
        let text = format!(
            "PREDICT {aggr}(Sales.StoreKey, 0, 30, days) FOR EACH Budget.(StoreKey, Month)"
        );
        let warnings: Vec<_> = accepted(&text)
            .validation_response
            .warnings
            .iter()
            .map(|w| w.code)
            .collect();
        assert_eq!(
            warnings,
            ["PQL_TYPE_AGGREGATION_WANTS_NUMERIC_TEXT_OR_TIME"],
            "{text}"
        );
    }
}
