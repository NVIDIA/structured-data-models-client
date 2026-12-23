// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A group across tables answered in full by a non-SQL source: the
//! minimal provider (`sdm_testkit::memory`) declaring
//! `memory::memberships::capabilities` builds a group's membership rows
//! from its own tables and answers each read of them, and of their
//! grouping, as it answers a table's. Each read is checked against rows
//! counted by hand on the sales fixture's shop and its bridge shop, then
//! the group-across-tables run end to end against frames.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, TimestampMicrosecondType};
use arrow_array::{
    Array, ArrayRef, Int64Array, RecordBatch, StringArray, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::data::{
    AttachmentId, DataRequest, Filter, Grouped, GroupedPart, GroupedSide, KeySet, Membership,
    MembershipPart, MembershipStep, NeighborLimit, Relation, SeedBound, TieBreak, TieTerm, Window,
};
use sdm_contract::names;
use sdm_contract::types::ColumnType;
use sdm_testkit::bases;
use sdm_testkit::memory::Memory;

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
#[path = "support/sales.rs"]
#[allow(
    dead_code,
    reason = "the shared sales fixture serves several test files"
)]
mod sales;

use groups::{ANCHOR_NS, DAY_NS, grouping_source, repository};
use sales::{Asked, Run};

/// A month after the prediction date, 2024-03-31: asked then, the context
/// holds the labels at the prediction date, 2024-03-01.
const A_MONTH_LATER: i64 = ANCHOR_NS + 30 * DAY_NS;

/// The two shops: the sale's own promotion, and the promotions of the
/// bridge, `sale_promotions`.
#[derive(Clone, Copy)]
enum Shop {
    Base,
    Bridge,
}

impl Shop {
    fn asked(self) -> Asked {
        match self {
            Shop::Base => Asked::genders_and_promotions(&[("F", 1), ("M", 2)]),
            Shop::Bridge => Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]),
        }
    }

    /// The shop's tables in the source answering a group in full.
    fn source(self) -> Memory {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        grouping_source(&self.asked().case(ANCHOR_NS, None), &bases)
    }

    /// The membership relation of `(customers.gender, promotion_id)` as
    /// the engine names it: each sale, its customer's gender and its
    /// promotion, dated by the sale.
    fn members(self) -> Relation {
        let step = |from: &str, table: &str, to: &str| MembershipStep {
            from: from.into(),
            table: Relation::named(table),
            to: to.into(),
        };
        let (promotions, promotion_step) = match self {
            Shop::Base => (
                "promotions",
                step("promotion_id", "promotions", "promotion_id"),
            ),
            Shop::Bridge => (
                "sale_promotions",
                step("sale_id", "sale_promotions", "sale_id"),
            ),
        };
        let parts = [
            ("customers".to_owned(), "gender".to_owned()),
            (promotions.to_owned(), "promotion_id".to_owned()),
        ];
        Relation {
            membership: Some(Box::new(Membership {
                summed: Relation::named("sales"),
                key: "sale_id".into(),
                time: Some("sold_at".into()),
                parts: vec![
                    MembershipPart {
                        steps: vec![step("customer_id", "customers", "customer_id")],
                        column: "gender".into(),
                    },
                    MembershipPart {
                        steps: vec![promotion_step],
                        column: "promotion_id".into(),
                    },
                ],
                columns: COLUMNS.iter().map(|c| (*c).to_owned()).collect(),
            })),
            ..Relation::named(names::member_table(&parts))
        }
    }
}

/// The membership relation's columns: the sale, each part, the date.
const COLUMNS: [&str; 4] = [names::MEMBER_ROW, "gender", "promotion_id", "sold_at"];

/// A source's answer to `request`, its seeds `seeds` where it has any.
fn answered(source: &Memory, request: &DataRequest, seeds: Option<&RecordBatch>) -> RecordBatch {
    let keys: BTreeMap<AttachmentId, RecordBatch> = seeds
        .map(|seeds| BTreeMap::from([(AttachmentId(1), seeds.clone())]))
        .unwrap_or_default();
    source
        .answer(request, &keys)
        .unwrap_or_else(|failed| panic!("{request:?}: {failed:?}"))
}

/// A key set of `columns`, as the engine binds one.
fn seeds(columns: Vec<(&str, ArrayRef)>) -> (KeySet, RecordBatch) {
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
        .collect();
    let declared = fields
        .iter()
        .map(|f| {
            let held = ColumnType::from_arrow(f.name(), f.data_type()).unwrap();
            sdm_contract::data::field(f.name(), held, true)
        })
        .collect();
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns.into_iter().map(|(_, array)| array).collect(),
    )
    .unwrap();
    (
        KeySet {
            attachment: AttachmentId(1),
            columns: declared,
        },
        batch,
    )
}

/// The days of the anchor, 2024-03-01, after which a time of `rows`' column
/// `name` falls, in microseconds as the source holds a time.
fn day(rows: &RecordBatch, name: &str, row: usize) -> i64 {
    let at = rows
        .column_by_name(name)
        .unwrap()
        .as_primitive::<TimestampMicrosecondType>()
        .value(row);
    (at * 1_000 - ANCHOR_NS).div_euclid(DAY_NS)
}

/// The membership rows in `rows`, as `(sale, gender, promotion, day)`, in
/// the order given.
fn members(rows: &RecordBatch) -> Vec<(i64, String, i64, i64)> {
    let int = |name: &str| {
        rows.column_by_name(name)
            .unwrap()
            .as_primitive::<Int64Type>()
    };
    let (sale, promotion) = (int(names::MEMBER_ROW), int("promotion_id"));
    let gender = rows.column_by_name("gender").unwrap().as_string::<i32>();
    (0..rows.num_rows())
        .map(|row| {
            (
                sale.value(row),
                gender.value(row).to_owned(),
                promotion.value(row),
                day(rows, "sold_at", row),
            )
        })
        .collect()
}

/// The membership rows of the base shop, counted by hand from the sales:
/// sale 1 (F, 1, day -100), 2 (M, 2, -20), 3 (F, 1, -10) and 5 (F, 1, 10);
/// sale 4, with no promotion, reaches no value of it and makes none.
fn base_members() -> Vec<(i64, String, i64, i64)> {
    [
        (1, "F", 1, -100),
        (2, "M", 2, -20),
        (3, "F", 1, -10),
        (5, "F", 1, 10),
    ]
    .map(|(sale, gender, promotion, day)| (sale, gender.to_owned(), promotion, day))
    .to_vec()
}

/// The membership rows of the bridge shop, counted by hand from the
/// bridge: sale 1 (F) had promotions 1 and 2, sale 2 (M) promotion 2, sale
/// 3 (F) promotion 1 twice and 2, once each here, sale 5 (F) promotion 1;
/// sale 4 had none.
fn bridge_members() -> Vec<(i64, String, i64, i64)> {
    [
        (1, "F", 1, -100),
        (1, "F", 2, -100),
        (2, "M", 2, -20),
        (3, "F", 1, -10),
        (3, "F", 2, -10),
        (5, "F", 1, 10),
    ]
    .map(|(sale, gender, promotion, day)| (sale, gender.to_owned(), promotion, day))
    .to_vec()
}

/// The membership relation is read as a table: one row for each sale and
/// combination of the values its paths reach, each once, a sale reaching
/// no value of a part making none.
///
/// Assumptions:
/// - Counted by hand ([`base_members`], [`bridge_members`]).
/// - Each relation asked as the engine names it, all its columns.
#[test]
fn the_membership_rows_are_each_sale_and_the_values_its_paths_reach() {
    for (shop, expected) in [
        (Shop::Base, base_members()),
        (Shop::Bridge, bridge_members()),
    ] {
        let scan = DataRequest::Scan {
            table: shop.members(),
            columns: COLUMNS.iter().map(|c| (*c).to_owned()).collect(),
            filters: Vec::new(),
            limit: None,
        };

        let rows = answered(&shop.source(), &scan, None);

        let mut found = members(&rows);
        found.sort();
        assert_eq!(found, expected);
    }
}

/// The grouping of the membership relation gives each combination with
/// how many membership rows hold it and the earliest of their dates.
///
/// Assumptions:
/// - The bridge shop ([`bridge_members`]): (F, 1) holds sales 1, 3 and 5,
///   first on day -100; (F, 2) sales 1 and 3, first on day -100; (M, 2)
///   sale 2, on day -20.
/// - The grouping as the engine names it for two parts: one side, the
///   membership relation, its members counted.
#[test]
fn the_grouping_counts_each_group_s_rows_and_gives_its_first_date() {
    let shop = Shop::Bridge;
    let columns = [
        "gender",
        "promotion_id",
        names::VALUE_ROWS,
        names::VALUE_FIRST,
    ]
    .map(str::to_owned)
    .to_vec();
    let grouping = Relation {
        group: Some(Box::new(Grouped {
            columns: columns.clone(),
            sides: vec![GroupedSide {
                table: shop.members(),
                columns: ["gender", "promotion_id", "sold_at"]
                    .map(str::to_owned)
                    .to_vec(),
                members: true,
            }],
            cutoff: None,
            stored: None,
            binary_order: false,
            floats: false,
            parts: vec![
                GroupedPart {
                    binary_order: true,
                    floats: false,
                },
                GroupedPart {
                    binary_order: false,
                    floats: false,
                },
            ],
        })),
        ..Relation::named(names::group_table(&[
            ("customers".to_owned(), "gender".to_owned()),
            ("sale_promotions".to_owned(), "promotion_id".to_owned()),
        ]))
    };
    let scan = DataRequest::Scan {
        table: grouping,
        columns,
        filters: Vec::new(),
        limit: None,
    };

    let rows = answered(&shop.source(), &scan, None);

    let gender = rows.column(0).as_string::<i32>();
    let promotion = rows.column(1).as_primitive::<Int64Type>();
    let counted = rows.column(2).as_primitive::<Int64Type>();
    let mut found: Vec<(String, i64, i64, i64)> = (0..rows.num_rows())
        .map(|row| {
            (
                gender.value(row).to_owned(),
                promotion.value(row),
                counted.value(row),
                day(&rows, names::VALUE_FIRST, row),
            )
        })
        .collect();
    found.sort();
    assert_eq!(
        found,
        [("F", 1, 3, -100), ("F", 2, 2, -100), ("M", 2, 1, -20)]
            .map(|(g, p, n, d)| (g.to_owned(), p, n, d))
            .to_vec()
    );
}

/// The time, in nanoseconds, of `days` after the anchor, as a seed's window
/// bound.
fn at_day(days: Vec<i64>) -> ArrayRef {
    Arc::new(TimestampNanosecondArray::from(
        days.into_iter()
            .map(|d| ANCHOR_NS + d * DAY_NS)
            .collect::<Vec<_>>(),
    ))
}

/// `neighbors` of the bridge shop's membership relation by `key`, the
/// newest first, ties by sale, at most `per_seed` a seed, within each
/// seed's window up to its `end`.
fn neighbors(key: &[&str], set: KeySet, per_seed: Option<u64>) -> DataRequest {
    DataRequest::Neighbors {
        table: Shop::Bridge.members(),
        key: key.iter().map(|k| (*k).to_owned()).collect(),
        columns: COLUMNS.iter().map(|c| (*c).to_owned()).collect(),
        seeds: set,
        window: Some(Window {
            column: "sold_at".into(),
            source_type: None,
            lower: None,
            upper: Some(SeedBound {
                seed_column: "end".into(),
                inclusive: true,
            }),
        }),
        per_seed: per_seed.map(NeighborLimit::Unsigned),
        order: Some(TieBreak(vec![
            TieTerm {
                string_like: false,
                column: "sold_at".into(),
                as_timestamp: true,
                descending: true,
                nulls_last: true,
            },
            TieTerm {
                string_like: false,
                column: names::MEMBER_ROW.into(),
                as_timestamp: false,
                descending: false,
                nulls_last: true,
            },
        ])),
    }
}

/// Each answered row as `(seed's batch, sale, gender, promotion, day)`, in
/// the order given.
fn by_seed(rows: &RecordBatch) -> Vec<(i64, i64, String, i64, i64)> {
    let batch = rows
        .column_by_name(names::BATCH_COLUMN)
        .unwrap()
        .as_primitive::<Int64Type>();
    members(rows)
        .into_iter()
        .enumerate()
        .map(|(row, (sale, gender, promotion, day))| {
            (batch.value(row), sale, gender, promotion, day)
        })
        .collect()
}

/// `neighbors` seeded by groups keep each group's membership rows within
/// its seed's window, the newest first, at most `per_seed` of them.
///
/// Assumptions:
/// - The bridge shop ([`bridge_members`]). Seeds (F, 1) and (F, 2) up to
///   the anchor (day 0), and (M, 2) up to day -30.
/// - Counted by hand: by day 0, (F, 1) holds sales 3 (day -10) and 1
///   (-100), sale 5 (day 10) being after it; one a seed keeps sale 3. (F,
///   2) holds sales 3 and 1, so sale 3. (M, 2)'s one sale, on day -20, is
///   after its bound.
#[test]
fn neighbors_by_group_keep_each_group_s_newest_rows_in_its_window() {
    let (set, batch) = seeds(vec![
        (
            "key_1",
            Arc::new(StringArray::from(vec!["F", "F", "M"])) as ArrayRef,
        ),
        ("key_2", Arc::new(Int64Array::from(vec![1, 2, 2]))),
        ("batch", Arc::new(Int64Array::from(vec![0, 1, 2]))),
        ("end", at_day(vec![0, 0, -30])),
    ]);

    let rows = answered(
        &Shop::Bridge.source(),
        &neighbors(&["gender", "promotion_id"], set, Some(1)),
        Some(&batch),
    );

    assert_eq!(
        by_seed(&rows),
        [(0, 3, "F", 1, -10), (1, 3, "F", 2, -10)]
            .map(|(b, s, g, p, d)| (b, s, g.to_owned(), p, d))
            .to_vec()
    );
}

/// `neighbors` seeded by sales give each sale's membership rows within its
/// window, the newest first.
///
/// Assumptions:
/// - The bridge shop ([`bridge_members`]). Seeds sales 3 and 4, up to the
///   anchor (day 0), no limit a seed.
/// - Counted by hand: sale 3 (day -10) is in (F, 1) and (F, 2), tied by
///   date and sale, so in the order the rows are held; sale 4 reaches no
///   promotion and has no row.
#[test]
fn neighbors_by_sale_give_each_sale_s_rows() {
    let (set, batch) = seeds(vec![
        ("key", Arc::new(Int64Array::from(vec![3, 4])) as ArrayRef),
        ("batch", Arc::new(Int64Array::from(vec![0, 1]))),
        ("end", at_day(vec![0, 0])),
    ]);

    let rows = answered(
        &Shop::Bridge.source(),
        &neighbors(&[names::MEMBER_ROW], set, None),
        Some(&batch),
    );

    let mut found = by_seed(&rows);
    found.sort();
    assert_eq!(
        found,
        [(0, 3, "F", 1, -10), (0, 3, "F", 2, -10)]
            .map(|(b, s, g, p, d)| (b, s, g.to_owned(), p, d))
            .to_vec()
    );
}

/// A `lookup` by the membership key, the sale and its group, gives one row
/// for each seed the relation holds, with how many rows hold its key.
///
/// Assumptions:
/// - The bridge shop ([`bridge_members`]). Seeds (sale 3, F, 2), held
///   once, and (sale 4, F, 1), not held.
#[test]
fn a_lookup_by_the_membership_key_gives_one_row_a_seed() {
    let (set, batch) = seeds(vec![
        ("key_1", Arc::new(Int64Array::from(vec![3, 4])) as ArrayRef),
        ("key_2", Arc::new(StringArray::from(vec!["F", "F"]))),
        ("key_3", Arc::new(Int64Array::from(vec![2, 1]))),
        ("batch", Arc::new(Int64Array::from(vec![0, 1]))),
    ]);
    let lookup = DataRequest::Lookup {
        table: Shop::Bridge.members(),
        key: [names::MEMBER_ROW, "gender", "promotion_id"]
            .map(str::to_owned)
            .to_vec(),
        columns: COLUMNS.iter().map(|c| (*c).to_owned()).collect(),
        seeds: set,
    };

    let rows = answered(&Shop::Bridge.source(), &lookup, Some(&batch));

    let matches = rows
        .column_by_name(names::MATCHES_COLUMN)
        .unwrap()
        .as_primitive::<Int64Type>();
    assert_eq!(
        (by_seed(&rows), matches.values().to_vec()),
        (vec![(0, 3, "F".to_owned(), 2, -10)], vec![1])
    );
}

/// The probe of a stored time, one date of the relation that is not null,
/// reads the relation as a table.
///
/// Assumptions:
/// - The base shop ([`base_members`]): every membership row is dated.
#[test]
fn the_stored_time_probe_reads_one_date() {
    let probe = DataRequest::Scan {
        table: Shop::Base.members(),
        columns: vec!["sold_at".into()],
        filters: vec![Filter::NotNull {
            column: "sold_at".into(),
        }],
        limit: Some(1),
    };

    let rows = answered(&Shop::Base.source(), &probe, None);

    assert_eq!(
        (rows.num_rows(), rows.column(0).data_type().clone()),
        (1, DataType::Timestamp(TimeUnit::Microsecond, None))
    );
}

/// What a run gives that frames must give alike: the labels, and each
/// half's groups, membership rows and sales.
type Given = (
    Vec<(String, String, f64)>,
    Vec<Vec<(String, String)>>,
    Vec<Vec<(String, String, String, String, String)>>,
    Vec<Vec<(String, String, String)>>,
);

fn given(asked: &Asked, run: &Run) -> Given {
    let read = asked.read(&run.payload);
    let halves = ["context", "predict"];
    (
        read.labels(),
        halves.iter().map(|h| read.groups(h)).collect(),
        halves.iter().map(|h| read.members(h)).collect(),
        halves.iter().map(|h| read.sales(h)).collect(),
    )
}

/// End to end, a group across tables on the source answering it in full
/// gives the labels, groups, membership rows and sales frames give; the
/// source groups the membership relation itself, by one grouped `scan`,
/// and is asked for the relation's rows only seeded, by `neighbors`.
///
/// Assumptions:
/// - Asked at 2024-03-31 on the base and bridge shops, and of one part
///   written with its path.
#[test]
fn a_group_on_a_source_answering_it_in_full_is_given_as_on_frames() {
    let shops = [
        Shop::Base.asked(),
        Shop::Bridge.asked(),
        Asked::genders(&["F", "M"]),
    ];
    for asked in &shops {
        let runs = asked.runs(A_MONTH_LATER, &["frames", "memory_full"]);
        let (frames, full) = (&runs[0], &runs[1]);
        let read = |wanted: &str| -> Vec<_> {
            full.requests()
                .into_iter()
                .filter(|(kind, _, membership, _)| kind == wanted && *membership)
                .collect()
        };

        assert_eq!(given(asked, full), given(asked, frames), "{}", asked.query);
        assert_eq!(full.groupings().len(), 1, "{}", asked.query);
        assert_eq!(read("scan"), vec![], "{}", asked.query);
        assert!(!read("neighbors").is_empty(), "{}", asked.query);
    }
}

/// The bridge shop with channels ([`sales::CHANNELS`]), each bridge row
/// holding a promotion and the channel it came by, and `link` added after
/// them where given.
fn channels(link: Option<sales::Link>) -> Asked {
    let asked = Asked::promotions_and_channels(1, "web");
    match link {
        Some(link) => asked.with_link(link),
        None => asked,
    }
}

/// The membership rows of `(promotion, channel)`, both read on the bridge
/// row, as `(sale, promotion, channel, day)`, sorted.
fn paired_members(asked: &Asked) -> Vec<(i64, i64, String, i64)> {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let source = grouping_source(&asked.case(ANCHOR_NS, None), &bases);
    let bridge = MembershipStep {
        from: "sale_id".into(),
        table: Relation::named("sale_promotions"),
        to: "sale_id".into(),
    };
    let columns = [names::MEMBER_ROW, "promotion_id", "channel", "sold_at"].map(str::to_owned);
    let relation = Relation {
        membership: Some(Box::new(Membership {
            summed: Relation::named("sales"),
            key: "sale_id".into(),
            time: Some("sold_at".into()),
            parts: ["promotion_id", "channel"]
                .map(|column| MembershipPart {
                    steps: vec![bridge.clone()],
                    column: column.into(),
                })
                .to_vec(),
            columns: columns.to_vec(),
        })),
        ..Relation::named(names::member_table(&[
            ("sale_promotions".to_owned(), "promotion_id".to_owned()),
            ("sale_promotions".to_owned(), "channel".to_owned()),
        ]))
    };
    let scan = DataRequest::Scan {
        table: relation,
        columns: columns.to_vec(),
        filters: Vec::new(),
        limit: None,
    };
    let rows = answered(&source, &scan, None);
    let int = |name: &str| {
        rows.column_by_name(name)
            .unwrap()
            .as_primitive::<Int64Type>()
    };
    let (sale, promotion) = (int(names::MEMBER_ROW), int("promotion_id"));
    let channel = rows.column_by_name("channel").unwrap().as_string::<i32>();
    let mut found: Vec<(i64, i64, String, i64)> = (0..rows.num_rows())
        .map(|row| {
            (
                sale.value(row),
                promotion.value(row),
                channel.value(row).to_owned(),
                day(&rows, "sold_at", row),
            )
        })
        .collect();
    found.sort();
    found
}

/// Parts whose paths begin with the same step read their values on the
/// same row of it: each promotion with the channel of its own bridge row,
/// never with another row's; a bridge row with no channel makes no row.
///
/// Assumptions:
/// - The channels' bridge ([`sales::CHANNELS`]): sale 1 holds (1, web) and
///   (2, app); sale 2 (2, web); sale 3 (1, app), (2, web) and (1, web);
///   sale 5 (1, app). Every promotion with every channel of a sale would
///   make 12 rows; paired, 7.
/// - With bridge row 8, sale 2's promotion 1 with no channel: no row more.
#[test]
fn parts_sharing_a_step_are_paired_on_its_rows() {
    let paired: Vec<(i64, i64, String, i64)> = [
        (1, 1, "web", -100),
        (1, 2, "app", -100),
        (2, 2, "web", -20),
        (3, 1, "app", -10),
        (3, 1, "web", -10),
        (3, 2, "web", -10),
        (5, 1, "app", 10),
    ]
    .map(|(sale, promotion, channel, day)| (sale, promotion, channel.to_owned(), day))
    .to_vec();

    assert_eq!(paired_members(&channels(None)), paired);
    assert_eq!(paired_members(&channels(Some((8, 2, 1, None)))), paired);
}

/// The context examples of the pairs `(promotion, channel)`, counted by
/// hand from the channels' bridge: (1, web) and (2, app) are examples from
/// sale 1 (2023-11-22) on, so at 2023-12-02, 2024-01-01 and 2024-01-31;
/// (2, web) and (1, app) first on 2024-02-10 and 2024-02-20, after every
/// past date. (1, web) is labelled 40.0 at 2024-01-31 (sale 3), else 0.0;
/// (2, app) 0.0 at each.
fn paired_labels(promotion: [&str; 2]) -> Vec<(String, String, f64)> {
    let (one, two) = (
        format!("{} web", promotion[0]),
        format!("{} app", promotion[1]),
    );
    [
        (one.clone(), "2023-12-02", 0.0),
        (one.clone(), "2024-01-01", 0.0),
        (one, "2024-01-31", 40.0),
        (two.clone(), "2023-12-02", 0.0),
        (two.clone(), "2024-01-01", 0.0),
        (two, "2024-01-31", 0.0),
    ]
    .into_iter()
    .map(|(group, day, label)| (group, day.to_owned(), label))
    .collect()
}

/// End to end, a group whose parts share the bridge step is labelled as on
/// frames and as counted by hand, the promotion read by its id or by its
/// name one step further, and with a bridge row holding no channel.
///
/// Assumptions:
/// - Asked at 2024-03-01 ([`paired_labels`]); bridge row 8 holds sale 2's
///   promotion 1 with no channel, which joins no pair.
#[test]
fn a_group_of_paired_parts_is_labelled_as_on_frames() {
    let asked = [
        (channels(None), ["1", "2"]),
        (
            Asked::names_and_channels("spring", "web"),
            ["spring", "summer"],
        ),
        (channels(Some((8, 2, 1, None))), ["1", "2"]),
    ];
    for (asked, promotion) in &asked {
        for run in asked.runs(ANCHOR_NS, &["frames", "memory_full"]) {
            assert_eq!(
                asked.read(&run.payload).labels(),
                paired_labels(*promotion),
                "{} {}",
                run.source,
                asked.query
            );
        }
    }
}

/// The source as [`grouping_source`] builds it, declaring no `is_null`
/// filter, and fallback limits where `fallback`.
fn undeclared(asked: &Asked, fallback: bool) -> Memory {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let mut source = grouping_source(&asked.case(ANCHOR_NS, None), &bases);
    let mut declared = sdm_testkit::memory::memberships::capabilities();
    declared.filters = Default::default();
    declared.fallback = fallback.then_some(sdm_contract::data::FallbackLimits {
        max_rows: 1_000_000,
        max_bytes: 1 << 30,
    });
    source.declared = Some(declared);
    source
}

/// A source declaring group memberships but no `is_null` filter is sent no
/// `count_rows`: with fallback limits, a part's rows holding no value are
/// read within them, and said as a source counting them says them; without,
/// only that each part is read as it is now.
///
/// Assumptions:
/// - The channels' bridge with row 8, sale 2's promotion 1 with no channel:
///   one row of `sale_promotions` holds no channel, none no promotion.
/// - The source declaring `is_null` counts it ([`grouping_source`]).
#[test]
fn a_source_without_the_null_filter_is_sent_no_count() {
    let asked = channels(Some((8, 2, 1, None)));
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = asked.case(ANCHOR_NS, None);
    let run = |source: &Memory| {
        sdm_testkit::host::run_memory_over(&given, source, &sdm_testkit::layer::root()).unwrap()
    };
    let said = |observed: &sdm_testkit::host::Observed| -> Vec<String> {
        let mut said: Vec<String> = observed
            .warnings
            .iter()
            .filter(|w| w["code"] == "VALUE_ENTITY")
            .map(|w| w["fields"].to_string())
            .collect();
        said.sort();
        said
    };
    let counted = |observed: &sdm_testkit::host::Observed| {
        observed
            .fetches
            .iter()
            .filter(|f| f["request"]["request"] == "count_rows")
            .count()
    };
    let declaring = run(&grouping_source(&given, &bases));
    let read = run(&undeclared(&asked, true));
    let unread = run(&undeclared(&asked, false));

    let nulls: Vec<String> = said(&declaring)
        .into_iter()
        .filter(|w| w.contains("\"rows\""))
        .collect();
    assert_eq!(nulls.len(), 1, "{:?}", said(&declaring));
    assert!(nulls[0].contains("sale_promotions.channel"), "{nulls:?}");
    assert_eq!((counted(&read), counted(&unread)), (0, 0));
    assert_eq!(said(&read), said(&declaring));
    assert_eq!(
        said(&unread),
        said(&declaring)
            .into_iter()
            .filter(|w| !w.contains("\"rows\""))
            .collect::<Vec<_>>()
    );
}

/// What a run of `given` on `source` sent and said: how many `count_rows` it
/// sent, and each `VALUE_ENTITY` warning's fields, sorted.
fn counted_and_said(given: &sdm_testkit::case::Case, source: &Memory) -> (usize, Vec<String>) {
    let observed =
        sdm_testkit::host::run_memory_over(given, source, &sdm_testkit::layer::root()).unwrap();
    assert!(
        observed.materialized.is_some(),
        "not materialized: {:?}",
        observed.answer
    );
    let counted = observed
        .fetches
        .iter()
        .filter(|f| f["request"]["request"] == "count_rows")
        .count();
    let mut said: Vec<String> = observed
        .warnings
        .iter()
        .filter(|w| w["code"] == "VALUE_ENTITY")
        .map(|w| w["fields"].to_string())
        .collect();
    said.sort();
    (counted, said)
}

/// A group of one column of one table on a source declaring grouped
/// relations but no `is_null` filter is sent no `count_rows`: with fallback
/// limits, the rows holding no value are read within them and said as a
/// source counting them says them; without, they are not said.
///
/// Assumptions:
/// - `FOR EACH customers.city` over the group fixture's customers, Nice's
///   one customer (4) with no city: one row holds no value.
/// - The source declaring `is_null` counts it ([`grouping_source`]).
#[test]
fn a_one_column_group_on_a_source_without_the_null_filter_is_sent_no_count() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let mut given = groups::Asked::cities().case(true);
    given
        .input
        .setup
        .get_or_insert_with(Vec::new)
        .push("UPDATE customers SET city = NULL WHERE cid = 4".into());
    let variant = |fallback: bool| {
        let mut source = grouping_source(&given, &bases);
        let mut declared = sdm_testkit::memory::memberships::capabilities();
        declared.filters = Default::default();
        declared.fallback = fallback.then_some(sdm_contract::data::FallbackLimits {
            max_rows: 1_000_000,
            max_bytes: 1 << 30,
        });
        source.declared = Some(declared);
        source
    };

    let declaring = counted_and_said(&given, &grouping_source(&given, &bases));
    let read = counted_and_said(&given, &variant(true));
    let unread = counted_and_said(&given, &variant(false));

    let nulls: Vec<&String> = declaring
        .1
        .iter()
        .filter(|w| w.contains("\"rows\""))
        .collect();
    assert_eq!(nulls.len(), 1, "{:?}", declaring.1);
    assert!(
        nulls[0].contains("customers.city") && nulls[0].contains("\"1\""),
        "{nulls:?}"
    );
    assert_eq!((read.0, unread.0), (0, 0));
    assert_eq!(read.1, declaring.1);
    assert_eq!(
        unread.1,
        declaring
            .1
            .iter()
            .filter(|w| !w.contains("\"rows\""))
            .cloned()
            .collect::<Vec<_>>()
    );
}
