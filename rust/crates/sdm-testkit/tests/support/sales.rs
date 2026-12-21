// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A shop's sales, each of one customer and of one promotion or none, and,
// where asked, a bridge of the promotions each sale had: asked for each
// group across tables on frames and on sources, and read back from the
// request each sends. Uses the group fixture's helpers (`groups`).

use std::sync::Arc;

use arrow_array::{
    ArrayRef, Date32Array, Float64Array, Int64Array, RecordBatch, StringArray, StructArray,
    TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_testkit::case::{self, Case};
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

use crate::groups::frames::{self, Frames};
use crate::groups::{ANCHOR_NS, DAY_NS, context_labels, repository, text};
use sdm_contract::names;
use std::collections::BTreeMap;

/// Customers, as `(customer_id, gender)`.
pub const CUSTOMERS: [(i64, &str); 3] = [(1, "F"), (2, "M"), (3, "F")];

/// Promotions, as `(promotion_id, name)`.
pub const PROMOTIONS: [(i64, &str); 2] = [(1, "spring"), (2, "summer")];

/// Sales, as `(sale_id, customer_id, promotion_id, amount, day)`, days
/// counted from the anchor, 2024-03-01: sale 1 on 2023-11-22, 2 on
/// 2024-02-10, 3 on 2024-02-20, 4 on 2024-02-25 with no promotion, 5 on
/// 2024-03-11, after the anchor. The earliest, 100 days before the anchor,
/// puts the context anchors at 2023-12-02, 2024-01-01 and 2024-01-31.
pub const SALES: [(i64, i64, Option<i64>, f64, i64); 5] = [
    (1, 1, Some(1), 10.0, -100),
    (2, 2, Some(2), 20.0, -20),
    (3, 3, Some(1), 40.0, -10),
    (4, 1, None, 80.0, -5),
    (5, 3, Some(1), 160.0, 10),
];

/// The promotions each sale had, as `(link_id, sale_id, promotion_id)`:
/// sale 1 had both, sale 3 promotion 1 twice and promotion 2, sale 4 none.
pub const SALE_PROMOTIONS: [(i64, i64, i64); 7] = [
    (1, 1, 1),
    (2, 1, 2),
    (3, 2, 2),
    (4, 3, 1),
    (5, 3, 2),
    (6, 3, 1),
    (7, 5, 1),
];

/// One row of the bridge with the channel it came by, where the shop holds
/// channels: `(link_id, sale_id, promotion_id, channel)`, none for a
/// missing channel.
pub type Link = (i64, i64, i64, Option<&'static str>);

/// [`SALE_PROMOTIONS`], each with the channel it came by: sale 1 had
/// promotion 1 on the web and 2 on the app; sale 2 had 2 on the web; sale 3
/// had 1 on the app, 2 on the web and 1 on the web; sale 5 had 1 on the
/// app.
pub const CHANNELS: [Link; 7] = [
    (1, 1, 1, Some("web")),
    (2, 1, 2, Some("app")),
    (3, 2, 2, Some("web")),
    (4, 3, 1, Some("app")),
    (5, 3, 2, Some("web")),
    (6, 3, 1, Some("web")),
    (7, 5, 1, Some("app")),
];

/// The day each sale of [`SALES`] was paid, in their order, where the shop
/// is dated ([`Asked::dated`]): two days after it was sold, but sale 2,
/// sold on 2024-02-10, paid on 2024-03-06, after the anchor.
pub const PAID: [i64; 5] = [-98, 5, -8, -3, 12];

/// The day each promotion of [`PROMOTIONS`] started, its date, in their
/// order, where the shop is dated: with the first sale, so before every
/// anchor.
pub const STARTS: [i64; 2] = [-100, -100];

/// Returns, as `(return_id, sale_id, day)`, where the shop is dated: sale 3,
/// sold on 2024-02-20, returned on 2024-03-26; sale 5, sold on 2024-03-11,
/// returned on 2024-03-21.
pub const RETURNS: [(i64, i64, i64); 2] = [(1, 3, 25), (2, 5, 20)];

/// A sale row as a test may change it: `(sale_id, customer_id,
/// promotion_id, amount, day)`, none for a missing key, promotion or day.
pub type Row = (Option<i64>, i64, Option<i64>, f64, Option<i64>);

/// What every query here predicts: each group's sales in the 30 days
/// after an anchor.
pub const SPEND: &str = "PREDICT SUM(sales.amount, 0, 30, days)";

/// The labels of the customer's two groups, (F, 1) and (M, 2), asked at
/// 2024-03-31: (F, 1) by its sales 3 (40, 2024-02-20) and 5 (160,
/// 2024-03-11); (M, 2), an example from its one sale on 2024-02-10, by
/// none.
pub fn base_labels() -> Vec<(String, String, f64)> {
    crate::groups::labelled(&[
        ("F 1", "2023-12-02", 0.0),
        ("F 1", "2024-01-01", 0.0),
        ("F 1", "2024-01-31", 40.0),
        ("F 1", "2024-03-01", 160.0),
        ("M 2", "2024-03-01", 0.0),
    ])
}

/// Membership rows as [`Read::members`] gives them.
pub fn members<const N: usize>(
    rows: [[&str; 5]; N],
) -> Vec<(String, String, String, String, String)> {
    rows.iter()
        .map(|[a, b, c, d, e]| {
            let text = |s: &str| s.to_owned();
            (text(a), text(b), text(c), text(d), text(e))
        })
        .collect()
}

/// A query asked for its groups: its text, the groups as a frame's index
/// column holds them, and whether the shop holds the bridge.
pub struct Asked {
    pub query: String,
    /// The group's parts, `(table, column)`, in the order written.
    parts: Vec<(String, String)>,
    index: ArrayRef,
    bridge: bool,
    /// Whether sales hold the day each was paid ([`PAID`]), a later date
    /// `ON` may name, promotions the day each started ([`STARTS`]), and
    /// sales have returns ([`RETURNS`]).
    dated: bool,
    /// The day each sale was paid where the shop is dated: [`PAID`] unless
    /// moved ([`Asked::paid_on`]).
    paid: [i64; 5],
    /// The sales: [`SALES`] unless changed ([`Asked::undated`],
    /// [`Asked::with_row`]).
    rows: Vec<Row>,
    /// The day each promotion started where the shop is dated: [`STARTS`]
    /// unless moved ([`Asked::started_on`]).
    starts: [i64; 2],
    /// The bridge's rows with their channels, where the shop holds them
    /// ([`Asked::promotions_and_channels`]).
    channels: Option<Vec<Link>>,
    /// `num_neighbors` as JSON text, where given ([`Asked::with_neighbors`]).
    neighbors: Option<&'static str>,
    /// The SQL type the sales' day sold is stored as ([`Asked::sold_as`]).
    sold: &'static str,
    /// A column whose values name groups, `(table, column)`, declared
    /// categorical: in the frames' schema, and on a source by an edit.
    categorical: Option<(&'static str, &'static str)>,
}

/// The shop's sales as [`SALES`] holds them.
fn sales() -> Vec<Row> {
    SALES
        .iter()
        .map(|&(id, customer, promotion, amount, day)| {
            (Some(id), customer, promotion, amount, Some(day))
        })
        .collect()
}

/// What a materialize on one source gave: its payload, its warnings, each
/// as `{"code", "fields"}`, and the requests it read the source with, none
/// on frames; what the source's driver ran, none on frames and the
/// memory provider; and, for a forecast, the payload of each later step.
pub struct Run {
    pub source: &'static str,
    pub payload: Value,
    pub steps: Vec<Value>,
    pub warnings: Vec<Value>,
    pub fetches: Vec<Value>,
    pub driver: Option<Value>,
}

impl Run {
    /// What the source's driver returned for reads of a membership
    /// relation: `(rows returned, seed rows bound for them, statements
    /// bound no seeds)`. None on frames and the memory provider.
    pub fn membership_reads(&self) -> Option<(u64, u64, u64)> {
        let capture = &self.driver.as_ref()?["capture"];
        let listed = |field: &str| capture[field].as_array().cloned().unwrap_or_default();
        let (mut rows, mut seeds, mut unseeded) = (0, 0, 0);
        let bindings = listed("bindings");
        for statement in listed("statements") {
            let sql = statement["sql"].as_str().unwrap_or_default();
            if !sql.contains("AS \"__kumo_member_row\"") {
                continue;
            }
            rows += statement["results"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|r| r["rows"].as_u64())
                .sum::<u64>();
            let bound: u64 = bindings
                .iter()
                .filter(|b| b["handle"] == statement["handle"])
                .filter_map(|b| b["rows"].as_u64())
                .sum();
            seeds += bound;
            unseeded += u64::from(bound == 0);
        }
        Some((rows, seeds, unseeded))
    }

    /// How many keys each windowed read of `table` was seeded with, in the
    /// order read: each key set the source's driver bound with a window's
    /// `end` among its columns, for a statement joining `table`. None on
    /// frames and the memory provider.
    pub fn windowed_seeds(&self, table: &str) -> Vec<u64> {
        let Some(capture) = self.driver.as_ref().map(|driver| &driver["capture"]) else {
            return Vec::new();
        };
        let listed = |field: &str| capture[field].as_array().cloned().unwrap_or_default();
        let joined = format!("JOIN \"{table}\" t");
        let reads: Vec<u64> = listed("statements")
            .iter()
            .filter(|statement| {
                statement["sql"]
                    .as_str()
                    .is_some_and(|sql| sql.contains(&joined))
            })
            .filter_map(|statement| statement["handle"].as_u64())
            .collect();
        listed("bindings")
            .iter()
            .filter(|bound| {
                bound["handle"]
                    .as_u64()
                    .is_some_and(|handle| reads.contains(&handle))
                    && bound["values"]["columns"]
                        .as_array()
                        .is_some_and(|columns| columns.iter().any(|c| c == "end"))
            })
            .filter_map(|bound| bound["rows"].as_u64())
            .collect()
    }

    /// Each step's payload, in step order: the one payload where the query
    /// asks no forecast.
    pub fn payloads(&self) -> Vec<&Value> {
        std::iter::once(&self.payload).chain(&self.steps).collect()
    }

    /// The columns read by each `scan` of a grouping of a membership
    /// relation: the group's table as the source groups it.
    pub fn groupings(&self) -> Vec<Vec<String>> {
        self.fetches
            .iter()
            .map(|fetch| &fetch["request"])
            .filter(|request| {
                request["request"] == "scan"
                    && request["table"]["group"]["sides"]
                        .as_array()
                        .is_some_and(|sides| {
                            sides.iter().any(|s| !s["table"]["membership"].is_null())
                        })
            })
            .map(|request| {
                request["columns"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|c| c.as_str().map(str::to_owned))
                    .collect()
            })
            .collect()
    }

    /// Each request read, as `(kind, table's name parts joined by dots,
    /// whether the table is a membership relation, the columns read)`.
    pub fn requests(&self) -> Vec<(String, String, bool, Vec<String>)> {
        self.fetches
            .iter()
            .map(|fetch| {
                let request = &fetch["request"];
                let table = &request["table"];
                let source = table["source"]
                    .as_array()
                    .map(|parts| {
                        parts
                            .iter()
                            .map(|p| p.as_str().unwrap_or(""))
                            .collect::<Vec<_>>()
                            .join(".")
                    })
                    .unwrap_or_default();
                let columns = request["columns"]
                    .as_array()
                    .map(|columns| {
                        columns
                            .iter()
                            .filter_map(|c| c.as_str().map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                (
                    request["request"].as_str().unwrap_or("").to_owned(),
                    source,
                    !table["membership"].is_null(),
                    columns,
                )
            })
            .collect()
    }
}

impl Asked {
    /// Each customer gender and promotion's sales, the customer's
    /// question, asked for `groups`.
    pub fn genders_and_promotions(groups: &[(&str, i64)]) -> Asked {
        Asked::tuples(
            format!("{SPEND} FOR EACH (customers.gender, promotions.promotion_id)"),
            "promotions",
            groups,
            false,
        )
    }

    /// [`Asked::genders_and_promotions`], its examples chosen by the
    /// entity filter `condition`.
    pub fn filtered(condition: &str, groups: &[(&str, i64)]) -> Asked {
        Asked::tuples(
            format!(
                "{SPEND} FOR EACH (customers.gender, promotions.promotion_id) WHERE {condition}"
            ),
            "promotions",
            groups,
            false,
        )
    }

    /// Each customer gender and promotion a sale had, through the bridge,
    /// asked for `groups`.
    pub fn genders_and_bridged_promotions(groups: &[(&str, i64)]) -> Asked {
        Asked::tuples(
            format!(
                "{SPEND} FOR EACH (customers.gender, sales.sale_id -> sale_promotions.sale_id -> \
                 sale_promotions.promotion_id)"
            ),
            "sale_promotions",
            groups,
            true,
        )
    }

    /// Each customer gender's sales, one part written with its path, asked
    /// for `genders`, each its plain value.
    pub fn genders(genders: &[&str]) -> Asked {
        Asked {
            query: format!(
                "{SPEND} FOR EACH sales.customer_id -> customers.customer_id -> customers.gender"
            ),
            parts: vec![("customers".into(), "gender".into())],
            index: Arc::new(StringArray::from(genders.to_vec())),
            bridge: false,
            dated: false,
            paid: PAID,
            rows: sales(),
            starts: STARTS,
            channels: None,
            neighbors: None,
            sold: "TIMESTAMP",
            categorical: None,
        }
    }

    /// Each promotion a sale had through the bridge and the channel of the
    /// same bridge row, both written along the bridge, asked for the group
    /// `(promotion, channel)`.
    pub fn promotions_and_channels(promotion: i64, channel: &str) -> Asked {
        Asked::paired(
            "sales.sale_id -> sale_promotions.sale_id -> sale_promotions.promotion_id",
            ("sale_promotions", "promotion_id"),
            Arc::new(Int64Array::from(vec![promotion])),
            channel,
        )
    }

    /// [`Asked::promotions_and_channels`], the promotion read by its name,
    /// one step past the bridge row, asked for the group `(name, channel)`.
    pub fn names_and_channels(name: &str, channel: &str) -> Asked {
        Asked::paired(
            "sales.sale_id -> sale_promotions.sale_id -> sale_promotions.promotion_id -> \
             promotions.promotion_id -> promotions.name",
            ("promotions", "name"),
            Arc::new(StringArray::from(vec![name])),
            channel,
        )
    }

    /// The group of the promotion `written` reaches and the channel of the
    /// same bridge row ([`CHANNELS`]), asked for `(first, channel)`.
    fn paired(written: &str, part: (&str, &str), first: ArrayRef, channel: &str) -> Asked {
        let index = StructArray::from(vec![
            (
                Arc::new(Field::new(part.1, first.data_type().clone(), true)),
                first,
            ),
            (
                Arc::new(Field::new("channel", DataType::Utf8, true)),
                Arc::new(StringArray::from(vec![channel])) as ArrayRef,
            ),
        ]);
        Asked {
            query: format!(
                "{SPEND} FOR EACH ({written}, sales.sale_id -> sale_promotions.sale_id -> \
                 sale_promotions.channel)"
            ),
            parts: vec![
                (part.0.into(), part.1.into()),
                ("sale_promotions".into(), "channel".into()),
            ],
            index: Arc::new(index),
            bridge: true,
            dated: false,
            paid: PAID,
            rows: sales(),
            starts: STARTS,
            channels: Some(CHANNELS.to_vec()),
            neighbors: None,
            sold: "TIMESTAMP",
            categorical: None,
        }
    }

    /// This query asked of the shop with the bridge row `link` added after
    /// the others.
    pub fn with_link(mut self, link: Link) -> Asked {
        self.channels.get_or_insert_with(Vec::new).push(link);
        self
    }

    /// This query asked of the dated shop: sales paid ([`PAID`]),
    /// promotions started ([`STARTS`]) and returns ([`RETURNS`]).
    pub fn dated(self) -> Asked {
        Asked {
            dated: true,
            ..self
        }
    }

    /// This query asked of the dated shop, sale `sale` paid on `day`.
    pub fn paid_on(mut self, sale: i64, day: i64) -> Asked {
        self.paid[usize::try_from(sale - 1).unwrap()] = day;
        self.dated()
    }

    /// This query asked of the dated shop, promotion `promotion` started
    /// on `day`.
    pub fn started_on(mut self, promotion: i64, day: i64) -> Asked {
        self.starts[usize::try_from(promotion - 1).unwrap()] = day;
        self.dated()
    }

    /// This query asked of the shop with sale `sale` holding no day.
    pub fn undated(mut self, sale: i64) -> Asked {
        for row in self.rows.iter_mut().filter(|r| r.0 == Some(sale)) {
            row.4 = None;
        }
        self
    }

    /// This query asked of the shop with the sale row `row` added after
    /// the others: a key repeated, a link naming no row, or no key. Keys
    /// repeated or missing are left unchecked, as a source checking them
    /// refuses them.
    pub fn with_row(mut self, row: Row) -> Asked {
        self.rows.push(row);
        self
    }

    /// `query`, grouped by the customer's gender and `promotions`'
    /// `promotion_id`, asked for `groups`.
    fn tuples(query: String, promotions: &str, groups: &[(&str, i64)], bridge: bool) -> Asked {
        let gender: ArrayRef = Arc::new(StringArray::from(
            groups.iter().map(|g| g.0).collect::<Vec<_>>(),
        ));
        let promotion: ArrayRef = Arc::new(Int64Array::from(
            groups.iter().map(|g| g.1).collect::<Vec<_>>(),
        ));
        let index = StructArray::from(vec![
            (Arc::new(Field::new("gender", DataType::Utf8, true)), gender),
            (
                Arc::new(Field::new("promotion_id", DataType::Int64, true)),
                promotion,
            ),
        ]);
        Asked {
            query,
            parts: vec![
                ("customers".into(), "gender".into()),
                (promotions.into(), "promotion_id".into()),
            ],
            index: Arc::new(index),
            bridge,
            dated: false,
            paid: PAID,
            rows: sales(),
            starts: STARTS,
            channels: None,
            neighbors: None,
            sold: "TIMESTAMP",
            categorical: None,
        }
    }

    /// Each customer gender and sale amount's sales, counted, asked for
    /// `groups`: a part of floats on the summed table itself.
    pub fn genders_and_amounts(groups: &[(&str, f64)]) -> Asked {
        let gender: ArrayRef = Arc::new(StringArray::from(
            groups.iter().map(|g| g.0).collect::<Vec<_>>(),
        ));
        let amount: ArrayRef = Arc::new(Float64Array::from(
            groups.iter().map(|g| g.1).collect::<Vec<_>>(),
        ));
        let index = StructArray::from(vec![
            (Arc::new(Field::new("gender", DataType::Utf8, true)), gender),
            (
                Arc::new(Field::new("amount", DataType::Float64, true)),
                amount,
            ),
        ]);
        Asked {
            query: "PREDICT COUNT(sales.*, 0, 30, days) FOR EACH (customers.gender, sales.amount)"
                .into(),
            parts: vec![
                ("customers".into(), "gender".into()),
                ("sales".into(), "amount".into()),
            ],
            index: Arc::new(index),
            bridge: false,
            dated: false,
            paid: PAID,
            rows: sales(),
            starts: STARTS,
            channels: None,
            neighbors: None,
            sold: "TIMESTAMP",
            categorical: Some(("sales", "amount")),
        }
    }

    /// This query asked of the shop whose sales store the day sold as
    /// `sql_type`, `DATE` or `VARCHAR`, in place of a `TIMESTAMP`: a date,
    /// or its text, on every source and, for a date, on frames.
    pub fn sold_as(mut self, sql_type: &'static str) -> Asked {
        self.sold = sql_type;
        self
    }

    /// This query asked with `num_neighbors` given as `sizes`, JSON text,
    /// on frames and on every source.
    pub fn with_neighbors(mut self, sizes: &'static str) -> Asked {
        self.neighbors = Some(sizes);
        self
    }

    /// The option values a frames call is given: `num_neighbors` where
    /// asked, and `max_groups` where given.
    fn values(&self, max_groups: Option<&str>) -> Option<Value> {
        let mut values = serde_json::Map::new();
        if let Some(sizes) = self.neighbors {
            values.insert("num_neighbors".into(), serde_json::from_str(sizes).unwrap());
        }
        if let Some(most) = max_groups {
            values.insert("max_groups".into(), json!(most.parse::<u64>().unwrap()));
        }
        (!values.is_empty()).then_some(Value::Object(values))
    }

    /// A payload of this query, read back by its group's tables.
    pub fn read<'p>(&self, payload: &'p Value) -> Read<'p> {
        Read::of(payload, &self.parts)
    }

    /// The groups as a frame's index batch holds them.
    fn index(&self) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "group",
                self.index.data_type().clone(),
                true,
            )])),
            vec![Arc::clone(&self.index)],
        )
        .unwrap()
    }

    /// `base.binary`, its tables replaced by the shop's, asked this query
    /// for its groups at `anchor_ns`, `max_groups` where given, run until
    /// it is materialized: this host records no tuple among a result's
    /// columns.
    pub fn case(&self, anchor_ns: i64, max_groups: Option<&str>) -> Case {
        let path = repository().join("contract/cases/s1/base.binary.json");
        let mut given = case::load(&[path]).unwrap().remove(0).case;
        let day = |at: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY");
        let rows = |rows: Vec<String>| rows.join(", ");
        // The dated shop's further column, and each row's value of it.
        let (started, paid) = match self.dated {
            true => (", starts TIMESTAMP", ", paid_at TIMESTAMP"),
            false => ("", ""),
        };
        let dated = |at: i64| match self.dated {
            true => format!(", {}", day(at)),
            false => String::new(),
        };
        let mut setup = vec![
            "DROP TABLE orders".to_owned(),
            "DROP TABLE users".to_owned(),
            "CREATE TABLE customers (customer_id BIGINT, gender VARCHAR)".to_owned(),
            format!(
                "INSERT INTO customers VALUES {}",
                rows(
                    CUSTOMERS
                        .iter()
                        .map(|(id, g)| format!("({id}, '{g}')"))
                        .collect()
                )
            ),
            format!("CREATE TABLE promotions (promotion_id BIGINT, name VARCHAR{started})"),
            format!(
                "INSERT INTO promotions VALUES {}",
                rows(
                    PROMOTIONS
                        .iter()
                        .zip(self.starts)
                        .map(|((id, n), starts)| format!("({id}, '{n}'{})", dated(starts)))
                        .collect()
                )
            ),
            format!(
                "CREATE TABLE sales (sale_id BIGINT, customer_id BIGINT, promotion_id BIGINT, \
                 amount DOUBLE, sold_at {}{paid})",
                self.sold
            ),
            format!(
                "INSERT INTO sales VALUES {}",
                rows(
                    self.rows
                        .iter()
                        .enumerate()
                        .map(|(at, (id, customer, promotion, amount, sold))| {
                            let null = |v: Option<String>| v.unwrap_or_else(|| "NULL".to_owned());
                            let paid = self.paid.get(at).copied().or(*sold).unwrap_or(0);
                            // A literal `-0.0` is a decimal, which has no
                            // negative zero: the text cast keeps the sign.
                            let amount = match *amount == 0.0 && amount.is_sign_negative() {
                                true => "CAST('-0.0' AS DOUBLE)".to_owned(),
                                false => format!("{amount:?}"),
                            };
                            format!(
                                "({}, {customer}, {}, {amount}, {}{})",
                                null(id.map(|i| i.to_string())),
                                null(promotion.map(|p| p.to_string())),
                                null(sold.map(|at| match self.sold {
                                    "DATE" => format!("CAST({} AS DATE)", day(at)),
                                    "VARCHAR" => {
                                        format!("strftime({}, '%Y-%m-%d %H:%M:%S')", day(at))
                                    }
                                    _ => day(at),
                                })),
                                dated(paid)
                            )
                        })
                        .collect()
                )
            ),
        ];
        let mut keys = vec![
            ("customers", "customer_id"),
            ("promotions", "promotion_id"),
            ("sales", "sale_id"),
        ];
        let mut links = vec![
            link(("sales", "customer_id"), ("customers", "customer_id")),
            link(("sales", "promotion_id"), ("promotions", "promotion_id")),
        ];
        if self.dated {
            setup.push(
                "CREATE TABLE returns (return_id BIGINT, sale_id BIGINT, returned_at TIMESTAMP)"
                    .to_owned(),
            );
            setup.push(format!(
                "INSERT INTO returns VALUES {}",
                rows(
                    RETURNS
                        .iter()
                        .map(|(id, sale, at)| format!("({id}, {sale}, {})", day(*at)))
                        .collect()
                )
            ));
            keys.push(("returns", "return_id"));
            links.push(link(("returns", "sale_id"), ("sales", "sale_id")));
        }
        if let (true, Some(channels)) = (self.bridge, &self.channels) {
            setup.push(
                "CREATE TABLE sale_promotions (link_id BIGINT, sale_id BIGINT, promotion_id \
                 BIGINT, channel VARCHAR)"
                    .to_owned(),
            );
            setup.push(format!(
                "INSERT INTO sale_promotions VALUES {}",
                rows(
                    channels
                        .iter()
                        .map(|(id, sale, promotion, channel)| {
                            let channel = channel.map_or("NULL".to_owned(), |c| format!("'{c}'"));
                            format!("({id}, {sale}, {promotion}, {channel})")
                        })
                        .collect()
                )
            ));
        } else if self.bridge {
            setup.push(
                "CREATE TABLE sale_promotions (link_id BIGINT, sale_id BIGINT, promotion_id BIGINT)"
                    .to_owned(),
            );
            setup.push(format!(
                "INSERT INTO sale_promotions VALUES {}",
                rows(
                    SALE_PROMOTIONS
                        .iter()
                        .map(|(id, sale, promotion)| format!("({id}, {sale}, {promotion})"))
                        .collect()
                )
            ));
        }
        if self.bridge {
            keys.push(("sale_promotions", "link_id"));
            links.push(link(("sale_promotions", "sale_id"), ("sales", "sale_id")));
            links.push(link(
                ("sale_promotions", "promotion_id"),
                ("promotions", "promotion_id"),
            ));
        }
        given.input.setup = Some(setup);
        given.input.pql = self.query.clone();
        given.input.materialize.max_groups = max_groups.map(|m| case::Written(m.into()));
        given.input.materialize.num_neighbors = self.neighbors.map(|n| case::AsWritten(n.into()));
        if let Some((table, column)) = self.categorical {
            given.input.edits = Some(vec![case::Edit::SetStype {
                table: case::Name(table.into()),
                column: case::Name(column.into()),
                stype: case::Name("categorical".into()),
            }]);
        }
        let core = given.core.as_mut().unwrap();
        let primary_keys: serde_json::Map<String, Value> = keys
            .iter()
            .map(|(table, key)| ((*table).to_owned(), json!({"value": [key]})))
            .collect();
        core.describe_source.as_mut().unwrap().source = json!({
            "tables": [],
            "primary_keys": primary_keys,
            "time_columns": match self.dated {
                true => json!({
                    "sales": {"value": ["sold_at", "paid_at"]},
                    "promotions": {"value": "starts"},
                    "returns": {"value": "returned_at"}
                }),
                false => json!({"sales": {"value": "sold_at"}}),
            },
            "relationships": links
        });
        let keys: Vec<Option<i64>> = self.rows.iter().map(|r| r.0).collect();
        let unkeyed =
            keys.contains(&None) || (1..keys.len()).any(|at| keys[..at].contains(&keys[at]));
        core.describe_source.as_mut().unwrap().check_keys = !unkeyed;
        let materialize = core.materialize.as_mut().unwrap();
        materialize.anchor_time =
            json!({"t": "ts", "v": anchor_ns.to_string(), "unit": "ns", "zone": null});
        match self.index.as_any().downcast_ref::<StringArray>() {
            Some(values) => {
                materialize.indices = values
                    .iter()
                    .map(|v| json!({"t": "utf8", "v": v.unwrap()}))
                    .collect();
            }
            None => {
                materialize.indices = Vec::new();
                materialize.tuples = Some(Arc::clone(&self.index));
            }
        }
        core.predict = None;
        given.until = case::Until::Materialize;
        given
    }

    /// The materialize call of this query at `anchor_ns` over frames: its
    /// options travel in the call's values.
    fn call(&self, anchor_ns: i64) -> Value {
        json!({"candidate_prediction": null, "query": self.query, "candidates": null,
            "anchor_time": {"t": "ts", "v": anchor_ns.to_string(), "unit": "ns", "zone": null},
            "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
            "most_parts": null})
    }

    /// A materialize of this query at `anchor_ns` on each of `sources`
    /// (`frames`, `duckdb`, `sqlite`, `memory`, and `memory_full`, the
    /// memory provider answering the group in full). Also, the run
    /// building a group's membership rows itself: from one scan of the
    /// membership relation, keys left uncounted (`duckdb_stage1`,
    /// `sqlite_stage1`), or from its own reads of the tables, DuckDB
    /// declaring no membership relation (`duckdb_own_reads`).
    pub fn runs(&self, anchor_ns: i64, sources: &[&'static str]) -> Vec<Run> {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        sources
            .iter()
            .map(|&source| {
                let given = self.case(anchor_ns, None);
                let observed = match source {
                    "frames" => {
                        let (mut steps, warnings) = frames::steps_given(
                            graph(
                                self.bridge,
                                self.dated,
                                &self.paid,
                                &self.rows,
                                &self.starts,
                                self.channels.as_deref(),
                                self.sold,
                                self.categorical,
                            ),
                            &self.call(anchor_ns),
                            &self.index(),
                            self.values(None).as_ref(),
                        );
                        return Run {
                            source,
                            payload: steps.remove(0),
                            steps,
                            warnings,
                            fetches: Vec::new(),
                            driver: None,
                        };
                    }
                    "duckdb" => host::run(&given, &bases),
                    "sqlite" => host::run_sqlite(&given, &bases, &repository()),
                    "memory" => host::run_memory(&given, &bases, &layer::root()),
                    "memory_full" => host::run_memory_over(
                        &given,
                        &crate::groups::grouping_source(&given, &bases),
                        &layer::root(),
                    ),
                    "duckdb_stage1" => host::run(&keys_unchecked(given), &bases),
                    "sqlite_stage1" => {
                        host::run_sqlite(&keys_unchecked(given), &bases, &repository())
                    }
                    "duckdb_own_reads" => host::run_declaring(&given, &bases, &no_memberships()),
                    other => panic!("no source {other}"),
                }
                .unwrap();
                let materialized = observed
                    .materialized
                    .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
                Run {
                    source,
                    payload: materialized["payload"].clone(),
                    steps: observed.forecast,
                    warnings: observed.warnings,
                    fetches: observed.fetches,
                    driver: observed.driver,
                }
            })
            .collect()
    }

    /// This query refused at the anchor on the source `source` (`duckdb`,
    /// `sqlite`, `memory` or `memory_full`), beside a run of it that only
    /// describes the source ([`Refused`]).
    pub fn refused_on(&self, source: &'static str) -> Refused {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        let run = |given: &Case| {
            match source {
                "duckdb" => host::run(given, &bases),
                "sqlite" => host::run_sqlite(given, &bases, &repository()),
                "memory" => host::run_memory(given, &bases, &layer::root()),
                "memory_full" => host::run_memory_over(
                    given,
                    &crate::groups::grouping_source(given, &bases),
                    &layer::root(),
                ),
                other => panic!("no source {other}"),
            }
            .unwrap()
        };
        let mut given = self.case(ANCHOR_NS, None);
        let refused = run(&given);
        given.until = case::Until::FromSource;
        let described = run(&given);
        let host::Answer::Error { code, fields, .. } = refused.answer else {
            panic!("{source}: not refused: {:?}", refused.answer)
        };
        Refused {
            code,
            fields: json!(fields),
            reads: refused.fetches,
            described: described.fetches,
        }
    }

    /// The refusal of this query at the anchor on each of `sources`, as
    /// `(source, refusal reason, fields)`, `max_groups` where given.
    pub fn refusals(
        &self,
        sources: &[&'static str],
        max_groups: Option<&str>,
    ) -> Vec<(&'static str, Option<String>, Value)> {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        sources
            .iter()
            .map(|&source| {
                let given = self.case(ANCHOR_NS, max_groups);
                let observed = match source {
                    "frames" => {
                        let values = self.values(max_groups);
                        let refused = frames::refusal_given(
                            graph(
                                self.bridge,
                                self.dated,
                                &self.paid,
                                &self.rows,
                                &self.starts,
                                self.channels.as_deref(),
                                self.sold,
                                self.categorical,
                            ),
                            &self.call(ANCHOR_NS),
                            &self.index(),
                            values.as_ref(),
                        );
                        let reason = refused.refusal_reason.map(|r| {
                            serde_json::to_value(r)
                                .unwrap()
                                .as_str()
                                .unwrap()
                                .to_owned()
                        });
                        let fields = refused
                            .fields
                            .iter()
                            .map(|(name, detail)| (name.clone(), json!(shown(detail))))
                            .collect::<serde_json::Map<_, _>>();
                        return (source, reason, Value::Object(fields));
                    }
                    "duckdb" => host::run(&given, &bases),
                    "sqlite" => host::run_sqlite(&given, &bases, &repository()),
                    "memory" => host::run_memory(&given, &bases, &layer::root()),
                    "memory_full" => host::run_memory_over(
                        &given,
                        &crate::groups::grouping_source(&given, &bases),
                        &layer::root(),
                    ),
                    other => panic!("no source {other}"),
                }
                .unwrap();
                let host::Answer::Error {
                    fields,
                    refusal_reason,
                    ..
                } = observed.answer
                else {
                    panic!("{source}: not refused: {:?}", observed.answer)
                };
                (source, refusal_reason, json!(fields))
            })
            .collect()
    }
}

/// A query refused on a source ([`Asked::refused_on`]): the refusal's code
/// and text fields, the requests the refused run read with, and the ones a
/// run describing the source alone reads with.
pub struct Refused {
    pub code: String,
    pub fields: Value,
    pub reads: Vec<Value>,
    pub described: Vec<Value>,
}

/// `given` with its tables' keys left uncounted: a source then serves no
/// group's membership rows, and the run holds them from one scan.
fn keys_unchecked(mut given: Case) -> Case {
    given
        .core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap()
        .check_keys = false;
    given
}

/// What the DuckDB provider declares, but no membership relation: the run
/// builds a group's membership rows from its own reads of the tables.
fn no_memberships() -> sdm_contract::data::ProviderCapabilities {
    let mut declared = sdm_testkit::sql_source::SqlSource::of("duckdb")
        .provider()
        .unwrap()
        .capabilities;
    declared.group_memberships = false;
    declared.group_member_reads = false;
    declared
}

/// A refusal's field as a source's run records it: a text as it is, a
/// number as its digits.
fn shown(detail: &sdm_contract::Detail) -> String {
    match detail {
        sdm_contract::Detail::Scalar(sdm_contract::Scalar::Utf8(text)) => text.clone(),
        sdm_contract::Detail::Scalar(sdm_contract::Scalar::UInt64(n)) => n.to_string(),
        other => format!("{other:?}"),
    }
}

/// The labels operation's rows for `query` at `anchor_ns` over the shop's
/// frames, the bridge where asked.
pub fn labels(query: &str, bridge: bool, anchor_ns: i64) -> RecordBatch {
    let call = json!({"query": query, "size": 10, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": anchor_ns.to_string(), "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    frames::labels(
        graph(
            bridge,
            false,
            &PAID,
            &sales(),
            &STARTS,
            None,
            "TIMESTAMP",
            None,
        ),
        &call,
    )
}

/// The shop as a frame graph, the bridge where asked, dated where asked
/// ([`Asked::dated`]), its sales paid on `paid` and their day sold stored
/// as `sold` ([`Asked::sold_as`]).
#[allow(
    clippy::too_many_arguments,
    reason = "each a way the shop is held: its rows, dates, links and types"
)]
fn graph(
    bridge: bool,
    dated: bool,
    paid: &[i64],
    rows: &[Row],
    starts: &[i64],
    channels: Option<&[Link]>,
    sold: &str,
    categorical: Option<(&str, &str)>,
) -> sdm_host::Attachment {
    shop(bridge, dated, paid, rows, starts, channels, sold).graph(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            if let Some((name, column)) = categorical
                && table["name"] == name
            {
                for held in table["columns"].as_array_mut().unwrap() {
                    if held["name"] == column {
                        held["stype"] = json!("categorical");
                    }
                }
            }
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" => ("customer_id", None),
                "promotions" => ("promotion_id", dated.then_some("starts")),
                "sale_promotions" => ("link_id", None),
                "returns" => ("return_id", Some("returned_at")),
                _ => ("sale_id", Some("sold_at")),
            };
            table["primary_key"] = json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
            if dated && key == "sale_id" {
                table["later_time_columns"] = json!(["paid_at"]);
            }
        }
        let mut links = vec![
            link(("sales", "customer_id"), ("customers", "customer_id")),
            link(("sales", "promotion_id"), ("promotions", "promotion_id")),
        ];
        if dated {
            links.push(link(("returns", "sale_id"), ("sales", "sale_id")));
        }
        if bridge {
            links.push(link(("sale_promotions", "sale_id"), ("sales", "sale_id")));
            links.push(link(
                ("sale_promotions", "promotion_id"),
                ("promotions", "promotion_id"),
            ));
        }
        schema["links"] = json!(links);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = json!([]);
        }
    })
}

/// A link from `child`'s column to `parent`'s, each `(table, column)`.
fn link(child: (&str, &str), parent: (&str, &str)) -> Value {
    json!([
        {"table": child.0, "column": child.1},
        {"table": parent.0, "column": parent.1}
    ])
}

/// The shop's rows as frames, the bridge where asked, dated where asked,
/// its sales paid on `paid`, a sale past them paid on its day sold, as a
/// source's are; the day sold a date where `sold` is `DATE`.
fn shop(
    bridge: bool,
    dated: bool,
    paid: &[i64],
    rows: &[Row],
    starts: &[i64],
    channels: Option<&[Link]>,
    sold: &str,
) -> Frames {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let texts = |values: Vec<&str>| Arc::new(StringArray::from(values)) as ArrayRef;
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let int = |name: &str| Field::new(name, DataType::Int64, true);
    let time = |name: &str| Field::new(name, DataType::Timestamp(TimeUnit::Nanosecond, None), true);
    let days = |days: Vec<i64>| {
        Arc::new(TimestampNanosecondArray::from(
            days.into_iter()
                .map(|d| ANCHOR_NS + d * DAY_NS)
                .collect::<Vec<_>>(),
        )) as ArrayRef
    };
    // A table's batch, with the dated shop's further date where it is
    // dated.
    let dated_batch =
        |mut fields: Vec<Field>, mut columns: Vec<ArrayRef>, date: &str, at: &[i64]| {
            if dated {
                fields.push(time(date));
                columns.push(days(at.to_vec()));
            }
            batch(fields, columns)
        };
    let customers = batch(
        vec![
            int("customer_id"),
            Field::new("gender", DataType::Utf8, true),
        ],
        vec![
            ints(CUSTOMERS.iter().map(|c| c.0).collect()),
            texts(CUSTOMERS.iter().map(|c| c.1).collect()),
        ],
    );
    let promotions = dated_batch(
        vec![
            int("promotion_id"),
            Field::new("name", DataType::Utf8, true),
        ],
        vec![
            ints(PROMOTIONS.iter().map(|p| p.0).collect()),
            texts(PROMOTIONS.iter().map(|p| p.1).collect()),
        ],
        "starts",
        starts,
    );
    let (sold_field, sold_days): (Field, ArrayRef) = match sold {
        "DATE" => (
            Field::new("sold_at", DataType::Date32, true),
            Arc::new(Date32Array::from(
                rows.iter()
                    .map(|s| {
                        s.4.map(|d| i32::try_from((ANCHOR_NS + d * DAY_NS) / DAY_NS).unwrap())
                    })
                    .collect::<Vec<_>>(),
            )),
        ),
        _ => (
            time("sold_at"),
            Arc::new(TimestampNanosecondArray::from(
                rows.iter()
                    .map(|s| s.4.map(|d| ANCHOR_NS + d * DAY_NS))
                    .collect::<Vec<_>>(),
            )),
        ),
    };
    let paid: Vec<i64> = rows
        .iter()
        .enumerate()
        .map(|(at, s)| paid.get(at).copied().or(s.4).unwrap_or(0))
        .collect();
    let sales = dated_batch(
        vec![
            int("sale_id"),
            int("customer_id"),
            int("promotion_id"),
            Field::new("amount", DataType::Float64, true),
            sold_field,
        ],
        vec![
            Arc::new(Int64Array::from(
                rows.iter().map(|s| s.0).collect::<Vec<_>>(),
            )),
            ints(rows.iter().map(|s| s.1).collect()),
            Arc::new(Int64Array::from(
                rows.iter().map(|s| s.2).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|s| s.3).collect::<Vec<_>>(),
            )),
            sold_days,
        ],
        "paid_at",
        &paid,
    );
    let mut tables = vec![
        ("customers", customers),
        ("promotions", promotions),
        ("sales", sales),
    ];
    if dated {
        tables.push((
            "returns",
            batch(
                vec![int("return_id"), int("sale_id"), time("returned_at")],
                vec![
                    ints(RETURNS.iter().map(|r| r.0).collect()),
                    ints(RETURNS.iter().map(|r| r.1).collect()),
                    days(RETURNS.iter().map(|r| r.2).collect()),
                ],
            ),
        ));
    }
    if let (true, Some(channels)) = (bridge, channels) {
        tables.push((
            "sale_promotions",
            batch(
                vec![
                    int("link_id"),
                    int("sale_id"),
                    int("promotion_id"),
                    Field::new("channel", DataType::Utf8, true),
                ],
                vec![
                    ints(channels.iter().map(|l| l.0).collect()),
                    ints(channels.iter().map(|l| l.1).collect()),
                    ints(channels.iter().map(|l| l.2).collect()),
                    Arc::new(StringArray::from(
                        channels.iter().map(|l| l.3).collect::<Vec<_>>(),
                    )),
                ],
            ),
        ));
    } else if bridge {
        tables.push((
            "sale_promotions",
            batch(
                vec![int("link_id"), int("sale_id"), int("promotion_id")],
                vec![
                    ints(SALE_PROMOTIONS.iter().map(|l| l.0).collect()),
                    ints(SALE_PROMOTIONS.iter().map(|l| l.1).collect()),
                    ints(SALE_PROMOTIONS.iter().map(|l| l.2).collect()),
                ],
            ),
        ));
    }
    Frames::new(tables)
}

/// A payload of a group across tables, read back by the shop's tables:
/// each row of a related table with its example's anchor day; a group as
/// its parts' values, `F 1`; a sale as its amount; a time as its day.
pub struct Read<'p> {
    payload: &'p Value,
    groups: String,
    members: String,
    /// The group table's columns holding each part, in order.
    parts: Vec<String>,
}

impl<'p> Read<'p> {
    /// `payload`, a group of `parts`, `(table, column)` in the order
    /// written, read back by its group's tables.
    pub fn of(payload: &'p Value, parts: &[(String, String)]) -> Read<'p> {
        Read {
            payload,
            groups: names::group_table(parts),
            members: names::member_table(parts),
            parts: names::group_key_parts(parts)
                .iter()
                .map(|part| names::group_attribute(part))
                .collect(),
        }
    }
}

impl Read<'_> {
    /// The rows of `table` in the payload's `half`, each as its columns'
    /// cells by name, with its example's anchor day; none where the half
    /// sends no such table.
    fn rows(&self, half: &str, table: &str) -> Vec<(String, BTreeMap<String, Value>)> {
        let examples = &self.payload[half]["instance_table"];
        let anchors: BTreeMap<String, String> = cells(examples)
            .into_iter()
            .map(|row| {
                let anchor = row["__kumo_anchor_time"].as_str().unwrap()[..10].to_owned();
                (text(&row["instance_id"]), anchor)
            })
            .collect();
        let related = &self.payload[half]["related_tables"][table];
        if related.is_null() {
            return Vec::new();
        }
        cells(related)
            .into_iter()
            .map(|row| (anchors[&text(&row["instance_id"])].clone(), row))
            .collect()
    }

    /// The column `table` is keyed by in the payload, beside `instance_id`.
    fn key(&self, table: &str) -> String {
        let key = &self.payload["schema"]["related_tables"][table]["primary_key"];
        key[1].as_str().unwrap().to_owned()
    }

    /// Each group sent in the payload's `half`, by its example and key.
    fn shown_groups(&self, half: &str) -> BTreeMap<(String, String), String> {
        let key = self.key(&self.groups);
        self.rows(half, &self.groups)
            .into_iter()
            .map(|(_, row)| {
                let parts: Vec<String> = self.parts.iter().map(|p| text(&row[p])).collect();
                (
                    (text(&row["instance_id"]), text(&row[&key])),
                    parts.join(" "),
                )
            })
            .collect()
    }

    /// The group rows sent in the payload's `half`, as `(anchor day,
    /// group)`, sorted.
    pub fn groups(&self, half: &str) -> Vec<(String, String)> {
        let mut groups: Vec<(String, String)> = self
            .rows(half, &self.groups)
            .into_iter()
            .map(|(anchor, row)| {
                let parts: Vec<String> = self.parts.iter().map(|p| text(&row[p])).collect();
                (anchor, parts.join(" "))
            })
            .collect();
        groups.sort();
        groups
    }

    /// The context examples, as `(group, anchor day, label)`, sorted.
    pub fn labels(&self) -> Vec<(String, String, f64)> {
        let shown = self.shown_groups("context");
        let by_key: BTreeMap<&String, &String> = shown.iter().map(|((_, k), g)| (k, g)).collect();
        let mut labels: Vec<(String, String, f64)> = context_labels(self.payload)
            .into_iter()
            .map(|(key, day, label)| (by_key[&key].clone(), day, label))
            .collect();
        labels.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
        labels
    }

    /// The sales sent in the payload's `half`, as `(anchor day, amount,
    /// day sold)`, sorted.
    pub fn sales(&self, half: &str) -> Vec<(String, String, String)> {
        let mut sales: Vec<(String, String, String)> = self
            .rows(half, "sales")
            .into_iter()
            .map(|(anchor, row)| (anchor, text(&row["amount"]), day(&row["sold_at"])))
            .collect();
        sales.sort();
        sales
    }

    /// Every row sent for the example of `group` at the day `anchor` in the
    /// payload's `half`, as `(table, its cells by column as JSON)`, the
    /// example's id left out, sorted: what the model sees of it.
    pub fn input(&self, half: &str, group: &str, anchor: &str) -> Vec<(String, String)> {
        let groups = self.shown_groups(half);
        let example = cells(&self.payload[half]["instance_table"])
            .into_iter()
            .find(|row| {
                let shown =
                    &groups[&(text(&row["instance_id"]), text(&row["__kumo_entity_ref_0"]))];
                shown == group && day(&row["__kumo_anchor_time"]) == anchor
            })
            .map(|row| row["instance_id"].clone())
            .unwrap_or_else(|| panic!("no example of {group} at {anchor}"));
        let tables = self.payload[half]["related_tables"].as_object().unwrap();
        let mut rows: Vec<(String, String)> = tables
            .iter()
            .flat_map(|(table, related)| {
                cells(related)
                    .into_iter()
                    .filter(|row| row["instance_id"] == example)
                    .map(|mut row| {
                        row.remove("instance_id");
                        (table.clone(), serde_json::to_string(&row).unwrap())
                    })
            })
            .collect();
        rows.sort();
        rows
    }

    /// The sales sent in the payload's `half` of the dated shop, as
    /// `(anchor day, amount, day paid)`, the day paid none where it is
    /// blank, sorted.
    pub fn paid(&self, half: &str) -> Vec<(String, String, Option<String>)> {
        let mut sales: Vec<(String, String, Option<String>)> = self
            .rows(half, "sales")
            .into_iter()
            .map(|(anchor, row)| {
                let paid = (!row["paid_at"].is_null()).then(|| day(&row["paid_at"]));
                (anchor, text(&row["amount"]), paid)
            })
            .collect();
        sales.sort();
        sales
    }

    /// The membership rows sent in the payload's `half`, as `(anchor day,
    /// the example's group, the row's group, amount of the sale it links,
    /// day it is dated)`, sorted: each link read as the payload writes it,
    /// the key of the row it names in the same example; the row's group
    /// `-` where its link is blank, its group not sent with the example.
    pub fn members(&self, half: &str) -> Vec<(String, String, String, String, String)> {
        let groups = self.shown_groups(half);
        let examples: BTreeMap<String, String> = cells(&self.payload[half]["instance_table"])
            .into_iter()
            .map(|row| {
                let example = text(&row["instance_id"]);
                let group = groups[&(example.clone(), text(&row["__kumo_entity_ref_0"]))].clone();
                (example, group)
            })
            .collect();
        let sales_key = self.key("sales");
        let sales: BTreeMap<(String, String), String> = self
            .rows(half, "sales")
            .into_iter()
            .map(|(_, row)| {
                (
                    (text(&row["instance_id"]), text(&row[&sales_key])),
                    text(&row["amount"]),
                )
            })
            .collect();
        let mut members: Vec<(String, String, String, String, String)> = self
            .rows(half, &self.members)
            .into_iter()
            .map(|(anchor, row)| {
                let example = text(&row["instance_id"]);
                let group = &row[names::MEMBER_GROUP];
                let sale = &row[names::MEMBER_ROW];
                let group = match group.is_null() {
                    true => "-".to_owned(),
                    false => groups[&(example.clone(), text(group))].clone(),
                };
                (
                    anchor,
                    examples[&example].clone(),
                    group,
                    sales[&(example, text(sale))].clone(),
                    day(&row[&self.date()]),
                )
            })
            .collect();
        members.sort();
        members
    }

    /// The payload as frames and every source send it alike: the request
    /// but its halves and the keys a source numbers itself
    /// (`client_generated_keys`); each related table's columns but its own
    /// key, which frames send as held and a source as a row number; the
    /// links between tables; and each half's examples ([`Read::examples`]).
    pub fn alike(&self) -> Value {
        let schema = &self.payload["schema"];
        let tables: serde_json::Map<String, Value> = schema["related_tables"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, table)| {
                let mut columns = table["columns"].as_object().unwrap().clone();
                columns.retain(|column, _| table["primary_key"][1] != column.as_str());
                (name.clone(), Value::Object(columns))
            })
            .collect();
        let mut links: Vec<(String, String, String)> = schema["relationships"]
            .as_array()
            .unwrap()
            .iter()
            .map(|link| {
                let named = |field: &Value| field.as_str().unwrap_or("").to_owned();
                (
                    named(&link["source_table"]),
                    named(&link["source_columns"][0]),
                    named(&link["target_table"]),
                )
            })
            .collect();
        links.sort();
        let mut request = self.payload.as_object().unwrap().clone();
        for part in ["schema", "context", "predict", "client_generated_keys"] {
            request.remove(part);
        }
        json!({
            "request": request,
            "examples": schema["instance_table"],
            "tables": tables,
            "links": links,
            "context": self.examples("context"),
            "predict": self.examples("predict"),
        })
    }

    /// Each example of the payload's `half`, in order: its row but its id,
    /// and each table's rows sent with it ([`Read::seen`]), sorted.
    pub fn examples(&self, half: &str) -> Vec<(Value, BTreeMap<String, Vec<String>>)> {
        let sent = &self.payload[half];
        let tables: BTreeMap<String, Vec<BTreeMap<String, Value>>> = sent["related_tables"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, table)| (name.clone(), cells(table)))
            .collect();
        cells(&sent["instance_table"])
            .into_iter()
            .map(|mut example| {
                let id = example.remove("instance_id").unwrap();
                let rows = tables
                    .iter()
                    .map(|(name, rows)| {
                        let mut seen: Vec<String> = rows
                            .iter()
                            .filter(|row| row["instance_id"] == id)
                            .map(|row| self.seen(&tables, name, row))
                            .collect();
                        seen.sort();
                        (name.clone(), seen)
                    })
                    .filter(|(_, seen)| !seen.is_empty())
                    .collect();
                (json!(example), rows)
            })
            .collect()
    }

    /// `row` of `table` as JSON text, as frames and sources send it alike:
    /// its own key left out but a group's, and each link in place of the
    /// row it names among the same example's rows of `tables`, read so in
    /// turn, null where it names none.
    fn seen(
        &self,
        tables: &BTreeMap<String, Vec<BTreeMap<String, Value>>>,
        table: &str,
        row: &BTreeMap<String, Value>,
    ) -> String {
        let schema = &self.payload["schema"];
        let key = |table: &str| schema["related_tables"][table]["primary_key"][1].clone();
        let mut seen = serde_json::Map::new();
        for (column, cell) in row {
            if column == "instance_id" || (key(table) == column.as_str() && table != self.groups) {
                continue;
            }
            let target = schema["relationships"]
                .as_array()
                .unwrap()
                .iter()
                .find(|link| link["source_table"] == table && link["source_columns"][0] == *column)
                .and_then(|link| link["target_table"].as_str());
            let value = match target {
                Some(target) => tables
                    .get(target)
                    .and_then(|rows| {
                        rows.iter().find(|named| {
                            named["instance_id"] == row["instance_id"]
                                && named.get(key(target).as_str().unwrap()) == Some(cell)
                        })
                    })
                    .map_or(Value::Null, |named| {
                        Value::String(self.seen(tables, target, named))
                    }),
                None => cell.clone(),
            };
            seen.insert(column.clone(), value);
        }
        Value::Object(seen).to_string()
    }

    /// Each value of a time column sent in the payload's `half` that is
    /// after its example's date, as `(anchor day, table, column, day)`:
    /// none where the example sees nothing from after its date.
    pub fn after_their_example(&self, half: &str) -> Vec<(String, String, String, String)> {
        let schema = &self.payload["schema"]["related_tables"];
        let examples: BTreeMap<String, String> = cells(&self.payload[half]["instance_table"])
            .into_iter()
            .map(|row| {
                let anchor = row["__kumo_anchor_time"].as_str().unwrap().to_owned();
                (text(&row["instance_id"]), anchor)
            })
            .collect();
        let mut after = Vec::new();
        for (table, sent) in self.payload[half]["related_tables"].as_object().unwrap() {
            for row in cells(sent) {
                let anchor = &examples[&text(&row["instance_id"])];
                for (column, cell) in &row {
                    let dated = schema[table]["columns"][column]["stype"] == "timestamp";
                    if let (true, Some(at)) = (dated, cell.as_str())
                        && at > anchor.as_str()
                    {
                        after.push((
                            anchor[..10].to_owned(),
                            table.clone(),
                            column.clone(),
                            at.to_owned(),
                        ));
                    }
                }
            }
        }
        after
    }

    /// How many membership rows the payload's `half` sends.
    pub fn member_count(&self, half: &str) -> usize {
        self.rows(half, &self.members).len()
    }

    /// The membership rows sent in the payload's `half`, as `(anchor day,
    /// the row's group, day it is dated)`, sorted: of any summed table.
    pub fn member_days(&self, half: &str) -> Vec<(String, String, String)> {
        let groups = self.shown_groups(half);
        let date = self.date();
        let mut members: Vec<(String, String, String)> = self
            .rows(half, &self.members)
            .into_iter()
            .map(|(anchor, row)| {
                let example = text(&row["instance_id"]);
                let group = groups[&(example, text(&row[names::MEMBER_GROUP]))].clone();
                (anchor, group, day(&row[&date]))
            })
            .collect();
        members.sort();
        members
    }

    /// The membership table's date column: the one column it sends that
    /// is no link, key or example.
    fn date(&self) -> String {
        let columns = &self.payload["schema"]["related_tables"][&self.members]["columns"];
        columns
            .as_object()
            .unwrap()
            .iter()
            .find(|(_, spec)| spec["stype"] == "timestamp")
            .map(|(name, _)| name.clone())
            .unwrap()
    }

    /// Each column of `table` as the payload's schema declares it, as
    /// `(name, dtype, stype)`, the stype `-` where none is declared,
    /// sorted.
    pub fn declared(&self, table: &str) -> Vec<(String, String, String)> {
        let columns = self.payload["schema"]["related_tables"][self.table(table)]["columns"]
            .as_object()
            .unwrap_or_else(|| panic!("no schema of {table}"));
        let mut found: Vec<(String, String, String)> = columns
            .iter()
            .map(|(name, spec)| {
                (
                    name.clone(),
                    spec["dtype"].as_str().unwrap().to_owned(),
                    spec["stype"].as_str().unwrap_or("-").to_owned(),
                )
            })
            .collect();
        found.sort();
        found
    }

    /// `groups` or `members` as the group's tables are named; any other
    /// table as it is.
    fn table<'n>(&'n self, table: &'n str) -> &'n str {
        match table {
            "groups" => &self.groups,
            "members" => &self.members,
            other => other,
        }
    }

    /// Each link the payload's schema declares from `table`, as `(source
    /// column, target table, target column)`, `groups` and `members` named
    /// so.
    pub fn links_from(&self, table: &str) -> Vec<(String, String, String)> {
        let source = self.table(table);
        let mut links: Vec<(String, String, String)> = self.payload["schema"]["relationships"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|link| link["source_table"] == source)
            .map(|link| {
                let target = link["target_table"].as_str().unwrap();
                let target = if target == self.groups {
                    "groups"
                } else if target == self.members {
                    "members"
                } else {
                    target
                };
                (
                    link["source_columns"][0].as_str().unwrap().to_owned(),
                    target.to_owned(),
                    link["target_columns"][0].as_str().unwrap().to_owned(),
                )
            })
            .collect();
        links.sort();
        links
    }

    /// The keys of the examples the payload's `half` predicts for, as the
    /// payload writes them.
    pub fn entities(&self, half: &str) -> Vec<Value> {
        cells(&self.payload[half]["instance_table"])
            .into_iter()
            .map(|row| row["__kumo_entity_ref_0"].clone())
            .collect()
    }
}

/// The rows of a payload table, each as its cells by column name.
fn cells(table: &Value) -> Vec<BTreeMap<String, Value>> {
    let columns: Vec<String> = table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap().to_owned())
        .collect();
    table["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            columns
                .iter()
                .cloned()
                .zip(row.as_array().unwrap().iter().cloned())
                .collect()
        })
        .collect()
}

/// A time a payload writes, as its day.
fn day(cell: &Value) -> String {
    cell.as_str().unwrap()[..10].to_owned()
}
