// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A group across tables answered in full by a source that holds its own
//! tables (`FOR EACH (customers.gender, promotions.promotion_id)`), as a
//! custom, non-SQL source answers it: the reference for one.
//!
//! A source declaring [`capabilities`] is named two relations no table of
//! it holds:
//! - the membership relation ([`Relation::membership`]): one row per
//!   distinct summed row's key, value of each part and summed row's date.
//!   Each part is followed from the summed row along its steps by inner
//!   joins (the step's `from` on the rows so far equal to its `to` on its
//!   table). Parts whose steps begin alike read their values on the same
//!   rows of those steps, paired row by row; parts sharing no first step
//!   combine every value with every value. A summed row whose key or date
//!   is null makes no row, and a combination missing a part's value is
//!   none. Its columns are named by the relation's `columns`, in order: the
//!   key's columns, each part, the date ([`membership_rows`]). A key or a
//!   step of several columns matches them in order;
//! - a grouped relation ([`Relation::group`]): one row per distinct
//!   combination of its sides' values, none of them null, with how many
//!   member rows hold it (`__kumo_rows`) and the earliest of their dates
//!   (`__kumo_first`) ([`grouped_rows`]).
//!
//! The source turns each relation into its rows, then answers every read of
//! it, a `scan`, `neighbors` or `lookup`, with the code that answers a
//! table's: the seeds, the window, `per_seed` and the order apply to these
//! rows as to any table's.

use super::*;
use sdm_contract::data::{Grouped, Membership, MembershipStep};

/// What the memory provider declares where it answers a group across
/// tables in full: its own ([`Memory::capabilities`]), with the membership
/// relation read as a table, its key and links of one column or several,
/// the groupings of one and of several columns, a time read through links
/// ([`Relation::derived_time`]), and the `is_null`, `any_of` and `all_of`
/// filters, with which the engine counts the rows of a part's table that
/// hold no value.
pub fn capabilities() -> ProviderCapabilities {
    use sdm_contract::data::FilterKind;
    ProviderCapabilities {
        group_memberships: true,
        group_member_reads: true,
        group_member_paths: true,
        grouped_relations: true,
        grouped_parts: true,
        derived_times: true,
        filters: [FilterKind::IsNull, FilterKind::AnyOf, FilterKind::AllOf]
            .into_iter()
            .collect(),
        ..Memory::capabilities()
    }
}

/// The membership rows `membership` names over `memory`'s tables, each
/// once, in the summed rows' order.
pub(super) fn membership_rows(
    memory: &Memory,
    membership: &Membership,
) -> Result<RecordBatch, ProviderError> {
    let timed = usize::from(membership.time.is_some());
    let key = membership.key.names();
    if membership.columns.len() != key.len() + membership.parts.len() + timed {
        return Err(not_read());
    }
    let summed = memory.rows(&membership.summed)?;
    let key = named(&summed, key)?;
    let date = membership
        .time
        .as_ref()
        .map(|time| column(&summed, time))
        .transpose()?;
    let paths = Node::grown(
        memory,
        summed.clone(),
        membership
            .parts
            .iter()
            .enumerate()
            .map(|(at, part)| (at, part.steps.as_slice(), part.column.as_str()))
            .collect(),
    )?;
    let mut values: Vec<Option<ArrayRef>> = vec![None; membership.parts.len()];
    paths.values(&mut values);
    // Each summed row once for each combination of the parts' values.
    let mut rows: Vec<u32> = Vec::new();
    let mut at: Vec<Vec<u32>> = vec![Vec::new(); membership.parts.len()];
    for row in 0..summed.num_rows() {
        if key.iter().any(|k| !k.is_valid(row)) || date.as_ref().is_some_and(|d| !d.is_valid(row)) {
            continue;
        }
        for mut combination in paths.combinations(position(row)?) {
            combination.sort_unstable();
            rows.push(position(row)?);
            for (part, held) in combination {
                at[part].push(held);
            }
        }
    }
    let mut arrays = key
        .iter()
        .map(|k| taken_array(k, &rows))
        .collect::<Result<Vec<_>, _>>()?;
    for (values, at) in values.iter().zip(&at) {
        arrays.push(taken_array(values.as_ref().ok_or_else(not_read)?, at)?);
    }
    if let Some(date) = &date {
        arrays.push(taken_array(date, &rows)?);
    }
    let fields: Vec<Field> = membership
        .columns
        .iter()
        .zip(&arrays)
        .map(|(name, array)| Field::new(name, array.data_type().clone(), true))
        .collect();
    let all = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).map_err(arrow_failed)?;
    // Each distinct row once, the first held.
    let mut seen = BTreeSet::new();
    let first: Vec<u32> = row_values(all.columns())?
        .into_iter()
        .enumerate()
        .filter(|(_, row)| seen.insert(row.clone()))
        .map(|(at, _)| position(at))
        .collect::<Result<_, _>>()?;
    taken(&all, &first)
}

/// One part to read from a table: its position among the parts, the steps
/// still to walk, and its column.
type Part<'m> = (usize, &'m [MembershipStep], &'m str);

/// The parts' paths from one table, walked as a tree: parts whose steps
/// begin alike (equal `from`, `table` and `to`) walk those steps once,
/// together, and read their values on the same rows; parts that part ways
/// combine every value of one with every value of the other.
struct Node {
    /// The parts read on this table's rows: each one's position among the
    /// parts, and its column.
    read: Vec<(usize, ArrayRef)>,
    /// Each step from here: the rows of its table each row here links to,
    /// an inner join on equal values, and where it leads.
    steps: Vec<(Vec<Vec<u32>>, Node)>,
}

impl Node {
    /// The paths of `parts` from `rows`, the rows of the table they start
    /// from, over `memory`'s tables.
    fn grown(
        memory: &Memory,
        rows: RecordBatch,
        parts: Vec<Part<'_>>,
    ) -> Result<Node, ProviderError> {
        let mut read = Vec::new();
        let mut onward: Vec<(&MembershipStep, Vec<Part<'_>>)> = Vec::new();
        for (part, steps, name) in parts {
            match steps.split_first() {
                None => read.push((part, column(&rows, name)?)),
                Some((step, rest)) => match onward.iter_mut().find(|(s, _)| *s == step) {
                    Some((_, held)) => held.push((part, rest, name)),
                    None => onward.push((step, vec![(part, rest, name)])),
                },
            }
        }
        let mut steps = Vec::with_capacity(onward.len());
        for (step, parts) in onward {
            let next = memory.rows(&step.table)?;
            let mut linked: Vec<Vec<u32>> = vec![Vec::new(); rows.num_rows()];
            let reached = named(&next, step.to.names())?;
            for (from, to) in pairs(&reached, &named(&rows, step.from.names())?)? {
                linked[from as usize].push(to);
            }
            steps.push((linked, Node::grown(memory, next, parts)?));
        }
        Ok(Node { read, steps })
    }

    /// Each part's column, at its position.
    fn values(&self, into: &mut [Option<ArrayRef>]) {
        for (part, values) in &self.read {
            into[*part] = Some(values.clone());
        }
        for (_, next) in &self.steps {
            next.values(into);
        }
    }

    /// Each combination of the parts' values reached from `row` of this
    /// table, as each part's position and the row holding its value: the
    /// parts read here on this row, which must hold each of their values;
    /// each step's parts on each row it links to; none where some part
    /// reaches no value.
    fn combinations(&self, row: u32) -> Vec<Vec<(usize, u32)>> {
        if self
            .read
            .iter()
            .any(|(_, values)| values.is_null(row as usize))
        {
            return Vec::new();
        }
        let mut combinations = vec![self.read.iter().map(|(part, _)| (*part, row)).collect()];
        for (linked, next) in &self.steps {
            let reached: Vec<Vec<(usize, u32)>> = linked[row as usize]
                .iter()
                .flat_map(|&at| next.combinations(at))
                .collect();
            combinations = combinations
                .into_iter()
                .flat_map(|held: Vec<(usize, u32)>| {
                    reached.iter().map(move |more| {
                        let mut held = held.clone();
                        held.extend(more.iter().copied());
                        held
                    })
                })
                .collect();
        }
        combinations
    }
}

/// The rows `group` names over `memory`'s relations: one per distinct
/// combination of the sides' values, none null, with its member rows
/// counted (up to `cutoff` by their time, where given) and the earliest
/// time of its rows, as the member side holds it; any order.
pub(super) fn grouped_rows(memory: &Memory, group: &Grouped) -> Result<RecordBatch, ProviderError> {
    let parts = group.parts.len().max(1);
    let floats: Vec<bool> = match group.parts.as_slice() {
        [] => vec![group.floats],
        several => several.iter().map(|part| part.floats).collect(),
    };
    let (keys, rest) = group.columns.split_at(parts.min(group.columns.len()));
    let [rows_name, rest @ ..] = rest else {
        return Err(not_read());
    };
    let timed = group.sides.iter().any(|side| side.columns.len() > parts);
    // Each side's rows holding a value of every part: those values, a
    // float's `-0.0` read as `0.0`, whether they are members, their time.
    let mut sides = Vec::with_capacity(group.sides.len());
    for side in &group.sides {
        if side.columns.len() < parts {
            return Err(not_read());
        }
        let rows = memory.rows(&side.table)?;
        let read = named(&rows, &side.columns[..parts])?;
        let held: Vec<u32> = present(&read)
            .into_iter()
            .enumerate()
            .filter(|(_, held)| *held)
            .map(|(at, _)| position(at))
            .collect::<Result<_, _>>()?;
        let values = read
            .iter()
            .zip(&floats)
            .map(|(array, floats)| match floats {
                true => taken_array(&compared(array), &held),
                false => taken_array(array, &held),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let time = match side.columns.get(parts) {
            Some(time) if timed => Some(taken_array(&column(&rows, time)?, &held)?),
            _ => None,
        };
        sides.push((values, side.members, time, held.len()));
    }
    let joined = |arrays: Vec<ArrayRef>| -> Result<ArrayRef, ProviderError> {
        let arrays: Vec<&dyn Array> = arrays.iter().map(|a| a.as_ref()).collect();
        arrow_select::concat::concat(&arrays).map_err(|_| not_read())
    };
    let values = (0..parts)
        .map(|part| joined(sides.iter().map(|side| side.0[part].clone()).collect()))
        .collect::<Result<Vec<_>, _>>()?;
    let members: Vec<bool> = sides
        .iter()
        .flat_map(|side| std::iter::repeat_n(side.1, side.3))
        .collect();
    // The times as the member side holds them, a side with none null.
    let held_type = sides
        .iter()
        .find_map(|side| side.2.as_ref())
        .map(|t| t.data_type().clone());
    let stored = match &held_type {
        Some(held_type) => Some(joined(
            sides
                .iter()
                .map(|side| match &side.2 {
                    Some(time) => time.clone(),
                    None => arrow_array::new_null_array(held_type, side.3),
                })
                .collect(),
        )?),
        None => None,
    };
    let times = match &stored {
        Some(stored) => wall_us(stored)?,
        None => vec![None; members.len()],
    };
    let cutoff = group.cutoff.map(|ns| ns.div_euclid(1_000));
    let mut groups: BTreeMap<OwnedRow, Counted> = BTreeMap::new();
    let mut order: Vec<OwnedRow> = Vec::new();
    for (at, combination) in row_values(&values)?.into_iter().enumerate() {
        let at = position(at)?;
        let entry = groups.entry(combination.clone()).or_insert_with(|| {
            order.push(combination);
            Counted {
                first: at,
                members: 0,
                earliest: None,
            }
        });
        let time = times[at as usize];
        let counted = members[at as usize]
            && match cutoff {
                Some(cutoff) if timed => time.is_some_and(|time| time <= cutoff),
                _ => true,
            };
        entry.members += i64::from(counted);
        if let Some(time) = time
            && entry.earliest.is_none_or(|(earliest, _)| time < earliest)
        {
            entry.earliest = Some((time, at));
        }
    }
    let firsts: Vec<u32> = order.iter().map(|g| groups[g].first).collect();
    let mut fields = Vec::new();
    let mut arrays = Vec::new();
    for (name, array) in keys.iter().zip(&values) {
        let array = taken_array(array, &firsts)?;
        fields.push(Field::new(name, array.data_type().clone(), true));
        arrays.push(array);
    }
    fields.push(Field::new(rows_name, DataType::Int64, false));
    arrays.push(Arc::new(Int64Array::from(
        order.iter().map(|g| groups[g].members).collect::<Vec<_>>(),
    )));
    if let (Some(first), Some(stored)) = (rest.first(), &stored) {
        let earliest: Vec<Option<u32>> = order
            .iter()
            .map(|g| groups[g].earliest.map(|(_, at)| at))
            .collect();
        let array = take(stored, &UInt32Array::from(earliest), None).map_err(arrow_failed)?;
        fields.push(Field::new(first, array.data_type().clone(), true));
        arrays.push(array);
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).map_err(arrow_failed)
}

/// One combination as a grouping counts it: its first row, its member rows
/// counted, and its earliest time with that time's row.
struct Counted {
    first: u32,
    members: i64,
    earliest: Option<(i64, u32)>,
}

/// The column `name` of `rows`.
fn column(rows: &RecordBatch, name: &str) -> Result<ArrayRef, ProviderError> {
    Ok(named(rows, std::slice::from_ref(&name.to_owned()))?.remove(0))
}

/// The values `at` of `array`, in that order.
fn taken_array(array: &ArrayRef, at: &[u32]) -> Result<ArrayRef, ProviderError> {
    take(array, &UInt32Array::from(at.to_vec()), None).map_err(arrow_failed)
}
