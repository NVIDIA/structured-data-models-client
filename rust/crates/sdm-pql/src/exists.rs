// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Where an entity filter tests a table many of whose rows one entity
//! reaches, which row it asks about (owner decision D5, 3 Dec).
//!
//! A comparison of such a table holds for an entity where some such row
//! meets it, `EXISTS o (...)` in SQL. Where comparisons of the same rows
//! (the same *key*: the table counted, along one path) are joined by
//! `AND`, one row meets them together: `orders.status = 'paid' AND
//! orders.amount > 100` holds for a customer one of whose orders is paid
//! and over 100, never for one with a paid order and another over 100.
//! The warning shows it as one count, `COUNT(orders.* WHERE (...) AND
//! (...), -INF, 0, days) > 0` (a column of a table the counted rows reach
//! up their links is read on them, so a store is met by the same order).
//!
//! Each existence is placed as narrowly as it can be (miniscoped), so the
//! reading never depends on the order or grouping of an `AND` or an `OR`
//! chain:
//!
//! - `OR` never shares a row: each branch is an existence of its own, so
//!   `customers.segment = 'vip' OR orders.status = 'paid'` keeps a VIP with
//!   no orders, whatever the order of the operands.
//! - A row is shared only within an `AND` group holding at least one
//!   comparison of the key outside any `NOT`. Within such a group a
//!   negated comparison of the key is read on the same row:
//!   `orders.amount > 100 AND NOT orders.status = 'paid'` is some order
//!   over 100 that is not paid. A comparison of the key under `NOT` with
//!   no such sibling is an existence of its own under the `NOT`:
//!   `NOT orders.status = 'paid'` keeps a customer with no paid order,
//!   `NOT (a AND b)` one none of whose orders meets both, and `NOT a AND
//!   NOT b` one with no order meeting `a` and none meeting `b`.
//! - A comparison of no key (of the entity's own row, or an aggregation)
//!   is one value for each entity and stays outside every existence; an
//!   `OR` mixing it with comparisons of the key inside an `AND` group is
//!   spread out as far as it must be: `a AND (b OR p)` is `EXISTS (a AND
//!   b) OR (p AND EXISTS a)`.
//! - Rows of another key are met by a row of their own: a chain across
//!   tables is never folded into one count.

/// `AND` or `OR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    And,
    Or,
}

/// A boolean condition over leaves `L`, each a comparison or any other
/// condition the caller reads whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Formula<L> {
    Leaf(L),
    Not(Box<Formula<L>>),
    Both(Op, Box<Formula<L>>, Box<Formula<L>>),
}

/// A condition with each of its existences placed: [`Scoped::Some`]
/// holds where some one row of the rows a key names meets its formula,
/// every leaf of which has that key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Scoped<L, K> {
    /// A leaf of no key, read as the caller reads it.
    Leaf(L),
    Some(K, Formula<L>),
    Not(Box<Scoped<L, K>>),
    Both(Op, Box<Scoped<L, K>>, Box<Scoped<L, K>>),
}

/// `formula` with every existence placed, `key` naming the rows each
/// leaf is a comparison of, where it is one of rows many of which one
/// entity reaches.
pub fn scope<L: Clone, K: Clone + Eq>(
    formula: &Formula<L>,
    key: &dyn Fn(&L) -> Option<K>,
) -> Scoped<L, K> {
    settle(lift(formula), key)
}

fn lift<L: Clone, K>(formula: &Formula<L>) -> Scoped<L, K> {
    match formula {
        Formula::Leaf(leaf) => Scoped::Leaf(leaf.clone()),
        Formula::Not(inner) => Scoped::Not(Box::new(lift(inner))),
        Formula::Both(op, left, right) => {
            Scoped::Both(*op, Box::new(lift(left)), Box::new(lift(right)))
        }
    }
}

/// `node` with the existences of its region, the leaves it reaches through
/// `AND` and `OR` alone, placed one key at a time, and those under each
/// `NOT` placed within it.
fn settle<L: Clone, K: Clone + Eq>(
    node: Scoped<L, K>,
    key: &dyn Fn(&L) -> Option<K>,
) -> Scoped<L, K> {
    if let Some(k) = first_key(&node, key) {
        // Each pass leaves no leaf of `k` in the region, so this ends.
        return settle(gather(node, &k, key), key);
    }
    match node {
        Scoped::Not(inner) => Scoped::Not(Box::new(settle(*inner, key))),
        Scoped::Both(op, left, right) => Scoped::Both(
            op,
            Box::new(settle(*left, key)),
            Box::new(settle(*right, key)),
        ),
        done => done,
    }
}

/// The key of the first leaf of `node`'s region that has one.
fn first_key<L, K>(node: &Scoped<L, K>, key: &dyn Fn(&L) -> Option<K>) -> Option<K> {
    match node {
        Scoped::Leaf(leaf) => key(leaf),
        Scoped::Both(_, left, right) => first_key(left, key).or_else(|| first_key(right, key)),
        Scoped::Not(_) | Scoped::Some(..) => None,
    }
}

/// Whether some leaf of `node`'s region, outside any `NOT`, has key `k`.
fn has<L, K: Eq>(node: &Scoped<L, K>, k: &K, key: &dyn Fn(&L) -> Option<K>) -> bool {
    match node {
        Scoped::Leaf(leaf) => key(leaf).as_ref() == Some(k),
        Scoped::Both(_, left, right) => has(left, k, key) || has(right, k, key),
        Scoped::Not(_) | Scoped::Some(..) => false,
    }
}

/// Whether some leaf of `node`, under `NOT` or not, has key `k`.
fn mentions<L, K: Eq>(node: &Scoped<L, K>, k: &K, key: &dyn Fn(&L) -> Option<K>) -> bool {
    match node {
        Scoped::Leaf(leaf) => key(leaf).as_ref() == Some(k),
        Scoped::Both(_, left, right) => mentions(left, k, key) || mentions(right, k, key),
        Scoped::Not(inner) => mentions(inner, k, key),
        Scoped::Some(..) => false,
    }
}

/// `node` as a formula, where every leaf of it has key `k`.
fn pure<L: Clone, K: Eq>(
    node: &Scoped<L, K>,
    k: &K,
    key: &dyn Fn(&L) -> Option<K>,
) -> Option<Formula<L>> {
    match node {
        Scoped::Leaf(leaf) if key(leaf).as_ref() == Some(k) => Some(Formula::Leaf(leaf.clone())),
        Scoped::Not(inner) => Some(Formula::Not(Box::new(pure(inner, k, key)?))),
        Scoped::Both(op, left, right) => Some(Formula::Both(
            *op,
            Box::new(pure(left, k, key)?),
            Box::new(pure(right, k, key)?),
        )),
        _ => None,
    }
}

/// `node` with an existence of key `k` for each `AND` group of its region
/// holding a comparison of `k` outside any `NOT`, and for each such
/// comparison alone; each branch of an `OR` apart.
fn gather<L: Clone, K: Clone + Eq>(
    node: Scoped<L, K>,
    k: &K,
    key: &dyn Fn(&L) -> Option<K>,
) -> Scoped<L, K> {
    if !has(&node, k, key) {
        return node;
    }
    match node {
        Scoped::Leaf(leaf) => Scoped::Some(k.clone(), Formula::Leaf(leaf)),
        Scoped::Both(Op::Or, left, right) => Scoped::Both(
            Op::Or,
            Box::new(gather(*left, k, key)),
            Box::new(gather(*right, k, key)),
        ),
        Scoped::Both(Op::And, left, right) => {
            let whole = Scoped::Both(Op::And, left, right);
            let mut parts = Vec::new();
            conjuncts(whole.clone(), &mut parts);
            conjunction(parts, k, key).unwrap_or(whole)
        }
        other => other,
    }
}

/// The operands of a chain of `AND`s, in order.
fn conjuncts<L, K>(node: Scoped<L, K>, into: &mut Vec<Scoped<L, K>>) {
    match node {
        Scoped::Both(Op::And, left, right) => {
            conjuncts(*left, into);
            conjuncts(*right, into);
        }
        other => into.push(other),
    }
}

/// `parts`, the operands of an `AND` group some of which compares `k`
/// outside any `NOT`, with one row of `k` meeting every part that
/// compares `k` alone. None where `parts` is empty.
fn conjunction<L: Clone, K: Clone + Eq>(
    mut parts: Vec<Scoped<L, K>>,
    k: &K,
    key: &dyn Fn(&L) -> Option<K>,
) -> Option<Scoped<L, K>> {
    // A part comparing `k` beside anything else: a `NOT` of one is pushed
    // inward (`NOT (a AND p)` is `NOT a OR NOT p`), and an `OR` spread
    // over the rest (`(a OR p) AND c` is `(a AND c) OR (p AND c)`), so
    // that each comparison of `k` meets the row the group shares.
    let mixed = parts
        .iter()
        .position(|p| mentions(p, k, key) && pure(p, k, key).is_none());
    if let Some(at) = mixed {
        match parts.remove(at) {
            Scoped::Both(Op::Or, a, b) => {
                let with = |part: Scoped<L, K>| {
                    let mut all = parts.clone();
                    all.insert(at, part);
                    and_all(all).map(|all| gather(all, k, key))
                };
                return Some(Scoped::Both(
                    Op::Or,
                    Box::new(with(*a)?),
                    Box::new(with(*b)?),
                ));
            }
            Scoped::Not(inner) => {
                let mut pushed = Vec::new();
                conjuncts(negated(*inner), &mut pushed);
                for (i, part) in pushed.into_iter().enumerate() {
                    parts.insert(at + i, part);
                }
                return and_all(parts).map(|all| gather(all, k, key));
            }
            // Never so: an `AND` is flattened and a leaf or an existence
            // is pure or compares no `k`.
            other => parts.insert(at, other),
        }
    }
    // The parts comparing `k` alone, one existence where the first stood.
    let mut together: Option<Formula<L>> = None;
    let mut first = None;
    let mut rest = Vec::new();
    for part in parts {
        match pure(&part, k, key) {
            Some(formula) => {
                first.get_or_insert(rest.len());
                together = Some(match together {
                    Some(so_far) => Formula::Both(Op::And, Box::new(so_far), Box::new(formula)),
                    None => formula,
                });
            }
            None => rest.push(part),
        }
    }
    if let (Some(at), Some(formula)) = (first, together) {
        rest.insert(at, Scoped::Some(k.clone(), formula));
    }
    and_all(rest)
}

/// `NOT node`, pushed one step inward by De Morgan's laws.
fn negated<L, K>(node: Scoped<L, K>) -> Scoped<L, K> {
    let not = |n: Box<Scoped<L, K>>| Box::new(Scoped::Not(n));
    match node {
        Scoped::Not(inner) => *inner,
        Scoped::Both(Op::And, a, b) => Scoped::Both(Op::Or, not(a), not(b)),
        Scoped::Both(Op::Or, a, b) => Scoped::Both(Op::And, not(a), not(b)),
        other => Scoped::Not(Box::new(other)),
    }
}

/// `parts` joined by `AND` from the left, as the query reads a chain.
fn and_all<L, K>(parts: Vec<Scoped<L, K>>) -> Option<Scoped<L, K>> {
    parts
        .into_iter()
        .reduce(|so_far, part| Scoped::Both(Op::And, Box::new(so_far), Box::new(part)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A leaf named by its text: `o.x` compares a column of `o`, of many
    /// rows; `c.x` the entity's own row.
    fn leaf(text: &'static str) -> Formula<&'static str> {
        Formula::Leaf(text)
    }

    fn and(a: Formula<&'static str>, b: Formula<&'static str>) -> Formula<&'static str> {
        Formula::Both(Op::And, Box::new(a), Box::new(b))
    }

    fn or(a: Formula<&'static str>, b: Formula<&'static str>) -> Formula<&'static str> {
        Formula::Both(Op::Or, Box::new(a), Box::new(b))
    }

    fn not(a: Formula<&'static str>) -> Formula<&'static str> {
        Formula::Not(Box::new(a))
    }

    /// `scoped` written out: `∃o(...)` for an existence.
    fn shown(scoped: &Scoped<&'static str, &'static str>) -> String {
        fn formula(f: &Formula<&'static str>) -> String {
            match f {
                Formula::Leaf(l) => (*l).to_owned(),
                Formula::Not(a) => format!("NOT {}", formula(a)),
                Formula::Both(op, a, b) => format!("({} {op:?} {})", formula(a), formula(b)),
            }
        }
        match scoped {
            Scoped::Leaf(l) => (*l).to_owned(),
            Scoped::Some(k, f) => format!("∃{k}{}", formula(f)),
            Scoped::Not(a) => format!("NOT {}", shown(a)),
            Scoped::Both(op, a, b) => format!("({} {op:?} {})", shown(a), shown(b)),
        }
    }

    fn scoped(f: &Formula<&'static str>) -> String {
        let key = |l: &&'static str| (!l.starts_with("c.")).then(|| &l[..1]);
        shown(&scope(f, &key))
    }

    #[test]
    fn comparisons_of_one_table_are_met_by_one_row() {
        assert_eq!(scoped(&and(leaf("o.a"), leaf("o.b"))), "∃o(o.a And o.b)");
        assert_eq!(
            scoped(&and(or(leaf("o.a"), leaf("o.b")), leaf("o.c"))),
            "∃o((o.a Or o.b) And o.c)"
        );
    }

    #[test]
    fn or_never_shares_a_row() {
        assert_eq!(scoped(&or(leaf("o.a"), leaf("o.b"))), "(∃oo.a Or ∃oo.b)");
        // A VIP with no orders is kept, whatever the order or grouping.
        let (v, a, b) = (|| leaf("c.v"), || leaf("o.a"), || leaf("o.b"));
        assert_eq!(scoped(&or(or(v(), a()), b())), "((c.v Or ∃oo.a) Or ∃oo.b)");
        assert_eq!(scoped(&or(v(), or(a(), b()))), "(c.v Or (∃oo.a Or ∃oo.b))");
        assert_eq!(scoped(&or(or(a(), b()), v())), "((∃oo.a Or ∃oo.b) Or c.v)");
        assert_eq!(
            scoped(&not(or(not(a()), leaf("o.w")))),
            "NOT (NOT ∃oo.a Or ∃oo.w)"
        );
    }

    #[test]
    fn not_bounds_an_existence() {
        assert_eq!(scoped(&not(leaf("o.a"))), "NOT ∃oo.a");
        assert_eq!(
            scoped(&not(and(leaf("o.a"), leaf("o.b")))),
            "NOT ∃o(o.a And o.b)"
        );
        assert_eq!(
            scoped(&and(not(leaf("o.a")), not(leaf("o.b")))),
            "(NOT ∃oo.a And NOT ∃oo.b)"
        );
        // Beside a comparison outside any NOT, a negated one is of the
        // same row.
        assert_eq!(
            scoped(&and(leaf("o.a"), not(leaf("o.b")))),
            "∃o(o.a And NOT o.b)"
        );
        assert_eq!(
            scoped(&and(not(and(leaf("o.b"), leaf("c.p"))), leaf("o.a"))),
            "(∃o(NOT o.b And o.a) Or (NOT c.p And ∃oo.a))"
        );
    }

    #[test]
    fn the_entity_s_own_row_moves_out_of_an_existence() {
        assert_eq!(scoped(&and(leaf("o.a"), leaf("c.p"))), "(∃oo.a And c.p)");
        // A chain whose comparisons of `o` are split by one of the row.
        assert_eq!(
            scoped(&and(and(leaf("o.a"), leaf("c.p")), leaf("o.b"))),
            "(∃o(o.a And o.b) And c.p)"
        );
        // EXISTS o (a AND (b OR p)) = EXISTS o (a AND b) OR (p AND EXISTS o a).
        assert_eq!(
            scoped(&and(leaf("o.a"), or(leaf("o.b"), leaf("c.p")))),
            "(∃o(o.a And o.b) Or (∃oo.a And c.p))"
        );
    }

    #[test]
    fn tables_counted_apart_are_met_apart() {
        assert_eq!(
            scoped(&and(and(leaf("o.a"), leaf("i.b")), leaf("o.c"))),
            "(∃o(o.a And o.c) And ∃ii.b)"
        );
        assert_eq!(
            scoped(&or(not(and(leaf("o.a"), leaf("o.b"))), leaf("c.p"))),
            "(NOT ∃o(o.a And o.b) Or c.p)"
        );
    }
}
