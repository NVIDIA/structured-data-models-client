// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Where an entity filter tests a table many of whose rows one entity
//! reaches, which row it asks about (owner decision D5, 3 Dec).
//!
//! A filter is read as SQL's `EXISTS` reads it: one row must meet the
//! whole condition. `orders.status = 'paid' AND orders.amount > 100` holds
//! for a customer some one of whose orders is paid and over 100, never for
//! one with a paid order and another over 100. The comparisons a boolean
//! expression makes of rows counted together, its *key*, are therefore
//! read as one existence over the whole expression (a column of a table
//! the counted rows reach up their links read on them), `COUNT(orders.* WHERE
//! <expression>, -INF, 0, days) > 0`, not as one count each.
//!
//! `NOT` bounds an existence: `NOT orders.status = 'paid'` holds for a
//! customer none of whose orders is paid (`!=` asks for some order not
//! paid), and `NOT (a AND b)` for one none of whose orders meets both.
//!
//! The rows of another table are met by a row of their own. A comparison
//! of no key (of the entity's own row, or an aggregation) is one value for
//! each entity, so it moves out of an existence unchanged: `EXISTS o (p AND a(o)) = p AND EXISTS o a(o)`, and
//! an existence distributes over `OR`. A condition mixing the two under
//! `AND` and `OR` is spread out only as far as it must be:
//! `a AND (b OR p)` is `EXISTS (a AND b) OR (p AND EXISTS a)`.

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

/// Whether some leaf of `node`'s region has key `k`.
fn has<L, K: Eq>(node: &Scoped<L, K>, k: &K, key: &dyn Fn(&L) -> Option<K>) -> bool {
    match node {
        Scoped::Leaf(leaf) => key(leaf).as_ref() == Some(k),
        Scoped::Both(_, left, right) => has(left, k, key) || has(right, k, key),
        Scoped::Not(_) | Scoped::Some(..) => false,
    }
}

/// `node` as a formula, where it is `AND` and `OR` of leaves of key `k`
/// alone.
fn pure<L: Clone, K: Eq>(
    node: &Scoped<L, K>,
    k: &K,
    key: &dyn Fn(&L) -> Option<K>,
) -> Option<Formula<L>> {
    match node {
        Scoped::Leaf(leaf) if key(leaf).as_ref() == Some(k) => Some(Formula::Leaf(leaf.clone())),
        Scoped::Both(op, left, right) => Some(Formula::Both(
            *op,
            Box::new(pure(left, k, key)?),
            Box::new(pure(right, k, key)?),
        )),
        _ => None,
    }
}

/// `node` with some row of key `k` meeting the comparisons of `k` in its
/// region, together wherever `AND` joins them.
fn gather<L: Clone, K: Clone + Eq>(
    node: Scoped<L, K>,
    k: &K,
    key: &dyn Fn(&L) -> Option<K>,
) -> Scoped<L, K> {
    if let Some(formula) = pure(&node, k, key) {
        return Scoped::Some(k.clone(), formula);
    }
    if !has(&node, k, key) {
        return node;
    }
    match node {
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

/// `parts`, the operands of a chain of `AND`s mixing comparisons of `k`
/// with others, with some row of `k` meeting the comparisons of `k`
/// together. None where `parts` is empty.
fn conjunction<L: Clone, K: Clone + Eq>(
    mut parts: Vec<Scoped<L, K>>,
    k: &K,
    key: &dyn Fn(&L) -> Option<K>,
) -> Option<Scoped<L, K>> {
    // An `OR` mixing `k` with anything else, spread over the rest:
    // `(a OR b) AND c` is `(a AND c) OR (b AND c)`.
    let mixed = parts.iter().position(|p| {
        matches!(p, Scoped::Both(Op::Or, ..)) && has(p, k, key) && pure(p, k, key).is_none()
    });
    if let Some(at) = mixed
        && let Scoped::Both(Op::Or, a, b) = parts.remove(at)
    {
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
    // The comparisons of `k`, one existence where the first stood.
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
        assert_eq!(scoped(&or(leaf("o.a"), leaf("o.b"))), "∃o(o.a Or o.b)");
        assert_eq!(
            scoped(&and(or(leaf("o.a"), leaf("o.b")), leaf("o.c"))),
            "∃o((o.a Or o.b) And o.c)"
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
            scoped(&and(leaf("o.a"), not(leaf("o.b")))),
            "(∃oo.a And NOT ∃oo.b)"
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
