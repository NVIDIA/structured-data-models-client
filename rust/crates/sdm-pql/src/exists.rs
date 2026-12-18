// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Where an entity filter tests a table many of whose rows one entity
//! reaches, which row it asks about (owner decision D5, 3 Dec, and the
//! three rules the owner adopted on 4 Dec).
//!
//! A comparison of such a table holds for an entity where some such row
//! meets it; `NOT` before it means no such row does. Comparisons of the
//! same rows (the same *key*: the table counted, along one path) may
//! repeat only as direct operands of one `AND` or of one `OR`, with no
//! `NOT` on or above them. In the `AND` they test one shared row, as one
//! `COUNT(orders.* WHERE (...) AND (...), -INF, 0, days) > 0` would (a
//! column of a table the counted rows reach up their links is read on
//! them, so a store is met by the same order); in the `OR` each is an
//! existence of its own, which is the same. Any other repeat is refused
//! ([`repeated`]), since whether it asks about one row or several is not
//! plain: the refusal shows both rewrites. Comparisons of different keys
//! are met apart, and a comparison of no key (of the entity's own row, or
//! an aggregation) is one value for each entity, read outside every
//! existence.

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

/// The keys `formula` repeats other than side by side in one `AND` or one
/// `OR` with no `NOT` on or above them, each once, in the order first
/// met; `key` names the rows each leaf compares, where they are many for
/// one entity. Empty where the formula is read without doubt.
pub fn repeated<L, K: Clone + Eq>(formula: &Formula<L>, key: &dyn Fn(&L) -> Option<K>) -> Vec<K> {
    /// Each leaf of a key: whether a `NOT` is above it, and the chain of
    /// one `AND` or one `OR` it is a direct operand of.
    fn visit<L, K>(
        node: &Formula<L>,
        negated: bool,
        chain: Option<(Op, usize)>,
        chains: &mut usize,
        key: &dyn Fn(&L) -> Option<K>,
        found: &mut Vec<(K, bool, Option<usize>)>,
    ) {
        match node {
            Formula::Leaf(leaf) => {
                if let Some(k) = key(leaf) {
                    found.push((k, negated, chain.map(|(_, id)| id)));
                }
            }
            Formula::Not(inner) => visit(inner, true, None, chains, key, found),
            Formula::Both(op, left, right) => {
                let id = match chain {
                    Some((outer, id)) if outer == *op => id,
                    _ => {
                        *chains += 1;
                        *chains
                    }
                };
                visit(left, negated, Some((*op, id)), chains, key, found);
                visit(right, negated, Some((*op, id)), chains, key, found);
            }
        }
    }
    let mut found = Vec::new();
    visit(formula, false, None, &mut 0, key, &mut found);
    let mut refused: Vec<K> = Vec::new();
    for (k, _, _) in &found {
        if refused.contains(k) {
            continue;
        }
        let mine: Vec<_> = found.iter().filter(|(other, ..)| other == k).collect();
        let side_by_side = mine
            .iter()
            .all(|(_, negated, chain)| !negated && chain.is_some() && *chain == mine[0].2);
        if mine.len() > 1 && !side_by_side {
            refused.push(k.clone());
        }
    }
    refused
}

/// `formula` with every existence placed, `key` naming the rows each
/// leaf is a comparison of, where it is one of rows many of which one
/// entity reaches: the comparisons of one key side by side in one `AND`
/// share one, where its first stood; every other is one alone. Meant for a
/// formula [`repeated`] finds nothing in.
pub fn scope<L: Clone, K: Clone + Eq>(
    formula: &Formula<L>,
    key: &dyn Fn(&L) -> Option<K>,
) -> Scoped<L, K> {
    match formula {
        Formula::Leaf(leaf) => match key(leaf) {
            Some(k) => Scoped::Some(k, formula.clone()),
            None => Scoped::Leaf(leaf.clone()),
        },
        Formula::Not(inner) => Scoped::Not(Box::new(scope(inner, key))),
        Formula::Both(Op::Or, left, right) => Scoped::Both(
            Op::Or,
            Box::new(scope(left, key)),
            Box::new(scope(right, key)),
        ),
        Formula::Both(Op::And, left, right) => {
            let mut operands = Vec::new();
            conjuncts(formula, &mut operands);
            // Each operand placed, or the index of its key's group.
            let mut groups: Vec<(K, Formula<L>)> = Vec::new();
            let mut placed: Vec<Result<Scoped<L, K>, usize>> = Vec::new();
            for operand in operands {
                let k = match operand {
                    Formula::Leaf(leaf) => key(leaf),
                    _ => None,
                };
                match k {
                    Some(k) => match groups.iter().position(|(other, _)| *other == k) {
                        Some(at) => {
                            let (_, so_far) = groups.remove(at);
                            let joined =
                                Formula::Both(Op::And, Box::new(so_far), Box::new(operand.clone()));
                            groups.insert(at, (k, joined));
                        }
                        None => {
                            placed.push(Err(groups.len()));
                            groups.push((k, operand.clone()));
                        }
                    },
                    None => placed.push(Ok(scope(operand, key))),
                }
            }
            let mut groups: Vec<Option<(K, Formula<L>)>> = groups.into_iter().map(Some).collect();
            placed
                .into_iter()
                .filter_map(|part| match part {
                    Ok(scoped) => Some(scoped),
                    Err(at) => groups
                        .get_mut(at)
                        .and_then(Option::take)
                        .map(|(k, met)| Scoped::Some(k, met)),
                })
                .reduce(|so_far, part| Scoped::Both(Op::And, Box::new(so_far), Box::new(part)))
                // Never so: a chain has two operands at least.
                .unwrap_or_else(|| {
                    Scoped::Both(
                        Op::And,
                        Box::new(scope(left, key)),
                        Box::new(scope(right, key)),
                    )
                })
        }
    }
}

/// The operands of a chain of `AND`s, in order.
fn conjuncts<'f, L>(node: &'f Formula<L>, into: &mut Vec<&'f Formula<L>>) {
    match node {
        Formula::Both(Op::And, left, right) => {
            conjuncts(left, into);
            conjuncts(right, into);
        }
        other => into.push(other),
    }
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

    fn key(l: &&'static str) -> Option<&'static str> {
        (!l.starts_with("c.")).then(|| &l[..1])
    }

    fn scoped(f: &Formula<&'static str>) -> String {
        assert!(repeated(f, &key).is_empty(), "{f:?}");
        shown(&scope(f, &key))
    }

    fn refused(f: &Formula<&'static str>) -> Vec<&'static str> {
        repeated(f, &key)
    }

    #[test]
    fn comparisons_side_by_side_in_an_and_share_one_row() {
        assert_eq!(scoped(&and(leaf("o.a"), leaf("o.b"))), "∃o(o.a And o.b)");
        // However the chain is grouped, the entity's own row beside it.
        assert_eq!(
            scoped(&and(and(leaf("o.a"), leaf("c.p")), leaf("o.b"))),
            "(∃o(o.a And o.b) And c.p)"
        );
        assert_eq!(
            scoped(&and(leaf("c.p"), and(leaf("o.b"), leaf("o.a")))),
            "(c.p And ∃o(o.b And o.a))"
        );
        // A chain inside an OR, and another table's rows met apart.
        assert_eq!(
            scoped(&or(and(leaf("o.a"), leaf("o.b")), leaf("c.p"))),
            "(∃o(o.a And o.b) Or c.p)"
        );
        assert_eq!(
            scoped(&and(and(leaf("o.a"), leaf("i.b")), leaf("o.c"))),
            "(∃o(o.a And o.c) And ∃ii.b)"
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
    }

    #[test]
    fn one_negated_comparison_is_no_row_meeting_it() {
        assert_eq!(scoped(&not(leaf("o.a"))), "NOT ∃oo.a");
        assert_eq!(
            scoped(&and(not(leaf("o.a")), leaf("c.p"))),
            "(NOT ∃oo.a And c.p)"
        );
        assert_eq!(
            scoped(&and(not(leaf("o.a")), leaf("i.b"))),
            "(NOT ∃oo.a And ∃ii.b)"
        );
    }

    #[test]
    fn any_other_repeat_is_refused() {
        let (a, b) = (|| leaf("o.a"), || leaf("o.b"));
        for f in [
            and(a(), not(b())),
            not(and(a(), b())),
            not(or(a(), b())),
            and(not(a()), not(b())),
            and(a(), or(b(), leaf("c.p"))),
            and(or(a(), b()), leaf("o.c")),
            or(and(a(), leaf("c.p")), b()),
        ] {
            assert_eq!(refused(&f), vec!["o"], "{f:?}");
        }
        // Each key judged apart.
        assert_eq!(
            refused(&and(and(a(), not(b())), and(leaf("i.a"), leaf("i.b")))),
            vec!["o"]
        );
    }
}
