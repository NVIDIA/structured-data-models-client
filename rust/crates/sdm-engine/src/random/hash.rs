// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RS-2's seeded integer hash: a cubic polynomial modulo 2**31 - 1, its
//! four coefficients drawn from the legacy MT19937 stream of the seed, as
//! the reference's SQLite sampler draws them (`_seeded_hash`). It is plain
//! integer arithmetic, so a SQL dialect and the engine compute it alike,
//! and it is stable across versions; a table of a column's values is drawn
//! by it on every path (`per-value-entities.md`, "One draw, every path").

use super::Mt19937;

/// The hash's modulus, 2**31 - 1.
pub const HASH_PRIME: u64 = (1 << 31) - 1;

/// The stream of `seed`, a non-negative integer of any size, as
/// `random_state(seed)` seeds it: below 2**32 the integer itself, above
/// it its 32-bit words, least significant first.
fn stream(seed: u128) -> Mt19937 {
    match u32::try_from(seed) {
        Ok(small) => Mt19937::seeded(small),
        Err(_) => {
            let mut words = Vec::new();
            let mut rest = seed;
            while rest > 0 {
                words.push(rest as u32);
                rest >>= 32;
            }
            Mt19937::by_array(&words)
        }
    }
}

/// The four coefficients `c0` to `c3` of the seeded hash of `seed`, each
/// below [`HASH_PRIME`].
pub fn coefficients(seed: u128) -> [u64; 4] {
    let mut generator = stream(seed);
    let high = HASH_PRIME as u32;
    [(); 4].map(|_| u64::from(generator.below(high)))
}

/// The hash of `x` under `coefficients`, as the reference's SQL writes it:
/// `x` taken modulo the prime into its range first, then
/// `((c3 * x + c2) % p * x + c1) % p * x + c0) % p`.
pub fn seeded_hash(coefficients: &[u64; 4], x: i64) -> u64 {
    let p = HASH_PRIME;
    let x = (i128::from(x).rem_euclid(i128::from(p))) as u64;
    let [c0, c1, c2, c3] = *coefficients;
    let step = |acc: u64, c: u64| (acc * x + c) % p;
    step(step(step(c3, c2), c1), c0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The coefficients are the ones the SQLite dialect draws, recorded
    /// from the reference's numpy, so a draw of values is the same on
    /// every path.
    #[test]
    fn the_coefficients_are_the_recorded_ones() {
        let recorded: serde_json::Value =
            serde_json::from_str(include_str!("../../../sdm-sql/tests/rs2.json")).unwrap();
        for vector in recorded["vectors"].as_array().unwrap() {
            let seed: u128 = vector["seed"].as_str().unwrap().parse().unwrap();
            let expected: Vec<u64> = vector["coefficients"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_u64().unwrap())
                .collect();
            assert_eq!(coefficients(seed).to_vec(), expected, "seed {seed}");
        }
    }

    #[test]
    fn the_hash_is_the_cubic_the_sql_writes() {
        let c = coefficients(42);
        assert!(c.iter().all(|&c| c < HASH_PRIME));
        let p = HASH_PRIME as u128;
        let x = 7u128;
        let [c0, c1, c2, c3] = c.map(u128::from);
        let written = ((((c3 * x + c2) % p) * x + c1) % p * x + c0) % p;
        assert_eq!(u128::from(seeded_hash(&c, 7)), written);
        assert_eq!(
            seeded_hash(&c, -1),
            seeded_hash(&c, (HASH_PRIME - 1) as i64)
        );
    }
}
