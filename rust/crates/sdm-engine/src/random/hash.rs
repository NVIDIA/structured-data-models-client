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

    /// The coefficients are numpy's, recorded from the reference for seeds
    /// on both sides of each seeding's edge (one 32-bit word, then words
    /// least significant first). The draw in a database is held to this
    /// one by the per-value tests, which compare the two draws.
    #[test]
    fn the_coefficients_are_the_recorded_ones() {
        let recorded: [(u128, [u64; 4]); 8] = [
            (0, [209652396, 398764591, 924231285, 1478610112]),
            (42, [1608637542, 1273642419, 1935803228, 787846414]),
            (2147483647, [1689602031, 1683664746, 672857501, 597262924]),
            (4294967295, [419326371, 479346978, 1771170828, 269265991]),
            (4294967296, [485306839, 1508871100, 1794561286, 1867113682]),
            (
                18446744073709551616,
                [2051475107, 1011314613, 1593907883, 395124210],
            ),
            (
                79228162514264337593543950336,
                [1386687762, 946893446, 2020088715, 1926955118],
            ),
            (
                85070591730234615865843651857942052864,
                [151000173, 61197737, 1870612467, 1360558579],
            ),
        ];
        for (seed, expected) in recorded {
            assert_eq!(coefficients(seed), expected, "seed {seed}");
        }
    }

    #[test]
    fn the_hash_is_the_cubic_polynomial_written_out() {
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
