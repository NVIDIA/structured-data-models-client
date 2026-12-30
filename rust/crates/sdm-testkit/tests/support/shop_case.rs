// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `base.binary` over the shop, asked another question through
//! `materialize`: users 0 to 7, aged 20 to 27, from the US, DE and IN (user
//! `i` from the `i % 3`th); orders 0 to 79, order `i` by user `i % 8` on
//! 2023-01-01 plus `7 * i` days, so to 2024-07-07.

use std::path::PathBuf;

use sdm_testkit::bases::{self, Bases};
use sdm_testkit::case::{self, Case, Until};
use serde_json::{Value, json};

pub fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

pub fn shop() -> Bases {
    bases::load(&repository().join("contract/bases.yaml")).unwrap()
}

/// The shop asked `pql` for `indices` at `anchor`, nanoseconds since the
/// epoch as text, through `materialize`.
pub fn asked(pql: &str, indices: Vec<Value>, anchor: &str) -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    given.input.pql = pql.into();
    given.until = Until::Materialize;
    let core = given.core.as_mut().unwrap();
    core.predict = None;
    let materialize = core.materialize.as_mut().unwrap();
    materialize.indices = indices;
    materialize.anchor_time = json!({"t": "ts", "v": anchor, "unit": "ns", "zone": null});
    given
}
