// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The limit on a request for groups (`FOR EACH` on a column that is not a
//! key): how many groups it predicts for and in how many model calls, said
//! before any call, and refused past `max_groups`. A group is one row of
//! the table of groups, so the groups are the entities the request scores.

use sdm_contract::{CoreError, CoreWarning, Detail, Scalar, Sentence};

use crate::run::Asker;

/// How a request's model calls are counted.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Calls {
    /// One question, its entities asked a batch a call.
    Batched,
    /// A forecast's steps or a ranking's candidates, one call each; the
    /// part asked first says so for the whole request.
    Parts { parts: u64, first: bool },
}

/// A request for groups: the groups as the caller names them, how many it
/// predicts for, in how many calls, and the most it may.
pub(super) struct Groups {
    column: String,
    groups: u64,
    calls: u64,
    limit: u64,
    /// Whether this part of the request says it.
    said: bool,
}

impl Groups {
    /// `groups` groups of `column`, within `limit`, their calls counted as
    /// `calls` counts them, `per_call` groups a call where they are batched.
    pub(super) fn new(
        column: String,
        groups: usize,
        calls: Calls,
        per_call: u64,
        limit: u64,
    ) -> Self {
        let groups = u64::try_from(groups).unwrap_or(u64::MAX);
        let (calls, said) = match calls {
            Calls::Batched => (groups.div_ceil(per_call.max(1)), true),
            Calls::Parts { parts, first } => (parts, first),
        };
        Groups {
            column,
            groups,
            calls,
            limit,
            said,
        }
    }

    /// Refused past the limit, before anything is read for the groups;
    /// else said, once a request.
    pub(super) fn check(&self, asker: &Asker) -> Result<(), CoreError> {
        let one = self.calls == 1;
        if self.groups > self.limit {
            let sentence = if one {
                Sentence::TooManyGroupsOne
            } else {
                Sentence::TooManyGroups
            };
            return Err(self.fields().into_iter().fold(
                CoreError::new(
                    sentence,
                    "a request for groups predicts for more groups than max_groups allows",
                ),
                |error, (name, value)| error.with_field(name, value),
            ));
        }
        if self.said {
            let sentence = if one {
                Sentence::GroupCallsOne
            } else {
                Sentence::GroupCalls
            };
            asker.warn(
                CoreWarning::new(
                    sentence,
                    "a request for groups says how many it predicts for, in how many model calls",
                )
                .with_fields(self.fields()),
            );
        }
        Ok(())
    }

    fn fields(&self) -> [(&'static str, Detail); 4] {
        let count = |n: u64| Detail::Scalar(Scalar::UInt64(n));
        [
            ("column", Detail::text(self.column.as_str())),
            ("groups", count(self.groups)),
            ("calls", count(self.calls)),
            ("limit", count(self.limit)),
        ]
    }
}
