// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one clock the host layer reads: a run's monotonic time since it
//! started. The host supplies live elapsed readings for candidate budgets
//! and reply-time readings for existing sampling limits. The core owns no
//! platform clock, and every binding uses this same source of elapsed time.

/// When a run started, by the monotonic clock.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Started(std::time::Instant);

impl Started {
    /// Now.
    pub(crate) fn now() -> Started {
        Started(std::time::Instant::now())
    }

    /// The nanoseconds since the run started, at most `u64::MAX`.
    pub(crate) fn elapsed_ns(self) -> u64 {
        u64::try_from(self.0.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }
}
