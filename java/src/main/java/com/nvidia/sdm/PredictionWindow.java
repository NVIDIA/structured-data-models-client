// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * A prediction interval in UTC. A bound outside the supported timestamp range is null.
 * The latest time in {@code inferredFrom} supplied the anchor, or the caller set it
 * explicitly when {@code inferredFrom} is empty.
 */
public record PredictionWindow(
    Instant anchorTime, Instant startExclusive, Instant endInclusive, Optional<String> inferredFrom) {
  public PredictionWindow {
    Objects.requireNonNull(anchorTime);
    Objects.requireNonNull(inferredFrom);
  }

  static PredictionWindow read(Object value) {
    if (!(value instanceof Map<?, ?> row) || row.get("anchor_ns") == null
        || !row.containsKey("start_exclusive_ns") || !row.containsKey("end_inclusive_ns")
        || !row.containsKey("inferred_from")) {
      throw new IllegalArgumentException("invalid prediction window");
    }
    Object source = row.get("inferred_from");
    if (source != null && !(source instanceof String)) {
      throw new IllegalArgumentException("invalid prediction time column");
    }
    return new PredictionWindow(
        instant(row.get("anchor_ns")), instant(row.get("start_exclusive_ns")),
        instant(row.get("end_inclusive_ns")), Optional.ofNullable((String) source));
  }

  private static Instant instant(Object value) {
    if (value == null) return null;
    if (!(value instanceof Long || value instanceof Integer)
        || ((Number) value).longValue() == Long.MIN_VALUE) {
      throw new IllegalArgumentException("invalid prediction timestamp");
    }
    return Instant.ofEpochSecond(0, ((Number) value).longValue());
  }

  private static Long nanos(Instant time) {
    return time == null ? null : time.getEpochSecond() * 1_000_000_000L + time.getNano();
  }

  Map<String, Object> saved() {
    Map<String, Object> row = new LinkedHashMap<>();
    row.put("anchor_ns", nanos(anchorTime));
    row.put("start_exclusive_ns", nanos(startExclusive));
    row.put("end_inclusive_ns", nanos(endInclusive));
    row.put("inferred_from", inferredFrom.orElse(null));
    return row;
  }
}
