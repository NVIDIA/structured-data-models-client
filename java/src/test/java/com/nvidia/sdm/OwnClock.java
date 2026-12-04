// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * A query whose target's window counts by the target table's own time where it has one, as these
 * tests mean a window ({@code docs/development/designs/window-clock.md}); as written otherwise.
 * Python's tests use {@code generated_sources.own_clock}.
 */
final class OwnClock {
  private static final Pattern TARGET = Pattern.compile(
      "\\b(?:SUM|COUNT|AVG|MIN|MAX|FIRST|LAST|COUNT_DISTINCT|LIST_DISTINCT)\\((\\w+)\\.");

  private OwnClock() {}

  static PredictiveQuery of(String query, Schema schema) {
    PredictiveQuery parsed = PredictiveQuery.parse(query);
    Matcher found = TARGET.matcher(query);
    if (!found.find()) return parsed;
    String table = found.group(1);
    return schema.tables().stream()
        .filter(t -> t.name().equals(table) && t.timeColumn().isPresent())
        .findFirst()
        .map(t -> parsed.windowOn(table))
        .orElse(parsed);
  }
}
