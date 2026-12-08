// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import java.time.LocalDateTime;
import java.time.ZonedDateTime;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Sum each event once per entity's explicit period, without creating a target column.
 * Both tables require stable primary keys. Dates include their whole calendar day,
 * timestamps denote exact instants, and timezone interprets values without an offset.
 * Non-UTC policies require explicitly zoned event timestamps so feature cutoffs agree.
 * Only complete periods with known amounts produce training examples.
 */
public final class StaticRangeTarget {
  /** Which period boundaries are included. */
  public enum Bounds { BOTH, LEFT, RIGHT, NEITHER }
  /** Count an event once in each matching period, or refuse overlapping periods. */
  public enum Overlap { EACH, REJECT }

  private final Map<String, Object> input;

  private StaticRangeTarget(Builder builder) {
    for (String field : List.of("entity_table", "event_table", "amount_column",
        "entity_product_key", "event_product_key", "event_time_column", "start_column",
        "end_column", "bounds", "overlap", "timezone", "observed_start", "observed_end")) {
      if (builder.values.get(field) == null)
        throw new StructuredDataException(field + " is required", "INVALID_REQUEST", Map.of("field", field), null);
    }
    input = Map.copyOf(builder.values);
  }

  public static Builder builder() { return new Builder(); }
  Map<String, Object> input() { return input; }

  /** Every range and coverage policy is explicit. */
  public static final class Builder {
    private final Map<String, Object> values = new LinkedHashMap<>();
    private Builder() {}

    /** Entity table, its product key, and period start and end columns. */
    public Builder entity(String table, String productKey, String start, String end) {
      values.put("entity_table", table); values.put("entity_product_key", productKey);
      values.put("start_column", start); values.put("end_column", end); return this;
    }

    /** Event table, its product key, amount and event-time columns. */
    public Builder events(String table, String productKey, String amount, String time) {
      values.put("event_table", table); values.put("event_product_key", productKey);
      values.put("amount_column", amount); values.put("event_time_column", time); return this;
    }

    public Builder bounds(Bounds bounds) {
      values.put("bounds", bounds == null ? null : bounds.name().toLowerCase(Locale.ROOT)); return this;
    }

    public Builder overlap(Overlap overlap) {
      values.put("overlap", overlap == null ? null : overlap.name().toLowerCase(Locale.ROOT)); return this;
    }

    public Builder timezone(String zone) { values.put("timezone", zone); return this; }

    /** Inclusive limits of confirmed complete event history, in the declared timezone. */
    public Builder observedBetween(LocalDateTime start, LocalDateTime end) {
      return observed(start, end);
    }

    /** Inclusive limits of confirmed complete event history, as absolute instants. */
    public Builder observedBetween(ZonedDateTime start, ZonedDateTime end) {
      return observed(start, end);
    }

    private Builder observed(Object start, Object end) {
      values.put("observed_start", PredictiveQuery.timestamp(start));
      values.put("observed_end", PredictiveQuery.timestamp(end)); return this;
    }

    public StaticRangeTarget build() { return new StaticRangeTarget(this); }
  }
}
