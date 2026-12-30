// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.Map;
import java.util.Objects;

/**
 * What {@link PredictiveQuery#accuracyReport} takes, with Python's defaults: 100 rows held back,
 * drawn with seed 42, a windowed query scored at the latest date whose window is complete.
 *
 * <pre>{@code
 * AccuracyReport report = query.accuracyReport(client, schema,
 *     AccuracyOptions.builder(SdmClient.KUMO_RELATIONAL).heldBack(500).build());
 * }</pre>
 */
public final class AccuracyOptions {
  private final String model;
  private final int heldBack;
  private final long randomSeed;
  private final LocalDateTime anchorTime;
  private final MaterializeOptions materialize;

  private AccuracyOptions(Builder builder) {
    if (builder.heldBack < 1) {
      throw new StructuredDataException(
          "held_back is " + builder.heldBack + "; it must be a whole number of rows, at least 1",
          "INVALID_REQUEST", Map.of(), null);
    }
    model = builder.model;
    heldBack = builder.heldBack;
    randomSeed = builder.randomSeed;
    anchorTime = builder.anchorTime;
    materialize = builder.materialize;
  }

  /** Options scoring {@code model}, such as {@link SdmClient#KUMO_RELATIONAL}. */
  public static Builder builder(String model) {
    return new Builder(model);
  }

  String model() { return model; }
  int heldBack() { return heldBack; }
  long randomSeed() { return randomSeed; }
  LocalDateTime anchorTime() { return anchorTime; }
  MaterializeOptions materialize() { return materialize; }

  /** Builds {@link AccuracyOptions}. */
  public static final class Builder {
    private final String model;
    private int heldBack = 100;
    private long randomSeed = 42;
    private LocalDateTime anchorTime;
    private MaterializeOptions materialize = MaterializeOptions.builder().build();

    private Builder(String model) {
      this.model = Objects.requireNonNull(model, "model");
    }

    /** How many rows to hold back; fewer come back where fewer have a known answer. */
    public Builder heldBack(int rows) { heldBack = rows; return this; }

    /** The seed of the sample. */
    public Builder randomSeed(long seed) { randomSeed = seed; return this; }

    /** The past date to score a windowed query at, a wall-clock time with no zone. */
    public Builder anchorTime(LocalDateTime value) { anchorTime = Objects.requireNonNull(value); return this; }

    /** The past date to score a windowed query at, from the start of its day. */
    public Builder anchorTime(LocalDate value) { return anchorTime(value.atStartOfDay()); }

    /**
     * What {@link PredictiveQuery#materialize} takes besides the rows to predict, their anchor time
     * and the model, such as {@code numContextSamples} or {@code rowsPerCall}.
     *
     * @throws IllegalArgumentException when {@code options} names indices, an anchor time or a
     *     model, which the report sets
     */
    public Builder materialize(MaterializeOptions options) {
      Objects.requireNonNull(options, "options");
      if (options.indices() != null || options.anchorTime() != null || options.model() != null) {
        throw new IllegalArgumentException(
            "the report sets the rows to predict, their anchor time and the model: leave them out");
      }
      materialize = options;
      return this;
    }

    /**
     * The options.
     *
     * @throws StructuredDataException {@code INVALID_REQUEST} when fewer than 1 row is held back
     */
    public AccuracyOptions build() { return new AccuracyOptions(this); }
  }
}
