// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * What {@link PredictiveQuery#materialize} gathers, as Python's {@code materialize(...)} takes it:
 * the entities to predict for ({@code indices}), the anchor time, the context size, and the
 * sampling options, each passed to the core as given, which takes or refuses it by name.
 *
 * <pre>{@code
 * MaterializeOptions options = MaterializeOptions.builder()
 *     .indices(List.of(1, 2, 3))
 *     .anchorTime(LocalDate.of(2024, 3, 1))
 *     .option("num_neighbors", List.of(8, 8))
 *     .build();
 * }</pre>
 *
 * <p>An option is a name and a plain value (a number, text, a boolean, null, a {@code List} or
 * {@code Map} of them), as Python's keyword arguments are: {@code random_seed}, {@code num_hops},
 * {@code num_neighbors}, {@code max_pq_iterations}, {@code use_prediction_time}, {@code
 * return_embeddings}, {@code exclude_cols_dict}, {@code prediction_statistic}, {@code
 * inference_config}, {@code rows_per_call}, {@code lag_timesteps}, {@code top_k}, {@code data_coverage}; one the core does
 * not read is refused by it, {@code INVALID_REQUEST}.
 */
public final class MaterializeOptions {
  /** The anchor time each entity is asked about at its own time ({@code anchor_time='entity'}). */
  static final Object EACH_ENTITY = new Object();

  private final String model;
  private final String task;
  private final List<Object> candidates;
  private final List<Object> indices;
  private final List<Object> contextIndices;
  private final Object anchorTime;
  private final Integer numContextSamples;
  private final Object contextAnchorTime;
  private final boolean contextAnchorGiven;
  private final Map<String, Object> options;

  private MaterializeOptions(Builder builder) {
    this.model = builder.model;
    this.task = builder.task;
    this.candidates = builder.candidates == null ? null : Collections.unmodifiableList(new ArrayList<>(builder.candidates));
    this.indices = builder.indices == null ? null : Collections.unmodifiableList(builder.indices);
    this.contextIndices = builder.contextIndices == null ? null
        : Collections.unmodifiableList(new ArrayList<>(builder.contextIndices));
    this.anchorTime = builder.anchorTime;
    this.numContextSamples = builder.numContextSamples;
    this.contextAnchorTime = builder.contextAnchorTime;
    this.contextAnchorGiven = builder.contextAnchorGiven;
    this.options = Collections.unmodifiableMap(new LinkedHashMap<>(builder.options));
  }

  public static Builder builder() {
    return new Builder();
  }

  String model() { return model; }
  String task() { return task; }
  List<Object> candidates() { return candidates; }

  List<Object> indices() {
    return indices;
  }

  List<Object> contextIndices() { return contextIndices; }

  Object anchorTime() {
    return anchorTime;
  }

  Integer numContextSamples() {
    return numContextSamples;
  }

  Object contextAnchorTime() {
    return contextAnchorTime;
  }

  boolean contextAnchorGiven() {
    return contextAnchorGiven;
  }

  Map<String, Object> options() {
    return options;
  }

  /** These options asked of {@code model} for the rows {@code indices}, at {@code anchorTime} where not null. */
  MaterializeOptions forRows(String model, List<Object> indices, Object anchorTime) {
    Builder copy = new Builder().model(model);
    copy.task = task;
    copy.candidates = candidates;
    copy.indices = new ArrayList<>(indices);
    copy.contextIndices = contextIndices;
    copy.anchorTime = anchorTime;
    copy.numContextSamples = numContextSamples;
    copy.contextAnchorTime = contextAnchorTime;
    copy.contextAnchorGiven = contextAnchorGiven;
    copy.options.putAll(options);
    return copy.build();
  }

  /** Builds {@link MaterializeOptions}. */
  public static final class Builder {
    private String model;
    private String task;
    private List<Object> candidates;
    private List<Object> indices;
    private List<Object> contextIndices;
    private Object anchorTime;
    private Integer numContextSamples;
    private Object contextAnchorTime;
    private boolean contextAnchorGiven;
    private final Map<String, Object> options = new LinkedHashMap<>();

    private Builder() {}

    /** Explicit model selection; otherwise multiple tables or relationships select Relational. */
    public Builder model(String model) {
      if (!SdmClient.KUMO_RELATIONAL.equals(model) && !SdmClient.KUMO_TABULAR.equals(model))
        throw new StructuredDataException("unknown model " + model, "UNKNOWN_MODEL", Map.of(), null);
      this.model = model;
      return this;
    }

    /** Explicit Tabular task, such as regression or classification; Rust validates it. */
    public Builder task(String task) { this.task = Objects.requireNonNull(task); return this; }

    /** Values to rank, in caller order. Rust prepares and combines candidate questions. */
    public Builder candidates(List<?> candidates) {
      this.candidates = new ArrayList<>(Objects.requireNonNull(candidates, "candidates"));
      return this;
    }

    /**
     * The entities to predict for, by their keys' values (a {@code Long}, text, a {@code
     * BigDecimal}, ...). Relational queries can omit indices when {@code FOR} names the IDs.
     * If both are provided, only matching indices are scored in the supplied order.
     * {@code FOR EACH} requires explicit indices.
     */
    public Builder indices(List<?> indices) {
      this.indices = new ArrayList<>(Objects.requireNonNull(indices, "indices"));
      return this;
    }

    /** The entities to predict for. */
    public Builder indices(Object... indices) {
      return indices(Arrays.asList(indices));
    }

    /** Eligible context entities, independent of scoring IDs; scored and unlabelled rows are excluded. */
    public Builder contextIndices(List<?> contextIndices) {
      this.contextIndices = new ArrayList<>(Objects.requireNonNull(contextIndices, "contextIndices"));
      return this;
    }

    /** Eligible context entities, independent of scoring IDs. */
    public Builder contextIndices(Object... contextIndices) {
      return contextIndices(Arrays.asList(contextIndices));
    }

    /** The anchor time, a wall-clock time with no zone, as a {@code pandas.Timestamp} holds one. */
    public Builder anchorTime(LocalDateTime anchorTime) {
      this.anchorTime = Objects.requireNonNull(anchorTime, "anchorTime");
      return this;
    }

    /** The anchor time at the start of {@code anchorTime}'s day. */
    public Builder anchorTime(LocalDate anchorTime) {
      return anchorTime(anchorTime.atStartOfDay());
    }

    /** The anchor time, an instant in a zone. */
    public Builder anchorTime(ZonedDateTime anchorTime) {
      this.anchorTime = Objects.requireNonNull(anchorTime, "anchorTime");
      return this;
    }

    /** Each entity asked about at its own time, as Python's {@code anchor_time='entity'}. */
    public Builder anchorAtEachEntity() {
      this.anchorTime = EACH_ENTITY;
      return this;
    }

    /** The most labelled context rows to use. */
    public Builder numContextSamples(int numContextSamples) {
      this.numContextSamples = numContextSamples;
      return this;
    }

    /** The context's anchor time, a wall-clock time with no zone. */
    public Builder contextAnchorTime(LocalDateTime contextAnchorTime) {
      this.contextAnchorTime = Objects.requireNonNull(contextAnchorTime, "contextAnchorTime");
      this.contextAnchorGiven = true;
      return this;
    }

    /** The context's anchor time at the start of its day. */
    public Builder contextAnchorTime(LocalDate contextAnchorTime) {
      return contextAnchorTime(contextAnchorTime.atStartOfDay());
    }

    /** The context anchored at each entity's own time ({@code context_anchor_time='entity'}). */
    public Builder contextAnchorAtEachEntity() {
      this.contextAnchorTime = EACH_ENTITY;
      this.contextAnchorGiven = true;
      return this;
    }

    /** The sampling option {@code name}, with a plain value, passed to the core as given. */
    public Builder option(String name, Object value) {
      options.put(Objects.requireNonNull(name, "name"), value);
      return this;
    }

    /** Named inference options; Rust supplies defaults and task validation. */
    public Builder inferenceConfig(InferenceConfig config) {
      return option("inference_config", Objects.requireNonNull(config).toMap());
    }

    /** The seed of the sample ({@code random_seed}). */
    public Builder randomSeed(long seed) {
      return option("random_seed", seed);
    }

    /** How many entities one call scores ({@code rows_per_call}). */
    public Builder rowsPerCall(long rows) {
      return option("rows_per_call", rows);
    }

    /**
     * The most groups a {@code FOR EACH} on a column that is not a key predicts for ({@code
     * max_groups}), 10,000 where not set. A request for more is refused before any model call.
     */
    public Builder maxGroups(long groups) {
      return option("max_groups", groups);
    }

    /**
     * How long the context's draws may take ({@code context_time_limit}), five minutes where not
     * set. A draw that keeps too few examples is drawn again, larger, only while this time has not
     * passed; then the examples kept so far are the context. A draw already reading runs on. Zero
     * draws once.
     */
    public Builder contextTimeLimit(java.time.Duration limit) {
      if (Objects.requireNonNull(limit, "limit").isNegative())
        throw new IllegalArgumentException("contextTimeLimit must not be negative");
      return option(
          "context_time_limit", limit.getSeconds() + limit.getNano() / 1_000_000_000.0);
    }

    public MaterializeOptions build() {
      return new MaterializeOptions(this);
    }
  }
}
