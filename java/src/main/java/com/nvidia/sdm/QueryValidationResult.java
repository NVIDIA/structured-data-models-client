// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.util.List;

/**
 * Relational PQL validation. A rejection has errors and no query details. For an accepted
 * query, resolvedText shows its paths, forecastSteps is one for a single prediction and topK
 * holds the exact decimal digits of RANK TOP when present.
 */
public record QueryValidationResult(
    boolean valid,
    List<String> errors,
    Entity entity,
    Expression target,
    String resolvedText,
    Long forecastSteps,
    String topK,
    Expression assuming) {
  public QueryValidationResult {
    errors = List.copyOf(errors);
  }

  /** A schema column. A wildcard such as orders.* has name "*". */
  public record Column(String table, String name) {}

  /** Columns in scoring order, a WHERE filter and any explicit FOR ID predicate. */
  public record Entity(List<Column> columns, Expression condition, Expression ids) {
    public Entity {
      columns = List.copyOf(columns);
    }
  }

  /** Offsets from the anchor. An unbounded start is null. */
  public record Window(Integer start, int end, String unit) {}

  /**
   * A column, aggregation, predicate or literal. Comparisons and logical operations use ordered
   * arguments. An aggregation's condition filters its input rows. Literal values are text to
   * retain exact numbers, with their type in operation. A windowed aggregation names its
   * effective date column, including a date selected with ON.
   */
  public record Expression(
      String operation,
      Column column,
      String value,
      Window window,
      Expression condition,
      List<Expression> arguments,
      Column timeColumn) {
    public Expression {
      arguments = List.copyOf(arguments);
    }
  }
}
