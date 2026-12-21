// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.util.List;

/** Schema validation of a PQL query. A rejected query has errors and no entity or target. */
public record QueryValidationResult(
    boolean valid, List<String> errors, Entity entity, Expression target) {
  public QueryValidationResult {
    errors = List.copyOf(errors);
  }

  /** A schema column. A wildcard such as orders.* has name "*". */
  public record Column(String table, String name) {}

  /** Columns in scoring ID order and the optional FOR EACH filter. */
  public record Entity(List<Column> columns, Expression condition) {
    public Entity {
      columns = List.copyOf(columns);
    }
  }

  /** Offsets from the anchor. An unbounded start is null. */
  public record Window(Integer start, int end, String unit) {}

  /**
   * A column, aggregation, predicate or literal. Comparisons and logical operations use ordered
   * arguments. An aggregation's condition filters its input rows. Literal values are text to
   * retain exact numbers, with their type in operation.
   */
  public record Expression(
      String operation,
      Column column,
      String value,
      Window window,
      Expression condition,
      List<Expression> arguments) {
    public Expression {
      arguments = List.copyOf(arguments);
    }
  }
}
