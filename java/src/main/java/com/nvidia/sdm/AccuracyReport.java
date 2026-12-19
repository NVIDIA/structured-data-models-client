// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.time.LocalDateTime;
import java.util.List;

/**
 * How well a model predicted held-back rows of a query's past, as Python's {@code AccuracyReport}
 * ({@link PredictiveQuery#accuracyReport}).
 *
 * @param score the share of rows predicted right for a yes/no or class prediction; the mean
 *     absolute error for a number
 * @param metric {@value #SHARE_CORRECT} or {@value #MEAN_ABSOLUTE_ERROR}
 * @param heldBack how many rows were held back and predicted
 * @param anchorTime the past date the rows were taken at, for a query with a time window; null for
 *     one without
 * @param modelCalls how many calls the model answered
 * @param rows one row per held-back entity
 */
public record AccuracyReport(
    double score, String metric, int heldBack, LocalDateTime anchorTime, int modelCalls, List<Row> rows) {
  /** The score of a yes/no or class prediction. */
  public static final String SHARE_CORRECT = "share correct";

  /** The score of a number. */
  public static final String MEAN_ABSOLUTE_ERROR = "mean absolute error";

  /** Copies the rows. */
  public AccuracyReport {
    rows = List.copyOf(rows);
  }

  /**
   * One held-back entity.
   *
   * @param id the entity's key
   * @param actual its known answer
   * @param predicted the model's prediction; null where the model gave none
   */
  public record Row(Object id, Object actual, Object predicted) {}
}
