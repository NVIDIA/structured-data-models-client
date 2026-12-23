// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * A regression's statistic chosen by {@code prediction_statistic} is the output type its inference
 * config sends too, where the config sets none, as the core's {@code statistic_as_output_type.rs}
 * says. The shop of {@link LabelsPastTheDataTest}.
 */
class StatisticAsOutputTypeTest {
  /**
   * A statistic chosen where the inference config sets no output type is the output type too.
   *
   * <p>Assumptions: the shop in memory; the count of orders is a regression, whose output type is
   * median unless set; both stores asked at the latest order's day.
   */
  @Test @SuppressWarnings("unchecked")
  void aStatisticChosenIsTheOutputTypeToo() throws Exception {
    try (Connection connection = LabelsPastTheDataTest.shop()) {
      Request request = PredictiveQuery.parse(LabelsPastTheDataTest.ORDERS).materialize(
          LabelsPastTheDataTest.described("frames", connection), MaterializeOptions.builder()
              .model(SdmClient.KUMO_RELATIONAL).indices(List.of(1L, 2L)).anchorTime(LabelsPastTheDataTest.LATEST)
              .option("prediction_statistic", "mean").build());
      Map<String, Object> payload = GroupsAcrossTablesMoreTest.payload(request);
      assertEquals(Map.of("fields", List.of("prediction"), "prediction_statistic", "mean"), payload.get("output"));
      assertEquals("mean", ((Map<String, Object>) ((Map<String, Object>) payload.get("inference"))
          .get("inference_config")).get("output_type"));
    }
  }
}
