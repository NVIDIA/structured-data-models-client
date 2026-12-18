// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.time.LocalDateTime;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A refusal says why in one word a program acts on: {@link StructuredDataException#reason()}, one
 * of the core's {@code unknown_value}, {@code too_many_combinations}, {@code not_enough_history}
 * and {@code unsupported_theme}; empty where none fits. The {@code reason} entry of {@code details}
 * keeps its own meaning beside it. The same cases as the Python test {@code
 * test_refusal_reasons.py}, on the shop of {@link AccuracyReportTest.Shop}; {@link MaxGroupsTest}
 * has {@code too_many_combinations}.
 */
class RefusalReasonsTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);
  static final LocalDateTime PREDICT_AT = ANCHOR.plusDays(60);
  /** A filter comparing text by order, which the model does not serve. */
  static final String TEXT_ORDER =
      "PREDICT SUM(Sales.Amount WHERE Products.Kind > 'a', 0, 30, days) FOR EACH Customers.CustomerKey";

  /** {@code query} materialized on {@code schema} for {@code indices}, predicting at {@code at}. */
  static Request materialize(String query, Schema schema, List<?> indices, LocalDateTime at) {
    return PredictiveQuery.parse(query).materialize(schema, MaterializeOptions.builder()
        .model(SdmClient.KUMO_RELATIONAL).indices(indices).anchorTime(at).contextAnchorTime(ANCHOR).build());
  }

  /**
   * An index no customer holds is refused as an unknown value; {@code details}' {@code reason}
   * still names the rule.
   *
   * <p>Assumptions: no customer has the key 999.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aKeyNotInTheTableIsAnUnknownValue(String route) throws Exception {
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      Schema schema = shop.schema(route);
      var refused = assertThrows(StructuredDataException.class,
          () -> materialize(AccuracyReportTest.SPENT, schema, List.of(999L), PREDICT_AT));
      assertEquals(Optional.of("unknown_value"), refused.reason(), refused.getMessage());
      assertEquals("not_in_table", refused.details().get("reason"));
    }
  }

  /**
   * An anchor before the first sale is refused for want of history.
   *
   * <p>Assumptions: the first sale is in late 2023; the anchor is in 2020.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void anAnchorBeforeTheDataHasNotEnoughHistory(String route) throws Exception {
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      Schema schema = shop.schema(route);
      var refused = assertThrows(StructuredDataException.class, () -> materialize(
          AccuracyReportTest.SPENT, schema, List.of(0L), LocalDateTime.of(2020, 1, 1, 0, 0)));
      assertEquals(Optional.of("not_enough_history"), refused.reason(), refused.getMessage());
    }
  }

  /**
   * The labels of an anchor before the first sale are refused for want of history, as {@code
   * materialize} refuses it.
   *
   * <p>Assumptions: the first sale is in late 2023; the anchor is in 2020.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void theLabelsOfAnAnchorBeforeTheDataHaveNotEnoughHistory(String route) throws Exception {
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      Schema schema = shop.schema(route);
      var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(AccuracyReportTest.SPENT)
          .labels(schema, LabelsOptions.builder(10).anchorTime(LocalDateTime.of(2020, 1, 1, 0, 0)).build()));
      assertEquals(Optional.of("not_enough_history"), refused.reason(), refused.getMessage());
    }
  }

  /**
   * Text compared by order is refused as a theme the model does not serve, by {@code materialize}
   * and by {@code labels}; {@code labels} keeps the code in {@code details}' {@code reason}.
   *
   * <p>Assumptions: {@code Products.Kind} is text.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aPartTheModelDoesNotServeIsAnUnsupportedTheme(String route) throws Exception {
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      Schema schema = shop.schema(route);
      var made = assertThrows(StructuredDataException.class,
          () -> materialize(TEXT_ORDER, schema, List.of(0L), PREDICT_AT));
      var labelled = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(TEXT_ORDER)
          .labels(schema, LabelsOptions.builder(10).anchorTime(ANCHOR).build()));
      assertEquals(Optional.of("unsupported_theme"), made.reason(), made.getMessage());
      assertEquals(Optional.of("unsupported_theme"), labelled.reason(), labelled.getMessage());
      assertEquals("PQL_MODEL_NO_STRING_COMPARISON", labelled.details().get("reason"));
    }
  }

  /**
   * A query that does not parse is refused with no reason.
   *
   * <p>Assumptions: the query misses the aggregation's closing parenthesis.
   */
  @Test void aRefusalNoReasonFitsHasNone() throws Exception {
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      Schema schema = shop.schema("frames");
      var refused = assertThrows(StructuredDataException.class, () -> materialize(
          "PREDICT SUM(Sales.Amount, 0, 30, days FOR EACH Customers.CustomerKey", schema, List.of(0L), PREDICT_AT));
      assertEquals("INVALID_REQUEST", refused.code());
      assertEquals(Optional.empty(), refused.reason());
    }
  }

  /**
   * An error built without a reason has none, and one built with a reason keeps it as given.
   *
   * <p>Assumptions: the errors are built directly.
   */
  @Test void anErrorMadeByHandHasNoReasonUnlessGiven() {
    assertEquals(Optional.empty(), new StructuredDataException("no", "INVALID_REQUEST", Map.of(), null).reason());
    var given = new StructuredDataException("no", "INVALID_REQUEST", Map.of(), null, false, "unknown_value", null);
    assertEquals(Optional.of("unknown_value"), given.reason());
    assertEquals(Map.of(), given.details());
  }
}
