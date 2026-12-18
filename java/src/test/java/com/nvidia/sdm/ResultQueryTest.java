// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.time.LocalDateTime;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A result says what its query was, under {@code query} in its metadata, as the core writes it: the
 * query's {@code text}, its {@code entity}, its {@code filters}, the {@code window} and the date
 * ({@code on}) of each aggregation, and the {@code anchor_time} the predictions are made at. The
 * same cases as the Python test {@code test_a_result_says_its_query.py}, on the shop and the
 * scripted model of {@link AccuracyReportTest}.
 */
@SuppressWarnings("unchecked")
class ResultQueryTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);
  /** 2024-03-01 plus 60 days. */
  static final LocalDateTime PREDICT_AT = ANCHOR.plusDays(60);
  /** {@code PREDICT_AT}, as the core writes a time. */
  static final String AT = "2024-04-30T00:00:00";

  /** {@code query} materialized on {@code schema} for two customers. */
  static Request materialized(String query, Schema schema) {
    return PredictiveQuery.parse(query).materialize(schema, MaterializeOptions.builder()
        .model(SdmClient.KUMO_RELATIONAL).indices(List.of(0L, 1L)).anchorTime(PREDICT_AT)
        .contextAnchorTime(ANCHOR).build());
  }

  /** What {@code request}'s result says of its query, from a model that answers {@code answer}. */
  static Map<String, Object> said(Request request, Object answer) throws Exception {
    try (AccuracyReportTest.Endpoint endpoint = new AccuracyReportTest.Endpoint(payload -> answer);
        SdmClient client = endpoint.client()) {
      return (Map<String, Object>) client.predict(request, SdmClient.KUMO_RELATIONAL).metadata().get("query");
    }
  }

  /**
   * A sum filtered twice says its text, entity, both filters (the entity's first), its window, the
   * date it counts by, and the anchor.
   *
   * <p>Assumptions: sales are dated by {@code PurchasedAt}, their only date.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aResultSaysItsQueryItsFiltersWindowAndAnchor(String route) throws Exception {
    String query = "PREDICT SUM(Sales.Amount WHERE Sales.ProductKey = 101, 0, 30, days) "
        + "FOR EACH Customers.CustomerKey WHERE COUNT(Sales.*, -30, 0, days) > 0";
    Map<String, Object> expected = new LinkedHashMap<>();
    expected.put("text", query);
    expected.put("entity", "Customers.CustomerKey");
    expected.put("filters", List.of("COUNT(Sales.*, -30, 0, days) > 0", "Sales.ProductKey = 101"));
    expected.put("window", List.of(Map.of("start", 0L, "end", 30L, "unit", "days")));
    expected.put("on", List.of("Sales.PurchasedAt"));
    expected.put("anchor_time", AT);
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      assertEquals(expected, said(materialized(query, shop.schema(route)), 1.5));
    }
  }

  /**
   * A forecast of two steps says the query asked, its window, and the anchor of its first step.
   *
   * <p>Assumptions: the first step is asked at {@code PREDICT_AT}.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aForecastSaysItsQueryAndItsFirstStepsAnchor(String route) throws Exception {
    String query = "PREDICT SUM(Sales.Amount, 0, 7, days) FORECAST 2 TIMEFRAMES FOR EACH Customers.CustomerKey";
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      Map<String, Object> said = said(materialized(query, shop.schema(route)), 1.5);
      assertEquals(query, said.get("text"));
      assertEquals(List.of(Map.of("start", 0L, "end", 7L, "unit", "days")), said.get("window"));
      assertEquals(AT, said.get("anchor_time"));
    }
  }

  /**
   * A question of a column's value says no window, no date and no filter.
   *
   * <p>Assumptions: {@code Customers.Preference} is a column of the entity's own table.
   */
  @Test void aStaticQuestionSaysNoWindow() throws Exception {
    String query = AccuracyReportTest.PREFERENCE;
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      Map<String, Object> said = said(materialized(query, shop.schema("frames")), "a");
      assertEquals(query, said.get("text"));
      assertEquals(List.of(), said.get("window"));
      assertEquals(List.of(), said.get("on"));
      assertEquals(List.of(), said.get("filters"));
    }
  }

  /** {@code query}'s first part, gathered on the in-memory shop. */
  static Request firstPart(String query, AccuracyReportTest.Shop shop) throws Exception {
    return materialized(query, shop.schema("frames")).parts().orElseThrow().get(0);
  }

  /** A forecast of two steps, asked in parts. */
  static final String FORECAST =
      "PREDICT SUM(Sales.Amount, 0, 7, days) FORECAST 2 TIMEFRAMES FOR EACH Customers.CustomerKey";

  /**
   * A part of a forecast, predicted on its own, says nothing of its query, as a part does in
   * Python: what a result says of its query is materialize's, and a part was not materialized as a
   * question of its own, so no anchor of its own is known to say.
   *
   * <p>Assumptions: the core puts no query in a result's metadata itself.
   */
  @Test void aPartPredictedOnItsOwnSaysNoQuery() throws Exception {
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      assertNull(said(firstPart(FORECAST, shop), 1.5));
    }
  }

  /**
   * A part saved and read back says nothing of its query either.
   *
   * <p>Assumptions: the shop is in memory, so its part can be saved.
   */
  @Test void aPartReadBackSaysNoQuery() throws Exception {
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      ByteArrayOutputStream saved = new ByteArrayOutputStream();
      firstPart(FORECAST, shop).writeTo(saved);
      Request restored = Request.readFrom(new ByteArrayInputStream(saved.toByteArray()));
      assertNull(said(restored, 1.5));
    }
  }

  /**
   * A request saved and read back says of its query what it said before, its anchor too, which a
   * request read back takes from what was saved.
   *
   * <p>Assumptions: the shop is in memory, so its request can be saved.
   */
  @Test void aRequestReadBackSaysWhatItSaidOfItsQuery() throws Exception {
    try (AccuracyReportTest.Shop shop = new AccuracyReportTest.Shop()) {
      Request request = materialized(AccuracyReportTest.SPENT, shop.schema("frames"));
      ByteArrayOutputStream saved = new ByteArrayOutputStream();
      request.writeTo(saved);
      Request restored = Request.readFrom(new ByteArrayInputStream(saved.toByteArray()));
      Map<String, Object> said = said(request, 1.5);
      assertEquals(AT, said.get("anchor_time"));
      assertEquals(said, said(restored, 1.5));
    }
  }
}
