// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.QueryValidationResult.Column;
import com.nvidia.sdm.QueryValidationResult.Window;
import java.sql.Connection;
import java.util.List;
import org.junit.jupiter.api.Test;

class QueryValidationTest {
  private static Schema closedShop() throws Exception {
    try (Connection db = QueryFixtures.shop(false)) {
      return QueryFixtures.described("duckdb", db, false);
    }
  }

  @Test
  void previewsGroupsAndPredicatesWithTheDatabaseClosed() throws Exception {
    Schema schema = closedShop();
    var query = PredictiveQuery.parse(
        "PREDICT COUNT(sales.* WHERE sales.amount > 10, 0, 30, days) > 0 "
            + "FOR EACH (promotions.promotion_id, customers.gender)");
    var result = query.validate(schema);
    assertTrue(result.valid(), result.errors().toString());
    assertEquals(List.of(), result.errors());
    var columns = result.entity().columns();
    assertEquals(
        List.of(new Column("promotions", "promotion_id"), new Column("customers", "gender")),
        columns);
    assertThrows(UnsupportedOperationException.class, columns::clear);
    assertNull(result.entity().condition());
    assertEquals(">", result.target().operation());
    var count = result.target().arguments().get(0);
    assertEquals("COUNT", count.operation());
    assertEquals("sales", count.column().table());
    assertEquals("*", count.column().name());
    assertEquals(new Window(0, 30, "days"), count.window());
    assertEquals(0, count.window().start());
    assertEquals(30, count.window().end());
    assertEquals("days", count.window().unit());
    assertEquals(">", count.condition().operation());
    assertEquals(new Column("sales", "amount"), count.condition().arguments().get(0).column());
    assertEquals("10", count.condition().arguments().get(1).value());
    assertEquals("0", result.target().arguments().get(1).value());
    var repeated = query.validate(schema);
    assertEquals(result, repeated);
    assertEquals(result.hashCode(), repeated.hashCode());
    assertTrue(result.toString().contains("promotion_id"));
    assertEquals(1L, result.forecastSteps());
  }

  @Test
  void rejectsAPackedDateAsAQueryError() throws Exception {
    var invalid = PredictiveQuery.parse(
        "PREDICT COUNT(sales.* WHERE sales.sold_at > 20240101/00/123456, 0, 30, days) "
            + "FOR EACH customers.customer_id").validate(closedShop());
    assertFalse(invalid.valid());
    assertTrue(invalid.errors().get(0).contains("20240101/00/123456"));
  }

  @Test
  void keepsTheDayFirstLiteralInTheCondition() throws Exception {
    var result = PredictiveQuery.parse(
        "PREDICT SUM(sales.amount WHERE sales.sold_at > 13/01/2024, 0, 30, days) "
            + "FOR EACH customers.customer_id").validate(closedShop());
    assertTrue(result.valid(), result.errors().toString());
    assertEquals("13/01/2024", result.target().condition().arguments().get(1).value());
  }

  @Test
  void distinguishesACompositeKeyFromAnInvalidTarget() throws Exception {
    try (Connection db = QueryFixtures.budgets(0)) {
      Schema schema = Schema.fromSource(DuckDbSource.of(db), FromSourceOptions.builder()
          .primaryKey("Budget", "StoreKey", "Month").checkKeys(false).build());
      var result = PredictiveQuery.parse("PREDICT Budget.Target FOR EACH Budget.(StoreKey, Month)")
          .validate(schema);
      assertTrue(result.valid(), result.errors().toString());
      assertEquals(List.of(new Column("Budget", "StoreKey"), new Column("Budget", "Month")),
          result.entity().columns());
      assertEquals("COLUMN", result.target().operation());
      assertEquals(new Column("Budget", "Target"), result.target().column());
      var invalid = PredictiveQuery.parse("PREDICT Budget.missing FOR EACH Budget.(StoreKey, Month)")
          .validate(schema);
      assertFalse(invalid.valid());
      assertTrue(invalid.errors().stream().anyMatch(error -> error.contains("missing")));
      assertNull(invalid.entity());
      assertNull(invalid.target());
    }
  }

  @Test
  void refusesForecastWithAnAssumptionWithoutThrowing() throws Exception {
    var result = PredictiveQuery.parse(
        "PREDICT SUM(sales.amount, 0, 30, days) FORECAST 3 TIMEFRAMES "
            + "FOR EACH customers.customer_id ASSUMING COUNT(sales.*, 0, 30, days) > 0")
        .validate(closedShop());
    assertFalse(result.valid());
    assertTrue(result.errors().get(0).contains("FORECAST and ASSUMING"), result.errors().toString());
    assertNull(result.forecastSteps());
    assertNull(result.resolvedText());
    assertNull(result.assuming());
  }

  @Test
  void suggestsACorrectionForAQuotedNumber() throws Exception {
    var result = PredictiveQuery.parse(
        "PREDICT SUM(sales.amount WHERE sales.amount > '10', 0, 30, days) FOR EACH customers.customer_id")
        .validate(closedShop());
    assertFalse(result.valid());
    assertTrue(result.errors().get(0).contains("Use sales.amount > 10."), result.errors().toString());
  }

  @Test
  void keepsForecastStepsAndTheDateOfTheTarget() throws Exception {
    String path = "customers.customer_id -> sales.customer_id -> sales.amount";
    var result = PredictiveQuery.parse(
        "PREDICT SUM(" + path + ", 0, 30, days ON sales.sold_at) "
            + "FORECAST 3 TIMEFRAMES FOR EACH customers.customer_id").validate(closedShop());
    assertTrue(result.valid(), result.errors().toString());
    assertEquals(3L, result.forecastSteps());
    assertEquals(new Column("sales", "sold_at"), result.target().timeColumn());
    assertTrue(result.resolvedText().contains(path), result.resolvedText());
  }

  @Test
  void separatesHistoricalEligibilityFromTheAssumption() throws Exception {
    var result = PredictiveQuery.parse(
        "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH customers.customer_id "
            + "WHERE COUNT(sales.*, -INF, 0, days) > 0 ASSUMING COUNT(sales.*, 0, 30, days) > 0")
        .validate(closedShop());
    assertTrue(result.valid(), result.errors().toString());
    assertEquals(new Window(null, 0, "days"), result.entity().condition().arguments().get(0).window());
    assertEquals(">", result.assuming().operation());
    assertEquals(new Window(0, 30, "days"), result.assuming().arguments().get(0).window());
  }

  @Test
  void preservesTheRankLimitAndExplicitScoringIds() throws Exception {
    var result = PredictiveQuery.parse(
        "PREDICT LIST_DISTINCT(sales.promotion_id, 0, 30, days) "
            + "RANK TOP 2 FOR customers.customer_id IN (2, 1)").validate(closedShop());
    assertTrue(result.valid(), result.errors().toString());
    assertEquals("2", result.topK());
    var ids = result.entity().ids();
    assertEquals("IN", ids.operation());
    assertEquals(List.of("2", "1"),
        ids.arguments().get(1).arguments().stream().map(QueryValidationResult.Expression::value).toList());
  }
}
