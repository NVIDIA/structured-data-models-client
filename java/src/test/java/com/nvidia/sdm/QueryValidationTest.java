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
  @Test
  void previewsGroupsAndPredicatesWithTheDatabaseClosed() throws Exception {
    Schema schema;
    try (Connection db = GroupsAcrossTablesTest.shop(false)) {
      schema = GroupsAcrossTablesTest.described("duckdb", db, false);
    }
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

    var invalid = PredictiveQuery.parse(
        "PREDICT COUNT(sales.* WHERE sales.sold_at > 20240101/00/123456, 0, 30, days) "
            + "FOR EACH customers.customer_id").validate(schema);
    assertFalse(invalid.valid());
    assertTrue(invalid.errors().get(0).contains("20240101/00/123456"));
  }

  @Test
  void validatesALinkedDateWithoutAskingTheCustomSourceForRows() throws Exception {
    try (var fixture = new PartialSourceJourneyTest.Fixture(true, "details")) {
      fixture.source.requests.clear();
      var result = PredictiveQuery.parse(PartialSourceJourneyTest.SUM + "Sales.CustomerKey")
          .validate(fixture.schema);
      assertTrue(result.valid(), result.errors().toString());
      assertEquals(List.of(new Column("Sales", "CustomerKey")), result.entity().columns());
      assertEquals("SUM", result.target().operation());
      assertEquals(new Column("Sales", "Amount"), result.target().column());
      assertTrue(fixture.source.requests.isEmpty());
    }
  }

  @Test
  void distinguishesACompositeKeyFromAnInvalidTarget() throws Exception {
    try (Connection db = CompositeEntitiesTest.budgets(0)) {
      Schema schema = Schema.fromSource(DuckDbSource.of(db), FromSourceOptions.builder()
          .primaryKey("Budget", "StoreKey", "Month").checkKeys(false).build());
      var result = PredictiveQuery.parse(CompositeEntitiesTest.QUERY).validate(schema);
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
}
