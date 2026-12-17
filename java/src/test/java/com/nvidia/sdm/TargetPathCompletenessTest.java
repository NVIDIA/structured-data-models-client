// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import static com.nvidia.sdm.InMemoryProviderExampleTest.*;

import java.util.*;
import org.junit.jupiter.api.Test;

/** Complete target paths on a representative Source whose scans return extra rows. */
class TargetPathCompletenessTest {
  private static OptimizedSourceTest.Memory source(boolean missingBridge) {
    var source = new OptimizedSourceTest.Memory(false, false);
    source.tables.clear();
    source.tables.put("Categories", new InMemoryProviderExampleTest.Table(
        Map.of("CategoryKey", INT), Map.of("CategoryKey", List.of(1L, 2L, 3L))));
    source.tables.put("Products", new InMemoryProviderExampleTest.Table(
        Map.of("ProductKey", INT), Map.of("ProductKey", List.of(10L, 20L))));
    source.tables.put("Links", new InMemoryProviderExampleTest.Table(
        Map.of("ProductKey", INT, "CategoryKey", INT),
        Map.of("ProductKey", missingBridge ? List.of(10L, 10L) : List.of(10L, 10L, 20L),
            "CategoryKey", missingBridge ? List.of(1L, 1L) : List.of(1L, 1L, 2L))));
    source.tables.put("Sales", new InMemoryProviderExampleTest.Table(
        Map.of("SaleKey", INT, "ProductKey", INT, "Amount", INT, "At", TIME),
        Map.of("SaleKey", List.of(0L, 1L, 2L, 3L), "ProductKey", List.of(10L, 20L, 999L, 10L),
            "Amount", List.of(10L, 10L, 999L, 0L),
            "At", List.of(OptimizedSourceTest.ANCHOR.plusDays(1),
                OptimizedSourceTest.ANCHOR.plusDays(30), OptimizedSourceTest.ANCHOR.plusDays(31),
                OptimizedSourceTest.ANCHOR.minusDays(1)))));
    return source;
  }

  private static Schema schema(OptimizedSourceTest.Memory source) {
    return Schema.fromSource(source, FromSourceOptions.builder()
        .primaryKey("Categories", "CategoryKey").primaryKey("Products", "ProductKey")
        .primaryKey("Sales", "SaleKey").timeColumn("Sales", "At").build())
        .withRelationships(List.of(
            new Relationship("Sales", "ProductKey", "Products", "ProductKey"),
            new Relationship("Links", "ProductKey", "Products", "ProductKey"),
            new Relationship("Links", "CategoryKey", "Categories", "CategoryKey")));
  }

  /** Each category's sales, through the product-category bridge and each product. */
  private static final String QUERY = "PREDICT SUM(Links.CategoryKey -> Links.ProductKey -> Products.ProductKey -> "
      + "Sales.ProductKey -> Sales.Amount, 0, 30, days) FOR EACH Categories.CategoryKey";

  @Test void absentBridgeEntryCannotBecomeAZeroCategoryTotal() {
    var schema = schema(source(true));
    var error = assertThrows(StructuredDataException.class,
        () -> PartialSourceJourneyTest.labels(schema, QUERY));
    assertEquals("INVALID_REQUEST", error.code());
    assertTrue(error.getMessage().contains("reach"));
  }

  @Test void duplicatePathsAndOutOfWindowOrphansDoNotChangeCompleteTotals() throws Exception {
    var labels = PartialSourceJourneyTest.labels(schema(source(false)), QUERY);
    assertEquals(Set.of(1L, 2L, 3L), labels.keySet());
    assertEquals(10.0, ((Number) labels.get(1L)).doubleValue());
    assertEquals(10.0, ((Number) labels.get(2L)).doubleValue());
    assertEquals(0.0, ((Number) labels.get(3L)).doubleValue());
  }

  @Test void validBridgeEdgeCannotHideAnotherBrokenRequiredEdge() {
    var source = source(false);
    source.tables.put("Links", new InMemoryProviderExampleTest.Table(
        Map.of("ProductKey", INT, "CategoryKey", INT),
        Map.of("ProductKey", List.of(10L, 10L, 20L, 20L),
            "CategoryKey", List.of(1L, 1L, 2L, 999L))));
    var error = assertThrows(StructuredDataException.class,
        () -> PartialSourceJourneyTest.labels(schema(source), QUERY));
    assertEquals("INVALID_REQUEST", error.code());
    assertTrue(error.getMessage().contains("reach"));
  }
}
