// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import static com.nvidia.sdm.InMemoryProviderExampleTest.*;

import java.util.*;
import org.junit.jupiter.api.Test;

/**
 * Target paths on a representative Source whose scans return extra rows. A row whose link names no
 * parent counts for nobody; the run reports it once per link, with the counts, and goes on.
 */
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

  /** The sale naming product 999, which no product holds, as the run reports it. */
  private static final String UNMATCHED_SALE =
      PartialSourceJourneyTest.Labelled.report("Sales.ProductKey", "Products.ProductKey", 0, 1);

  /**
   * A product the bridge holds no row of is in no category: its sales count for nobody, and its
   * category's total is 0. Only the sale naming no product is reported.
   *
   * <p>Assumptions: the bridge holds product 10 in category 1 twice and no row of product 20;
   * sale 0 (product 10) and sale 1 (product 20) are in the window, 10 each.
   */
  @Test void anAbsentBridgeEntryLeavesItsSalesToNoCategory() throws Exception {
    var labelled = PartialSourceJourneyTest.Labelled.of(schema(source(true)), QUERY);
    assertEquals(Map.of(1L, 10.0, 2L, 0.0, 3L, 0.0), labelled.numbers());
    assertEquals(List.of(UNMATCHED_SALE), labelled.reports());
  }

  @Test void duplicatePathsAndOutOfWindowOrphansDoNotChangeCompleteTotals() throws Exception {
    var labels = PartialSourceJourneyTest.labels(schema(source(false)), QUERY);
    assertEquals(Set.of(1L, 2L, 3L), labels.keySet());
    assertEquals(10.0, ((Number) labels.get(1L)).doubleValue());
    assertEquals(10.0, ((Number) labels.get(2L)).doubleValue());
    assertEquals(0.0, ((Number) labels.get(3L)).doubleValue());
  }

  /**
   * A bridge row naming no category, beside a valid row of the same product, counts for nobody and
   * is reported; the valid row still counts.
   *
   * <p>Assumptions: the bridge holds product 20 in category 2 and in category 999, which does not
   * exist; sale 1 (product 20) is in the window, 10.
   */
  @Test void aBrokenBridgeEdgeBesideAValidOneCountsForNobodyAndIsReported() throws Exception {
    var source = source(false);
    source.tables.put("Links", new InMemoryProviderExampleTest.Table(
        Map.of("ProductKey", INT, "CategoryKey", INT),
        Map.of("ProductKey", List.of(10L, 10L, 20L, 20L),
            "CategoryKey", List.of(1L, 1L, 2L, 999L))));
    var labelled = PartialSourceJourneyTest.Labelled.of(schema(source), QUERY);
    assertEquals(Map.of(1L, 10.0, 2L, 10.0, 3L, 0.0), labelled.numbers());
    assertEquals(List.of(PartialSourceJourneyTest.Labelled.report(
        "Links.CategoryKey", "Categories.CategoryKey", 0, 1), UNMATCHED_SALE), labelled.reports());
  }
}
