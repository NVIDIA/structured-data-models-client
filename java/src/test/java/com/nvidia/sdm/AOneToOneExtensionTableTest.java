// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.nio.charset.StandardCharsets;
import java.time.LocalDate;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

/**
 * A one-to-one extension table, whose key is also its link to the table it extends, is followed like any other
 * link; the request writes the link as a copy of the key (owner, 1 Dec). The same cases as
 * {@code test_a_one_to_one_extension_table.py}.
 */
@SuppressWarnings("unchecked")
class AOneToOneExtensionTableTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final int[] OFFSETS = {-40, -20, 1, 10, 29, 30, 31, 45};
  static final int SALES = 40;

  static BigIntVector longs(RootAllocator allocator, String name, long... values) {
    var vector = new BigIntVector(name, allocator);
    vector.allocateNew(values.length);
    for (int i = 0; i < values.length; i++) vector.set(i, values[i]);
    vector.setValueCount(values.length);
    return vector;
  }

  static Schema schema() {
    try (RootAllocator allocator = new RootAllocator()) {
      var tier = new VarCharVector("tier", allocator);
      String[] tiers = {"gold", "silver", "gold", "bronze", "gold"};
      tier.allocateNew(tiers.length);
      for (int i = 0; i < tiers.length; i++) tier.set(i, tiers[i].getBytes(StandardCharsets.UTF_8));
      tier.setValueCount(tiers.length);
      long[] saleIds = new long[SALES], customers = new long[SALES];
      var amount = new Float8Vector("amount", allocator);
      var at = new TimeStampMilliVector("at", allocator);
      amount.allocateNew(SALES);
      at.allocateNew(SALES);
      for (int i = 0; i < SALES; i++) {
        saleIds[i] = i;
        customers[i] = i % 5;
        amount.set(i, i % 7 + 1.0);
        at.set(i, ANCHOR.plusDays(OFFSETS[i % OFFSETS.length]).toEpochDay() * 86_400_000L);
      }
      amount.setValueCount(SALES);
      at.setValueCount(SALES);
      Map<String, Table> tables = new LinkedHashMap<>();
      tables.put("customers", new Table(List.of(longs(allocator, "customer_id", 0, 1, 2, 3, 4))));
      tables.put("customer_details", new Table(List.of(longs(allocator, "customer_id", 0, 1, 2, 3, 9), tier)));
      tables.put("sales", new Table(List.of(longs(allocator, "sale_id", saleIds),
          longs(allocator, "customer_id", customers), amount, at)));
      try {
        return Schema.fromData(tables).withPrimaryKey("customers", "customer_id")
            .withPrimaryKey("customer_details", "customer_id").withPrimaryKey("sales", "sale_id")
            .withTimeColumn("sales", "at")
            .withRelationships(List.of(
                new Relationship("customer_details", "customer_id", "customers", "customer_id"),
                new Relationship("sales", "customer_id", "customers", "customer_id")));
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  static void check(String query, List<Long> indices) throws Exception {
    Request request = PredictiveQuery.parse(query)
        .materialize(schema(), MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(indices).anchorTime(ANCHOR.plusDays(60)).contextAnchorTime(ANCHOR).build());
    var payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
    var table = (Map<String, Object>) ((Map<String, Object>) payload.get("context")).get("instance_table");
    List<String> columns = (List<String>) table.get("columns");
    int entity = columns.indexOf("__kumo_entity_ref_0"), anchor = columns.indexOf("__kumo_anchor_time"),
        target = columns.indexOf("TARGET");
    var rows = (List<List<Object>>) table.get("rows");
    assertFalse(rows.isEmpty());
    for (List<Object> row : rows) {
      long customer = ((Number) row.get(entity)).longValue();
      long day = LocalDate.parse(row.get(anchor).toString().substring(0, 10)).toEpochDay() - ANCHOR.toEpochDay();
      double want = 0;
      for (int sale = 0; sale < SALES; sale++) {
        int at = OFFSETS[sale % OFFSETS.length];
        if (sale % 5 == customer && at > day && at <= day + 30) want += sale % 7 + 1;
      }
      assertEquals(want, ((Number) row.get(target)).doubleValue(), 1e-4, customer + " at " + day);
    }
  }

  @Test void aSchemaWithAnExtensionTableIsAnswered() throws Exception {
    check("PREDICT SUM(sales.amount, 0, 30, days) FOR EACH customers.customer_id", List.of(0L, 1L, 2L, 3L, 4L));
  }

  /**
   * Per details row: the sales of the customer it extends, along the path through the customer's key.
   *
   * <p>Assumptions: the key of customer_details is also its link to customers.
   */
  @Test void theExtensionTableIsAnEntity() throws Exception {
    check("PREDICT SUM(customers.customer_id -> sales.customer_id -> sales.amount, 0, 30, days) "
        + "FOR EACH customer_details.customer_id", List.of(0L, 1L, 2L, 3L));
  }
}
