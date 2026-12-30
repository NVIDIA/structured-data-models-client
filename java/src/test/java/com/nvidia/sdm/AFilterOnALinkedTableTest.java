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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A filter of an aggregation on a column of the table a link points at: each sale's product color is read and
 * the red ones kept (owner, 1 Dec). A sale with no product, or one naming no product, is not kept. The same cases
 * as {@code test_a_filter_on_a_linked_table.py}.
 */
@SuppressWarnings("unchecked")
class AFilterOnALinkedTableTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final int[] OFFSETS = {-40, -20, 1, 10, 29, 30, 31, 45};
  static final int SALES = 40;
  static final String[] COLORS = {"Red", "Blue", "Red", null, "Green"};

  static Long product(int sale) {
    return sale % 9 == 0 ? null : sale % 11 == 0 ? 99L : (long) (sale % COLORS.length);
  }

  static BigIntVector longs(RootAllocator allocator, String name, Long[] values) {
    var vector = new BigIntVector(name, allocator);
    vector.allocateNew(values.length);
    for (int i = 0; i < values.length; i++) {
      if (values[i] == null) vector.setNull(i);
      else vector.set(i, values[i]);
    }
    vector.setValueCount(values.length);
    return vector;
  }

  static Schema schema() {
    try (RootAllocator allocator = new RootAllocator()) {
      var color = new VarCharVector("color", allocator);
      color.allocateNew(COLORS.length);
      for (int i = 0; i < COLORS.length; i++) {
        if (COLORS[i] == null) color.setNull(i);
        else color.set(i, COLORS[i].getBytes(StandardCharsets.UTF_8));
      }
      color.setValueCount(COLORS.length);
      var amount = new Float8Vector("amount", allocator);
      var at = new TimeStampMilliVector("at", allocator);
      amount.allocateNew(SALES);
      at.allocateNew(SALES);
      Long[] saleIds = new Long[SALES], customers = new Long[SALES], products = new Long[SALES];
      for (int i = 0; i < SALES; i++) {
        saleIds[i] = (long) i;
        customers[i] = (long) (i % 4);
        products[i] = product(i);
        amount.set(i, i % 7 + 1.0);
        at.set(i, ANCHOR.plusDays(OFFSETS[i % OFFSETS.length]).toEpochDay() * 86_400_000L);
      }
      amount.setValueCount(SALES);
      at.setValueCount(SALES);
      Map<String, Table> tables = new LinkedHashMap<>();
      tables.put("products", new Table(List.of(longs(allocator, "product_id", new Long[] {0L, 1L, 2L, 3L, 4L}), color)));
      tables.put("customers", new Table(List.of(longs(allocator, "customer_id", new Long[] {0L, 1L, 2L, 3L}))));
      tables.put("sales", new Table(List.of(longs(allocator, "sale_id", saleIds),
          longs(allocator, "customer_id", customers), longs(allocator, "product_id", products), amount, at)));
      try {
        return Schema.fromData(tables).withPrimaryKey("products", "product_id")
            .withPrimaryKey("customers", "customer_id").withPrimaryKey("sales", "sale_id")
            .withTimeColumn("sales", "at")
            .withRelationships(List.of(new Relationship("sales", "product_id", "products", "product_id"),
                new Relationship("sales", "customer_id", "customers", "customer_id")));
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  static boolean red(int sale) {
    Long product = product(sale);
    return product != null && product < COLORS.length && "Red".equals(COLORS[(int) (long) product]);
  }

  @ParameterizedTest
  @ValueSource(strings = {"SUM", "COUNT"})
  void anAggregationKeepsTheRowsWhoseParentHoldsTheValue(String aggregation) throws Exception {
    String column = aggregation.equals("SUM") ? "amount" : "*";
    Request request = PredictiveQuery.parse("PREDICT " + aggregation + "(sales." + column
            + " WHERE products.color = 'Red', 0, 30, days) FOR EACH customers.customer_id")
        .materialize(schema(), MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(List.of(0L, 1L, 2L, 3L)).anchorTime(ANCHOR.plusDays(60)).contextAnchorTime(ANCHOR).build());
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
        if (sale % 4 == customer && red(sale) && at > day && at <= day + 30)
          want += aggregation.equals("SUM") ? sale % 7 + 1 : 1;
      }
      assertEquals(want, ((Number) row.get(target)).doubleValue(), 1e-4, customer + " at " + day);
    }
  }
}
