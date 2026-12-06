// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

class UndatedFilterNoticeTest {
  static final String QUERY = "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH customers.customer_id WHERE products.color = 'Red'";
  static final String NOTICE = "[UNDATED_FILTER_VALUES] This filter uses supplied values for all dates. Historical values are not reconstructed.";

  static MaterializeOptions options() {
    return MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
        .indices(List.of(2L, 3L)).numContextSamples(2).rowsPerCall(1)
        .anchorTime(AFilterOnALinkedTableTest.ANCHOR.plusDays(60))
        .contextAnchorTime(AFilterOnALinkedTableTest.ANCHOR).build();
  }

  static void checkLabels(PredictiveQuery query, Schema schema) {
    try (Table rows = query.labels(schema, LabelsOptions.builder(2)
        .anchorTime(AFilterOnALinkedTableTest.ANCHOR).build());
        FieldVector ids = rows.getVectorCopy(0); FieldVector target = rows.getVectorCopy(2)) {
      Map<Long, Double> labels = new LinkedHashMap<>();
      for (int i = 0; i < rows.getRowCount(); i++)
        labels.put(((Number) ids.getObject(i)).longValue(), ((Number) target.getObject(i)).doubleValue());
      assertEquals(Map.of(0L, 21.0, 1L, 19.0), labels);
    }
  }

  @SuppressWarnings("unchecked")
  static void checkRequest(Request request) throws Exception {
    assertEquals(2, request.payloads().size());
    Map<String, Object> payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
    Map<String, Object> table = (Map<String, Object>) ((Map<?, ?>) payload.get("context")).get("instance_table");
    List<String> columns = (List<String>) table.get("columns");
    Map<Long, Double> labels = new LinkedHashMap<>();
    for (List<Object> row : (List<List<Object>>) table.get("rows"))
      labels.put(((Number) row.get(columns.indexOf("__kumo_entity_ref_0"))).longValue(),
          ((Number) row.get(columns.indexOf("TARGET"))).doubleValue());
    assertEquals(Map.of(0L, 21.0, 1L, 19.0), labels);
  }

  @Test void labelsAndMaterializeShareOneNoticeWithoutChangingResults() throws Exception {
    var schema = AFilterOnALinkedTableTest.schema();
    var query = PredictiveQuery.parse(QUERY);
    var notices = AmbiguousLinksTest.warningsOf("UNDATED_FILTER_VALUES", () -> {
      checkLabels(query, schema);
      checkLabels(query, schema);
      checkRequest(query.materialize(schema, options()));
      checkRequest(query.materialize(schema, options()));
      return null;
    });
    assertEquals(1, notices.size(), notices::toString);
    assertTrue(notices.get(0).endsWith(NOTICE), notices::toString);
  }

  @Test void anIndependentQueryGetsItsOwnNotice() throws Exception {
    var schema = AFilterOnALinkedTableTest.schema();
    var notices = AmbiguousLinksTest.warningsOf("UNDATED_FILTER_VALUES", () -> {
      checkLabels(PredictiveQuery.parse(QUERY), schema);
      checkLabels(PredictiveQuery.parse(QUERY), schema);
      return null;
    });
    assertEquals(2, notices.size(), notices::toString);
  }

  @Test void aReusableMaterializerRetainsNoticesAcrossQueryObjects() throws Exception {
    var schema = AFilterOnALinkedTableTest.schema();
    try (var materializer = new RelationalMaterializer(schema)) {
      var notices = AmbiguousLinksTest.warningsOf("UNDATED_FILTER_VALUES", () -> {
        checkRequest(PredictiveQuery.parse(QUERY).materialize(materializer, options()));
        checkRequest(PredictiveQuery.parse(QUERY).materialize(materializer, options()));
        PredictiveQuery.parse(QUERY.replace("'Red'", "'Blue'"))
            .materialize(materializer, options());
        return null;
      });
      assertEquals(2, notices.size(), notices::toString);
    }
  }
}
