// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * {@code via} picks the path a query follows where two tables are joined by more than one, as
 * Python's {@code via} does ({@code docs/development/designs/path-choice.md}). On the fixture of
 * {@link AmbiguousLinksTest}, orders reach addresses by the address billed and the one shipped to;
 * the query must choose which relationship to follow.
 */
@SuppressWarnings("unchecked")
class PathChoiceTest {
  static final String QUERY = AmbiguousLinksTest.countForEach("addresses.address_id");

  static List<AmbiguousLinksTest.Label> labels(PredictiveQuery query) throws Exception {
    Schema schema = AmbiguousLinksTest.schema(
        AmbiguousLinksTest.ADDRESSES_AND_ORDERS, AmbiguousLinksTest.TWO_LINKS);
    Request request = query.materialize(schema, MaterializeOptions.builder()
        .model(SdmClient.KUMO_RELATIONAL).indices(List.of(100L))
        .anchorTime(AmbiguousLinksTest.ANCHOR.plusDays(90))
        .contextAnchorTime(AmbiguousLinksTest.ANCHOR).build());
    return AmbiguousLinksTest.labelsOf((Map<String, Object>) com.nvidia.sdm.internal.Json.read(
        request.payloads().get(0).getBytes(StandardCharsets.UTF_8)));
  }

  @Test
  void parallel_links_require_a_choice() {
    var refused = assertThrows(StructuredDataException.class, () -> labels(PredictiveQuery.parse(QUERY)));
    assertTrue(refused.getMessage().contains("via"), refused.getMessage());
    assertTrue(refused.getMessage().contains("orders." + AmbiguousLinksTest.BILL_TO));
    assertTrue(refused.getMessage().contains("orders." + AmbiguousLinksTest.SHIP_TO));
  }

  @Test
  void via_picks_the_bill_to_path() throws Exception {
    var got = labels(PredictiveQuery.parse(QUERY).via(List.of("orders." + AmbiguousLinksTest.BILL_TO)));
    assertFalse(got.isEmpty());
    assertEquals(AmbiguousLinksTest.expected(got, AmbiguousLinksTest.BILL_TO),
        got.stream().map(AmbiguousLinksTest.Label::label).toList());
  }

  @Test
  void via_picks_the_other_path() throws Exception {
    var got = labels(PredictiveQuery.parse(QUERY).via(List.of("orders." + AmbiguousLinksTest.SHIP_TO)));
    assertFalse(got.isEmpty());
    assertEquals(AmbiguousLinksTest.expected(got, AmbiguousLinksTest.SHIP_TO),
        got.stream().map(AmbiguousLinksTest.Label::label).toList());
  }

  @Test
  void a_via_that_is_no_link_is_refused() {
    var query = PredictiveQuery.parse(QUERY).via(List.of("orders.placed"));
    var refused = assertThrows(StructuredDataException.class, () -> labels(query));
    assertTrue(refused.getMessage().contains("orders.placed"), refused.getMessage());
  }

  @Test
  void forecastPartsKeepTheChosenPath() throws Exception {
    Schema schema = AmbiguousLinksTest.schema(
        AmbiguousLinksTest.ADDRESSES_AND_ORDERS, AmbiguousLinksTest.TWO_LINKS);
    String query = QUERY.replace(" FOR EACH", " FORECAST 2 TIMEFRAMES FOR EACH");
    Request request = PredictiveQuery.parse(query).via(List.of("orders." + AmbiguousLinksTest.BILL_TO))
        .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(100L).anchorTime(AmbiguousLinksTest.ANCHOR.plusDays(90))
            .contextAnchorTime(AmbiguousLinksTest.ANCHOR).build());
    var snapshot = new java.io.ByteArrayOutputStream();
    request.writeTo(snapshot);
    request = Request.readFrom(new java.io.ByteArrayInputStream(snapshot.toByteArray()));
    List<Request> parts = request.parts().orElseThrow();
    assertEquals(2, parts.size());
    assertEquals(request.payloads(), parts.stream().flatMap(part -> part.payloads().stream()).toList());
    for (Request part : parts) {
      assertEquals("regression", ((Map<?, ?>) ((Map<?, ?>) com.nvidia.sdm.internal.Json.read(
          part.payloads().get(0).getBytes(StandardCharsets.UTF_8))).get("task")).get("kind"));
      assertEquals("addresses", part.entityTable());
      assertTrue(part.targetMovesWithTime());
      var saved = new java.io.ByteArrayOutputStream();
      part.writeTo(saved);
      Request restored = Request.readFrom(new java.io.ByteArrayInputStream(saved.toByteArray()));
      assertEquals(part.payloads(), restored.payloads());
      assertEquals(part.problemType(), restored.problemType());
      assertEquals(part.targetMovesWithTime(), restored.targetMovesWithTime());
    }
    var got = AmbiguousLinksTest.labelsOf((Map<String, Object>) com.nvidia.sdm.internal.Json.read(
        parts.get(0).payloads().get(0).getBytes(StandardCharsets.UTF_8)));
    assertFalse(got.isEmpty());
    assertEquals(AmbiguousLinksTest.expected(got, AmbiguousLinksTest.BILL_TO),
        got.stream().map(AmbiguousLinksTest.Label::label).toList());
  }

  @ParameterizedTest @ValueSource(booleans = {false, true})
  void sourceForecastPartsKeepTheChosenPath(boolean partial) throws Exception {
    try (var allocator = new org.apache.arrow.memory.RootAllocator();
        var addresses = AmbiguousLinksTest.arrow(allocator, AmbiguousLinksTest.table("addresses"));
        var orders = AmbiguousLinksTest.arrow(allocator, AmbiguousLinksTest.table("orders"));
        var source = new GeneratedCasesTest.TablesSource(Map.of("addresses", addresses, "orders", orders), partial)) {
      Schema schema = Schema.fromSource(source)
          .withPrimaryKey("addresses", "address_id").withPrimaryKey("orders", "order_id")
          .withTimeColumn("orders", "placed").withRelationships(AmbiguousLinksTest.TWO_LINKS);
      Request request = PredictiveQuery.parse(QUERY.replace(" FOR EACH", " FORECAST 2 TIMEFRAMES FOR EACH"))
          .via(List.of("orders." + AmbiguousLinksTest.BILL_TO))
          .materialize(schema, MaterializeOptions.builder().indices(100L)
              .anchorTime(AmbiguousLinksTest.ANCHOR.plusDays(90))
              .contextAnchorTime(AmbiguousLinksTest.ANCHOR).build());
      List<Request> parts = request.parts().orElseThrow();
      assertEquals(2, parts.size());
      var got = AmbiguousLinksTest.labelsOf((Map<String, Object>) com.nvidia.sdm.internal.Json.read(
          parts.get(0).payloads().get(0).getBytes(StandardCharsets.UTF_8)));
      assertFalse(got.isEmpty());
      assertEquals(AmbiguousLinksTest.expected(got, AmbiguousLinksTest.BILL_TO),
          got.stream().map(AmbiguousLinksTest.Label::label).toList());
    }
  }

  @Test
  void via_is_kept_and_checked() {
    var query = PredictiveQuery.parse(QUERY).via(List.of("orders.bill_to_address_id"));
    assertEquals(List.of("orders.bill_to_address_id"), query.via());
    assertEquals(List.of(), PredictiveQuery.parse(QUERY).via());
    assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(QUERY).via(List.of(" ")));
  }
}
