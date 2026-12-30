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
 * The path written in an aggregation picks which of two links a query follows. On the fixture of
 * {@link AmbiguousLinksTest}, orders reach addresses by the address billed and the one shipped to;
 * with no path written the query is refused.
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

  /**
   * With no path written, the count is refused, naming both links.
   *
   * <p>Assumptions: two foreign keys of orders point at the address key.
   */
  @Test
  void parallel_links_require_a_choice() {
    var refused = assertThrows(StructuredDataException.class, () -> labels(PredictiveQuery.parse(QUERY)));
    assertEquals("PQL_JOIN_AMBIGUOUS_FOREIGN_KEY", refused.details().get("reason"), refused.getMessage());
    assertTrue(refused.getMessage().contains("orders." + AmbiguousLinksTest.BILL_TO));
    assertTrue(refused.getMessage().contains("orders." + AmbiguousLinksTest.SHIP_TO));
  }

  /** The path through bill-to counts the orders billed to each address. */
  @Test
  void a_written_link_picks_the_bill_to_path() throws Exception {
    var got = labels(PredictiveQuery.parse(AmbiguousLinksTest.countThrough(AmbiguousLinksTest.BILL_TO)));
    assertFalse(got.isEmpty());
    assertEquals(AmbiguousLinksTest.expected(got, AmbiguousLinksTest.BILL_TO),
        got.stream().map(AmbiguousLinksTest.Label::label).toList());
  }

  /** The path through ship-to counts the orders shipped to each address. */
  @Test
  void a_written_link_picks_the_other_path() throws Exception {
    var got = labels(PredictiveQuery.parse(AmbiguousLinksTest.countThrough(AmbiguousLinksTest.SHIP_TO)));
    assertFalse(got.isEmpty());
    assertEquals(AmbiguousLinksTest.expected(got, AmbiguousLinksTest.SHIP_TO),
        got.stream().map(AmbiguousLinksTest.Label::label).toList());
  }

  /**
   * Each forecast part keeps the written path, through a snapshot of the request and of the part.
   *
   * <p>Assumptions: the query writes the bill-to link.
   */
  @Test
  void forecastPartsKeepTheChosenPath() throws Exception {
    Schema schema = AmbiguousLinksTest.schema(
        AmbiguousLinksTest.ADDRESSES_AND_ORDERS, AmbiguousLinksTest.TWO_LINKS);
    String query = AmbiguousLinksTest.countThrough(AmbiguousLinksTest.BILL_TO)
        .replace(" FOR EACH", " FORECAST 2 TIMEFRAMES FOR EACH");
    Request request = PredictiveQuery.parse(query)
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

  /**
   * Over a caller's own source, each forecast part keeps the written path.
   *
   * <p>Assumptions: the partial source answers previews and returns extra rows for value filters.
   */
  @ParameterizedTest @ValueSource(booleans = {false, true})
  void sourceForecastPartsKeepTheChosenPath(boolean partial) throws Exception {
    try (var allocator = new org.apache.arrow.memory.RootAllocator();
        var addresses = AmbiguousLinksTest.arrow(allocator, AmbiguousLinksTest.table("addresses"));
        var orders = AmbiguousLinksTest.arrow(allocator, AmbiguousLinksTest.table("orders"));
        var source = new GeneratedCasesTest.TablesSource(Map.of("addresses", addresses, "orders", orders), partial)) {
      Schema schema = Schema.fromSource(source)
          .withPrimaryKey("addresses", "address_id").withPrimaryKey("orders", "order_id")
          .withTimeColumn("orders", "placed").withRelationships(AmbiguousLinksTest.TWO_LINKS);
      Request request = PredictiveQuery.parse(AmbiguousLinksTest.countThrough(AmbiguousLinksTest.BILL_TO)
              .replace(" FOR EACH", " FORECAST 2 TIMEFRAMES FOR EACH"))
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
}
