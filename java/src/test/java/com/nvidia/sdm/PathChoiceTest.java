// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * {@code via} picks the path a query follows where two tables are joined by more than one, as
 * Python's {@code via} does ({@code docs/development/designs/path-choice.md}). On the fixture of
 * {@link AmbiguousLinksTest}, orders reach addresses by the address billed and the one shipped to;
 * the last order names no ship-to address, so the bill-to path reaches more orders and is followed
 * unless {@code via} names the other.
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
  void the_path_most_rows_follow_is_taken() throws Exception {
    var got = labels(PredictiveQuery.parse(QUERY));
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
  void via_is_kept_and_checked() {
    var query = PredictiveQuery.parse(QUERY).via(List.of("orders.bill_to_address_id"));
    assertEquals(List.of("orders.bill_to_address_id"), query.via());
    assertEquals(List.of(), PredictiveQuery.parse(QUERY).via());
    assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(QUERY).via(List.of(" ")));
  }
}
