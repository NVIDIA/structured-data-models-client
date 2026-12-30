// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * {@code maxGroups}: the most groups a request for each value of a column predicts for. Such a
 * request says how many groups it predicts for, in how many model calls, and the limit; past the
 * limit it is refused before any model call. The client passes the option as given, and the core
 * checks it. The same cases as the Python test {@code test_max_groups.py}, on the customers and
 * transactions of {@link PerValueEntitiesTest}.
 */
class MaxGroupsTest {
  /** One prediction for each city. The fixture holds seven cities. */
  static final String PER_CITY = PerValueEntitiesTest.SUM_PER + PerValueEntitiesTest.CITY;

  /** {@code query} for {@code indices} on {@code route}'s customers and transactions, as {@code more} says. */
  static PerValueEntitiesTest.Said asked(String route, String query, List<?> indices,
      Function<MaterializeOptions.Builder, MaterializeOptions.Builder> more) throws Exception {
    if (route.equals("frames"))
      return PerValueEntitiesTest.materialize(query, PerValueEntitiesTest.shop(), indices, more);
    try (Connection connection = PerValueEntitiesTest.database(route, false)) {
      return PerValueEntitiesTest.materialize(query, PerValueEntitiesTest.described(route, connection), indices, more);
    }
  }

  /** The statements of groups among what {@code said} wrote, each from its code on. */
  static List<String> statements(PerValueEntitiesTest.Said said) {
    return said.warnings().stream().filter(line -> line.contains("[GROUP_CALLS]"))
        .map(line -> line.substring(line.indexOf("[GROUP_CALLS]"))).toList();
  }

  /**
   * A request for each city is answered. It says once how many groups it predicts for, in how many
   * model calls, and the limit: {@code maxGroups} as given, or 10,000.
   *
   * <p>Assumptions: seven cities asked; one call scores up to 10,000 entities by default.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {"frames||10,000", "frames|7|7", "duckdb||10,000", "duckdb|7|7"})
  void aRequestForGroupsSaysItsGroupsCallsAndLimit(String route, Long given, String limit) throws Exception {
    var said = asked(route, PER_CITY, PerValueEntitiesTest.ALL_CITIES,
        options -> given == null ? options : options.maxGroups(given));
    assertEquals(1, said.calls());
    assertEquals(List.of("[GROUP_CALLS] You are predicting for each value of customers.city. This request "
        + "predicts for 7 of these groups in one model call; the limit is " + limit + "."), statements(said));
  }

  /**
   * Seven groups at two a call are asked in four model calls, and the statement says four.
   *
   * <p>Assumptions: in memory; {@code rowsPerCall(2)}, so ceil(7 / 2) = 4 calls.
   */
  @Test void rowsPerCallSetsTheCallsARequestForGroupsStates() throws Exception {
    var said = asked("frames", PER_CITY, PerValueEntitiesTest.ALL_CITIES, options -> options.rowsPerCall(2));
    assertEquals(4, said.calls());
    assertEquals(List.of("[GROUP_CALLS] You are predicting for each value of customers.city. This request "
        + "predicts for 7 of these groups in 4 model calls; the limit is 10,000."), statements(said));
  }

  /**
   * One group past {@code maxGroups} is refused as too many combinations. The refusal gives the
   * counts in its details and spells the way out in Java.
   *
   * <p>Assumptions: seven cities asked, {@code maxGroups(6)}; one call by default, four at two rows a
   * call.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "frames||1|one model call", "frames|2|4|4 model calls",
      "duckdb||1|one model call", "duckdb|2|4|4 model calls"})
  void pastTheLimitARequestForGroupsIsRefused(String route, Long perCall, long calls, String inCalls) {
    var refused = assertThrows(StructuredDataException.class, () -> asked(route, PER_CITY,
        PerValueEntitiesTest.ALL_CITIES,
        options -> perCall == null ? options.maxGroups(6) : options.maxGroups(6).rowsPerCall(perCall)));
    assertEquals("INVALID_REQUEST", refused.code());
    assertEquals(Optional.of("too_many_combinations"), refused.reason());
    Map<String, Object> counts = new LinkedHashMap<>();
    for (String name : List.of("column", "groups", "calls", "limit"))
      counts.put(name, refused.details().get(name) instanceof Number n ? (Object) n.longValue() : refused.details().get(name));
    assertEquals(Map.of("column", "customers.city", "groups", 7L, "calls", calls, "limit", 6L), counts);
    assertEquals("You are predicting for each value of customers.city. This request would predict for 7 of "
        + "these groups in " + inCalls + ", more than the limit of 6, so it was refused before any model call. "
        + "Raise the limit with MaterializeOptions.builder().maxGroups(7), or pass fewer indices.",
        refused.getMessage());
  }

  /**
   * A forecast for more groups than {@code maxGroups} is refused before any step runs, naming no
   * step.
   *
   * <p>Assumptions: seven cities asked, {@code maxGroups(6)}, two steps.
   */
  @Test void aForecastPastTheLimitIsRefusedNamingNoStep() {
    var refused = assertThrows(StructuredDataException.class, () -> asked("frames",
        "PREDICT SUM(transactions.amount, 0, 30, days) FORECAST 2 TIMEFRAMES FOR EACH " + PerValueEntitiesTest.CITY,
        PerValueEntitiesTest.ALL_CITIES, options -> options.maxGroups(6)));
    assertEquals(Optional.of("too_many_combinations"), refused.reason(), refused.getMessage());
    assertEquals(7L, ((Number) refused.details().get("groups")).longValue(), refused.getMessage());
    assertFalse(refused.getMessage().contains("forecast step"), refused.getMessage());
  }

  /**
   * A {@code maxGroups} below one is refused, naming the field, in the core's words.
   *
   * <p>Assumptions: in memory; one city asked, within any valid limit.
   */
  @ParameterizedTest
  @ValueSource(longs = {0, -1})
  void aMaxGroupsBelowOneIsRefused(long given) {
    var refused = assertThrows(StructuredDataException.class,
        () -> asked("frames", PER_CITY, List.of("Paris"), options -> options.maxGroups(given)));
    assertEquals("INVALID_REQUEST", refused.code());
    assertEquals("max_groups", refused.details().get("field"));
    assertEquals("below_one", refused.details().get("reason"));
    assertEquals(Optional.empty(), refused.reason());
    assertEquals("max_groups is the most groups one request may predict for, so it is a whole number of at "
        + "least one, and the value given is not.", refused.getMessage());
  }

  /**
   * {@code maxGroups} limits only a request for each value of a column: a request for each customer
   * key goes past it and says nothing of groups.
   *
   * <p>Assumptions: in memory; three customer keys asked, {@code maxGroups(1)}.
   */
  @Test void aRequestForAKeyIsNotLimited() throws Exception {
    var said = asked("frames", PerValueEntitiesTest.SUM_PER + "customers.cid", List.of(0L, 1L, 2L),
        options -> options.maxGroups(1));
    assertEquals(1, said.calls());
    assertEquals(List.of(), statements(said));
  }
}
