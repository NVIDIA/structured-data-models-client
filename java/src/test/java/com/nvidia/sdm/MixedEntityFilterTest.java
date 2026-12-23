// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static com.nvidia.sdm.PerValueEntitiesTest.*;
import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.time.LocalDateTime;
import java.util.*;
import java.util.stream.Stream;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * An entity filter that mixes a condition on the entity's own column and an aggregate, under
 * {@code AND}, {@code OR}, {@code NOT} and nested, with an ordinary primary-key entity: {@code FOR
 * EACH customers.cid}. The context examples at every anchor are the customers a direct computation
 * keeps, in memory and over DuckDB. A finite window works today; an open start ({@code -INF})
 * fails with {@code INTERNAL_ERROR} however it is combined. The fixture is {@link
 * PerValueEntitiesTest}'s; the Python twin is {@code test_mixed_entity_filter.py}; the design is
 * {@code docs/development/designs/mixed-entity-filter.md}.
 */
class MixedEntityFilterTest {
  static final String TARGET = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.cid WHERE ";
  static final String COL = "customers.segment = 'retail'";
  static final String VIP = "customers.vip = true";

  /** The filter's aggregate parts: a finite window, and one with an open start. */
  static final String FINITE = "COUNT(transactions.*, -30, 0, days) > 0";
  static final String OPEN = "COUNT(transactions.*, -INF, 0, days) > 0";

  /** Which of the three parts a customer meets at an anchor. */
  record Parts(boolean col, boolean agg, boolean vip) {}

  /** A filter, with {@code AGG} for its aggregate, and what it keeps, computed directly. */
  record Case(String where, Predicate keeps) {
    @Override public String toString() {
      return where;
    }
  }

  interface Predicate {
    boolean test(Parts p);
  }

  static final List<Case> CASES = List.of(
      new Case("AGG", p -> p.agg()),
      new Case("NOT AGG", p -> !p.agg()),
      new Case(COL + " AND AGG", p -> p.col() && p.agg()),
      new Case(COL + " OR AGG", p -> p.col() || p.agg()),
      new Case("AGG OR " + COL, p -> p.agg() || p.col()),
      new Case(COL + " AND NOT AGG", p -> p.col() && !p.agg()),
      new Case(COL + " OR NOT AGG", p -> p.col() || !p.agg()),
      new Case("NOT (" + COL + " OR AGG)", p -> !(p.col() || p.agg())),
      new Case("NOT (" + COL + " AND AGG)", p -> !(p.col() && p.agg())),
      new Case("(" + COL + " AND AGG) OR " + VIP, p -> (p.col() && p.agg()) || p.vip()),
      new Case("(" + COL + " OR AGG) AND " + VIP, p -> (p.col() || p.agg()) && p.vip()));

  static Stream<Arguments> cases() {
    return CASES.stream().flatMap(c -> Stream.of(Arguments.of(c, "memory"), Arguments.of(c, "duckdb")));
  }

  /** The customer has a transaction in the window up to the anchor: 30 days, or all time. */
  static boolean active(int i, LocalDateTime anchor, boolean open) {
    for (int row = 0; row < TRANSACTIONS; row++) {
      LocalDateTime at = days(OFFSETS[row % OFFSETS.length]);
      boolean after = open || at.isAfter(anchor.minusDays(WINDOW));
      if (row % CUSTOMERS == i && after && !at.isAfter(anchor)) return true;
    }
    return false;
  }

  static void check(Case c, String source, boolean open) throws Exception {
    String query = TARGET + c.where().replace("AGG", open ? OPEN : FINITE);
    Said said;
    if (source.equals("duckdb")) {
      try (Connection connection = database("duckdb", false)) {
        said = materialize(query, described("duckdb", connection), List.of(0L, 1L, 2L));
      }
    } else {
      said = materialize(query, shop(), List.of(0L, 1L, 2L));
    }
    Map<LocalDateTime, List<Long>> got = new TreeMap<>();
    for (var row : instances(said, "context"))
      got.computeIfAbsent(time(row.get("__kumo_anchor_time")), k -> new ArrayList<>())
          .add(((Number) row.get("__kumo_entity_ref_0")).longValue());
    assertTrue(got.containsKey(ANCHOR), got::toString);
    for (var anchor : got.entrySet()) {
      List<Long> want = new ArrayList<>();
      for (int i = 0; i < CUSTOMERS; i++) {
        var parts = new Parts(!CORPORATE.contains(i), active(i, anchor.getKey(), open), i % 3 == 0);
        if (!days(JOINED[i]).isAfter(anchor.getKey()) && c.keeps().test(parts)) want.add((long) i);
      }
      List<Long> have = new ArrayList<>(anchor.getValue());
      Collections.sort(have);
      assertEquals(want, have, "at " + anchor.getKey());
    }
  }

  /** Works today: a guard. */
  @ParameterizedTest(name = "{1}: {0}")
  @MethodSource("cases")
  void aFiniteWindowKeepsTheCustomersTheFilterKeeps(Case c, String source) throws Exception {
    check(c, source, false);
  }

  /** Fails today with INTERNAL_ERROR, in every combination. */
  @ParameterizedTest(name = "{1}: {0}")
  @MethodSource("cases")
  void anOpenStartKeepsTheCustomersTheFilterKeeps(Case c, String source) throws Exception {
    check(c, source, true);
  }
}
