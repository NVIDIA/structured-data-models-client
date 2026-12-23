// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.sql.Statement;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Collectors;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * An {@code ASSUMING} window longer than the target's reads no row after the prediction's anchor
 * when the context's examples are chosen: the newest context date is the anchor less the
 * assumption's window too. The same in memory, on DuckDB, on SQLite and on a source of the caller's
 * own that reads by scans or answers every read itself. The twin of the core's {@code
 * assumption_reads_nothing_after_the_anchor.rs}, on the shop base of {@link Shop} with its users and
 * orders replaced: users 0 to 2, with no date; each with an order on 2024-01-01 and one on
 * 2024-06-30; and coupons, each of a user on a day.
 */
@SuppressWarnings("unchecked")
class AssumptionReadsNothingAfterTheAnchorTest {
  /** Each user's orders in the 7 days after an anchor, assuming a coupon in the 30 days after it. */
  static final String MONTH = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH users.user_id ASSUMING "
      + "COUNT(coupons.*, 0, 30, days) > 0";

  /** The prediction's anchor. */
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 6, 1, 0, 0);

  static final List<Relationship> LINKS = List.of(new Relationship("orders", "user_id", "users", "user_id"),
      new Relationship("coupons", "user_id", "users", "user_id"));

  /** What a refusal for no example left says. */
  static final String TOO_RESTRICTIVE =
      "Failed to collect any context examples. Is your predictive query too restrictive?";

  /** What a run says of a context anchored at 2024-05-25 whose assumption reads past the anchor. */
  static final String LEAKS = "[CONTEXT_LEAKS] Aggregation for context examples at timestamp '2024-05-25T00:00:00' "
      + "will leak information from the prediction anchor timestamp '2024-06-01T00:00:00'. Please make sure this "
      + "is intended.";

  /**
   * The examples {@link CouponShop#mixed} keeps for {@link #MONTH}, each as its user and day: the dates
   * are 30 days and more before the anchor, a week apart from 2024-05-02, each kept where its user
   * has a coupon in the 30 days after it.
   */
  static final Set<String> MIXED_MONTH = Set.of("0 2024-03-14", "0 2024-03-21", "0 2024-03-28", "0 2024-04-04",
      "1 2024-04-25", "1 2024-05-02", "2 2024-01-18", "2 2024-01-25", "2 2024-02-01", "2 2024-02-08");

  /** A user's coupon, sent {@code day} days after 2024-01-01. */
  record Coupon(long user, int day) {}

  /** The shop with {@code coupons}. */
  record CouponShop(List<Coupon> coupons) {
    /** Coupons only after the anchor: each user's on 2024-06-02 and 06-03. */
    static CouponShop late() {
      List<Coupon> coupons = new ArrayList<>();
      for (long user = 0; user < 3; user++) coupons.addAll(List.of(new Coupon(user, 153), new Coupon(user, 154)));
      return new CouponShop(coupons);
    }

    /** User 0's coupon on 2024-04-10, user 1's on 05-20, user 2's on 02-15; each user's on 06-05. */
    static CouponShop mixed() {
      return new CouponShop(List.of(new Coupon(0, 100), new Coupon(1, 140), new Coupon(2, 45), new Coupon(0, 156),
          new Coupon(1, 156), new Coupon(2, 156)));
    }

    /** This shop in a new {@code database}, DuckDB or SQLite: a time as SQLite stores one, as ISO text. */
    Connection open(String database) throws Exception {
      boolean sqlite = database.equals("sqlite");
      String id = sqlite ? "INTEGER" : "BIGINT";
      String time = sqlite ? "TEXT" : "TIMESTAMP";
      Connection connection = Shop.open(database);
      try (Statement sql = connection.createStatement()) {
        sql.execute("DROP TABLE orders");
        sql.execute("DROP TABLE users");
        sql.execute("CREATE TABLE users (user_id " + id + ")");
        sql.execute("INSERT INTO users VALUES (0), (1), (2)");
        sql.execute("CREATE TABLE orders (order_id " + id + ", user_id " + id + ", ordered_at " + time + ")");
        sql.execute("INSERT INTO orders VALUES (0, 0, " + day(0) + "), (1, 0, " + day(181) + "), (2, 1, " + day(0)
            + "), (3, 1, " + day(181) + "), (4, 2, " + day(0) + "), (5, 2, " + day(181) + ")");
        sql.execute("CREATE TABLE coupons (coupon_id " + id + ", user_id " + id + ", sent_at " + time + ")");
        List<String> rows = new ArrayList<>();
        for (int at = 0; at < coupons.size(); at++)
          rows.add("(" + at + ", " + coupons.get(at).user() + ", " + day(coupons.get(at).day()) + ")");
        sql.execute("INSERT INTO coupons VALUES " + String.join(", ", rows));
      }
      return connection;
    }

    /**
     * {@link #MONTH} materialized for user 0 at the anchor on {@code route}, with {@code options}: in
     * memory ({@code frames}), on DuckDB, on SQLite, or on a source of the caller's own reading by
     * scans ({@code scans}) or answering every read itself ({@code pushed}).
     */
    Request materialized(String route, MaterializeOptions.Builder options) throws Exception {
      MaterializeOptions asked = options.model(SdmClient.KUMO_RELATIONAL).indices(List.of(0L)).anchorTime(ANCHOR)
          .build();
      PredictiveQuery query = PredictiveQuery.parse(MONTH);
      try (Connection connection = open(route.equals("sqlite") ? "sqlite" : "duckdb")) {
        if (route.equals("duckdb") || route.equals("sqlite"))
          return query.materialize(described(Shop.source(route, connection)), asked);
        try (RootAllocator allocator = new RootAllocator()) {
          Map<String, Table> tables = new LinkedHashMap<>();
          try {
            for (String name : List.of("users", "orders", "coupons"))
              tables.put(name, Readers.readTable(connection, name, allocator));
            if (route.equals("frames")) return query.materialize(inMemory(tables), asked);
            Source source = route.equals("scans") ? new GeneratedCasesTest.TablesSource(tables)
                : new GroupingSourceTest.FullSource(tables, false, true);
            try {
              return query.materialize(described(source), asked);
            } finally {
              ((AutoCloseable) source).close();
            }
          } finally {
            tables.values().forEach(Table::close);
          }
        }
      }
    }
  }

  /** {@code days} after 2024-01-01, written as a time literal. */
  static String day(int days) {
    return "'" + LocalDate.of(2024, 1, 1).plusDays(days) + " 00:00:00'";
  }

  /** The shop's keys, dates and links on {@code source}. */
  static Schema described(Source source) {
    return Schema.fromSource(source, FromSourceOptions.builder().primaryKey("users", "user_id")
        .primaryKey("orders", "order_id").primaryKey("coupons", "coupon_id").noTimeColumn("users")
        .timeColumn("orders", "ordered_at").timeColumn("coupons", "sent_at").relationships(LINKS).build());
  }

  /** The shop's {@code tables} in memory, keyed, dated and linked as {@link #described} declares them. */
  static Schema inMemory(Map<String, Table> tables) {
    return Schema.fromData(tables).withPrimaryKey("users", "user_id").withPrimaryKey("orders", "order_id")
        .withPrimaryKey("coupons", "coupon_id").withoutTimeColumn("users").withTimeColumn("orders", "ordered_at")
        .withTimeColumn("coupons", "sent_at").withRelationships(LINKS);
  }

  /** The context's examples of {@code request}, each as its user and day, such as {@code "0 2024-03-14"}. */
  static Set<String> examples(Request request) throws Exception {
    var context = (Map<String, Object>) GroupsAcrossTablesMoreTest.payload(request).get("context");
    return PerValueEntitiesTest.rows((Map<String, Object>) context.get("instance_table")).stream()
        .map(row -> ((Number) row.get("__kumo_entity_ref_0")).longValue() + " "
            + row.get("__kumo_anchor_time").toString().substring(0, 10))
        .collect(Collectors.toCollection(TreeSet::new));
  }

  /**
   * Where every coupon is after the anchor, no example holds the assumption before it, and the
   * request is refused as too restrictive.
   *
   * <p>Assumptions: {@link CouponShop#late}, coupons only on 2024-06-02 and 06-03; {@link #MONTH} at
   * 2024-06-01. The newest date is 2024-05-02, whose 30 days end on the anchor, so no coupon falls in
   * any example's 30 days. The users have no date; the orders span 2024-01-01 to 06-30, leaving room
   * for the target's window.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "sqlite", "scans", "pushed"})
  void couponsOnlyAfterTheAnchorLeaveNoExample(String route) {
    StructuredDataException refused = assertThrows(StructuredDataException.class,
        () -> CouponShop.late().materialized(route, MaterializeOptions.builder()));
    assertEquals("INVALID_REQUEST", refused.code(), refused.getMessage());
    assertEquals(TOO_RESTRICTIVE, refused.getMessage());
    assertEquals("too_restrictive", refused.details().get("reason"));
  }

  /**
   * Where coupons fall before the anchor, every example kept is dated 30 days or more before it,
   * each kept where its user's coupon falls in its 30 days; coupons after the anchor keep none.
   *
   * <p>Assumptions: {@link CouponShop#mixed}, {@link #MONTH} at 2024-06-01; dates step back a week,
   * the target's window, from 2024-05-02 to 2024-01-04. By hand ({@link #MIXED_MONTH}): user 0's
   * coupon of 04-10 falls in the 30 days after 03-14, 03-21, 03-28 and 04-04; user 1's of 05-20
   * after 04-25 and 05-02; user 2's of 02-15 after 01-18, 01-25, 02-01 and 02-08. The coupons of
   * 06-05 fall in no date's 30 days.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "sqlite", "scans", "pushed"})
  void couponsBeforeTheAnchorKeepExamplesDatedAMonthBeforeIt(String route) throws Exception {
    Set<String> kept = examples(CouponShop.mixed().materialized(route, MaterializeOptions.builder()));
    assertTrue(kept.stream().allMatch(example -> example.substring(2).compareTo("2024-05-02") <= 0), kept::toString);
    assertEquals(MIXED_MONTH, kept);
  }

  /**
   * An explicit context anchor whose assumption reads past the prediction's anchor is said to leak,
   * once, and its examples are kept.
   *
   * <p>Assumptions: {@link CouponShop#mixed}, {@link #MONTH} at 2024-06-01, the context anchored at
   * 2024-05-25: its 30 days end on 06-24, its target's 7 days on the anchor. Each user's coupon of
   * 06-05 falls in its 30 days.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "sqlite", "scans", "pushed"})
  void anExplicitContextAnchorWhoseAssumptionPassesTheAnchorIsSaidToLeak(String route) throws Exception {
    List<Request> made = new ArrayList<>();
    List<String> said = AmbiguousLinksTest.warningsOf("CONTEXT_LEAKS", () -> made.add(CouponShop.mixed()
        .materialized(route, MaterializeOptions.builder().contextAnchorTime(LocalDateTime.of(2024, 5, 25, 0, 0)))));
    assertEquals(List.of(LEAKS), said.stream().map(line -> line.substring(line.indexOf("[CONTEXT_LEAKS]"))).toList());
    Set<String> kept = examples(made.get(0));
    assertTrue(kept.stream().anyMatch(example -> example.endsWith(" 2024-05-25")), kept::toString);
  }
}
