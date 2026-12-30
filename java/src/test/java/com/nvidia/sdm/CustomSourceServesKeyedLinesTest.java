// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import com.nvidia.sdm.provider.DataRequest;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

/**
 * A source of the caller's own serves the membership rows of a group across tables whose summed
 * table is keyed by two columns and dated through a link, or is reached through a link of two
 * columns. The twin of the core's {@code custom_source_serves_keyed_lines.rs}: order lines keyed by
 * {@code (order_id, line_no)}, with no date of their own, each dated by its order; returns naming a
 * line by both columns. Each question is asked in memory, of a source declaring keys and links of
 * several columns and times read through links ({@code custom}), and of the same source declaring
 * neither ({@code scan}), whose run builds the membership rows from its own reads.
 *
 * <pre>
 * order  customer  ordered     shipped     lines (line: amount)
 * 9      1 (F)     2023-11-22  2023-11-24  1: 0.5
 * 10     1 (F)     2024-02-10  2024-02-12  1: 1, 2: 2
 * 11     2 (M)     2024-02-20  2024-03-07  1: 4
 * 12     1 (F)     2024-03-06  2024-03-08  1: 8, 2: 16
 * 13     3 (F)     2024-03-11  2024-03-13  1: 32
 * 14     2 (M)     2024-03-21  2024-03-23  1: 64
 * 15     1 (F)     2024-04-10  2024-04-12  1: 128
 * </pre>
 *
 * <p>Returns, each of a line, its refund and day: 100 of (9, 1), 5, 2023-11-22; 101 of (11, 1), 7,
 * 2024-02-25; 102 of (10, 2), 9, 2024-02-05; 103 of (13, 1), 11, 2024-03-16; 104 of (14, 1), 13,
 * 2024-03-26.
 */
@SuppressWarnings("unchecked")
class CustomSourceServesKeyedLinesTest {
  /** Asked then, the context holds the labels at 2024-03-01. */
  static final LocalDateTime A_MONTH_LATER = LocalDateTime.of(2024, 3, 31, 0, 0);

  /** The date an order line is counted by: its order's, through its link. */
  static final String ORDERED = "order_lines.order_id -> orders.order_id -> orders.ordered_at";

  /** Each gender's order lines' amounts in the 30 days after a date, counted by the order's date. */
  static final String SPENT = "PREDICT SUM(order_lines.amount, 0, 30, days ON " + ORDERED + ") FOR EACH "
      + "order_lines.order_id -> orders.order_id -> orders.customer_id -> customers.customer_id -> customers.gender";

  /** Each gender's refunds in the 30 days after a date, through the line each return names by both columns. */
  static final String REFUNDED = "PREDICT SUM(returns.refund, 0, 30, days) FOR EACH returns.(order_id, line_no) -> "
      + "order_lines.(order_id, line_no) -> order_lines.order_id -> orders.order_id -> orders.customer_id -> "
      + "customers.customer_id -> customers.gender";

  /** The lines' key. */
  static final List<String> LINE_KEY = List.of("order_id", "line_no");

  /** The question asked on each route: in memory, of the source declaring the paths, of the one declaring none. */
  static final List<String> ROUTES = List.of("frames", "custom", "scan");

  /** An order: its customer, and the days it was ordered and shipped, counted from 2024-03-01. */
  record Order(long id, long customer, int ordered, int shipped) {}

  /** An order line, keyed by its order and number. */
  record Line(long order, long number, double amount) {}

  static final List<Order> ORDERS = List.of(new Order(9, 1, -100, -98), new Order(10, 1, -20, -18),
      new Order(11, 2, -10, 6), new Order(12, 1, 5, 7), new Order(13, 3, 10, 12), new Order(14, 2, 20, 22),
      new Order(15, 1, 40, 42));

  static final List<Line> LINES = List.of(new Line(9, 1, 0.5), new Line(10, 1, 1.0), new Line(10, 2, 2.0),
      new Line(11, 1, 4.0), new Line(12, 1, 8.0), new Line(12, 2, 16.0), new Line(13, 1, 32.0),
      new Line(14, 1, 64.0), new Line(15, 1, 128.0));

  /** How a run read a group's membership rows. */
  enum Route {
    /** Seeded reads of the membership relation only. */
    SERVED,
    /** A read of the whole relation. */
    ONE_SCAN,
    /** No read of the relation: built from the run's own reads. */
    OWN_READS
  }

  /** A materialize on one route: its request, and every request the source was sent while materializing (none in memory). */
  record Run(String route, Request request, List<DataRequest> sent) {}

  /** A question asked for F and M at 2024-03-31 of the shop with {@code orders} and {@code lines}; with returns where {@code returns}. */
  record Asked(String query, boolean returns, List<Order> orders, List<Line> lines) {
    static Asked spent() {
      return new Asked(SPENT, false, ORDERS, LINES);
    }

    static Asked refunded() {
      return new Asked(REFUNDED, true, ORDERS, LINES);
    }

    /** This question asked of the shop holding {@code order} and {@code line} too. */
    Asked with(Order order, Line line) {
      List<Order> more = new ArrayList<>(orders);
      more.add(order);
      List<Line> moreLines = new ArrayList<>(lines);
      moreLines.add(line);
      return new Asked(query, returns, more, moreLines);
    }

    /** The shop's tables, in DuckDB. */
    Connection shop() throws Exception {
      String day = "TIMESTAMP '2024-03-01' + INTERVAL (%d) DAY";
      Connection connection = DriverManager.getConnection("jdbc:duckdb:");
      try (Statement sql = connection.createStatement()) {
        sql.execute("CREATE TABLE customers (customer_id BIGINT, gender VARCHAR)");
        sql.execute("INSERT INTO customers VALUES (1, 'F'), (2, 'M'), (3, 'F')");
        sql.execute("CREATE TABLE orders (order_id BIGINT, customer_id BIGINT, ordered_at TIMESTAMP, shipped_at TIMESTAMP)");
        sql.execute("INSERT INTO orders VALUES " + String.join(", ", orders.stream().map(order -> "(" + order.id() + ", "
            + order.customer() + ", " + day.formatted(order.ordered()) + ", " + day.formatted(order.shipped()) + ")")
            .toList()));
        sql.execute("CREATE TABLE order_lines (order_id BIGINT, line_no BIGINT, amount DOUBLE)");
        sql.execute("INSERT INTO order_lines VALUES " + String.join(", ", lines.stream()
            .map(line -> "(" + line.order() + ", " + line.number() + ", " + line.amount() + ")").toList()));
        if (returns) {
          sql.execute("CREATE TABLE returns (return_id BIGINT, order_id BIGINT, line_no BIGINT, refund DOUBLE, "
              + "returned_at TIMESTAMP)");
          sql.execute("INSERT INTO returns VALUES (100, 9, 1, 5.0, " + day.formatted(-100) + "), (101, 11, 1, 7.0, "
              + day.formatted(-5) + "), (102, 10, 2, 9.0, " + day.formatted(-25) + "), (103, 13, 1, 11.0, "
              + day.formatted(15) + "), (104, 14, 1, 13.0, " + day.formatted(25) + ")");
        }
      }
      return connection;
    }

    /** Each line's order and each order's customer; each return's line by both columns, where returns. */
    List<Relationship> links() {
      List<Relationship> links = new ArrayList<>(List.of(new Relationship("order_lines", "order_id", "orders", "order_id"),
          new Relationship("orders", "customer_id", "customers", "customer_id")));
      if (returns) {
        Map<String, String> line = new LinkedHashMap<>();
        line.put("order_id", "order_id");
        line.put("line_no", "line_no");
        links.add(Relationship.of("returns", line, "order_lines"));
      }
      return links;
    }

    /** The shop's keys, dates and links on a source: lines keyed by two columns, orders dated ordered then shipped. */
    FromSourceOptions described() {
      FromSourceOptions.Builder options = FromSourceOptions.builder().primaryKey("customers", "customer_id")
          .primaryKey("orders", "order_id").primaryKey("order_lines", "order_id", "line_no").noTimeColumn("customers")
          .timeColumns("orders", "ordered_at", "shipped_at").noTimeColumn("order_lines").relationships(links());
      if (returns) options.primaryKey("returns", "return_id").timeColumn("returns", "returned_at");
      return options.build();
    }

    /** The shop's {@code tables} in memory, keyed, dated and linked as {@link #described} declares them. */
    Schema inMemory(Map<String, Table> tables) {
      Schema schema = Schema.fromData(tables).withPrimaryKey("customers", "customer_id")
          .withPrimaryKey("orders", "order_id").withPrimaryKey("order_lines", "order_id", "line_no")
          .withoutTimeColumn("customers").withTimeColumns("orders", "ordered_at", "shipped_at")
          .withoutTimeColumn("order_lines");
      if (returns) schema = schema.withPrimaryKey("returns", "return_id").withTimeColumn("returns", "returned_at");
      return schema.withRelationships(links());
    }

    /** This question materialized for F and M at 2024-03-31 on {@code route}, one of {@link #ROUTES}. */
    Run run(String route) throws Exception {
      MaterializeOptions asked = MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
          .indices(List.of("F", "M")).anchorTime(A_MONTH_LATER).build();
      PredictiveQuery question = PredictiveQuery.parse(query);
      List<String> names = new ArrayList<>(List.of("customers", "orders", "order_lines"));
      if (returns) names.add("returns");
      try (Connection connection = shop(); RootAllocator allocator = new RootAllocator()) {
        Map<String, Table> tables = new LinkedHashMap<>();
        try {
          for (String name : names) tables.put(name, Readers.readTable(connection, name, allocator));
          if (route.equals("frames")) return new Run(route, question.materialize(inMemory(tables), asked), List.of());
          try (GroupingSourceTest.FullSource source =
              new GroupingSourceTest.FullSource(tables, true, true, route.equals("custom"))) {
            Schema schema = Schema.fromSource(source, described());
            int describing = source.requests.size();
            Request request = question.materialize(schema, asked);
            return new Run(route, request, List.copyOf(source.requests.subList(describing, source.requests.size())));
          }
        } finally {
          tables.values().forEach(Table::close);
        }
      }
    }

    /** This question on every route of {@link #ROUTES}, in order. */
    List<Run> runs() throws Exception {
      List<Run> runs = new ArrayList<>();
      for (String route : ROUTES) runs.add(run(route));
      return runs;
    }
  }

  /** The route a run took, read from the requests its source was sent. */
  static Route route(List<DataRequest> sent) {
    List<DataRequest> reads = sent.stream().filter(request -> {
      DataRequest.Relation table = GroupingSourceTest.relation(request);
      return table != null && table.membership().isPresent();
    }).toList();
    boolean seeded = reads.stream()
        .anyMatch(read -> read instanceof DataRequest.Neighbors || read instanceof DataRequest.Lookup);
    boolean whole = reads.stream().anyMatch(read -> !(read instanceof DataRequest.Neighbors
        || read instanceof DataRequest.Lookup) && !(read instanceof DataRequest.Scan scan && scan.limit().isPresent()));
    return whole ? Route.ONE_SCAN : seeded ? Route.SERVED : Route.OWN_READS;
  }

  /**
   * How many times {@code sent} read {@code table} whole: a scan of every column of {@code key}, with
   * no filter and no limit but the source's fallback cap.
   */
  static long wholeScans(List<DataRequest> sent, String table, List<String> key) {
    return sent.stream().filter(request -> request instanceof DataRequest.Scan scan
        && scan.table().parts().equals(List.of(table)) && scan.filters().isEmpty()
        && scan.limit().orElse(Long.MAX_VALUE) > GroupingSourceTest.FullSource.FALLBACK_ROWS
        && scan.columns().containsAll(key)).count();
  }

  /**
   * Asserts the runs of {@link #ROUTES} took their routes: the source declaring the paths served the
   * membership rows and never read {@code summed}, keyed by {@code key}, whole; the one declaring
   * none built them from its own reads.
   */
  static void servedByTheCustomSource(List<Run> runs, String summed, List<String> key) {
    assertEquals(List.of(Route.SERVED, Route.OWN_READS), List.of(route(runs.get(1).sent()), route(runs.get(2).sent())));
    assertEquals(0, wholeScans(runs.get(1).sent(), summed, key));
    assertTrue(wholeScans(runs.get(2).sent(), summed, key) > 0);
  }

  /** Every payload of {@code run}, as JSON read back. */
  static List<Object> payloads(Run run) throws Exception {
    List<Object> read = new ArrayList<>();
    for (String payload : run.request().payloads()) read.add(Json.read(payload.getBytes(StandardCharsets.UTF_8)));
    return read;
  }

  /** The context examples of {@code run} as "group day label", sorted. */
  static List<String> labels(Run run) throws Exception {
    return GroupsAcrossTablesMoreTest.labels(GroupsAcrossTablesMoreTest.payload(run.request()));
  }

  /** Each example's anchor time in the payload's {@code half}, by its id. */
  static Map<Object, String> anchors(Map<String, Object> payload, String half) {
    Map<Object, String> anchors = new HashMap<>();
    for (var row : PerValueEntitiesTest.rows((Map<String, Object>) ((Map<String, Object>) payload.get(half))
        .get("instance_table"))) anchors.put(row.get("instance_id"), row.get("__kumo_anchor_time").toString());
    return anchors;
  }

  /** Each column of {@code table} the payload's schema declares a timestamp. */
  static List<String> timeColumns(Map<String, Object> payload, String table) {
    var tables = (Map<String, Object>) ((Map<String, Object>) payload.get("schema")).get("related_tables");
    var columns = (Map<String, Object>) ((Map<String, Object>) tables.get(table)).get("columns");
    return columns.entrySet().stream()
        .filter(column -> column.getValue() instanceof Map<?, ?> spec && "timestamp".equals(spec.get("stype")))
        .map(Map.Entry::getKey).toList();
  }

  /**
   * Each value of a time column the payload's {@code half} sends after its example's date, as
   * "anchor table.column value": none where no example sees past its date.
   */
  static List<String> afterTheirExample(Map<String, Object> payload, String half) {
    Map<Object, String> anchors = anchors(payload, half);
    List<String> after = new ArrayList<>();
    var related = (Map<String, Object>) ((Map<String, Object>) payload.get(half)).get("related_tables");
    for (var table : related.entrySet()) {
      List<String> dated = timeColumns(payload, table.getKey());
      for (var row : PerValueEntitiesTest.rows((Map<String, Object>) table.getValue())) {
        String anchor = anchors.get(row.get("instance_id"));
        for (String column : dated) {
          if (row.get(column) instanceof String at && at.compareTo(anchor) > 0) {
            after.add(anchor + " " + table.getKey() + "." + column + " " + at);
          }
        }
      }
    }
    return after;
  }

  /** The membership rows the payload's {@code half} sends, as "anchor day, group, day dated", sorted. */
  static List<String> memberDays(Map<String, Object> payload, String half) {
    Map<List<Object>, String> groups = GroupsAcrossTablesMoreTest.shownGroups(payload, half);
    Map<Object, String> anchors = anchors(payload, half);
    var related = (Map<String, Object>) ((Map<String, Object>) payload.get(half)).get("related_tables");
    String members = related.keySet().stream().filter(name -> name.startsWith("__kumo_members_")).findFirst()
        .orElseThrow();
    String date = timeColumns(payload, members).get(0);
    List<String> days = new ArrayList<>();
    for (var row : PerValueEntitiesTest.rows((Map<String, Object>) related.get(members))) {
      days.add(anchors.get(row.get("instance_id")).substring(0, 10) + " "
          + groups.get(List.of(row.get("instance_id"), row.get("__kumo_member_group"))) + " "
          + row.get(date).toString().substring(0, 10));
    }
    days.sort(null);
    return days;
  }

  /**
   * A group of one part over lines keyed by two columns and dated through their order is served by
   * the source declaring the paths, labelled as in memory and as by the source declaring none, and
   * sent as that source sends it.
   *
   * <p>Assumptions: asked at 2024-03-31 for F and M. By hand, by each order's date: F's lines of
   * order 10 (1 + 2, 2024-02-10) fall in the window after 2024-01-31, of orders 12 (8 + 16) and 13
   * (32) after 2024-03-01; M, an example from order 11 (2024-02-20), has order 14 (64) after
   * 2024-03-01.
   */
  @Test
  void aGroupOverLinesKeyedByTwoColumnsIsServedByTheCustomSource() throws Exception {
    List<Run> runs = Asked.spent().runs();

    servedByTheCustomSource(runs, "order_lines", LINE_KEY);
    for (Run run : runs) {
      assertEquals(List.of("F 2023-12-02 0.0", "F 2024-01-01 0.0", "F 2024-01-31 3.0", "F 2024-03-01 56.0",
          "M 2024-03-01 64.0"), labels(run), run.route());
    }
    assertEquals(payloads(runs.get(2)), payloads(runs.get(1)));
  }

  /**
   * A group whose path goes up a link of two columns, from each return to the line it names, is
   * served by the source declaring the paths, labelled as in memory and as by the source declaring
   * none, and sent as that source sends it.
   *
   * <p>Assumptions: each gender's refunds, asked at 2024-03-31; returns have a date and a key of
   * their own. By hand: F's return 102 (9, 2024-02-05) falls in the window after 2024-01-31 and 103
   * (11, 2024-03-16) after 2024-03-01; M, an example from return 101 (2024-02-25), has 104 (13) after
   * 2024-03-01.
   */
  @Test
  void aPartUpALinkOfTwoColumnsIsServedByTheCustomSource() throws Exception {
    List<Run> runs = Asked.refunded().runs();

    servedByTheCustomSource(runs, "returns", List.of("return_id"));
    for (Run run : runs) {
      assertEquals(List.of("F 2023-12-02 0.0", "F 2024-01-01 0.0", "F 2024-01-31 9.0", "F 2024-03-01 11.0",
          "M 2024-03-01 13.0"), labels(run), run.route());
    }
    assertEquals(payloads(runs.get(2)), payloads(runs.get(1)));
  }

  /**
   * No example sees a line ordered after its date, on the served route as in memory, and a line
   * ordered exactly on an example's date is in that example's input and in the label of the example
   * before.
   *
   * <p>Assumptions: the question of lines keyed by two columns asked at 2024-03-31, with order 16 of
   * customer 1 (F) ordered at 2024-01-01 00:00, a context date, holding line (16, 1) of 256. By
   * hand: F at 2023-12-02 is labelled 256 (order 16 ends its window) and sees order 9's line; at
   * 2024-01-01 it is labelled 0 and sees the lines of orders 9 and 16; at 2024-03-01 also order 10's
   * two lines. M at 2024-03-01 sees order 11's line.
   */
  @Test
  void noExampleSeesALineAfterItsDate() throws Exception {
    List<Run> runs = Asked.spent().with(new Order(16, 1, -60, -58), new Line(16, 1, 256.0)).runs();

    servedByTheCustomSource(runs, "order_lines", LINE_KEY);
    for (Run run : runs) {
      Map<String, Object> payload = GroupsAcrossTablesMoreTest.payload(run.request());
      for (String half : List.of("context", "predict")) {
        assertEquals(List.of(), afterTheirExample(payload, half), run.route() + " " + half);
      }
      assertEquals(List.of("F 2023-12-02 256.0", "F 2024-01-01 0.0", "F 2024-01-31 3.0", "F 2024-03-01 56.0",
          "M 2024-03-01 64.0"), labels(run), run.route());
      assertEquals(List.of("2023-12-02 F 2023-11-22", "2024-01-01 F 2023-11-22", "2024-01-01 F 2024-01-01",
          "2024-01-31 F 2023-11-22", "2024-01-31 F 2024-01-01", "2024-03-01 F 2023-11-22", "2024-03-01 F 2024-01-01",
          "2024-03-01 F 2024-02-10", "2024-03-01 F 2024-02-10", "2024-03-01 M 2024-02-20"),
          memberDays(payload, "context"), run.route());
    }
    assertEquals(payloads(runs.get(2)), payloads(runs.get(1)));
  }
}
