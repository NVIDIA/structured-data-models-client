// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import com.nvidia.sdm.internal.Trace;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.sql.Connection;
import java.sql.DriverManager;
import java.time.LocalDateTime;
import java.util.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * {@code accuracyReport} holds back rows whose answer is known, hides their answers from the model,
 * predicts them and compares. The model is a scripted endpoint; each expected score is counted by
 * hand from its answer and from the shop's rows. The same shop and cases as the Python test of the
 * same name.
 */
@SuppressWarnings("unchecked")
class AccuracyReportTest {
  static final String PREFERENCE = "PREDICT Customers.Preference FOR EACH Customers.CustomerKey";
  static final String SPENT = "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey";
  static final String SPENT_OVER_200 = "PREDICT SUM(Sales.Amount, 0, 30, days) > 200 FOR EACH Customers.CustomerKey";
  /** The shop's last sale is on 2024-05-30, so the latest window of 30 days that is complete starts on 2024-04-30. */
  static final LocalDateTime LATEST = LocalDateTime.of(2024, 4, 30, 0, 0);

  /** Customer k's preference in the shop: 'a', 'b' or 'c' by k % 3. */
  static String preference(Object customer) {
    return String.valueOf("abc".charAt((int) (((Number) customer).longValue() % 3)));
  }

  /**
   * Customer k's spend in the 30 days after the anchor at 2024-03-01, -04-30 or any 30 days on:
   * four sales in each such window, 2, 3, 3 and 5 times (k + 1).
   */
  static double spent(Object customer) {
    return 13.0 * (((Number) customer).longValue() + 1);
  }

  /**
   * 24 customers, preferring 'abc'[k % 3]; three products; each customer's four sales in each of
   * six periods 30 days apart from 90 days before the anchor of 2024-03-01, on days 1, 10, 10 and 30
   * of the period, spending 2, 3, 3 and 5 times (k + 1); and two sales of no customer.
   */
  static final class Shop implements AutoCloseable {
    final Connection connection = DriverManager.getConnection("jdbc:duckdb:");

    Shop() throws Exception {
      try (var sql = connection.createStatement()) {
        sql.execute("CREATE TABLE Customers AS SELECT i::BIGINT CustomerKey, ['a', 'b', 'c'][i % 3 + 1] Preference "
            + "FROM range(24) t(i)");
        sql.execute("CREATE TABLE Products AS SELECT ProductKey::BIGINT ProductKey, Kind "
            + "FROM (VALUES (101, 'a'), (202, 'b'), (303, 'c')) t(ProductKey, Kind)");
        sql.execute("CREATE TABLE Sales AS SELECT (row_number() OVER (ORDER BY c, p, o) - 1)::BIGINT SaleKey, "
            + "c::BIGINT CustomerKey, ([101, 202, 303][c % 3 + 1])::BIGINT ProductKey, ((c + 1) * amount)::DOUBLE Amount, "
            + "TIMESTAMP '2024-03-01' + (p + d) * INTERVAL '1 day' PurchasedAt FROM range(24) t(c) "
            + "CROSS JOIN (VALUES (-90), (-60), (-30), (0), (30), (60)) ps(p) "
            + "CROSS JOIN (VALUES (0, 1, 2.0), (1, 10, 3.0), (2, 10, 3.0), (3, 30, 5.0)) os(o, d, amount)");
        sql.execute("INSERT INTO Sales VALUES (576, NULL, 101, 9999.0, TIMESTAMP '2024-03-01' - INTERVAL '80 days'), "
            + "(577, NULL, 101, 9999.0, TIMESTAMP '2024-03-01' + INTERVAL '10 days')");
      }
    }

    /** The shop's schema on {@code route}, keyed, timed and linked as declared. */
    Schema schema(String route) throws Exception {
      List<Relationship> links = List.of(new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey"),
          new Relationship("Sales", "ProductKey", "Products", "ProductKey"));
      if (route.equals("duckdb")) {
        return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
            .primaryKey("Customers", "CustomerKey").primaryKey("Products", "ProductKey")
            .primaryKey("Sales", "SaleKey").timeColumn("Sales", "PurchasedAt").relationships(links).build());
      }
      try (RootAllocator allocator = new RootAllocator()) {
        Map<String, Table> tables = new LinkedHashMap<>();
        try {
          for (String name : List.of("Customers", "Products", "Sales"))
            tables.put(name, Readers.readTable(connection, name, allocator));
          return Schema.fromData(tables).withPrimaryKey("Customers", "CustomerKey")
              .withPrimaryKey("Products", "ProductKey").withPrimaryKey("Sales", "SaleKey")
              .withTimeColumn("Sales", "PurchasedAt").withRelationships(links);
        } finally {
          tables.values().forEach(Table::close);
        }
      }
    }

    /** The customers alone, with a score each, as one in-memory table for the Tabular model. */
    Schema customers() throws Exception {
      try (RootAllocator allocator = new RootAllocator();
          Table table = Readers.readQuery(connection,
              "SELECT CustomerKey, Preference, (CustomerKey % 5)::DOUBLE Score FROM Customers", allocator)) {
        return Schema.fromData(Map.of("Customers", table)).withPrimaryKey("Customers", "CustomerKey");
      }
    }

    @Override public void close() throws java.sql.SQLException {
      connection.close();
    }
  }

  /** The scripted model: each predicted row gets {@code answer(payload)}; every payload it is sent is kept. */
  static final class Endpoint implements AutoCloseable {
    final HttpServer server;
    final List<Map<String, Object>> payloads = Collections.synchronizedList(new ArrayList<>());

    Endpoint(Function<Map<String, Object>, Object> answer) throws Exception {
      this(answer, "instance_id");
    }

    /** {@code key} names the column of the rows' IDs. */
    Endpoint(Function<Map<String, Object>, Object> answer, String key) throws Exception {
      server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
      server.createContext("/", exchange -> {
        try {
          var payload = (Map<String, Object>) Json.read(exchange.getRequestBody().readAllBytes());
          payloads.add(payload);
          var table = instances(payload, "predict");
          int at = ((List<?>) table.get("columns")).indexOf(key);
          List<Object> predictions = new ArrayList<>();
          for (List<Object> row : (List<List<Object>>) table.get("rows")) {
            Map<String, Object> prediction = new LinkedHashMap<>();
            prediction.put("id", String.valueOf(row.get(at)));
            prediction.put("row_index", predictions.size());
            prediction.put("prediction", answer.apply(payload));
            predictions.add(prediction);
          }
          byte[] body = Json.write(Map.of("object", "prediction.response", "id", "scripted", "model", "scripted",
              "metadata", Map.of(), "predictions", predictions));
          exchange.sendResponseHeaders(200, body.length);
          exchange.getResponseBody().write(body);
        } catch (Exception error) {
          exchange.sendResponseHeaders(500, -1);
        } finally {
          exchange.close();
        }
      });
      server.start();
    }

    /** A client posting each call to this endpoint's predictions URL. */
    SdmClient client() {
      return SdmClient.connect("http://127.0.0.1:" + server.getAddress().getPort() + "/v1/predictions",
          ClientOptions.builder().maxRetries(0).exactUrl(true).build());
    }

    /** The anchor of every row of the last call. */
    Set<LocalDateTime> anchorsSent() {
      var table = instances(payloads.get(payloads.size() - 1), "predict");
      int at = ((List<?>) table.get("columns")).indexOf("__kumo_anchor_time");
      Set<LocalDateTime> anchors = new HashSet<>();
      for (List<Object> row : (List<List<Object>>) table.get("rows"))
        anchors.add(LocalDateTime.parse(row.get(at).toString().substring(0, 19)));
      return anchors;
    }

    @Override public void close() {
      server.stop(0);
    }
  }

  static Map<String, Object> instances(Map<String, Object> payload, String half) {
    return (Map<String, Object>) ((Map<String, Object>) payload.get(half)).get("instance_table");
  }

  /** {@code payload} without its request ID, which each call draws anew. */
  static Map<String, Object> withoutRequestId(Map<String, Object> payload) {
    Map<String, Object> copy = new LinkedHashMap<>(payload);
    Map<String, Object> metadata = new LinkedHashMap<>((Map<String, Object>) copy.get("metadata"));
    metadata.remove("request_id");
    copy.put("metadata", metadata);
    return copy;
  }

  /** The options scoring the relational model with {@code heldBack} rows held back. */
  static AccuracyOptions.Builder relational(int heldBack) {
    return AccuracyOptions.builder(SdmClient.KUMO_RELATIONAL).heldBack(heldBack);
  }

  /** The IDs of a report's rows, in order. */
  static List<Object> ids(AccuracyReport report) {
    return report.rows().stream().map(AccuracyReport.Row::id).toList();
  }

  /** The mean of |answer - actual| over the IDs, the actual by {@code actual}. */
  static double meanAbsoluteError(List<Object> ids, double answer, Function<Object, Double> actual) {
    return ids.stream().mapToDouble(id -> Math.abs(answer - actual.apply(id))).average().orElseThrow();
  }

  /**
   * A query with no time window holds back customers, and scores the share whose preference the
   * model names.
   *
   * <p>Assumptions: the model answers 'a' for every customer; customer k prefers 'abc'[k % 3].
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aClassQueryScoresTheSharePredictedRight(String route) throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> "a");
        SdmClient client = endpoint.client()) {
      AccuracyReport report = PredictiveQuery.parse(PREFERENCE).accuracyReport(client, shop.schema(route),
          relational(5).build());
      List<Object> ids = ids(report);
      assertEquals(5, new HashSet<>(ids).size());
      assertEquals(ids.stream().map(AccuracyReportTest::preference).toList(),
          report.rows().stream().map(AccuracyReport.Row::actual).toList());
      assertEquals(Collections.nCopies(5, "a"), report.rows().stream().map(AccuracyReport.Row::predicted).toList());
      assertEquals(AccuracyReport.SHARE_CORRECT, report.metric());
      assertEquals(ids.stream().filter(id -> preference(id).equals("a")).count() / 5.0, report.score());
      assertEquals(5, report.heldBack());
      assertNull(report.anchorTime());
      assertEquals(1, report.modelCalls());
      assertEquals(1, endpoint.payloads.size());
    }
  }

  /**
   * A number is scored by the mean absolute error of the predictions.
   *
   * <p>Assumptions: the model answers 200.0 for every customer; each actual is the customer's spend
   * in the latest complete window, 13 times (k + 1).
   */
  @Test void aNumberQueryScoresTheMeanAbsoluteError() throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> 200.0);
        SdmClient client = endpoint.client()) {
      AccuracyReport report = PredictiveQuery.parse(SPENT).accuracyReport(client, shop.schema("frames"),
          relational(5).build());
      List<Object> ids = ids(report);
      assertEquals(ids.stream().map(AccuracyReportTest::spent).toList(),
          report.rows().stream().map(row -> ((Number) row.actual()).doubleValue()).toList());
      assertEquals(AccuracyReport.MEAN_ABSOLUTE_ERROR, report.metric());
      assertEquals(meanAbsoluteError(ids, 200.0, AccuracyReportTest::spent), report.score(), 1e-9);
    }
  }

  /**
   * With no anchor time, a windowed query is scored at the latest date whose window is complete, and
   * the model is asked at that date.
   *
   * <p>Assumptions: the model answers yes for every customer; a customer's answer is whether they
   * spent over 200 in the window, which customers 15 to 23 did.
   */
  @Test void aWindowedQueryIsScoredAtTheLatestCompleteWindow() throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> true);
        SdmClient client = endpoint.client()) {
      AccuracyReport report = PredictiveQuery.parse(SPENT_OVER_200).accuracyReport(client, shop.schema("frames"),
          relational(5).build());
      List<Object> ids = ids(report);
      assertEquals(LATEST, report.anchorTime());
      assertEquals(Set.of(LATEST), endpoint.anchorsSent());
      assertEquals(ids.stream().map(id -> spent(id) > 200).toList(),
          report.rows().stream().map(AccuracyReport.Row::actual).toList());
      assertEquals(AccuracyReport.SHARE_CORRECT, report.metric());
      assertEquals(ids.stream().filter(id -> spent(id) > 200).count() / 5.0, report.score());
    }
  }

  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aTimeFilterPinsTheScoreEvenForAStaticAnswer(String route) throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> "a");
        SdmClient client = endpoint.client()) {
      var query = PredictiveQuery.parse(PREFERENCE + " WHERE COUNT(Sales.*, -30, 0, days) > 0");
      var at = LocalDateTime.of(2024, 3, 1, 0, 0);
      var report = query.accuracyReport(client, shop.schema(route), relational(5).anchorTime(at).build());
      assertEquals(at, report.anchorTime());
      assertEquals(Set.of(at), endpoint.anchorsSent());
    }
  }

  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void onlyCompletePeriodsAreScored(String route) throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> 0.0);
        SdmClient client = endpoint.client()) {
      Schema schema = shop.schema(route);
      PredictiveQuery query = PredictiveQuery.parse(SPENT);
      var coverage = MaterializeOptions.builder()
          .option("data_coverage", Map.of("Sales", List.of(List.of("2023-12-01", "2024-04-15")))).build();
      var refused = assertThrows(StructuredDataException.class, () -> query.accuracyReport(client, schema,
          relational(5).materialize(coverage).anchorTime(LATEST).build()));
      assertEquals("INVALID_REQUEST", refused.code());
      assertTrue(refused.getMessage().contains("anchor_time"));
      assertTrue(endpoint.payloads.isEmpty());
      AccuracyReport report = query.accuracyReport(client, schema, relational(5).materialize(coverage).build());
      assertEquals(LocalDateTime.of(2024, 3, 16, 0, 0).minusNanos(1), report.anchorTime());
      assertEquals(meanAbsoluteError(ids(report), 0.0, AccuracyReportTest::spent), report.score(), 1e-9);
    }
  }

  /**
   * A yes/no prediction given as a word, in any case, compares as true or false with the answer.
   *
   * <p>Assumptions: the model answers "TRUE" for every customer; customers 15 to 23 spent over 200.
   */
  @Test void aYesOrNoPredictedAsAWordComparesAsTrueOrFalse() throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> "TRUE");
        SdmClient client = endpoint.client()) {
      AccuracyReport report = PredictiveQuery.parse(SPENT_OVER_200).accuracyReport(client, shop.schema("frames"),
          relational(5).build());
      double share = ids(report).stream().filter(id -> spent(id) > 200).count() / 5.0;
      assertTrue(share > 0, "the sample holds no yes");
      assertEquals(share, report.score());
    }
  }

  /**
   * With an anchor time, the rows are held back and predicted at that date.
   *
   * <p>Assumptions: the model answers 200.0 for every customer.
   */
  @Test void aWindowedQueryIsScoredAtTheAnchorTimeGiven() throws Exception {
    LocalDateTime given = LocalDateTime.of(2024, 3, 1, 0, 0);
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> 200.0);
        SdmClient client = endpoint.client()) {
      Schema schema = shop.schema("frames");
      AccuracyReport report = PredictiveQuery.parse(SPENT).accuracyReport(client, schema,
          relational(5).anchorTime(given).build());
      List<Object> ids = ids(report);
      assertEquals(given, report.anchorTime());
      assertEquals(Set.of(given), endpoint.anchorsSent());
      assertEquals(ids.stream().map(AccuracyReportTest::spent).toList(),
          report.rows().stream().map(row -> ((Number) row.actual()).doubleValue()).toList());
      assertEquals(meanAbsoluteError(ids, 200.0, AccuracyReportTest::spent), report.score(), 1e-9);
      // The same date given as a day holds back the same rows at the start of it.
      assertEquals(report, PredictiveQuery.parse(SPENT).accuracyReport(client, schema,
          relational(5).anchorTime(given.toLocalDate()).build()));
    }
  }

  /**
   * The rows held back are a sample drawn with the seed: one seed gives equal reports, another seed
   * other rows.
   *
   * <p>Assumptions: 24 customers have a known answer; 5 are held back.
   */
  @Test void oneSeedHoldsBackTheSameRowsAndAnotherSeedOthers() throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> 200.0);
        SdmClient client = endpoint.client()) {
      Schema schema = shop.schema("frames");
      PredictiveQuery query = PredictiveQuery.parse(SPENT);
      Function<Long, AccuracyReport> held =
          seed -> query.accuracyReport(client, schema, relational(5).randomSeed(seed).build());
      AccuracyReport first = held.apply(42L), again = held.apply(42L);
      assertEquals(first, again);
      assertEquals(first.hashCode(), again.hashCode());
      assertTrue(first.toString().contains("metric=mean absolute error"), first::toString);
      assertNotEquals(new HashSet<>(ids(first)), new HashSet<>(ids(held.apply(7L))));
    }
  }

  /**
   * Asking for more rows than have a known answer holds back every one that has.
   *
   * <p>Assumptions: each of the 24 customers has a spend, possibly 0, in the window.
   */
  @Test void moreRowsAskedThanHaveAnswersHoldsBackThemAll() throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> 200.0);
        SdmClient client = endpoint.client()) {
      AccuracyReport report = PredictiveQuery.parse(SPENT).accuracyReport(client, shop.schema("frames"),
          relational(1000).build());
      assertEquals(24, report.heldBack());
      List<Long> ids = new ArrayList<>(ids(report).stream().map(id -> ((Number) id).longValue()).toList());
      Collections.sort(ids);
      assertEquals(java.util.stream.LongStream.range(0, 24).boxed().toList(), ids);
      assertEquals(1, report.modelCalls());
    }
  }

  /** Counts the statements the providers run while installed. */
  static final class Statements implements Trace {
    final AtomicInteger run = new AtomicInteger();

    @Override public void statement(int handle, String sql) {
      run.incrementAndGet();
    }
  }

  /**
   * A forecast and a ranking get no report, refused as a theme the report does not serve; nothing
   * is read or sent.
   *
   * <p>Assumptions: the shop is in DuckDB, so each read is a statement the provider runs.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "PREDICT SUM(Sales.Amount, 0, 30, days) FORECAST 3 TIMEFRAMES FOR EACH Customers.CustomerKey|"
          + "accuracy_report does not score a forecast: it compares one known answer per held-back row at one "
          + "past date, and a forecast answers several periods",
      "PREDICT LIST_DISTINCT(Sales.ProductKey, 0, 30, days) RANK TOP 2 FOR EACH Customers.CustomerKey|"
          + "accuracy_report does not score a ranking: it compares one known answer per held-back row, and a "
          + "ranking has no such answer to compare"})
  void aForecastAndARankingAreRefusedBeforeAnyRead(String query, String said) throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> 200.0);
        SdmClient client = endpoint.client()) {
      Schema schema = shop.schema("duckdb");
      Statements statements = new Statements();
      Trace.install(statements);
      StructuredDataException refused;
      try {
        refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(query)
            .accuracyReport(client, schema, AccuracyOptions.builder(SdmClient.KUMO_RELATIONAL).build()));
      } finally {
        Trace.install(null);
      }
      assertEquals("UNSUPPORTED_REQUEST", refused.code());
      assertEquals(Optional.of("unsupported_theme"), refused.reason());
      assertEquals(said, refused.getMessage());
      assertEquals(0, statements.run.get());
      assertTrue(endpoint.payloads.isEmpty());
    }
  }

  /**
   * The same customers held back with other answers in the data send the model the same rows, and
   * get the same predictions.
   *
   * <p>Assumptions: the model answers the preference most common in its context; the second shop
   * changes the preference of every customer the first report held back.
   */
  @Test void heldBackAnswersNeverReachTheModel() throws Exception {
    Function<Map<String, Object>, Object> commonest = payload -> {
      var table = instances(payload, "context");
      int at = ((List<?>) table.get("columns")).indexOf("TARGET");
      Map<Object, Integer> counted = new LinkedHashMap<>();
      for (List<Object> row : (List<List<Object>>) table.get("rows")) counted.merge(row.get(at), 1, Integer::sum);
      return Collections.max(counted.entrySet(), Map.Entry.comparingByValue()).getKey();
    };
    try (Endpoint endpoint = new Endpoint(commonest); SdmClient client = endpoint.client()) {
      List<AccuracyReport> reports = new ArrayList<>();
      for (boolean changed : List.of(false, true)) {
        try (Shop shop = new Shop()) {
          if (changed) {
            StringJoiner held = new StringJoiner(", ");
            ids(reports.get(0)).forEach(id -> held.add(id.toString()));
            try (var sql = shop.connection.createStatement()) {
              sql.execute("UPDATE Customers SET Preference = CASE Preference WHEN 'a' THEN 'b' WHEN 'b' THEN 'c' "
                  + "ELSE 'a' END WHERE CustomerKey IN (" + held + ")");
            }
          }
          reports.add(PredictiveQuery.parse(PREFERENCE).accuracyReport(client, shop.schema("frames"),
              relational(5).build()));
        }
      }
      AccuracyReport first = reports.get(0), second = reports.get(1);
      assertEquals(ids(first), ids(second));
      assertNotEquals(first.rows().stream().map(AccuracyReport.Row::actual).toList(),
          second.rows().stream().map(AccuracyReport.Row::actual).toList());
      assertEquals(withoutRequestId(endpoint.payloads.get(0)), withoutRequestId(endpoint.payloads.get(1)));
      assertEquals(first.rows().stream().map(AccuracyReport.Row::predicted).toList(),
          second.rows().stream().map(AccuracyReport.Row::predicted).toList());
    }
  }

  /**
   * The model calls are the calls the model answered: one for a few rows, and one per {@code
   * rowsPerCall} rows where that is smaller.
   *
   * <p>Assumptions: 5 rows are held back.
   */
  @Test void eachModelCallIsCounted() throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> 200.0);
        SdmClient client = endpoint.client()) {
      Schema schema = shop.schema("frames");
      PredictiveQuery query = PredictiveQuery.parse(SPENT);
      AccuracyReport one = query.accuracyReport(client, schema, relational(5).build());
      assertEquals(1, one.modelCalls());
      assertEquals(1, endpoint.payloads.size());
      AccuracyReport three = query.accuracyReport(client, schema, relational(5)
          .materialize(MaterializeOptions.builder().rowsPerCall(2).build()).build());
      assertEquals(3, three.modelCalls());
      assertEquals(4, endpoint.payloads.size());
    }
  }

  /**
   * A single table answered by the Tabular model is scored the same way, and the rows predicted
   * carry no answer.
   *
   * <p>Assumptions: the model answers 'a' for every customer.
   */
  @Test void theTabularRouteScoresASingleTable() throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> "a", "CustomerKey");
        SdmClient client = endpoint.client()) {
      AccuracyReport report = PredictiveQuery.parse(PREFERENCE).accuracyReport(client, shop.customers(),
          AccuracyOptions.builder(SdmClient.KUMO_TABULAR).heldBack(5).build());
      List<Object> ids = ids(report);
      assertEquals(ids.stream().map(AccuracyReportTest::preference).toList(),
          report.rows().stream().map(AccuracyReport.Row::actual).toList());
      assertEquals(ids.stream().filter(id -> preference(id).equals("a")).count() / 5.0, report.score());
      assertEquals(1, report.modelCalls());
      assertEquals(1, endpoint.payloads.size());
      assertFalse(((List<?>) instances(endpoint.payloads.get(0), "predict").get("columns")).contains("Preference"));
    }
  }

  /**
   * Fewer than one row held back is refused as the options are built, before anything is read.
   *
   * <p>Assumptions: none.
   */
  @Test void heldBackMustBeAPositiveWholeNumber() {
    var refused = assertThrows(StructuredDataException.class, () -> relational(0).build());
    assertEquals("INVALID_REQUEST", refused.code());
    assertTrue(refused.getMessage().contains("held_back is 0"), refused.getMessage());
  }

  /**
   * The materialize options leave the rows to predict, their anchor time and the model to the
   * report.
   *
   * <p>Assumptions: none.
   */
  @Test void theMaterializeOptionsLeaveTheRowsTheirAnchorAndTheModelToTheReport() {
    for (MaterializeOptions given : List.of(MaterializeOptions.builder().indices(1L).build(),
        MaterializeOptions.builder().anchorTime(LATEST).build(),
        MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).build()))
      assertThrows(IllegalArgumentException.class, () -> relational(5).materialize(given));
  }

  /** The refusal of a held-back count that leaves the model nothing to learn from. */
  static String tooMany(int heldBack) {
    return "holding back " + heldBack + " rows leaves no row with a known answer for the model to learn from: "
        + "pass a smaller held_back";
  }

  /**
   * A query with no window whose rows with a known answer are all held back leaves no context: it is
   * refused before any model call, saying to hold back fewer, and how many rows have an answer where
   * that is known.
   *
   * <p>Assumptions: all 24 customers have a preference; asking for 100 draws all 24, so their number
   * is known; asking for 24 draws 24 and cannot tell whether more exist.
   */
  @ParameterizedTest @ValueSource(ints = {100, 24})
  void holdingBackEveryKnownAnswerIsRefusedBeforeAnyCall(int heldBack) throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> "a");
        SdmClient client = endpoint.client()) {
      Schema schema = shop.schema("frames");
      var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(PREFERENCE)
          .accuracyReport(client, schema, relational(heldBack).build()));
      assertEquals("INVALID_REQUEST", refused.code());
      assertEquals(tooMany(heldBack) + (heldBack == 100 ? "; 24 rows have a known answer, so hold back fewer than 24" : ""),
          refused.getMessage());
      assertTrue(endpoint.payloads.isEmpty());
    }
  }

  /**
   * The Tabular route refuses the same way.
   *
   * <p>Assumptions: all 24 customers of the single table have a preference.
   */
  @Test void theTabularRouteRefusesHoldingBackEveryKnownAnswer() throws Exception {
    try (Shop shop = new Shop(); Endpoint endpoint = new Endpoint(payload -> "a", "CustomerKey");
        SdmClient client = endpoint.client()) {
      Schema schema = shop.customers();
      var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(PREFERENCE)
          .accuracyReport(client, schema, AccuracyOptions.builder(SdmClient.KUMO_TABULAR).heldBack(100).build()));
      assertEquals(tooMany(100) + "; 24 rows have a known answer, so hold back fewer than 24", refused.getMessage());
      assertTrue(endpoint.payloads.isEmpty());
    }
  }
}
