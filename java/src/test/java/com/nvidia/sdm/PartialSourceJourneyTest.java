// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import static com.nvidia.sdm.RelationalTest.map;

import com.nvidia.sdm.provider.DataRequest;
import java.sql.DriverManager;
import java.time.Duration;
import java.time.LocalDate;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Representative Java Source journeys, with synthetic data only; no external adapter is used. */
class PartialSourceJourneyTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final List<Long> PRODUCT_IDS = List.of(41L, 39L, 40L);
  static final Relationship PRODUCT_CODE =
      new Relationship("Sales", "ProductCode", "Products", "ProductCode");
  static final Relationship PRODUCT_KEY =
      new Relationship("Sales", "ProductKey", "Products", "ProductKey");
  /** The date of a sale's order, read through its link to Dates; sales have no time of their own. */
  static final String ORDER_DATE = "Sales.OrderDateKey -> Dates.DateKey -> Dates.Date";
  static final String SUM = "PREDICT SUM(Sales.Amount, 0, 30, days ON " + ORDER_DATE + ") FOR EACH ";

  /**
   * Eight tables/eight single-column links, a fact table with no primary key, and a budget keyed
   * by (StoreKey, Month). SQL only builds Arrow fixtures: every client read goes through the
   * custom Source, whose optional preview and widened scans have no SQL implementation.
   */
  static final class Fixture implements AutoCloseable {
    final RootAllocator allocator = new RootAllocator();
    final Map<String, Table> tables = new LinkedHashMap<>();
    final GeneratedCasesTest.TablesSource source;
    final Schema schema;

    Fixture(boolean partial, String variant) throws Exception {
      try (var db = DriverManager.getConnection("jdbc:duckdb:"); var sql = db.createStatement()) {
        sql.execute("CREATE TABLE Products AS SELECT i::BIGINT ProductKey, ('P' || i) ProductCode, "
            + "(i % 3 + 1)::BIGINT CategoryKey, CASE WHEN i % 11 != 0 THEN "
            + "['Red','Blue','Black'][i % 3 + 1] END Color, "
            + "CASE WHEN i != 38 THEN (28 + i % 18)::VARCHAR END Size, "
            + "CASE WHEN i % 11 != 0 THEN CASE WHEN i % 2 = 0 THEN 'U ' ELSE 'W ' END END Style, "
            + "(i + 10)::DOUBLE Price FROM range(42) t(i)");
        sql.execute("CREATE TABLE Customers AS SELECT i::BIGINT CustomerKey, "
            + "CASE WHEN i % 2 = 0 THEN 'Gold' ELSE 'Silver' END Segment FROM range(12) t(i)");
        sql.execute("CREATE TABLE Dates AS SELECT i::BIGINT DateKey, "
            + "TIMESTAMP '2024-03-01' + (i-120) * INTERVAL '1 day' Date FROM range(240) t(i)");
        sql.execute("CREATE TABLE Sales AS SELECT i::BIGINT CustomerKey, (i % 3)::BIGINT StoreKey, "
            + "product::BIGINT ProductKey, ('P' || product) ProductCode, "
            + "(120 + period + day)::BIGINT OrderDateKey, (123 + period + day)::BIGINT ShipDateKey, "
            + "((i+1)*amount)::DOUBLE Amount FROM range(12) t(i) "
            + "CROSS JOIN (VALUES (-90),(-60),(-30),(0),(30),(60)) p(period) "
            + "CROSS JOIN (VALUES (1,1,2),(1,2,2),(10,3,3),(10,4,3),(30,5,5),(30,6,5)) a(day,product,amount)");
        sql.execute("INSERT INTO Sales VALUES (NULL,0,1,'P1',121,124,999), (0,0,NULL,NULL,150,153,0)");
        sql.execute("CREATE TABLE Stores AS SELECT i::BIGINT StoreKey, (i % 2)::BIGINT RegionKey FROM range(3) t(i)");
        sql.execute("CREATE TABLE Regions AS SELECT i::BIGINT RegionKey, ('Region' || i) Name FROM range(2) t(i)");
        sql.execute("CREATE TABLE Categories AS SELECT i::BIGINT CategoryKey, ('Category' || i) Name FROM range(1,4) t(i)");
        sql.execute("CREATE TABLE Budget AS SELECT i::BIGINT StoreKey, month::BIGINT AS \"Month\", "
            + "(100*i + month)::DOUBLE Target FROM range(3) t(i) CROSS JOIN (VALUES (1),(2)) m(month)");
        if (variant.equals("duplicate")) sql.execute("UPDATE Products SET ProductCode='P1' WHERE ProductKey=2");
        if (variant.equals("unmatched")) sql.execute("UPDATE Sales SET ProductCode='absent' WHERE CustomerKey=0");
        List<String> names = new ArrayList<>(List.of("Products", "Customers", "Dates", "Sales", "Stores", "Regions", "Categories", "Budget"));
        if (variant.equals("details")) {
          sql.execute("CREATE TABLE CustomerDetails AS SELECT CustomerKey, (CustomerKey + 20)::BIGINT Age FROM Customers");
          names.add("CustomerDetails");
        }
        for (String name : names) tables.put(name, Readers.readTable(db, name, allocator));
      }
      source = new GeneratedCasesTest.TablesSource(tables, partial);
      var options = FromSourceOptions.builder().primaryKey("Products", "ProductKey")
          .primaryKey("Customers", "CustomerKey").primaryKey("Dates", "DateKey")
          .primaryKey("Stores", "StoreKey").primaryKey("Regions", "RegionKey")
          .primaryKey("Categories", "CategoryKey").primaryKey("Budget", "StoreKey", "Month");
      if (variant.equals("details")) options.primaryKey("CustomerDetails", "CustomerKey");
      List<Relationship> links = new ArrayList<>(List.of(
          new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey"),
          PRODUCT_KEY,
          new Relationship("Sales", "StoreKey", "Stores", "StoreKey"),
          new Relationship("Sales", "OrderDateKey", "Dates", "DateKey"),
          new Relationship("Sales", "ShipDateKey", "Dates", "DateKey"),
          new Relationship("Products", "CategoryKey", "Categories", "CategoryKey"),
          new Relationship("Stores", "RegionKey", "Regions", "RegionKey"),
          new Relationship("Budget", "StoreKey", "Stores", "StoreKey")));
      if (variant.equals("details"))
        links.add(new Relationship("CustomerDetails", "CustomerKey", "Customers", "CustomerKey"));
      schema = Schema.fromSource(source, options.build()).withoutPrimaryKey("Sales")
          .withRelationships(links)
          .withStype("Products", "Size", "categorical").withStype("Budget", "Target", "numerical");
    }

    @Override public void close() {
      source.close();
      tables.values().forEach(Table::close);
      allocator.close();
    }
  }

  static Map<Long, Object> labels(Schema schema, String query) throws Exception {
    Map<Long, Object> result = new TreeMap<>();
    try (var table = PredictiveQuery.parse(query).labels(schema,
        LabelsOptions.builder(100).anchorTime(ANCHOR).build());
        var ids = table.getVectorCopy(0); var targets = table.getVectorCopy(2)) {
      for (int i = 0; i < table.getRowCount(); i++)
        assertNull(result.put(((Number) ids.getObject(i)).longValue(), targets.getObject(i)));
    }
    return result;
  }

  /** The labels of a query at {@link #ANCHOR}, and the run's reports of rows that reach no parent. */
  record Labelled(Map<Long, Object> labels, List<String> reports) {
    /** A report of rows that reach no parent, up to its counts, as {@link #reports} holds it. */
    static final java.util.regex.Pattern REPORT = java.util.regex.Pattern.compile(
        "\\[UNLINKED_ROWS\\] (.+?) (?:This row counts|These rows count) for no entity\\.");

    static Labelled of(Schema schema, String query) throws Exception {
      List<Map<Long, Object>> got = new ArrayList<>();
      List<String> reports = new ArrayList<>();
      for (String line : CompositeKeysTest.warnings(() -> got.add(PartialSourceJourneyTest.labels(schema, query)))) {
        var found = REPORT.matcher(line);
        while (found.find()) reports.add(found.group(1));
      }
      Collections.sort(reports);
      return new Labelled(got.get(0), reports);
    }

    /** Each entity's label as a number. */
    Map<Long, Double> numbers() {
      Map<Long, Double> out = new TreeMap<>();
      labels.forEach((entity, label) -> out.put(entity, ((Number) label).doubleValue()));
      return out;
    }
  }

  static void assertCustomerTotals(Schema schema, String entity) throws Exception {
    var actual = labels(schema, SUM + entity);
    assertEquals(12, actual.size());
    for (long i = 0; i < 12; i++)
      assertEquals(20.0 * (i + 1), ((Number) actual.get(i)).doubleValue(), "customer " + i);
  }

  @ParameterizedTest @ValueSource(booleans = {false, true})
  void repeatedFactEntitiesAndPrimaryKeyLinksKeepEveryPurchase(boolean partial) throws Exception {
    try (var fixture = new Fixture(partial, "details")) {
      assertTrue(fixture.schema.table("Sales").primaryKey().isEmpty());
      assertCustomerTotals(fixture.schema, "Sales.CustomerKey");
      assertCustomerTotals(fixture.schema, "Customers.CustomerKey");
      assertEquals(List.of("CustomerKey"), fixture.schema.table("CustomerDetails").primaryKey());
      var request = temporal(fixture.schema);
      assertEquals(List.of(0L, 1L), scoredIds(request));
      assertHistoricalInputs(request);
      assertTrue(request.context().relatedTables().contains("CustomerDetails"));
    }
  }

  /** Sales reach a product by its code, a column of Products declared unique, in place of its key. */
  static Schema byCode(Schema schema) {
    return schema.withoutRelationship(PRODUCT_KEY).withUniqueColumns("Products", "ProductCode")
        .withRelationship(PRODUCT_CODE);
  }

  /**
   * Sums over a link to a column declared unique are each product's own sales; first and last resolve
   * ties by the order date. A repeated code stops the run, naming the column; a code no product holds
   * reaches no product, and the run reports those sales once, with their count.
   *
   * <p>Assumptions: product i holds code 'P' || i; the duplicate variant gives product 2 the code 'P1',
   * and the unmatched variant gives customer 0's 37 sales a code no product holds.
   */
  @ParameterizedTest @ValueSource(booleans = {false, true})
  void alternateKeysValidateAndFirstLastResolveTies(boolean partial) throws Exception {
    try (var fixture = new Fixture(partial, "")) {
      var totals = labels(byCode(fixture.schema), SUM + "Products.ProductKey");
      assertEquals(42, totals.size());
      // The unassigned customer purchase still belongs to product 1, so it contributes 999.
      assertEquals(1155.0, ((Number) totals.get(1L)).doubleValue());
      assertEquals(156.0, ((Number) totals.get(2L)).doubleValue());
      assertEquals(390.0, ((Number) totals.get(6L)).doubleValue());
      for (String operation : List.of("FIRST", "LAST")) {
        var found = labels(fixture.schema, "PREDICT " + operation
            + "(Sales.ProductKey, 0, 30, days ON " + ORDER_DATE + ") FOR EACH Customers.CustomerKey");
        assertEquals(12, found.size());
        for (Object value : found.values())
          assertEquals(operation.equals("FIRST") ? 1L : 6L, ((Number) value).longValue());
      }
    }
    try (var fixture = new Fixture(partial, "duplicate")) {
      var error = assertThrows(StructuredDataException.class,
          () -> labels(byCode(fixture.schema), SUM + "Products.ProductKey"));
      assertTrue(error.getMessage().contains("Products.ProductCode"), error::getMessage);
    }
    try (var fixture = new Fixture(partial, "unmatched")) {
      var unmatched = Labelled.of(byCode(fixture.schema), SUM + "Products.ProductKey");
      assertEquals(42, unmatched.labels().size());
      assertEquals(List.of("Sales.ProductCode: 37 rows match no row of Products.ProductCode."),
          unmatched.reports());
    }
  }

  static Request classification(Schema schema, String target) {
    return PredictiveQuery.parse("PREDICT Products." + target + " FOR EACH Products.ProductKey")
        .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(PRODUCT_IDS).anchorTime(ANCHOR.plusDays(60)).numContextSamples(100).randomSeed(42).build());
  }

  static Set<String> assertClassification(Request request, String target) throws Exception {
    assertEquals(PRODUCT_IDS, scoredIds(request));
    Map<Long, String> expected = new TreeMap<>();
    for (long i = 0; i < 39; i++) {
      if (target.equals("Size") ? i == 38 : i % 11 == 0) continue;
      expected.put(i, switch (target) {
        case "Color" -> List.of("Red", "Blue", "Black").get((int) (i % 3));
        case "Size" -> Long.toString(28 + i % 18);
        default -> i % 2 == 0 ? "U " : "W ";
      });
    }
    Map<Long, String> actual = new TreeMap<>();
    for (int batch = 0; batch < request.payloads().size(); batch++) {
      var payload = RelationalTest.payload(request, batch);
      for (var row : PerValueEntitiesTest.rows(RelationalTest.instance(payload, "context"))) {
        assertInstanceOf(String.class, row.get("TARGET"));
        assertNull(actual.put(((Number) row.get("__kumo_entity_ref_0")).longValue(), (String) row.get("TARGET")));
      }
      for (String half : List.of("context", "predict")) {
        var products = map(map(map(payload.get(half)).get("related_tables")).get("Products"));
        assertFalse(((List<?>) products.get("columns")).contains(target));
      }
    }
    assertEquals(expected, actual);
    var vocabulary = new HashSet<>(actual.values());
    assertEquals(target.equals("Size") ? 18 : target.equals("Color") ? 3 : 2, vocabulary.size());
    return vocabulary;
  }

  static List<Long> scoredIds(Request request) throws Exception {
    List<Long> ids = new ArrayList<>();
    for (int i = 0; i < request.payloads().size(); i++)
      for (var row : PerValueEntitiesTest.rows(RelationalTest.instance(RelationalTest.payload(request, i), "predict")))
        ids.add(((Number) row.get("__kumo_entity_ref_0")).longValue());
    return ids;
  }

  @ParameterizedTest @ValueSource(booleans = {false, true})
  void explicitQueryIdsAndTextValues(boolean partial) throws Exception {
    try (var fixture = new Fixture(partial, "")) {
      var options = MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
          .anchorTime(ANCHOR.plusDays(60)).contextAnchorTime(ANCHOR).numContextSamples(12).build();
      var query = PredictiveQuery.parse("PREDICT SUM(Sales.Amount, 0, 30, days ON "
          + ORDER_DATE + ") FOR Customers.CustomerKey IN (3, 1) WHERE Customers.Segment = 'Gold'");
      var request = query.materialize(fixture.schema, options);
      assertEquals(List.of(3L, 1L), scoredIds(request));
      assertTrue(request.contextRows() > 0);
      var error = assertThrows(StructuredDataException.class, () ->
          PredictiveQuery.parse(SUM + "Customers.CustomerKey WHERE Customers.Segment = ' gold '")
              .materialize(fixture.schema, MaterializeOptions.builder().indices(3L).build()));
      assertTrue(error.getMessage().contains("Gold"), error::getMessage);
      var typo = assertThrows(StructuredDataException.class, () ->
          PredictiveQuery.parse("PREDICT SUM(Sales.Amount, 0, 30, days ON "
              + ORDER_DATE + ") FOR Customers.Typo IN (3, 1)").materialize(fixture.schema, options));
      assertTrue(typo.getMessage().contains("Typo"), typo::getMessage);
      var missing = assertThrows(StructuredDataException.class, () ->
          PredictiveQuery.parse(SUM + "Customers.CustomerKey").materialize(fixture.schema, options));
      assertTrue(missing.getMessage().contains("indices"), missing::getMessage);
    }
  }

  static Request temporal(Schema schema) {
    return PredictiveQuery.parse(SUM + "Customers.CustomerKey").materialize(schema,
        MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(0L, 1L)
            .anchorTime(ANCHOR.plusDays(60)).contextAnchorTime(ANCHOR).numContextSamples(12).build());
  }

  static void assertHistoricalInputs(Request request) throws Exception {
    var payload = RelationalTest.payload(request, 0);
    for (String half : List.of("context", "predict")) {
      var instances = PerValueEntitiesTest.rows(RelationalTest.instance(payload, half));
      var sales = PerValueEntitiesTest.rows(map(map(map(payload.get(half)).get("related_tables")).get("Sales")));
      assertFalse(sales.isEmpty());
      for (var sale : sales) {
        var instance = instances.stream().filter(row -> row.get("instance_id").equals(sale.get("instance_id"))).findFirst().orElseThrow();
        var time = sale.keySet().stream().filter(name -> name.startsWith("__kumo_time_")).findFirst().orElseThrow();
        assertTrue(java.time.Instant.parse(sale.get(time).toString()).compareTo(
            java.time.Instant.parse(instance.get("__kumo_anchor_time").toString())) <= 0);
      }
    }
    for (var row : PerValueEntitiesTest.rows(RelationalTest.instance(payload, "context")))
      assertEquals(20.0 * (((Number) row.get("__kumo_entity_ref_0")).longValue() + 1),
          ((Number) row.get("TARGET")).doubleValue());
  }

  @ParameterizedTest @ValueSource(booleans = {false, true})
  void textClassesKeepTheirExactValuesAcrossTheEightTableGraph(boolean partial) throws Exception {
    try (var fixture = new Fixture(partial, "")) {
      assertEquals(8, fixture.schema.tables().size());
      assertEquals(8, fixture.schema.relationships().size());
      for (String target : List.of("Color", "Size", "Style"))
        assertClassification(classification(fixture.schema, target), target);
      assertHistoricalInputs(temporal(fixture.schema));
      if (partial) {
        assertTrue(fixture.source.requests.stream().anyMatch(DataRequest.Preview.class::isInstance));
        assertTrue(fixture.source.requests.stream().filter(DataRequest.Scan.class::isInstance)
            .map(DataRequest.Scan.class::cast).flatMap(scan -> scan.filters().stream()).anyMatch(DataRequest.KeyIn.class::isInstance));
      }
    }
  }

  @ParameterizedTest @ValueSource(booleans = {false, true})
  void completeBudgetKeysReturnBothTypedParts(boolean partial) throws Exception {
    try (var fixture = new Fixture(partial, ""); var endpoint = new AutomaticBatchSessionTest.Endpoint("ok");
        var client = endpoint.client()) {
      List<Object> selected = List.of(List.of(2L, 2L), List.of(0L, 1L));
      var request = PredictiveQuery.parse("PREDICT Budget.Target FOR EACH Budget.(StoreKey, Month)")
          .materialize(fixture.schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
              .indices(selected).anchorTime(ANCHOR.plusDays(60)).numContextSamples(20).build());
      assertEquals(4, request.contextRows());
      assertEquals(selected, client.predict(request, SdmClient.KUMO_RELATIONAL).items().stream().map(PredictionItem::id).toList());
    }
  }

  @Test void widenedTimeFiltersCannotChangeTemporalLabels() throws Exception {
    try (var allocator = new RootAllocator();
        var customers = PerValueEntitiesTest.arrow(allocator, "customers");
        var transactions = PerValueEntitiesTest.arrow(allocator, "transactions");
        var source = new GeneratedCasesTest.TablesSource(Map.of("customers", customers, "transactions", transactions), true)) {
      var schema = Schema.fromSource(source, FromSourceOptions.builder()
          .primaryKey("customers", "cid").primaryKey("transactions", "tid")
          .timeColumn("transactions", "at").build())
          .withoutTimeColumn("customers").withRelationships(List.of(PerValueEntitiesTest.LINK));
      var actual = labels(schema, "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.cid");
      List<Double> expected = List.of(81.0, 45.0, 19.0, 4.0, 0.0, 32.0, 53.0, 63.0, 31.0, 10.0, 0.0, 38.0, 65.0);
      assertEquals(expected, actual.values().stream().map(value -> ((Number) value).doubleValue()).toList());
      assertTrue(source.requests.stream().filter(DataRequest.Scan.class::isInstance)
          .map(DataRequest.Scan.class::cast).flatMap(scan -> scan.filters().stream())
          .anyMatch(DataRequest.TimeRange.class::isInstance));
    }
  }

  @Test @EnabledIfEnvironmentVariable(named = "SDM_RELATIONAL_URL", matches = ".+")
  void livePartialSourceClassificationsAndLinkedTime() throws Exception {
    try (var fixture = new Fixture(true, ""); var client = SdmClient.connect(System.getenv("SDM_RELATIONAL_URL"),
        ClientOptions.builder().timeout(Duration.ofSeconds(180)).maxRetries(0).build())) {
      for (String target : List.of("Color", "Size", "Style")) {
        var request = classification(fixture.schema, target);
        var vocabulary = assertClassification(request, target);
        var items = client.predict(request, SdmClient.KUMO_RELATIONAL).items();
        assertEquals(PRODUCT_IDS, items.stream().map(PredictionItem::id).toList());
        for (var item : items) assertTrue(vocabulary.contains(item.prediction()), item::toString);
      }
      var request = temporal(fixture.schema);
      assertCustomerTotals(fixture.schema, "Customers.CustomerKey");
      assertHistoricalInputs(request);
      var items = client.predict(request, SdmClient.KUMO_RELATIONAL).items();
      assertEquals(List.of(0L, 1L), items.stream().map(PredictionItem::id).toList());
      for (var item : items) assertTrue(Double.isFinite(((Number) item.prediction()).doubleValue()));
    }
  }

  @Test
  void validatesALinkedDateWithoutAskingTheCustomSourceForRows() throws Exception {
    try (var fixture = new Fixture(true, "details")) {
      fixture.source.requests.clear();
      var result = PredictiveQuery.parse(SUM + "Sales.CustomerKey")
          .validate(fixture.schema);
      assertTrue(result.valid(), result.errors().toString());
      assertEquals(List.of(new QueryValidationResult.Column("Sales", "CustomerKey")), result.entity().columns());
      assertEquals("SUM", result.target().operation());
      assertEquals(new QueryValidationResult.Column("Sales", "Amount"), result.target().column());
      assertEquals(new QueryValidationResult.Column("Dates", "Date"), result.target().timeColumn());
      assertTrue(result.resolvedText().contains(ORDER_DATE));
      assertTrue(fixture.source.requests.isEmpty());
    }
  }
}
