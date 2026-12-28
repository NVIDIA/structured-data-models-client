// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.Statement;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.*;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.stream.Collectors;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * One prediction per distinct value of an ordinary column.
 *
 * <p>{@code FOR EACH customers.city}, where {@code city} is neither the key of {@code customers}
 * nor a link, makes the entity the distinct non-null values of the column. Each city's members are
 * the customers holding it, and a target reached through them is added up per city. The graph
 * gains a table of the values, which holds the value as its key and once more as a feature. A
 * {@code WHERE} on another customer column is refused, with a count to write in its place; one on
 * the value or on an aggregate filters which values are predicted, and a condition inside the
 * aggregation filters what it adds up. A link to a column that is not unique (issue 5) is refused
 * as the schema is built. The same fixture as the Python test {@code
 * test_per_value_entities.py}; the design is {@code docs/development/designs/per-value-entities.md}.
 */
@SuppressWarnings("unchecked")
class PerValueEntitiesTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);
  static final int WINDOW = 30;
  /** Days from ANCHOR. 5, 15 and 25 fall in its window; none sits on a window's edge. */
  static final int[] OFFSETS = {-20, 5, 15, 25, 40, 60};
  static final int TRANSACTIONS = 40;

  /** Two customers have no city; '' is a value; 'paris' and 'Nice ' are near matches. */
  static final String[] CITIES = {
    "Paris", "Lyon", "Paris", null, "Nice", "Lyon", "", "paris", "Paris", "Nice", null, "Rome", "Nice "
  };
  static final Set<Integer> CORPORATE = Set.of(1, 2, 4, 5, 7, 11);
  /** Days from ANCHOR; three customers join inside the window at ANCHOR. */
  static final int[] JOINED = {-100, -90, -80, 5, -70, 15, -60, -50, 25, -40, 10, -10, -20};
  static final Double[] SCORES = {1.5, -0.0, 0.0, 2.5, 1.5, null, 0.0, 2.5, -0.0, 1.5, 0.0, null, 2.5};
  static final LocalDateTime[] BIRTHS = {LocalDateTime.of(1990, 1, 1, 0, 0), LocalDateTime.of(1985, 6, 15, 0, 0), null};
  static final List<List<String>> TAGS = Arrays.asList(
      List.of("vip", "new"), List.of("new"), List.of(), null, List.of("vip"), List.of("old", "vip"),
      List.of("new"), null, List.of("old"), List.of("vip", "old"), List.of("new"), List.of(), List.of("vip"));
  static final int CUSTOMERS = CITIES.length;
  static final String[] STATUSES = {"paid", "refunded", "open"};

  static final Relationship LINK = new Relationship("transactions", "cid", "customers", "cid");
  static final Relationship TO_REGION = new Relationship("stores", "region", "targets", "region");
  static final Map<String, String> KEYS = Map.of("customers", "cid", "transactions", "tid", "stores", "sid",
      "targets", "gid", "visits", "vid", "shops", "shop", "areas", "area", "notes", "nid");
  static final Map<String, String> TIMES = Map.of("customers", "joined", "transactions", "at", "targets", "at");

  static LocalDateTime days(int n) {
    return ANCHOR.plusDays(n);
  }

  /** A table as column name to values: Long, Double, String, Boolean or LocalDateTime. */
  static Map<String, List<Object>> table(String name) {
    Map<String, List<Object>> t = new LinkedHashMap<>();
    switch (name) {
      case "customers" -> {
        t.put("cid", range(CUSTOMERS, i -> (long) i));
        t.put("city", range(CUSTOMERS, i -> CITIES[i]));
        t.put("segment", range(CUSTOMERS, i -> CORPORATE.contains(i) ? "corporate" : "retail"));
        t.put("joined", range(CUSTOMERS, i -> days(JOINED[i])));
        t.put("score", range(CUSTOMERS, i -> SCORES[i]));
        t.put("born", range(CUSTOMERS, i -> i == 6 ? null : BIRTHS[i % 3]));
        t.put("vip", range(CUSTOMERS, i -> i % 3 == 0));
      }
      case "transactions" -> {
        t.put("tid", range(TRANSACTIONS, i -> (long) i));
        t.put("cid", range(TRANSACTIONS, i -> (long) (i % CUSTOMERS)));
        t.put("amount", range(TRANSACTIONS, i -> i + 1.0));
        t.put("at", range(TRANSACTIONS, i -> days(OFFSETS[i % OFFSETS.length])));
        t.put("status", range(TRANSACTIONS, i -> STATUSES[i % 3]));
      }
      case "stores" -> {
        // Stores 0 and 2 share a region; 3's region has no targets; 4 has none.
        t.put("sid", range(5, i -> (long) i));
        t.put("region", Arrays.asList("north", "south", "north", "east", null));
      }
      case "targets" -> {
        // Many rows per region; 'west' belongs to no store.
        String[] regions = {"north", "south", "west"};
        t.put("gid", range(20, i -> (long) i));
        t.put("region", range(20, i -> regions[i % 3]));
        t.put("amount", range(20, i -> i + 1.0));
        t.put("at", range(20, i -> days(OFFSETS[i % OFFSETS.length])));
      }
      case "visits" -> {
        t.put("vid", range(20, i -> (long) i));
        t.put("cid", range(20, i -> (long) (i % CUSTOMERS)));
        t.put("shop", range(20, i -> (long) (i % 4)));
      }
      case "shops" -> {
        t.put("shop", range(4, i -> (long) i));
        t.put("area", range(4, i -> (long) (i % 2)));
      }
      case "areas" -> t.put("area", range(2, i -> (long) i));
      case "notes" -> t.put("nid", range(3, i -> (long) i));
      default -> throw new IllegalArgumentException(name);
    }
    return t;
  }

  static List<Object> range(int n, Function<Integer, Object> value) {
    List<Object> out = new ArrayList<>();
    for (int i = 0; i < n; i++) out.add(value.apply(i));
    return out;
  }

  static Object firstNonNull(List<Object> values) {
    return values.stream().filter(Objects::nonNull).findFirst().orElseThrow();
  }

  static Table arrow(RootAllocator allocator, String name) {
    List<FieldVector> columns = new ArrayList<>();
    try {
      for (var column : table(name).entrySet()) {
        String field = column.getKey();
        List<Object> values = column.getValue();
        Object sample = firstNonNull(values);
        FieldVector vector = sample instanceof LocalDateTime ? new TimeStampMilliVector(field, allocator)
            : sample instanceof Double ? new Float8Vector(field, allocator)
            : sample instanceof String ? new VarCharVector(field, allocator)
            : sample instanceof Boolean ? new BitVector(field, allocator)
            : new BigIntVector(field, allocator);
        columns.add(vector);
        vector.allocateNew();
        for (int row = 0; row < values.size(); row++) {
          Object value = values.get(row);
          if (value == null) vector.setNull(row);
          else if (vector instanceof TimeStampMilliVector time)
            time.setSafe(row, ((LocalDateTime) value).toInstant(ZoneOffset.UTC).toEpochMilli());
          else if (vector instanceof Float8Vector floats) floats.setSafe(row, (Double) value);
          else if (vector instanceof VarCharVector text) text.setSafe(row, ((String) value).getBytes(StandardCharsets.UTF_8));
          else if (vector instanceof BitVector bits) bits.setSafe(row, (Boolean) value ? 1 : 0);
          else ((BigIntVector) vector).setSafe(row, (Long) value);
        }
        vector.setValueCount(values.size());
      }
      return new Table(columns);
    } finally {
      columns.forEach(FieldVector::close);
    }
  }

  static Schema schema(List<String> names, List<Relationship> links) {
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : names) tables.put(name, arrow(allocator, name));
        Schema schema = Schema.fromData(tables);
        for (String name : names) {
          schema = schema.withPrimaryKey(name, KEYS.get(name));
          if (TIMES.containsKey(name)) schema = schema.withTimeColumn(name, TIMES.get(name));
        }
        return schema.withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  static Schema shop() {
    return schema(List.of("customers", "transactions"), List.of(LINK));
  }

  // --- reading a request ---------------------------------------------------------------------

  /** A materialized request's first payload, every warning materializing it wrote, and its model calls. */
  record Said(Map<String, Object> payload, List<String> warnings, int calls) {}

  static Said materialize(String query, Schema schema, List<?> indices) throws Exception {
    return materialize(query, schema, indices, options -> options);
  }

  static Said materialize(String query, Schema schema, List<?> indices,
      Function<MaterializeOptions.Builder, MaterializeOptions.Builder> more) throws Exception {
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    Request request;
    try {
      request = PredictiveQuery.parse(query).materialize(schema, more.apply(MaterializeOptions.builder()
          .model(SdmClient.KUMO_RELATIONAL).indices(indices).anchorTime(days(90)).contextAnchorTime(ANCHOR)).build());
    } finally {
      System.setErr(original);
    }
    var payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
    return new Said(payload, written.toString(StandardCharsets.UTF_8).lines().toList(), request.payloads().size());
  }

  static List<Map<String, Object>> rows(Map<String, Object> table) {
    List<String> columns = (List<String>) table.get("columns");
    List<Map<String, Object>> out = new ArrayList<>();
    for (List<Object> row : (List<List<Object>>) table.get("rows")) {
      Map<String, Object> named = new LinkedHashMap<>();
      for (int i = 0; i < columns.size(); i++) named.put(columns.get(i), row.get(i));
      out.add(named);
    }
    return out;
  }

  static List<Map<String, Object>> instances(Said said, String part) {
    return rows((Map<String, Object>) ((Map<String, Object>) said.payload().get(part)).get("instance_table"));
  }

  static List<Map<String, Object>> related(Said said, String part, String table) {
    var tables = (Map<String, Object>) ((Map<String, Object>) said.payload().get(part)).get("related_tables");
    return rows((Map<String, Object>) tables.get(table));
  }

  static LocalDateTime time(Object written) {
    return LocalDateTime.parse(written.toString().substring(0, 19));
  }

  /** One context label: a value, its anchor, and the label. */
  record Label(Object entity, LocalDateTime anchor, double label) {}

  static List<Label> labels(Said said) {
    return instances(said, "context").stream().map(row -> new Label(row.get("__kumo_entity_ref_0"),
        time(row.get("__kumo_anchor_time")), ((Number) row.get("TARGET")).doubleValue())).toList();
  }

  /** The one table of values the request carries, and its value column. */
  static String[] valueTable(Said said) {
    var tables = (Map<String, Object>) ((Map<String, Object>) said.payload().get("schema")).get("related_tables");
    var names = tables.keySet().stream().filter(n -> n.startsWith("__kumo_values_")).toList();
    assertEquals(1, names.size(), tables.keySet()::toString);
    var keys = ((List<String>) ((Map<String, Object>) tables.get(names.get(0))).get("primary_key")).stream()
        .filter(k -> !k.equals("instance_id")).toList();
    assertEquals(1, keys.size(), keys::toString);
    return new String[] {names.get(0), keys.get(0)};
  }

  static Set<List<Object>> linksInto(Said said, String table) {
    Set<List<Object>> out = new HashSet<>();
    for (var link : (List<Map<String, Object>>) ((Map<String, Object>) said.payload().get("schema")).get("relationships"))
      if (table.equals(link.get("target_table"))) out.add(List.of(String.valueOf(link.get("source_table")),
          link.get("source_columns")));
    return out;
  }

  // --- the direct computation ------------------------------------------------------------------

  /** A value as the fixture holds it, -0.0 as 0.0: the payload's JSON read back to that type. */
  static Object normal(String column, Object value) {
    if (value == null) return null;
    return switch (column) {
      case "score" -> ((Number) value).doubleValue() + 0.0;
      case "born" -> value instanceof LocalDateTime t ? t : time(value);
      case "vip" -> (Boolean) value;
      case "sid" -> ((Number) value).longValue();
      default -> value.toString();
    };
  }

  static boolean inWindow(LocalDateTime at, LocalDateTime anchor) {
    return at.isAfter(anchor) && !at.isAfter(anchor.plusDays(WINDOW));
  }

  static Predicate<Integer> everyone() {
    return i -> true;
  }

  static Predicate<Integer> segment(String segment) {
    return i -> (CORPORATE.contains(i) ? "corporate" : "retail").equals(segment);
  }

  /** The customers that count and hold {@code value} in {@code column}. */
  static List<Integer> holding(String column, Object value, Predicate<Integer> who) {
    var c = table("customers");
    List<Integer> out = new ArrayList<>();
    for (int i = 0; i < CUSTOMERS; i++) {
      Object held = normal(column, c.get(column).get(i));
      if (held != null && held.equals(normal(column, value)) && who.test(i)) out.add(i);
    }
    return out;
  }

  /** The amounts, in the window at {@code anchor}, of the transactions of {@code customers}. */
  static double sum(List<Integer> customers, LocalDateTime anchor) {
    var t = table("transactions");
    double total = 0;
    for (int row = 0; row < TRANSACTIONS; row++)
      if (customers.contains((int) (long) (Long) t.get("cid").get(row)) && inWindow((LocalDateTime) t.get("at").get(row), anchor))
        total += (Double) t.get("amount").get(row);
    return total;
  }

  static List<Double> expectedSums(List<Label> labels, String column, Predicate<Integer> who) {
    return labels.stream().map(l -> sum(holding(column, l.entity(), who), l.anchor())).toList();
  }

  static List<Double> expectedJoins(List<Label> labels) {
    return labels.stream().map(l -> (double) holding("city", l.entity(), everyone()).stream()
        .filter(i -> inWindow(days(JOINED[i]), l.anchor())).count()).toList();
  }

  /** The distinct non-null values held by a counted member that joined by {@code anchor}. */
  static List<Object> valuesAt(LocalDateTime anchor, String column, Predicate<Integer> who) {
    var c = table("customers");
    Set<Object> out = new HashSet<>();
    for (int i = 0; i < CUSTOMERS; i++)
      if (c.get(column).get(i) != null && !days(JOINED[i]).isAfter(anchor) && who.test(i))
        out.add(normal(column, c.get(column).get(i)));
    return sorted(out);
  }

  static List<Object> sorted(Collection<Object> values) {
    List<Object> out = new ArrayList<>(values);
    out.sort((a, b) -> ((Comparable<Object>) a).compareTo(b));
    return out;
  }

  static List<Object> atAnchor(List<Label> labels, String column) {
    return sorted(labels.stream().filter(l -> l.anchor().equals(ANCHOR)).map(l -> normal(column, l.entity())).toList());
  }

  static List<Double> values(List<Label> labels) {
    return labels.stream().map(Label::label).toList();
  }

  static List<String> mentioning(List<String> said, String... words) {
    return said.stream().filter(line -> Arrays.stream(words).allMatch(line::contains)).toList();
  }

  static final String SUM_PER = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH ";
  static final String CITY = "customers.city";
  /** Each city's retail customers' transactions: the condition on the members inside the aggregation. */
  static final String RETAIL =
      "PREDICT SUM(transactions.amount WHERE customers.segment=\"retail\", 0, 30, days) FOR EACH " + CITY;
  /** A condition on another column of the members after FOR EACH, which is refused. */
  static final String RETAIL_MEMBERS = SUM_PER + CITY + " WHERE customers.segment=\"retail\"";
  /** The count the refusal of {@link #RETAIL_MEMBERS} says to write in its place. */
  static final String A_RETAIL_MEMBER = "COUNT(customers.* WHERE customers.segment = \"retail\", -INF, 0) > 0";
  static final String AT_LEAST_ONE = "COUNT(transactions.*, -INF, 0, days) > 0";
  static final List<Object> ALL_CITIES =
      sorted(Arrays.stream(CITIES).filter(Objects::nonNull).collect(Collectors.toSet()));

  // --- one prediction per distinct value -------------------------------------------------------

  @Test void onePredictionPerDistinctCity() throws Exception {
    var said = materialize(SUM_PER + CITY, shop(), ALL_CITIES);
    assertEquals(ALL_CITIES, instances(said, "predict").stream().map(r -> r.get("__kumo_entity_ref_0")).toList());
    assertEquals(valuesAt(ANCHOR, "city", everyone()), atAnchor(labels(said), "city"));
    assertEquals(ALL_CITIES, valuesAt(ANCHOR, "city", everyone()));
    assertTrue(linksInto(said, valueTable(said)[0]).contains(List.of("customers", List.of("city"))));
  }

  /** COUNT(customers.*) counts the customers of each city that join in the window. */
  @Test void aTargetOnTheMembersIsCountedPerCity() throws Exception {
    var labels = labels(materialize("PREDICT COUNT(customers.*, 0, 30, days) FOR EACH " + CITY, shop(), List.of("Paris")));
    var want = expectedJoins(labels);
    assertEquals(want, values(labels));
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was counted");
  }

  /** transactions -> customers -> city: each city adds up its customers' transactions. */
  @Test void aTargetThroughTheMembersIsAddedUpPerCity() throws Exception {
    var labels = labels(materialize(SUM_PER + CITY, shop(), List.of("Paris")));
    var want = expectedSums(labels, "city", everyone());
    assertEquals(want, values(labels));
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
  }

  // --- the table of values ----------------------------------------------------------------------

  /**
   * The table of groups sent to the model holds its key and the value once more as a feature,
   * {@code __kumo_group_city}, typed as the column is: no count of the members and no time of its
   * own. Each row's feature is its key.
   *
   * <p>Assumptions: customers are dated by {@code joined}, the case in which the table had a size
   * and a time before; every city is asked; the city is text, inferred categorical.
   */
  @Test void theTableOfGroupsHoldsItsKeyAndTheValueAsAFeature() throws Exception {
    var said = materialize(SUM_PER + CITY, shop(), ALL_CITIES);
    String[] value = valueTable(said);
    String feature = "__kumo_group_" + value[1];
    for (String part : List.of("context", "predict")) {
      var tables = (Map<String, Object>) ((Map<String, Object>) said.payload().get(part)).get("related_tables");
      assertEquals(List.of("instance_id", value[1], feature),
          ((Map<String, Object>) tables.get(value[0])).get("columns"), part);
      var rows = related(said, part, value[0]);
      assertFalse(rows.isEmpty(), part);
      for (var row : rows) assertEquals(row.get(value[1]), row.get(feature), part + " " + row);
    }
    var declared = (Map<String, Map<String, Object>>) ((Map<String, Object>) ((Map<String, Object>)
        ((Map<String, Object>) said.payload().get("schema")).get("related_tables")).get(value[0])).get("columns");
    assertEquals(List.of("string", "categorical"),
        Arrays.asList(declared.get(feature).get("dtype"), declared.get(feature).get("stype")), declared::toString);
  }

  // --- nulls, empty strings and near matches ----------------------------------------------------

  @Test void nullsFormNoValueAndBelongToNoCity() throws Exception {
    var said = materialize(SUM_PER + CITY, shop(), List.of("Paris"));
    var labels = labels(said);
    assertTrue(labels.stream().noneMatch(l -> l.entity() == null));
    assertTrue(labels.stream().anyMatch(l -> "".equals(l.entity())), "the empty string is a value");
    List<Integer> homeless = new ArrayList<>(), housed = new ArrayList<>();
    for (int i = 0; i < CUSTOMERS; i++) (CITIES[i] == null ? homeless : housed).add(i);
    assertTrue(sum(homeless, ANCHOR) > 0, "the fixture lost its homeless rows in the window");
    assertEquals(sum(housed, ANCHOR),
        labels.stream().filter(l -> l.anchor().equals(ANCHOR)).mapToDouble(Label::label).sum());
    assertFalse(mentioning(said.warnings(), CITY, "null").isEmpty(), said.warnings()::toString);
  }

  @Test void caseVariantsStayDistinctAndAWarningNamesThem() throws Exception {
    var said = materialize(SUM_PER + CITY, shop(), List.of("Paris"));
    var labels = labels(said);
    assertTrue(labels.stream().map(Label::entity).collect(Collectors.toSet())
        .containsAll(List.of("Paris", "paris", "Nice", "Nice ")));
    assertEquals(expectedSums(labels, "city", everyone()), values(labels));
    Function<String, List<Double>> at = city -> labels.stream()
        .filter(l -> l.entity().equals(city) && l.anchor().equals(ANCHOR)).map(Label::label).toList();
    assertNotEquals(at.apply("Paris"), at.apply("paris"));
    assertFalse(mentioning(said.warnings(), CITY, "Paris", "paris", "Nice").isEmpty(), said.warnings()::toString);
  }

  // --- WHERE ------------------------------------------------------------------------------------

  /** The context labels of {@code query} for Paris at {@code ANCHOR}, by city. */
  static Map<Object, Double> atAnchorByCity(String query) throws Exception {
    Map<Object, Double> out = new TreeMap<>();
    for (var label : labels(materialize(query, shop(), List.of("Paris"))))
      if (label.anchor().equals(ANCHOR)) out.put(label.entity(), label.label());
    return out;
  }

  /**
   * A condition on another column of the members after {@code FOR EACH} is refused, saying to
   * write a count of the members that hold it in its place.
   *
   * <p>Assumptions: customers are dated by {@code joined}, so the count is written over all time up
   * to the anchor.
   */
  @Test void aMemberFilterIsRefusedSayingToWriteACount() {
    var refused = assertThrows(StructuredDataException.class, () -> materialize(RETAIL_MEMBERS, shop(), List.of("Paris")));
    assertEquals("PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER", refused.details().get("reason"), refused.getMessage());
    assertTrue(refused.getMessage().endsWith(
        "To select entities that have matching events, use '" + A_RETAIL_MEMBER + "'."), refused.getMessage());
  }

  /**
   * The count the refusal names keeps the cities with a retail customer by the anchor, and each
   * label adds up all its customers' transactions.
   *
   * <p>Assumptions: by hand at March 1, the retail customers who joined by then are 0 (Paris), 6
   * (''), 9 (Nice) and 12 ('Nice '); Lyon has none. The transactions in the window are those of
   * days 5, 15 and 25: Paris, customers 0, 2 and 8, 14 + 27 + 40, 3 + 16 and 9 + 22, so 131; Nice,
   * customer 9, 10; '', customer 6, 20 + 33 = 53; 'Nice ', customer 12, 26 + 39 = 65.
   */
  @Test void theCountInItsPlaceKeepsTheCitiesWithARetailMember() throws Exception {
    assertEquals(Map.of("Paris", 131.0, "Nice", 10.0, "", 53.0, "Nice ", 65.0),
        atAnchorByCity(SUM_PER + CITY + " WHERE " + A_RETAIL_MEMBER));
  }

  /**
   * The condition inside the aggregation adds up only the retail customers' transactions: every
   * city stays an entity, and the graph links every customer of it.
   *
   * <p>Assumptions: by hand at March 1, with the transactions of days 5, 15 and 25: Paris, retail
   * customers 0 and 8, 14 + 27 + 40 + 9 + 22 = 112; Nice, customer 9, 10; '', customer 6, 53;
   * 'Nice ', customer 12, 65; Lyon, 'paris' and Rome have only corporate customers, 0.
   */
  @Test void aConditionInsideTheAggregationAddsUpOnlyTheMembersThatPass() throws Exception {
    assertEquals(Map.of("Paris", 112.0, "Nice", 10.0, "", 53.0, "Nice ", 65.0, "Lyon", 0.0, "paris", 0.0,
        "Rome", 0.0), atAnchorByCity(RETAIL));
    var said = materialize(RETAIL, shop(), List.of("Paris", "Nice"));
    Set<Integer> linked = new HashSet<>();
    for (String part : List.of("context", "predict")) {
      Map<Object, Object> value = new HashMap<>();
      for (var row : instances(said, part)) value.put(row.get("instance_id"), row.get("__kumo_entity_ref_0"));
      for (var row : related(said, part, "customers")) {
        int cid = ((Number) row.get("cid")).intValue();
        assertTrue(holding("city", value.get(row.get("instance_id")), everyone()).contains(cid), part + " " + cid);
        linked.add(cid);
      }
    }
    assertTrue(linked.stream().anyMatch(CORPORATE::contains), "no corporate customer reached the graph: " + linked);
  }

  @Test void aFilterOnTheValueFiltersValues() throws Exception {
    var labels = labels(materialize(SUM_PER + CITY + " WHERE customers.city IN (\"Paris\", \"Nice\")", shop(),
        List.of("Paris")));
    assertEquals(Set.of("Paris", "Nice"), labels.stream().map(Label::entity).collect(Collectors.toSet()));
    assertEquals(expectedSums(labels, "city", everyone()), values(labels));
  }

  /** The cities, present at {@code anchor}, with a customer's transaction by then, whenever that customer joined. */
  static Set<Object> withATransactionBy(LocalDateTime anchor) {
    var t = table("transactions");
    Set<Object> out = new HashSet<>();
    for (int row = 0; row < TRANSACTIONS; row++) {
      int cid = (int) (long) (Long) t.get("cid").get(row);
      if (CITIES[cid] != null && !((LocalDateTime) t.get("at").get(row)).isAfter(anchor)) out.add(CITIES[cid]);
    }
    out.retainAll(valuesAt(anchor, "city", everyone()));
    return out;
  }

  @Test void aFilterOnAnAggregateFiltersValues() throws Exception {
    var labels = labels(materialize(SUM_PER + CITY + " WHERE " + AT_LEAST_ONE, shop(), List.of("Paris")));
    var kept = sorted(withATransactionBy(ANCHOR));
    // A middle table's date plays no part: Lyon is kept by tid 18, February 10, of customer 5,
    // though that customer joined March 16, after the March 1 anchor.
    assertEquals(List.of("", "Lyon", "Nice", "Nice ", "Paris", "Rome"), kept);
    assertTrue(!kept.isEmpty() && kept.size() < valuesAt(ANCHOR, "city", everyone()).size(), "the filter keeps all");
    assertEquals(kept, atAnchor(labels, "city"));
    assertEquals(expectedSums(labels, "city", everyone()), values(labels));
  }

  /**
   * A condition mixing another column of the members with an aggregation is refused.
   *
   * <p>Assumptions: the condition is on the customers' segment, under OR.
   */
  @Test void aMixedConditionIsRefused() {
    var refused = assertThrows(StructuredDataException.class, () -> materialize(
        SUM_PER + CITY + " WHERE customers.segment=\"corporate\" OR " + AT_LEAST_ONE, shop(), List.of("Paris")));
    assertEquals("PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER", refused.details().get("reason"), refused.getMessage());
  }

  /**
   * Written as two counts, the condition keeps a city with a corporate customer by the anchor or a
   * transaction by then, and each label adds up all its customers' transactions.
   *
   * <p>Assumptions: by hand at March 1, 'paris' is kept only by its corporate customer 7, who has
   * no transaction by then; the other six cities have a transaction by then. With the transactions
   * of days 5, 15 and 25: Paris 131; Lyon, customers 1 and 5, 2 + 15 + 28 + 32 = 77; Nice 10; ''
   * 53; 'paris', customer 7, 8 + 21 + 34 = 63; Rome, customer 11, 38; 'Nice ' 65.
   */
  @Test void theMixedConditionWrittenAsCountsKeepsEitherKindOfCity() throws Exception {
    assertEquals(Map.of("Paris", 131.0, "Lyon", 77.0, "Nice", 10.0, "", 53.0, "paris", 63.0, "Rome", 38.0,
        "Nice ", 65.0), atAnchorByCity(SUM_PER + CITY + " WHERE COUNT(customers.* WHERE customers.segment = "
        + "\"corporate\", -INF, 0) > 0 OR " + AT_LEAST_ONE));
    assertFalse(withATransactionBy(ANCHOR).contains("paris"), "the fixture cannot tell the counts apart");
  }

  // --- columns of other types ---------------------------------------------------------------------

  /** The shop with the float score declared categorical, so its values name groups. */
  static Schema scoresNameGroups() {
    return shop().withStype("customers", "score", "categorical");
  }

  /**
   * {@code FOR EACH customers.score} is refused while the score is read as numerical, naming the
   * column and its type and saying to declare its semantic type.
   *
   * <p>Assumptions: the score holds floats, inferred numerical.
   */
  @Test void aColumnOfNumbersIsRefusedUntilDeclaredToNameGroups() {
    var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(
        SUM_PER + "customers.score").labels(shop(), LabelsOptions.builder(10).anchorTime(ANCHOR).build()));
    String said = refused.getMessage();
    assertEquals("PQL_SCHEMA_GROUP_COLUMN_TYPE", refused.details().get("reason"), said);
    assertTrue(said.contains("but customers.score is numerical."), said);
    assertTrue(said.contains("Declare its semantic type as one of these where its values name groups."), said);
  }

  /**
   * Each value of a float, a timestamp or a boolean column is an entity, and adds up its members'
   * amounts.
   *
   * <p>Assumptions: the float score is declared categorical, as it is otherwise read as numerical,
   * which {@code FOR EACH} refuses; the timestamp and the boolean keep their inferred types.
   */
  @ParameterizedTest
  @ValueSource(strings = {"score", "born", "vip"})
  void aFloatTimestampOrBooleanColumnIsAValueEntity(String column) throws Exception {
    Object first = table("customers").get(column).get(0);
    var labels = labels(materialize(SUM_PER + "customers." + column,
        column.equals("score") ? scoresNameGroups() : shop(), List.of(first)));
    assertEquals(valuesAt(ANCHOR, column, everyone()), atAnchor(labels, column));
    var want = expectedSums(labels, column, everyone());
    assertEquals(want, values(labels));
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
  }

  @Test
  void fitHoldsOutTheRequestedBirthTime() throws Exception {
    Request request = PredictiveQuery.parse(SUM_PER + "customers.born").materialize(shop(),
        MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(BIRTHS[1])
            .anchorTime(days(90)).contextAnchorTime(ANCHOR).build());
    try (var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      client.fit(request, SdmClient.KUMO_RELATIONAL, List.of(BIRTHS[0])).close();
      var context = RelationalTest.instance(endpoint.created.get(0), "context");
      assertEquals(request.contextRows() - 1, RelationalTest.rows(context).size());
    }
  }

  /**
   * -0.0 and 0.0 of the score are one value, written 0.0.
   *
   * <p>Assumptions: the score is declared categorical, so its values name groups.
   */
  @Test void minusZeroAndZeroAreOneValue() throws Exception {
    var labels = labels(materialize(SUM_PER + "customers.score", scoresNameGroups(), List.of(0.0)));
    var zeros = labels.stream().filter(l -> l.anchor().equals(ANCHOR) && ((Number) l.entity()).doubleValue() == 0.0)
        .toList();
    assertEquals(1, zeros.size(), labels::toString);
    assertEquals("0.0", String.valueOf(((Number) zeros.get(0).entity()).doubleValue()));
    assertEquals(List.of(0.0, 1.5, 2.5), atAnchor(labels, "score"));
  }

  // --- a column whose value changes over time ---------------------------------------------------

  @Test void aColumnThatCanChangeIsReadAsItIsNowAndWarns() throws Exception {
    var said = materialize("PREDICT COUNT(transactions.*, 0, 30, days) FOR EACH transactions.status", shop(),
        List.of("paid"));
    var labels = labels(said);
    var t = table("transactions");
    // A status is an entity from its first transaction on, as a city is from its first customer's joining.
    Set<Object> held = new HashSet<>();
    for (int row = 0; row < TRANSACTIONS; row++)
      if (!((LocalDateTime) t.get("at").get(row)).isAfter(ANCHOR)) held.add(t.get("status").get(row));
    assertEquals(sorted(held), atAnchor(labels, "status"));
    List<Double> want = new ArrayList<>();
    for (Label l : labels) {
      double n = 0;
      for (int row = 0; row < TRANSACTIONS; row++)
        if (t.get("status").get(row).equals(l.entity()) && inWindow((LocalDateTime) t.get("at").get(row), l.anchor())) n++;
      want.add(n);
    }
    assertEquals(want, values(labels));
    assertFalse(mentioning(said.warnings(), "transactions.status", "is read as it is now").isEmpty(),
        said.warnings()::toString);
    var city = materialize(SUM_PER + CITY, shop(), List.of("Paris"));
    assertFalse(mentioning(city.warnings(), CITY, "is read as it is now").isEmpty(), city.warnings()::toString);
  }

  /**
   * The warning that a city is read as it is now advises a column of the table the query counts;
   * where the query counts the customers themselves, it advises no other table, though the
   * transactions link to them.
   *
   * <p>Assumptions: customers are dated by {@code joined}; the transactions are the one table linked
   * to the customers.
   */
  @Test void readingACityAsNowAdvisesOnlyATableTheQueryCounts() throws Exception {
    String now = "[VALUE_ENTITY] customers.city is read as it is now, so a row whose value changed counts toward "
        + "its new value at every past date";
    Function<String, List<String>> said = query -> {
      try {
        return mentioning(materialize(query, shop(), List.of("Paris")).warnings(), now).stream()
            .map(line -> line.substring(line.indexOf("[VALUE_ENTITY]"))).toList();
      } catch (Exception e) {
        throw new IllegalStateException(e);
      }
    };
    assertEquals(List.of(now + "; use a column of \"transactions\" to keep each of its rows' own value."),
        said.apply(SUM_PER + CITY));
    assertEquals(List.of(now + "."), said.apply("PREDICT COUNT(customers.*, 0, 30, days) FOR EACH " + CITY));
  }

  // --- explicit indices that name no value ------------------------------------------------------

  @Test void indicesNamingAbsentValuesAreRefusedWithTheNearMatch() {
    var raised = assertThrows(StructuredDataException.class,
        () -> materialize(SUM_PER + CITY, shop(), List.of("PARIS", "Atlantis")));
    String message = raised.getMessage();
    assertEquals("INVALID_REQUEST", raised.code(), message);
    for (String word : List.of("PARIS", "Atlantis", "'Paris'", "'paris'")) assertTrue(message.contains(word), message);
  }

  // --- a link to a column that is not unique (issue 5): refused --------------------------------

  static final String TARGETS_PER_STORE = "PREDICT SUM(targets.amount, 0, 30, days) FOR EACH stores.sid";

  /**
   * Today's refusal of {@link #TARGETS_PER_STORE}: the link {@code stores.region -> targets.region}
   * points at a column that repeats, neither a key nor declared unique, and is refused as the schema
   * is built.
   */
  static void assertTargetsPerStoreIsRefused() {
    var error = assertThrows(StructuredDataException.class, () -> materialize(TARGETS_PER_STORE,
        schema(List.of("stores", "targets"), List.of(TO_REGION)), List.of(3L)));
    assertEquals("not_the_key", error.details().get("reason"), error.getMessage());
  }

  /**
   * Each store's targets, through the region it shares with them, cannot be asked: a link to a
   * column that repeats is refused as the schema is built.
   *
   * <p>Assumptions: {@code targets.region} repeats, so it cannot be declared unique.
   */
  @Test void aLinkToARepeatedColumnCountsEachRowOnce() {
    assertTargetsPerStoreIsRefused();
  }

  /**
   * No table of region values is built from both sides of the link: the link is refused as the test
   * above shows.
   *
   * <p>Assumptions: as above.
   */
  @Test void theTableOfValuesIsTheUnionOfBothSides() {
    assertTargetsPerStoreIsRefused();
  }

  // --- the same values read from a database ---------------------------------------------------

  static final DateTimeFormatter ISO = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss");

  /** The shop in a new database, with the customers' tags as a list column on DuckDB if asked. */
  static Connection database(String kind, boolean withTags) throws Exception {
    boolean sqlite = kind.equals("sqlite");
    Connection connection = DriverManager.getConnection(sqlite ? "jdbc:sqlite::memory:" : "jdbc:duckdb:");
    for (String name : List.of("customers", "transactions")) {
      var t = table(name);
      List<String> columns = new ArrayList<>();
      for (var column : t.entrySet()) {
        Object sample = firstNonNull(column.getValue());
        String type = sample instanceof LocalDateTime ? (sqlite ? "TEXT" : "TIMESTAMP")
            : sample instanceof Double ? (sqlite ? "REAL" : "DOUBLE")
            : sample instanceof String ? (sqlite ? "TEXT" : "VARCHAR")
            : sample instanceof Boolean ? (sqlite ? "INTEGER" : "BOOLEAN") : (sqlite ? "INTEGER" : "BIGINT");
        columns.add("\"" + column.getKey() + "\" " + type);
      }
      try (Statement statement = connection.createStatement()) {
        statement.execute("CREATE TABLE " + name + " (" + String.join(", ", columns) + ")");
      }
      String marks = String.join(", ", Collections.nCopies(t.size(), "?"));
      try (PreparedStatement insert = connection.prepareStatement("INSERT INTO " + name + " VALUES (" + marks + ")")) {
        int count = t.values().iterator().next().size();
        for (int row = 0; row < count; row++) {
          int at = 1;
          for (List<Object> values : t.values()) {
            Object value = values.get(row);
            if (value instanceof LocalDateTime time)
              insert.setObject(at, sqlite ? time.format(ISO) : java.sql.Timestamp.valueOf(time));
            else if (sqlite && value instanceof Boolean b) insert.setLong(at, b ? 1 : 0);
            else insert.setObject(at, value);
            at++;
          }
          insert.executeUpdate();
        }
      }
    }
    if (withTags) {
      try (Statement statement = connection.createStatement()) {
        statement.execute("ALTER TABLE customers ADD COLUMN tags VARCHAR[]");
        for (int i = 0; i < CUSTOMERS; i++) {
          List<String> tags = TAGS.get(i);
          String list = tags == null ? "NULL"
              : tags.stream().map(tag -> "'" + tag + "'").collect(Collectors.joining(", ", "[", "]"));
          statement.execute("UPDATE customers SET tags = " + list + " WHERE cid = " + i);
        }
      }
    }
    return connection;
  }

  static Schema described(String kind, Connection connection) {
    Source source = kind.equals("sqlite") ? SqliteSource.of(connection) : DuckDbSource.of(connection);
    return Schema.fromSource(source, FromSourceOptions.builder()
        .primaryKey("customers", "cid").primaryKey("transactions", "tid")
        .timeColumn("customers", "joined").timeColumn("transactions", "at")
        .relationships(List.of(LINK)).checkKeys(false).build());
  }

  static List<String> sortedLabels(List<Label> labels) {
    return labels.stream().map(l -> l.entity() + "|" + l.anchor() + "|" + l.label()).sorted().toList();
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void aDatabaseSourceGivesTheLabelsFramesGive(boolean retail) throws Exception {
    String query = retail ? RETAIL : SUM_PER + CITY;
    try (Connection connection = database("duckdb", false)) {
      var labels = labels(materialize(query, described("duckdb", connection), List.of("Paris")));
      assertEquals(expectedSums(labels, "city", retail ? segment("retail") : everyone()), values(labels));
      assertEquals(sortedLabels(labels(materialize(query, shop(), List.of("Paris")))), sortedLabels(labels));
    }
  }

  /** A column holding a list is left out of the schema (owner, 1 Dec): FOR EACH on it is refused, saying why and what to do. */
  @Test void aListColumnIsRefusedSayingWhyAndWhatToDo() throws Exception {
    try (Connection connection = database("duckdb", true)) {
      var described = described("duckdb", connection);
      var raised = assertThrows(StructuredDataException.class,
          () -> materialize(SUM_PER + "customers.tags", described, List.of("vip")));
      String message = raised.getMessage();
      assertEquals("INVALID_REQUEST", raised.code(), message);
      assertTrue(message.contains("holds a list"), message);
      assertTrue(message.contains("one row per element"), message);
      assertFalse(message.contains("does not exist"), message);
    }
  }

  /**
   * The notice of tables a request leaves out walks the graph the request is built over, where the table of
   * values is linked to its members: shops and areas, linked through visits, are never said to be unlinked;
   * only notes, which nothing links, is. No notice names the table of values internally.
   */
  @Test void tablesLeftOutAreToldApartAsTheSchemaLinksThem() throws Exception {
    var described = schema(List.of("customers", "transactions", "visits", "shops", "areas", "notes"), List.of(LINK,
        new Relationship("visits", "cid", "customers", "cid"), new Relationship("visits", "shop", "shops", "shop"),
        new Relationship("shops", "area", "areas", "area")));
    var said = materialize(SUM_PER + CITY, described, List.of("Paris"), options -> options.option("num_hops", 1));
    assertTrue(mentioning(said.warnings(), "__kumo_").isEmpty(), said.warnings()::toString);
    var unlinked = mentioning(said.warnings(), "no relationship connects");
    assertEquals(1, unlinked.size(), said.warnings()::toString);
    assertTrue(unlinked.get(0).contains("notes"), unlinked::toString);
    assertTrue(unlinked.get(0).contains("values of customers.city"), unlinked::toString);
    assertFalse(unlinked.get(0).contains("shops") || unlinked.get(0).contains("areas"), unlinked::toString);
  }

  static List<String> contextDraw(String kind) throws Exception {
    try (Connection connection = database(kind, false)) {
      var said = materialize(SUM_PER + CITY, described(kind, connection), List.of("Paris"),
          options -> options.numContextSamples(4).randomSeed(11));
      return instances(said, "context").stream()
          .map(r -> r.get("__kumo_entity_ref_0") + "|" + r.get("__kumo_anchor_time")).toList();
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"duckdb", "sqlite"})
  void theSameSeedDrawsTheSameValues(String kind) throws Exception {
    var first = contextDraw(kind);
    assertTrue(!first.isEmpty() && first.size() <= 4, first::toString);
    assertEquals(first, contextDraw(kind));
  }

  /** Each row of the table of values in one part of the payload: its key and its feature. */
  static List<String> groupRows(Said said, String part) {
    String[] value = valueTable(said);
    return related(said, part, value[0]).stream()
        .map(r -> r.get(value[1]) + "|" + r.get("__kumo_group_" + value[1])).toList();
  }

  /**
   * DuckDB builds the table of values in SQL, and gives the labels, the rows of the table of values
   * and the draw of values the frames give, with and without a condition inside the aggregation.
   */
  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void aDatabaseBuildsTheValuesItselfAsFramesDo(boolean retail) throws Exception {
    String query = retail ? RETAIL : SUM_PER + CITY;
    List<Object> asked = List.of("Paris", "Nice");
    try (Connection connection = database("duckdb", false)) {
      var pushed = materialize(query, described("duckdb", connection), asked);
      var frames = materialize(query, shop(), asked);
      assertEquals(sortedLabels(labels(frames)), sortedLabels(labels(pushed)));
      for (String part : List.of("context", "predict")) assertEquals(groupRows(frames, part), groupRows(pushed, part), part);
      var draw = materialize(SUM_PER + CITY, described("duckdb", connection), List.of("Paris"),
          options -> options.numContextSamples(4).randomSeed(11));
      var framesDraw = materialize(SUM_PER + CITY, shop(), List.of("Paris"),
          options -> options.numContextSamples(4).randomSeed(11));
      Function<Said, List<String>> drawn = said -> instances(said, "context").stream()
          .map(r -> r.get("__kumo_entity_ref_0") + "|" + r.get("__kumo_anchor_time")).toList();
      assertEquals(drawn.apply(framesDraw), drawn.apply(draw));
    }
  }
}
