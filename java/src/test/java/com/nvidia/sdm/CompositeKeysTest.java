// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.DriverManager;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.*;
import java.util.concurrent.Callable;
import java.util.function.Function;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.complex.ListVector;
import org.apache.arrow.vector.complex.impl.UnionListWriter;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.FloatingPointPrecision;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A key of several columns, as the database or source declares it.
 *
 * <p>{@code offers} is keyed by {@code (offer_id, product_id)}, and each line points at one offer
 * by both columns together. The client keeps the key the catalog declares, reads the foreign key
 * of two columns as a link, and folds both of its ends into one hidden column inside the core
 * only. A query of offers then has the answer a direct computation gives, over DuckDB, a
 * caller's own {@link Source} and in-memory tables, which are given the link as its column
 * pairs. {@code relationships()} lists the link of two columns as its pairs, beside the links of
 * one column, and never a hidden name; the schema prints it by its real columns and compares it
 * in {@code equals}. A count of lines for each seller crosses the link of two columns and one more,
 * the one route between them, and follows that route with no path written as with it written.
 * {@code FOR EACH offers.offer_id}, a column of the key and so read as an ID, is one prediction per
 * distinct offer id. No link of two columns is inferred from names. The
 * same fixture as the Python test of the same name; the design is {@code
 * docs/development/designs/composite-keys.md}.
 */
@SuppressWarnings("unchecked")
class CompositeKeysTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final int WINDOW = 30;
  /** Days from ANCHOR. 5, 15 and 25 fall in its window; none sits on a window's edge. */
  static final int[] OFFSETS = {-20, 5, 15, 25, 40, 60};
  /** The last product and the last seller have no offers. */
  static final int PRODUCTS = 5, SELLERS = 4, OFFER_IDS = 6, LINES = 60;

  static final List<String> KEY = List.of("offer_id", "product_id");
  /** The link of two columns, as a schema prints it. */
  static final String COMPOSITE_LINK = "lines (offer_id, product_id) -> offers (offer_id, product_id)";
  static final Relationship OFFERS_TO_PRODUCTS =
      new Relationship("offers", "product_id", "products", "product_id");
  static final Relationship OFFERS_TO_SELLERS =
      new Relationship("offers", "seller_id", "sellers", "seller_id");
  /** The link of two columns, as its column pairs. */
  static final Relationship LINES_TO_OFFERS =
      Relationship.of("lines", Map.of("offer_id", "offer_id", "product_id", "product_id"), "offers");
  /** Every link of the fixture, as frames are given them. */
  static final List<Relationship> LINKS = List.of(OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS, LINES_TO_OFFERS);

  /** Lines reach a seller only through the offer their two columns name. */
  static final String THROUGH_OFFERS = "PREDICT COUNT(lines.*, 0, 30, days) FOR EACH sellers.seller_id";
  /** The route from a seller to its lines through offers, its hop of two columns written as tuples. */
  static final String THROUGH_OFFERS_ROUTE =
      "offers.seller_id -> offers.(offer_id, product_id) -> lines.(offer_id, product_id) -> lines.*";
  /** {@link #THROUGH_OFFERS} with the path of its one route written. */
  static final String THROUGH_OFFERS_WRITTEN = THROUGH_OFFERS.replace("lines.*", THROUGH_OFFERS_ROUTE);
  static final String OFFERS_PER_PRODUCT =
      "PREDICT SUM(offers.price, 0, 30, days) FOR EACH products.product_id";
  static final String FOR_EACH_OFFER = "PREDICT COUNT(lines.*, 0, 30, days) FOR EACH offers.offer_id";

  static final Map<String, List<String>> KEYS = Map.of("products", List.of("product_id"),
      "sellers", List.of("seller_id"), "offers", KEY, "lines", List.of("line_id"));
  static final Map<String, String> TIMES = Map.of("offers", "listed", "lines", "sold");

  static final ArrowType INT = new ArrowType.Int(64, true);
  static final ArrowType FLOAT = new ArrowType.FloatingPoint(FloatingPointPrecision.DOUBLE);
  static final ArrowType TIME = new ArrowType.Timestamp(TimeUnit.MICROSECOND, null);
  static final ArrowType TEXT = ArrowType.Utf8.INSTANCE;

  // --- the fixture ---------------------------------------------------------------------------

  /** One table: each column's Arrow type and values, in order; a time is days from ANCHOR. */
  record Data(Map<String, ArrowType> types, Map<String, List<Object>> columns) {
    int rows() {
      return columns.values().iterator().next().size();
    }
  }

  static Map<String, Data> tables() {
    Map<String, Data> tables = new LinkedHashMap<>();
    tables.put("products", data(Map.of("product_id", INT, "name", TEXT),
        "product_id", range(PRODUCTS, i -> (long) i), "name", range(PRODUCTS, i -> "p" + i)));
    tables.put("sellers", data(Map.of("seller_id", INT, "region", TEXT),
        "seller_id", range(SELLERS, i -> (long) i), "region", range(SELLERS, i -> "r" + i)));
    // Every offer id with each of the first four products: an offer id alone repeats.
    int offers = OFFER_IDS * (PRODUCTS - 1);
    Function<Integer, Integer> o = i -> i / (PRODUCTS - 1), q = i -> i % (PRODUCTS - 1);
    tables.put("offers", data(
        Map.of("offer_id", INT, "product_id", INT, "seller_id", INT, "price", FLOAT, "listed", TIME),
        "offer_id", range(offers, i -> (long) o.apply(i)),
        "product_id", range(offers, i -> (long) q.apply(i)),
        "seller_id", range(offers, i -> (long) ((o.apply(i) + q.apply(i)) % (SELLERS - 1))),
        "price", range(offers, i -> 10.0 * o.apply(i) + q.apply(i) + 1),
        "listed", range(offers, i -> OFFSETS[(o.apply(i) * 4 + q.apply(i)) % OFFSETS.length])));
    tables.put("lines", data(
        Map.of("line_id", INT, "offer_id", INT, "product_id", INT, "qty", INT, "sold", TIME),
        "line_id", range(LINES, i -> (long) i),
        "offer_id", range(LINES, i -> (long) (i % OFFER_IDS)),
        "product_id", range(LINES, i -> (long) ((i / OFFER_IDS) % (PRODUCTS - 1))),
        "qty", range(LINES, i -> (long) (i % 7 + 1)),
        "sold", range(LINES, i -> OFFSETS[(i / 2) % OFFSETS.length])));
    return tables;
  }

  static Data data(Map<String, ArrowType> types, Object... columns) {
    Map<String, List<Object>> out = new LinkedHashMap<>();
    for (int i = 0; i < columns.length; i += 2) out.put((String) columns[i], (List<Object>) columns[i + 1]);
    return new Data(types, out);
  }

  static List<Object> range(int n, Function<Integer, Object> value) {
    List<Object> out = new ArrayList<>();
    for (int i = 0; i < n; i++) out.add(value.apply(i));
    return out;
  }

  static LocalDateTime at(int days) {
    return ANCHOR.plusDays(days).atStartOfDay();
  }

  // --- DuckDB ----------------------------------------------------------------------------------

  static final List<String> DDL = List.of(
      "CREATE TABLE products (product_id BIGINT PRIMARY KEY, name VARCHAR)",
      "CREATE TABLE sellers (seller_id BIGINT PRIMARY KEY, region VARCHAR)",
      "CREATE TABLE offers (offer_id BIGINT, product_id BIGINT, seller_id BIGINT, price DOUBLE, "
          + "listed TIMESTAMP, PRIMARY KEY (offer_id, product_id), "
          + "FOREIGN KEY (product_id) REFERENCES products (product_id), "
          + "FOREIGN KEY (seller_id) REFERENCES sellers (seller_id))",
      "CREATE TABLE lines (line_id BIGINT PRIMARY KEY, offer_id BIGINT, product_id BIGINT, qty BIGINT, "
          + "sold TIMESTAMP, FOREIGN KEY (offer_id, product_id) REFERENCES offers (offer_id, product_id))");

  static Connection duckdb(List<String> ddl, boolean rows) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (var statement = connection.createStatement()) {
      for (String sql : ddl) statement.execute(sql);
      if (rows) {
        for (var table : tables().entrySet()) {
          StringBuilder sql = new StringBuilder("INSERT INTO " + table.getKey() + " VALUES ");
          Data data = table.getValue();
          for (int row = 0; row < data.rows(); row++) {
            if (row > 0) sql.append(", ");
            sql.append('(');
            int c = 0;
            for (var column : data.columns().entrySet()) {
              if (c++ > 0) sql.append(", ");
              Object value = column.getValue().get(row);
              if (data.types().get(column.getKey()) == TIME) sql.append("TIMESTAMP '").append(at((Integer) value).toString().replace('T', ' ')).append('\'');
              else if (value instanceof String text) sql.append('\'').append(text).append('\'');
              else sql.append(value);
            }
            sql.append(')');
          }
          statement.execute(sql.toString());
        }
      }
    }
    return connection;
  }

  static FromSourceOptions timed() {
    return FromSourceOptions.builder().timeColumn("offers", "listed").timeColumn("lines", "sold").build();
  }

  // --- a caller's own source -------------------------------------------------------------------

  /**
   * In-memory tables whose {@code describe} declares the key of two columns and the foreign key of
   * two columns itself, answering {@code scan} and leaving the rest to the client's fallback.
   */
  static final class CompositeSource implements Source {
    final Map<String, Data> tables = tables();
    /**
     * Whether {@code describe} flags each key column; when false, each key is declared only as a
     * constraint, as the Databricks and Snowflake catalogs declare one.
     */
    final boolean flagged;

    CompositeSource() {
      this(true);
    }

    CompositeSource(boolean flagged) {
      this.flagged = flagged;
    }

    @Override
    public Capabilities capabilities() {
      return Capabilities.builder().fallback(10_000_000, 1L << 31).build();
    }

    @Override
    public ArrowReader answer(DataRequest request, Optional<org.apache.arrow.vector.types.pojo.Schema> expected,
        BufferAllocator allocator) throws Exception {
      if (request instanceof DataRequest.Describe describe)
        return arrow(expected.orElseThrow(), describe(describe), allocator);
      if (request instanceof DataRequest.Scan scan) return scan(scan, allocator);
      throw new UnsupportedOperationException(request.name());
    }

    private List<List<Object>> describe(DataRequest.Describe request) {
      List<String> names = request.tables().isEmpty() ? List.copyOf(tables.keySet())
          : request.tables().stream().map(DataRequest.Relation::table).toList();
      List<List<Object>> rows = new ArrayList<>();
      switch (request.part()) {
        case TABLES -> names.forEach(name -> rows.add(List.of(name)));
        case COLUMNS -> {
          Data table = tables.get(names.get(0));
          List<String> key = KEYS.get(names.get(0));
          for (String column : table.columns().keySet())
            rows.add(List.of(column, table.types().get(column).toString(), flagged && key.contains(column),
                flagged && key.contains(column)));
        }
        case KEYS -> rows.add(List.of("primary", KEYS.get(names.get(0))));
        case FOREIGN_KEYS -> {
          switch (names.get(0)) {
            case "offers" -> {
              rows.add(List.of(0L, "products", List.of("product_id"), List.of("product_id")));
              rows.add(List.of(1L, "sellers", List.of("seller_id"), List.of("seller_id")));
            }
            case "lines" -> rows.add(List.of(0L, "offers", KEY, KEY));
            default -> {}
          }
        }
        default -> {}
      }
      return rows;
    }

    private ArrowReader scan(DataRequest.Scan request, BufferAllocator allocator) throws Exception {
      Data table = tables.get(request.table().table());
      List<Field> fields = new ArrayList<>();
      for (String column : request.columns())
        fields.add(new Field(column, FieldType.nullable(table.types().get(column)), null));
      List<List<Object>> rows = new ArrayList<>();
      for (int at = 0; at < table.rows(); at++) {
        final int row = at;
        if (!request.filters().stream().allMatch(f -> holds(table, row, f))) continue;
        rows.add(request.columns().stream().map(c -> {
          Object value = table.columns().get(c).get(row);
          return table.types().get(c) == TIME ? at((Integer) value) : value;
        }).toList());
        if (request.limit().isPresent() && rows.size() == request.limit().getAsLong()) break;
      }
      return arrow(new org.apache.arrow.vector.types.pojo.Schema(fields), rows, allocator);
    }

    /** The filters every source applies; a value filter left alone only widens the read. */
    private boolean holds(Data table, int row, DataRequest.Filter filter) {
      if (filter instanceof DataRequest.NotNull f) return table.columns().get(f.column()).get(row) != null;
      if (filter instanceof DataRequest.KeyIn f) {
        List<Object> key = f.columns().stream().map(c -> table.columns().get(c).get(row)).toList();
        return keys(f.keys()).contains(key);
      }
      if (filter instanceof DataRequest.TimeRange f) {
        LocalDateTime when = at((Integer) table.columns().get(f.column()).get(row));
        return f.lower().map(b -> b.inclusive() ? !when.isBefore(wall(b)) : when.isAfter(wall(b))).orElse(true)
            && f.upper().map(b -> b.inclusive() ? !when.isAfter(wall(b)) : when.isBefore(wall(b))).orElse(true);
      }
      return true;
    }
  }

  static LocalDateTime wall(DataRequest.Bound bound) {
    Object value = bound.value().value();
    return value instanceof java.time.Instant instant ? LocalDateTime.ofInstant(instant, ZoneOffset.UTC)
        : (LocalDateTime) value;
  }

  static Set<List<Object>> keys(DataRequest.KeySet keys) {
    Set<List<Object>> out = new HashSet<>();
    try (ArrowReader reader = keys.reader()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        for (int at = 0; at < root.getRowCount(); at++) {
          List<Object> key = new ArrayList<>();
          for (FieldVector vector : root.getFieldVectors()) key.add(vector.getObject(at));
          out.add(key);
        }
      }
    } catch (Exception e) {
      throw new IllegalStateException(e);
    }
    return out;
  }

  /** {@code rows} of {@code schema} as an Arrow stream the client reads and closes. */
  static ArrowReader arrow(org.apache.arrow.vector.types.pojo.Schema schema, List<List<Object>> rows,
      BufferAllocator allocator) throws Exception {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
        ArrowStreamWriter writer = new ArrowStreamWriter(root, null, bytes)) {
      root.allocateNew();
      for (int at = 0; at < rows.size(); at++)
        for (int c = 0; c < schema.getFields().size(); c++) set(root.getVector(c), at, rows.get(at).get(c));
      root.setRowCount(rows.size());
      writer.start();
      writer.writeBatch();
      writer.end();
    }
    return new ArrowStreamReader(new ByteArrayInputStream(bytes.toByteArray()), allocator);
  }

  static void set(FieldVector vector, int at, Object value) {
    if (value == null) vector.setNull(at);
    else if (vector instanceof BigIntVector v) v.setSafe(at, ((Number) value).longValue());
    else if (vector instanceof IntVector v) v.setSafe(at, ((Number) value).intValue());
    else if (vector instanceof Float8Vector v) v.setSafe(at, ((Number) value).doubleValue());
    else if (vector instanceof BitVector v) v.setSafe(at, (Boolean) value ? 1 : 0);
    else if (vector instanceof TimeStampMicroVector v) {
      LocalDateTime time = (LocalDateTime) value;
      v.setSafe(at, time.toEpochSecond(ZoneOffset.UTC) * 1_000_000L + time.getNano() / 1000);
    } else if (vector instanceof VarCharVector v) v.setSafe(at, value.toString().getBytes(StandardCharsets.UTF_8));
    else if (vector instanceof ListVector v) {
      UnionListWriter writer = v.getWriter();
      writer.setPosition(at);
      writer.startList();
      for (Object item : (List<Object>) value) writer.writeVarChar(item.toString());
      writer.endList();
      v.setLastSet(at);
    } else throw new IllegalStateException("no writer for " + vector.getField());
  }

  // --- in memory -------------------------------------------------------------------------------

  /** The fixture in memory, given its keys, time columns and {@code links}. */
  static Schema frames(List<Relationship> links) {
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, org.apache.arrow.vector.table.Table> tables = new LinkedHashMap<>();
      try {
        for (var entry : tables().entrySet()) {
          Data data = entry.getValue();
          List<Field> fields = new ArrayList<>();
          for (String column : data.columns().keySet())
            fields.add(new Field(column, FieldType.nullable(data.types().get(column)), null));
          List<List<Object>> rows = new ArrayList<>();
          for (int row = 0; row < data.rows(); row++) {
            final int r = row;
            rows.add(data.columns().entrySet().stream().map(c -> data.types().get(c.getKey()) == TIME
                ? (Object) at((Integer) c.getValue().get(r)) : c.getValue().get(r)).toList());
          }
          try (ArrowReader reader = arrow(new org.apache.arrow.vector.types.pojo.Schema(fields), rows, allocator)) {
            reader.loadNextBatch();
            VectorSchemaRoot root = reader.getVectorSchemaRoot();
            List<FieldVector> copies = new ArrayList<>();
            for (FieldVector vector : root.getFieldVectors()) {
              var pair = vector.getTransferPair(allocator);
              pair.transfer();
              copies.add((FieldVector) pair.getTo());
            }
            tables.put(entry.getKey(), new org.apache.arrow.vector.table.Table(copies));
          }
        }
        Schema schema = Schema.fromData(tables);
        for (String name : tables.keySet()) {
          schema = schema.withPrimaryKey(name, KEYS.get(name).toArray(String[]::new));
          if (TIMES.containsKey(name)) schema = schema.withTimeColumn(name, TIMES.get(name));
        }
        return schema.withRelationships(links);
      } catch (Exception e) {
        throw new IllegalStateException(e);
      } finally {
        tables.values().forEach(org.apache.arrow.vector.table.Table::close);
      }
    }
  }

  // --- labels and their direct computation -----------------------------------------------------

  record Label(long entity, int anchor, double label) {}

  static List<Label> contextLabels(String query, Schema schema) throws Exception {
    Request request = PredictiveQuery.parse(query).materialize(schema,
        MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(List.of(0L))
            .anchorTime(ANCHOR.plusDays(90)).contextAnchorTime(ANCHOR).build());
    var payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
    var table = (Map<String, Object>) ((Map<String, Object>) payload.get("context")).get("instance_table");
    List<String> columns = (List<String>) table.get("columns");
    int entity = columns.indexOf("__kumo_entity_ref_0"), anchor = columns.indexOf("__kumo_anchor_time"),
        target = columns.indexOf("TARGET");
    List<Label> out = new ArrayList<>();
    for (List<Object> row : (List<List<Object>>) table.get("rows")) {
      int day = (int) (LocalDate.parse(row.get(anchor).toString().substring(0, 10)).toEpochDay() - ANCHOR.toEpochDay());
      out.add(new Label(((Number) row.get(entity)).longValue(), day, ((Number) row.get(target)).doubleValue()));
    }
    return out;
  }

  /**
   * Each context row's label, computed directly: a line reaches the seller of the offer its two
   * columns name, an offer its own product.
   */
  static List<Double> expected(List<Label> labels, String query) {
    var offers = tables().get("offers").columns();
    var lines = tables().get("lines").columns();
    List<long[]> rows = new ArrayList<>(); // entity, day, value * 1000
    if (query.equals(FOR_EACH_OFFER) || query.equals(THROUGH_OFFERS)) {
      // A line counts toward the offer id, or the seller, of the offer its two columns name.
      String entity = query.equals(FOR_EACH_OFFER) ? "offer_id" : "seller_id";
      for (int i = 0; i < LINES; i++) {
        for (int j = 0; j < offers.get("offer_id").size(); j++) {
          if (offers.get("offer_id").get(j).equals(lines.get("offer_id").get(i))
              && offers.get("product_id").get(j).equals(lines.get("product_id").get(i)))
            rows.add(new long[] {(Long) offers.get(entity).get(j), (Integer) lines.get("sold").get(i), 1000});
        }
      }
    } else {
      for (int j = 0; j < offers.get("offer_id").size(); j++)
        rows.add(new long[] {(Long) offers.get("product_id").get(j), (Integer) offers.get("listed").get(j),
            Math.round((Double) offers.get("price").get(j) * 1000)});
    }
    List<Double> out = new ArrayList<>();
    for (Label label : labels) {
      long total = 0;
      for (long[] row : rows)
        if (row[0] == label.entity() && row[1] > label.anchor() && row[1] <= label.anchor() + WINDOW)
          total += row[2];
      out.add(total / 1000.0);
    }
    return out;
  }

  static void assertLabelsMatch(String query, Schema schema) throws Exception {
    var labels = contextLabels(query, schema);
    assertFalse(labels.isEmpty(), "no context rows");
    var want = expected(labels, query);
    assertEquals(want, labels.stream().map(Label::label).toList(), labels::toString);
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
  }

  /**
   * The refusal of {@link #THROUGH_OFFERS} where no route reaches the lines: without the link of two
   * columns, no link joins lines to offers.
   */
  static void assertThroughOffersIsRefused(Schema schema) {
    var error = assertThrows(StructuredDataException.class, () -> contextLabels(THROUGH_OFFERS, schema));
    assertEquals("PQL_JOIN_MISSING_FOREIGN_KEY", error.details().get("reason"), error.getMessage());
  }

  /**
   * {@link #THROUGH_OFFERS} writes no path: lines reach a seller across the link of two columns and
   * the link of offers to sellers, the one route between them, and are counted as with that route
   * written, and as computed directly.
   */
  static void assertThroughOffersFollowsItsOneRoute(Schema schema) throws Exception {
    var labels = contextLabels(THROUGH_OFFERS, schema);
    assertEquals(labels, contextLabels(THROUGH_OFFERS_WRITTEN, schema));
    assertLabelsMatch(THROUGH_OFFERS, schema);
  }

  /** What {@code action} wrote to the warnings' log, which the tests' SLF4J binding writes to stderr. */
  static List<String> warnings(Callable<?> action) throws Exception {
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    try {
      action.call();
    } finally {
      System.setErr(original);
    }
    return written.toString(StandardCharsets.UTF_8).lines().filter(l -> !l.isBlank()).toList();
  }

  /** The keys kept, the link of two columns listed as its pairs and printed. */
  static void assertKeptAndLinked(Schema schema) {
    assertEquals(KEY, schema.table("offers").primaryKey());
    assertEquals(List.of("seller_id"), schema.table("sellers").primaryKey());
    assertEquals(List.of("line_id"), schema.table("lines").primaryKey());
    var links = schema.relationships();
    // Only the declared links: lines.product_id is part of the link of two columns, so no name
    // guesses a link of its own to products.
    assertEquals(Set.copyOf(LINKS), Set.copyOf(links), links::toString);
    assertTrue(links.stream().noneMatch(l -> l.toString().contains("__kumo")), links::toString);
    assertTrue(schema.linkReport().toText().lines().anyMatch(COMPOSITE_LINK::equals),
        schema.linkReport()::toText);
    assertTrue(schema.toString().contains(COMPOSITE_LINK), schema::toString);
  }

  /** The one warning building the schema gives names the link of two columns by its columns. */
  static void assertSaidOnce(List<String> said) {
    assertEquals(1, said.size(), said::toString);
    assertTrue(said.get(0).contains(COMPOSITE_LINK), said::toString);
    assertFalse(said.get(0).contains("__kumo"), said::toString);
  }

  /**
   * {@code FOR EACH offers.offer_id}: one label per distinct offer id, as computed directly. The
   * offer id is a column of the key, read as an ID, so its values name groups with no declaration.
   */
  static void assertPerOfferId(Schema schema) throws Exception {
    var labels = contextLabels(FOR_EACH_OFFER, schema);
    assertFalse(labels.isEmpty(), "no context rows");
    assertTrue(labels.stream().allMatch(l -> l.entity() >= 0 && l.entity() < OFFER_IDS), labels::toString);
    assertTrue(labels.stream().map(Label::entity).distinct().count() > 1, labels::toString);
    var want = expected(labels, FOR_EACH_OFFER);
    assertEquals(want, labels.stream().map(Label::label).toList(), labels::toString);
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
    // An offer's listing date plays no part: offer id 4 counts lines 4, 28 and 52 through (4, 0),
    // listed April 10, as well as lines 16 and 40 through (4, 2).
    Map<Long, Double> byOffer = new TreeMap<>();
    labels.stream().filter(l -> l.anchor() == 0).forEach(l -> byOffer.put(l.entity(), l.label()));
    assertEquals(Map.of(0L, 5.0, 1L, 5.0, 3L, 5.0, 4L, 5.0), byOffer);
  }

  /** Equal to itself rebuilt, and to nothing that lacks the link of two columns. */
  static void assertEqualityHoldsTheLink(Schema schema) {
    Schema rebuilt = schema.withRelationships(schema.relationships());
    assertEquals(schema, rebuilt);
    assertEquals(schema.hashCode(), rebuilt.hashCode());
    Schema without = schema.withoutRelationship(LINES_TO_OFFERS);
    assertEquals(schema.tables(), without.tables());
    assertEquals(Set.of(OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS), Set.copyOf(without.relationships()));
    assertNotEquals(schema, without);
  }

  // --- DuckDB ----------------------------------------------------------------------------------

  /**
   * Each prediction of an offer carries both columns of its key, in the key's order.
   *
   * <p>Assumptions: the tables are in memory, given every link; the endpoint is a local stand-in.
   */
  @Test void predictionsForCompleteOfferKeysReturnBothComponents() throws Exception {
    Schema schema = frames(LINKS);
    List<Object> selected = List.of(List.of(4L, 2L), List.of(2L, 3L));
    Request request = PredictiveQuery.parse("PREDICT offers.price FOR EACH offers.(offer_id, product_id)")
        .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(selected).numContextSamples(8).anchorTime(ANCHOR.plusDays(90)).build());
    try (var endpoint = new AutomaticBatchSessionTest.Endpoint("ok"); var client = endpoint.client()) {
      var result = client.predict(request, SdmClient.KUMO_RELATIONAL);
      assertEquals(selected, result.items().stream().map(PredictionItem::id).toList());
    }
  }

  @Test void duckDbKeepsTheKeyAndTheForeignKeyOfTwoColumnsAndSaysSoOnce() throws Exception {
    try (Connection connection = duckdb(DDL, true)) {
      List<Schema> got = new ArrayList<>();
      var said = warnings(() -> got.add(Schema.fromSource(DuckDbSource.of(connection), timed())));
      assertKeptAndLinked(got.get(0));
      assertSaidOnce(said);
    }
  }

  @Test void duckDbLabelsThroughATableKeyedByTwoColumns() throws Exception {
    try (Connection connection = duckdb(DDL, true)) {
      Schema schema = Schema.fromSource(DuckDbSource.of(connection), timed());
      assertThroughOffersFollowsItsOneRoute(schema);
      assertLabelsMatch(OFFERS_PER_PRODUCT, schema);
      // Rebuilt from its own relationships, it keeps the link of two columns.
      Schema rebuilt = schema.withRelationships(schema.relationships());
      assertKeptAndLinked(rebuilt);
      assertThroughOffersFollowsItsOneRoute(rebuilt);
      assertEqualityHoldsTheLink(schema);
    }
  }

  @Test void duckDbPredictsForEachOneColumnOfAKeyOfTwoPerValue() throws Exception {
    try (Connection connection = duckdb(DDL, true)) {
      assertPerOfferId(Schema.fromSource(DuckDbSource.of(connection), timed()));
    }
  }

  /**
   * Inferring links keeps the link of two columns the catalog declares, and no name links {@code
   * lines.product_id}, a column of that link, to {@code products} alone.
   *
   * <p>Assumptions: the catalog declares every link, the link of two columns among them.
   */
  @Test void duckDbInferringLinksFindsNoLinkByNameForAColumnOfALinkOfPairs() throws Exception {
    try (Connection connection = duckdb(DDL, true)) {
      assertKeptAndLinked(Schema.fromSource(DuckDbSource.of(connection), timed()).inferLinks());
    }
  }

  /** A float among a key's columns folds by its value, as any key part does: the key is kept. */
  @Test void duckDbKeepsADeclaredKeyWithAFloat() throws Exception {
    try (Connection connection = duckdb(List.of(
        "CREATE TABLE offers (offer_id BIGINT, price DOUBLE, PRIMARY KEY (offer_id, price))",
        "INSERT INTO offers VALUES (1, 1.5), (1, 2.5), (2, 1.5)"), false)) {
      assertEquals(List.of("offer_id", "price"),
          Schema.fromSource(DuckDbSource.of(connection)).table("offers").primaryKey());
    }
  }

  // --- a caller's own source -------------------------------------------------------------------

  @Test void aCustomSourceKeepsTheKeyAndTheForeignKeyOfTwoColumns() throws Exception {
    List<Schema> got = new ArrayList<>();
    var said = warnings(() -> got.add(Schema.fromSource(new CompositeSource(), timed())));
    assertKeptAndLinked(got.get(0));
    assertSaidOnce(said);
  }

  /**
   * A source whose catalog flags no column as part of a key and declares each key only as a
   * constraint, as Databricks and Snowflake do, keeps the key of two columns too.
   */
  @Test void aSourceDeclaringKeysOnlyAsConstraintsKeepsTheKeyOfTwoColumns() throws Exception {
    List<Schema> got = new ArrayList<>();
    var said = warnings(() -> got.add(Schema.fromSource(new CompositeSource(false), timed())));
    assertKeptAndLinked(got.get(0));
    assertSaidOnce(said);
    assertThroughOffersFollowsItsOneRoute(got.get(0));
  }

  /**
   * Relationships given replace the catalog's: given the links of one column alone, the source's
   * link of two columns is left out, and no route reaches the lines from a seller.
   *
   * <p>Assumptions: the source's catalog declares the link of two columns.
   */
  @Test void relationshipsGivenReplaceTheCatalogsLinkOfTwoColumns() throws Exception {
    var options = FromSourceOptions.builder().timeColumn("offers", "listed").timeColumn("lines", "sold")
        .relationships(List.of(OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS)).build();
    Schema schema = Schema.fromSource(new CompositeSource(), options);
    assertEquals(KEY, schema.table("offers").primaryKey());
    assertEquals(List.of(OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS), schema.relationships());
    assertFalse(schema.linkReport().toText().contains(COMPOSITE_LINK), schema.linkReport()::toText);
    assertThroughOffersIsRefused(schema);
  }

  @Test void aCustomSourceLabelsThroughATableKeyedByTwoColumns() throws Exception {
    Schema schema = Schema.fromSource(new CompositeSource(), timed());
    assertThroughOffersFollowsItsOneRoute(schema);
    assertLabelsMatch(OFFERS_PER_PRODUCT, schema);
  }

  @Test void aCustomSourcePredictsForEachOneColumnOfAKeyOfTwoPerValue() throws Exception {
    assertPerOfferId(Schema.fromSource(new CompositeSource(), timed()));
  }

  // --- in memory -------------------------------------------------------------------------------

  /**
   * In memory, the link of two columns given as its pairs is kept, listed and printed, and the
   * schema's equality holds it; a count of lines per seller follows it and one more link, its one
   * route, as written.
   *
   * <p>Assumptions: the tables are given every link, the link of two columns as its pairs.
   */
  @Test void inMemoryTheLinkOfTwoColumnsGivenAsPairsIsKept() throws Exception {
    Schema schema = frames(LINKS);
    assertKeptAndLinked(schema);
    assertThroughOffersFollowsItsOneRoute(schema);
    assertEqualityHoldsTheLink(schema);
  }

  /**
   * Given the links of one column alone, no link of two columns is inferred from the names the
   * tables share, so no route reaches the lines from a seller.
   *
   * <p>Assumptions: lines and offers share the names offer_id and product_id, the key of offers.
   */
  @Test void inMemoryNoLinkOfTwoColumnsIsInferredFromTheNames() throws Exception {
    Schema schema = frames(List.of(OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS));
    assertEquals(KEY, schema.table("offers").primaryKey());
    assertEquals(List.of(OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS), schema.relationships());
    assertThroughOffersIsRefused(schema);
  }

  /**
   * {@code lines.offer_id -> offers.offer_id} names one column of a key of two: it is refused,
   * naming the key and saying to give the link as pairs.
   *
   * <p>Assumptions: the column is not declared unique.
   */
  @Test void inMemoryALinkToOneColumnOfTheKeyIsRefused() throws Exception {
    Schema schema = frames(List.of(OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS));
    var refused = assertThrows(StructuredDataException.class, () -> schema.withRelationships(List.of(
        new Relationship("lines", "offer_id", "offers", "offer_id"), OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS)));
    assertEquals("composite_key", refused.details().get("reason"), refused.getMessage());
    assertTrue(refused.getMessage().contains("points at one column of the primary key of \"offers\""),
        refused.getMessage());
    assertTrue(refused.getMessage().contains("give the relationship as pairs"), refused.getMessage());
  }

  /**
   * In memory, {@code FOR EACH offers.offer_id} is one label per distinct offer id, as computed
   * directly.
   *
   * <p>Assumptions: the tables are given every link, the link of two columns as its pairs.
   */
  @Test void inMemoryPredictsForEachOneColumnOfAKeyOfTwoPerValue() throws Exception {
    assertPerOfferId(frames(LINKS));
  }

  /**
   * In memory, one column of the key reads as an ID and names groups as on a source: {@code FOR EACH
   * offers.offer_id} answers with no declared semantic type and gives the labels the DuckDB source
   * gives.
   *
   * <p>Assumptions: {@code offers.offer_id} is declared nothing; both routes hold the same rows and
   * every link, the link of two columns as its pairs.
   */
  @Test void inMemoryOneColumnOfTheKeyNamesGroupsAsOnASource() throws Exception {
    Comparator<Label> order = Comparator.comparingLong(Label::entity).thenComparingInt(Label::anchor);
    Schema frames = frames(LINKS);
    assertEquals("ID", frames.table("offers").column("offer_id").stype());
    List<Label> inMemory = contextLabels(FOR_EACH_OFFER, frames).stream().sorted(order).toList();
    assertFalse(inMemory.isEmpty(), "no context rows");
    try (Connection connection = duckdb(DDL, true)) {
      Schema source = Schema.fromSource(DuckDbSource.of(connection), timed());
      assertEquals("ID", source.table("offers").column("offer_id").stype());
      assertEquals(contextLabels(FOR_EACH_OFFER, source).stream().sorted(order).toList(), inMemory);
    }
  }

  // --- a part of the key as a number -----------------------------------------------------------

  /** {@code frames} or DuckDB's catalog: the fixture with every link. */
  static Schema routed(String route, Connection connection) throws Exception {
    return route.equals("duckdb") ? Schema.fromSource(DuckDbSource.of(connection), timed()) : frames(LINKS);
  }

  /**
   * The sum and the mean of {@code offers.offer_id}, a numeric part of the key of two columns that
   * is no link of its own, are answered, in memory and on DuckDB.
   *
   * <p>Assumptions: by hand, the offers listed in the 30 days after March 1 (on days 5, 15 and 25)
   * are, by product: 0, offer ids 2 and 5; 1, offer ids 0, 2, 3 and 5; 2, offer ids 0 and 3; 3,
   * offer ids 0, 1, 3 and 4; product 4 has no offers.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aSumOrMeanOfANumericPartOfTheKeyIsAnswered(String route) throws Exception {
    try (Connection connection = duckdb(DDL, true)) {
      Schema schema = routed(route, connection);
      LabelsOptions atAnchor = LabelsOptions.builder(10).anchorTime(ANCHOR).build();
      assertEquals(Map.of(0L, 7.0, 1L, 10.0, 2L, 3.0, 3L, 8.0, 4L, 0.0), CompositePathsTest.labels(schema,
          "PREDICT SUM(offers.offer_id, 0, 30, days) FOR EACH products.product_id", atAnchor));
      Map<Object, Double> means = CompositePathsTest.labels(schema,
          "PREDICT AVG(offers.offer_id, 0, 30, days) FOR EACH products.product_id", atAnchor);
      assertEquals(Map.of(0L, 3.5, 1L, 2.5, 2L, 1.5, 3L, 2.0),
          Map.of(0L, means.get(0L), 1L, means.get(1L), 2L, means.get(2L), 3L, means.get(3L)), means::toString);
    }
  }

  /**
   * A part of the key that is also a link of one column, and a key of one column, are still
   * refused as a key's aggregation.
   *
   * <p>Assumptions: {@code offers.product_id} links offers to products; {@code lines.line_id} is the
   * lines' key.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aSumOfALinkPartOrOfAKeyOfOneColumnIsRefused(String route) throws Exception {
    try (Connection connection = duckdb(DDL, true)) {
      Schema schema = routed(route, connection);
      for (String query : List.of("PREDICT SUM(offers.product_id, 0, 30, days) FOR EACH sellers.seller_id",
          "PREDICT SUM(lines.line_id, 0, 30, days) FOR EACH sellers.seller_id")) {
        var refused = assertThrows(StructuredDataException.class, () -> CompositePathsTest.labels(schema, query,
            LabelsOptions.builder(10).anchorTime(ANCHOR).build()));
        assertEquals("PQL_TYPE_AGGREGATION_ON_KEY_COLUMN", refused.details().get("reason"), query + ": "
            + refused.getMessage());
      }
    }
  }

  // --- the one route ---------------------------------------------------------------------------

  /**
   * A count of lines per seller labels alike with no path written and with the path of its one route
   * written. The window holds the 30 lines sold on days 5, 15 and 25 (lines 2-7, 14-19, 26-31, 38-43
   * and 50-55). Line i names offer (i % 6, i / 6 % 4), sold by seller (i % 6 + i / 6 % 4) % 3:
   * seller 0 has lines 3, 16, 18, 27, 40, 42 and 51, 7 in all; seller 1 has 12; seller 2 has 11;
   * seller 3 has no offers.
   *
   * <p>Assumptions: lines reach offers only by the link of two columns; every line names an offer.
   */
  @ParameterizedTest @ValueSource(strings = {"duckdb", "custom", "frames"})
  void aCountPerSellerFollowsItsOneRouteWrittenOrNot(String route) throws Exception {
    try (Connection connection = duckdb(DDL, true)) {
      Schema schema = switch (route) {
        case "duckdb" -> Schema.fromSource(DuckDbSource.of(connection), timed());
        case "custom" -> Schema.fromSource(new CompositeSource(), timed());
        default -> frames(LINKS);
      };
      for (String query : List.of(THROUGH_OFFERS, THROUGH_OFFERS_WRITTEN))
        assertEquals(Map.of(0L, 7.0, 1L, 12.0, 2L, 11.0, 3L, 0.0),
            PartialSourceJourneyTest.Labelled.of(schema, query).numbers(), query);
    }
  }
}
