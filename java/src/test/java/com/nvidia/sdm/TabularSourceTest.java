// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import com.nvidia.sdm.provider.ProviderFailure;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Stream;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * One table left in its source, asked of the tabular model: the request is the one the same rows
 * make in memory, the source filters and reduces the context, and what the rows in memory refuse
 * is refused in the same words.
 */
class TabularSourceTest {
  private static final String QUERY = "PREDICT users.age FOR EACH users.user_id";

  /** A caller's source handing each request to {@code source}, keeping the name of each. */
  private static final class Recording implements Source {
    private final Source source;
    private final List<String> asked = new ArrayList<>();

    Recording(Source source) {
      this.source = source;
    }

    @Override
    public Capabilities capabilities() {
      return source.capabilities();
    }

    @Override
    public ArrowReader answer(
        DataRequest request,
        Optional<org.apache.arrow.vector.types.pojo.Schema> expected,
        BufferAllocator allocator)
        throws Exception {
      asked.add(request.name());
      return source.answer(request, expected, allocator);
    }

    @Override
    public ProviderFailure failure(Exception failure) {
      return source.failure(failure);
    }
  }

  /** The shop's users in {@code database}, and one more who has no age. */
  private static Connection users(String database) throws Exception {
    Connection connection = Shop.open(database);
    try (Statement statement = connection.createStatement()) {
      statement.execute("INSERT INTO users VALUES (8, NULL, 'US')");
    }
    return connection;
  }

  private static Schema inSource(Source source) {
    return Schema.fromSource(
        source,
        FromSourceOptions.builder()
            .table("users")
            .primaryKey("users", "user_id")
            .checkKeys(false)
            .build());
  }

  /** The same users in memory, each column meaning what {@code source} says it means. */
  private static Schema inMemory(Connection connection, Schema source, BufferAllocator allocator)
      throws Exception {
    try (org.apache.arrow.vector.table.Table rows =
        Readers.readQuery(connection, "SELECT * FROM users ORDER BY user_id", allocator)) {
      Schema read = Schema.fromData(Map.of("users", rows)).withPrimaryKey("users", "user_id");
      for (Column column : source.table("users").columns()) {
        if (!column.name().equals("user_id")) {
          read = read.withStype("users", column.name(), column.stype());
        }
      }
      return read;
    }
  }

  private static MaterializeOptions.Builder tabular() {
    return MaterializeOptions.builder().model(SdmClient.KUMO_TABULAR).task("regression");
  }

  /** The request for {@code indices}, or for the rows {@code scoring} selects when it is given. */
  private static Request asked(
      Schema schema, List<Long> indices, String scoring, Connection connection,
      BufferAllocator allocator)
      throws Exception {
    PredictiveQuery query = PredictiveQuery.parse(QUERY);
    if (scoring == null) {
      return query.materialize(schema, tabular().indices(indices).build());
    }
    try (org.apache.arrow.vector.table.Table rows =
        Readers.readQuery(connection, scoring, allocator)) {
      return query.materialize(schema, rows, tabular().build());
    }
  }

  /** What asking gave: the rows of the request, or the refusal's code and words. */
  private static String outcome(
      Schema schema, List<Long> indices, String scoring, Connection connection,
      BufferAllocator allocator)
      throws Exception {
    try {
      Request request = asked(schema, indices, scoring, connection, allocator);
      return request.contextRows() + " context rows, " + request.predictRows() + " to score";
    } catch (StructuredDataException refused) {
      return refused.code() + ": " + refused.getMessage();
    }
  }

  /** A posted body without the identifier each call is given. */
  private static Map<String, Object> posted(Map<String, Object> body) {
    Map<String, Object> kept = new LinkedHashMap<>(body);
    kept.remove("metadata");
    return kept;
  }

  @ParameterizedTest
  @CsvSource({
    "duckdb, indices", "duckdb, table", "sqlite, indices", "sqlite, table",
    "postgres, indices", "postgres, table"
  })
  void aTableInItsSourceIsAskedAsItsRowsInMemoryAre(String database, String form) throws Exception {
    String scoring =
        form.equals("table")
            ? "SELECT user_id, country FROM users WHERE user_id IN (1, 2) ORDER BY user_id"
            : null;
    try (Connection connection = users(database);
        BufferAllocator allocator = new RootAllocator();
        TabularTest.Endpoint endpoint = new TabularTest.Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Schema source = inSource(Shop.source(database, connection));
      for (Schema schema : List.of(source, inMemory(connection, source, allocator))) {
        Request request = asked(schema, List.of(1L, 2L), scoring, connection, allocator);
        assertEquals(6, request.contextRows());
        client.predict(request, SdmClient.KUMO_TABULAR);
      }
      assertEquals(posted(endpoint.calls.get(1)), posted(endpoint.calls.get(0)));
    }
  }

  private static final List<String> TYPED =
      List.of(
          "shop-numeric", "shop-date", "shop-null", "shop-text", "shop-temporal",
          "shop-temporal-micro");

  /** What an engine cannot hold of a fixture: the columns left out, and why. */
  private static final Map<String, List<String>> LEFT_OUT =
      Map.of("postgres:shop-temporal", List.of("observed_at", "Postgres holds no nanoseconds"));

  static Stream<Arguments> typed() {
    return Shop.DATABASES.stream()
        .flatMap(
            database ->
                TYPED.stream()
                    .map(
                        fixture -> {
                          List<String> left = LEFT_OUT.get(database + ":" + fixture);
                          String label = database + ":" + fixture;
                          if (left != null) {
                            label += " without " + left.get(0) + " (" + left.get(1) + ")";
                          }
                          return Arguments.of(
                              label, database, fixture, left == null ? null : left.get(0));
                        }));
  }

  /** How {@code database} stores a column DuckDB holds as {@code type}. */
  private static String stored(String database, String type) {
    boolean sqlite = database.equals("sqlite");
    if (type.startsWith("DECIMAL")) return sqlite ? "TEXT" : type.replace("DECIMAL", "numeric");
    return switch (type) {
      case "BIGINT" -> sqlite ? "INTEGER" : "bigint";
      case "SMALLINT" -> sqlite ? "INTEGER" : "smallint";
      case "DOUBLE" -> sqlite ? "REAL" : "double precision";
      case "FLOAT" -> sqlite ? "REAL" : "real";
      case "VARCHAR" -> sqlite ? "TEXT" : "text";
      case "BOOLEAN" -> sqlite ? "BOOLEAN" : "boolean";
      case "DATE" -> sqlite ? "DATE" : "date";
      case "TIMESTAMP" -> sqlite ? "TIMESTAMP" : "timestamp";
      case "TIMESTAMP_NS" -> sqlite ? "TIMESTAMP" : "timestamp";
      case "TIMESTAMP WITH TIME ZONE" -> sqlite ? "TIMESTAMPTZ" : "timestamp with time zone";
      default -> throw new IllegalArgumentException(type);
    };
  }

  /**
   * A typed fixture's users in {@code database}, without the column {@code without}: built on
   * DuckDB as the parity runner builds them, and copied from there for another engine, a time as
   * ISO text on SQLite, which has no type for one.
   */
  private static Connection typedUsers(String database, String fixture, String without)
      throws Exception {
    Connection duck = DriverManager.getConnection("jdbc:duckdb:");
    ParityRunner.Inputs.create(
        duck,
        ShopFixtures.load(Path.of("..", "tests", "compatibility", "fixtures", fixture + ".json")),
        false);
    try (Statement statement = duck.createStatement()) {
      if (without != null) statement.execute("ALTER TABLE users DROP COLUMN " + without);
      if (database.equals("duckdb")) return duck;
      Connection connection =
          database.equals("sqlite")
              ? DriverManager.getConnection("jdbc:sqlite::memory:")
              : Shop.open(database);
      List<String> fields = new ArrayList<>();
      List<String> read = new ArrayList<>();
      try (ResultSet columns = statement.executeQuery("DESCRIBE users")) {
        while (columns.next()) {
          String name = columns.getString(1);
          String type = columns.getString(2);
          fields.add(name + " " + stored(database, type));
          boolean text =
              database.equals("sqlite")
                  && (type.startsWith("DECIMAL") || type.startsWith("TIMESTAMP")
                      || type.equals("DATE"));
          read.add(
              text && type.startsWith("TIMESTAMP")
                  ? "strftime(" + name + (type.endsWith("ZONE") ? " AT TIME ZONE 'UTC'" : "")
                      + ", '%Y-%m-%dT%H:%M:%S.%f')" + (type.endsWith("ZONE") ? " || '+00:00'" : "")
                  : text ? "CAST(" + name + " AS VARCHAR)" : name);
        }
      }
      try (Statement target = connection.createStatement()) {
        target.execute("DROP TABLE IF EXISTS users");
        target.execute("CREATE TABLE users (" + String.join(", ", fields) + ")");
      }
      try (ResultSet rows = statement.executeQuery("SELECT " + String.join(", ", read) + " FROM users");
          PreparedStatement insert =
              connection.prepareStatement(
                  "INSERT INTO users VALUES ("
                      + String.join(", ", Collections.nCopies(fields.size(), "?")) + ")")) {
        while (rows.next()) {
          for (int at = 1; at <= fields.size(); at++) insert.setObject(at, rows.getObject(at));
          insert.executeUpdate();
        }
      }
      duck.close();
      return connection;
    }
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("typed")
  void eachTypeASourceHoldsIsSentAsItsRowsInMemoryAre(
      String label, String database, String fixture, String without) throws Exception {
    PredictiveQuery query = PredictiveQuery.parse("PREDICT users.value FOR EACH users.id");
    MaterializeOptions options = tabular().indices(1L, 2L, 5L).build();
    try (Connection connection = typedUsers(database, fixture, without);
        BufferAllocator allocator = new RootAllocator();
        TabularTest.Endpoint endpoint = new TabularTest.Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url());
        org.apache.arrow.vector.table.Table rows =
            Readers.readQuery(connection, "SELECT * FROM users ORDER BY id", allocator)) {
      Schema source =
          Schema.fromSource(
              Shop.source(database, connection),
              FromSourceOptions.builder().table("users").primaryKey("users", "id").build());
      Schema memory = Schema.fromData(Map.of("users", rows)).withPrimaryKey("users", "id");
      for (Column column : source.table("users").columns()) {
        if (!column.name().equals("id")) {
          memory = memory.withStype("users", column.name(), column.stype());
        }
      }
      client.predict(query.materialize(source, options), SdmClient.KUMO_TABULAR);
      client.predict(query.materialize(memory, options), SdmClient.KUMO_TABULAR);
      assertEquals(posted(endpoint.calls.get(1)), posted(endpoint.calls.get(0)));
    }
  }

  @Test
  void theContextIsFilteredAndReducedWhereTheRowsAre() throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      Recording recording = new Recording(DuckDbSource.of(connection));
      Schema schema = inSource(recording);
      recording.asked.clear();
      Request request =
          PredictiveQuery.parse(QUERY)
              .materialize(schema, tabular().indices(1L, 2L).numContextSamples(3).build());
      recording.asked.removeIf(name -> name.equals("describe") || name.equals("preview"));
      assertEquals(List.of("lookup", "count_rows", "sample_entities"), recording.asked);
      assertEquals(2, request.predictRows());
      Set<Long> context = new TreeSet<>();
      try (ArrowReader reader = request.context().read(allocator)) {
        while (reader.loadNextBatch()) {
          for (int row = 0; row < reader.getVectorSchemaRoot().getRowCount(); row++) {
            context.add(
                ((Number) reader.getVectorSchemaRoot().getVector("user_id").getObject(row))
                    .longValue());
          }
        }
      }
      assertEquals(3, context.size());
      assertTrue(Set.of(0L, 3L, 4L, 5L, 6L, 7L).containsAll(context), context.toString());
    }
  }

  @ParameterizedTest
  @CsvSource(
      delimiter = '|',
      value = {
        "indices-the-table-lacks | 999 |",
        "no-row-left-for-the-context | 0,1,2,3,4,5,6,7 |",
        "table-without-the-key | | SELECT country FROM users WHERE user_id IN (1, 2)",
        "table-with-the-target | | SELECT * FROM users WHERE user_id IN (1, 2)",
        "table-with-another-column | | SELECT user_id, country, 1 AS extra FROM users WHERE user_id = 1"
      })
  void whatTheRowsInMemoryRefuseIsRefusedInTheSameWords(String name, String keys, String scoring)
      throws Exception {
    List<Long> indices =
        keys == null ? null : List.of(keys.split(",")).stream().map(Long::valueOf).toList();
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      Schema source = inSource(DuckDbSource.of(connection));
      String memory =
          outcome(inMemory(connection, source, allocator), indices, scoring, connection, allocator);
      assertTrue(memory.startsWith("INVALID_REQUEST: "), memory);
      assertEquals(memory, outcome(source, indices, scoring, connection, allocator), name);
    }
  }

  @ParameterizedTest
  @CsvSource(
      delimiter = '|',
      value = {
        "duckdb | HUGEINT | user_id * 1000",
        "postgres | NUMERIC | user_id * 1.5"
      })
  void eachFetchHoldsAColumnInTheTypeItWasDescribedIn(String database, String type, String value)
      throws Exception {
    try (Connection connection = users(database)) {
      try (Statement statement = connection.createStatement()) {
        if (database.equals("duckdb")) statement.execute("SET arrow_lossless_conversion = true");
        statement.execute("ALTER TABLE users ADD COLUMN wide " + type);
        statement.execute("UPDATE users SET wide = " + value);
      }
      Source source =
          database.equals("duckdb") ? DuckDbSource.of(connection) : PostgresSource.of(connection);
      Request request =
          PredictiveQuery.parse(QUERY).materialize(inSource(source), tabular().indices(1L).build());
      assertEquals(1, request.predictRows());
      assertEquals(7, request.contextRows());
    }
  }

  @ParameterizedTest
  @CsvSource(
      delimiter = '|',
      value = {
        "no-index | |",
        "an-id-of-text | | SELECT 'new' AS user_id, 'US' AS country",
        "digits-as-text | | SELECT '1' AS user_id, 'US' AS country",
        "a-fraction | | SELECT 1.5::DOUBLE AS user_id, 'US' AS country",
        "a-whole-float | | SELECT 1.0::DOUBLE AS user_id, 'US' AS country"
      })
  void whatTheRowsInMemoryScoreIsScoredTheSame(String name, String keys, String scoring)
      throws Exception {
    List<Long> indices = scoring == null ? List.of() : null;
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      Schema source = inSource(DuckDbSource.of(connection));
      String memory =
          outcome(inMemory(connection, source, allocator), indices, scoring, connection, allocator);
      assertEquals(memory, outcome(source, indices, scoring, connection, allocator), name);
    }
  }

  /** Ids to score, each in a type of its own: row 1's key, row 2's key and one no row holds. */
  private static final Map<String, String> IDS =
      Map.ofEntries(
          Map.entry("tinyint", "1::TINYINT"),
          Map.entry("bigint", "1::BIGINT"),
          Map.entry("ubigint", "9223372036854775809::UBIGINT"),
          Map.entry("hugeint", "170141183460469231731687303715884105727::HUGEINT"),
          Map.entry("float", "1::FLOAT"),
          Map.entry("float-fraction", "2.5::FLOAT"),
          Map.entry("double", "1::DOUBLE"),
          Map.entry("double-fraction", "2.5::DOUBLE"),
          Map.entry("double-near", "1.0000000001::DOUBLE"),
          Map.entry("double-past-float", "16777217::DOUBLE"),
          Map.entry("decimal", "1::DECIMAL(18, 2)"),
          Map.entry("decimal-fraction", "2.5::DECIMAL(18, 2)"),
          Map.entry("text", "'new'"),
          Map.entry("digits", "'1'"),
          Map.entry("fraction-digits", "'2.5'"),
          Map.entry("another-spelling", "'01'"),
          Map.entry("boolean", "true"));

  @ParameterizedTest
  @CsvSource(
      delimiter = '|',
      value = {
        "BIGINT | 2",
        "UBIGINT | 9223372036854775809",
        "FLOAT | 2.5",
        "DOUBLE | 2.5",
        "DECIMAL(18, 2) | 2.5",
        "FLOAT | 16777216",
        "VARCHAR | 2.5"
      })
  void aSuppliedIdLeavesOutOfTheContextWhatItDoesInMemory(String type, String second)
      throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      try (Statement statement = connection.createStatement()) {
        statement.execute(
            "CREATE OR REPLACE TABLE users AS SELECT CASE user_id WHEN 2 THEN "
                + second
                + " ELSE user_id END::"
                + type
                + " AS user_id, * EXCLUDE (user_id) FROM users");
      }
      Schema source = inSource(DuckDbSource.of(connection));
      Schema memory = inMemory(connection, source, allocator);
      for (Map.Entry<String, String> id : IDS.entrySet()) {
        String scoring = "SELECT " + id.getValue() + " AS user_id, 'US' AS country";
        String cell = type + " key, " + id.getKey() + " id";
        String whole = outcome(memory, null, scoring, connection, allocator);
        assertEquals(whole, outcome(source, null, scoring, connection, allocator), cell);
        if (whole.startsWith("INVALID_REQUEST")) continue;
        int eligible = Integer.parseInt(whole.substring(0, whole.indexOf(' ')));
        PredictiveQuery query = PredictiveQuery.parse(QUERY);
        try (org.apache.arrow.vector.table.Table rows =
            Readers.readQuery(connection, scoring, allocator)) {
          for (int wanted : new int[] {1, 7}) {
            Request reduced =
                query.materialize(source, rows, tabular().numContextSamples(wanted).build());
            assertEquals(Math.min(wanted, eligible), reduced.contextRows(), cell + ", " + wanted);
          }
        }
      }
    }
  }

  @Test
  void aFloatTargetHoldingANanIsNoLabel() throws Exception {
    try (Connection connection = users("duckdb")) {
      try (Statement statement = connection.createStatement()) {
        statement.execute("ALTER TABLE users ADD COLUMN score DOUBLE");
        statement.execute(
            "UPDATE users SET score = CASE WHEN user_id < 6 THEN 'nan'::DOUBLE ELSE age END");
      }
      Request request =
          PredictiveQuery.parse("PREDICT users.score FOR EACH users.user_id")
              .materialize(
                  inSource(DuckDbSource.of(connection)), tabular().indices(7L).build());
      assertEquals(1, request.contextRows());
    }
  }

  @Test
  void anIndexAskedTwiceIsScoredTwiceAsItsRowsInMemoryAre() throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      Schema source = inSource(DuckDbSource.of(connection));
      List<Long> indices = List.of(1L, 2L, 1L);
      String memory =
          outcome(inMemory(connection, source, allocator), indices, null, connection, allocator);
      assertTrue(memory.endsWith("3 to score"), memory);
      assertEquals(memory, outcome(source, indices, null, connection, allocator));
      for (List<Object> mixed :
          List.of(
              List.<Object>of(1L, 1), List.<Object>of(1, (short) 1, 1L), List.<Object>of(1, "01"))) {
        Request request =
            PredictiveQuery.parse(QUERY).materialize(source, tabular().indices(mixed).build());
        assertEquals(mixed.size(), request.predictRows(), mixed.toString());
      }
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"NULL", "5"})
  void aContextRowWhoseKeyIsMissingOrRepeatedIsARow(String key) throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      try (Statement statement = connection.createStatement()) {
        statement.execute("INSERT INTO users VALUES (" + key + ", 30, 'US')");
      }
      Schema source = inSource(DuckDbSource.of(connection));
      assertEquals(
          7, asked(source, List.of(1L, 2L), null, connection, allocator).contextRows());
    }
  }

  @Test
  void aKeySeveralRowsHoldIsNotScoredAndTheWayOutWorks() throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      try (Statement statement = connection.createStatement()) {
        statement.execute("INSERT INTO users VALUES (1, 44, 'DE')");
      }
      Schema source = inSource(DuckDbSource.of(connection));
      StructuredDataException refused =
          assertThrows(
              StructuredDataException.class,
              () -> asked(source, List.of(1L, 2L), null, connection, allocator));
      assertEquals("INVALID_REQUEST", refused.code());
      assertTrue(
          refused.getMessage().startsWith("1 of the rows to score have a key that more than one"
              + " row of users holds: [1]."),
          refused.getMessage());
      assertTrue(refused.getMessage().contains("Schema.fromData"), refused.getMessage());
      try (org.apache.arrow.vector.table.Table once =
          Readers.readQuery(
              connection,
              "SELECT user_id, min(age) AS age, min(country) AS country FROM users"
                  + " GROUP BY user_id ORDER BY user_id",
              allocator)) {
        Schema memory = Schema.fromData(Map.of("users", once)).withPrimaryKey("users", "user_id");
        assertEquals(2, asked(memory, List.of(1L, 2L), null, connection, allocator).predictRows());
      }
    }
  }

  @Test
  void aSourceOfScansAloneAnswersFromItsFallback() {
    Schema schema =
        Schema.fromSource(
            new InMemoryProviderExampleTest.InMemorySource(),
            FromSourceOptions.builder().table("users").primaryKey("users", "id").build());
    Request request =
        PredictiveQuery.parse("PREDICT users.age FOR EACH users.id")
            .materialize(schema, tabular().indices(1L).build());
    assertEquals(2, request.contextRows());
    assertEquals(1, request.predictRows());
  }

  @Test
  void aSourceOfScansIsSentNoComparisonItDidNotDeclare() {
    Schema schema =
        Schema.fromSource(
            new InMemoryProviderExampleTest.InMemorySource(),
            FromSourceOptions.builder().table("orders").primaryKey("orders", "order_id").build());
    Request request =
        PredictiveQuery.parse("PREDICT orders.amount FOR EACH orders.order_id")
            .materialize(schema, tabular().indices(1L).numContextSamples(5).build());
    assertEquals(5, request.contextRows());
    assertEquals(1, request.predictRows());
  }

}
