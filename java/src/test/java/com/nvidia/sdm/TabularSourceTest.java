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
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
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
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.dictionary.Dictionary;
import org.apache.arrow.vector.dictionary.DictionaryEncoder;
import org.apache.arrow.vector.dictionary.DictionaryProvider;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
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

  /** Options asking for a context of {@code wanted} rows, or of every row for none. */
  private static MaterializeOptions.Builder sized(Integer wanted) {
    return wanted == null ? tabular() : tabular().numContextSamples(wanted);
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
        Request request = asked(schema, List.of(2L, 1L), scoring, connection, allocator);
        assertEquals(6, request.contextRows());
        client.predict(request, SdmClient.KUMO_TABULAR);
      }
      assertEquals(posted(endpoint.calls.get(1)), posted(endpoint.calls.get(0)));
    }
  }

  /**
   * The rows gathered read the first column that could be their key as their key. Once the key is
   * the schema's, that column means what its source says it means.
   */
  @Test
  void aColumnTheRowsReadAsTheirKeyMeansWhatItsSourceSays() throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator();
        TabularTest.Endpoint endpoint = new TabularTest.Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      try (Statement statement = connection.createStatement()) {
        statement.execute("ALTER TABLE users RENAME TO held");
        statement.execute("CREATE TABLE users AS SELECT user_id + 100 AS account_id, * FROM held");
      }
      Schema source = inSource(Shop.source("duckdb", connection));
      for (Schema schema : List.of(source, inMemory(connection, source, allocator))) {
        client.predict(
            asked(schema, List.of(1L), null, connection, allocator), SdmClient.KUMO_TABULAR);
      }
      assertEquals(posted(endpoint.calls.get(1)), posted(endpoint.calls.get(0)));
    }
  }

  private static final List<String> TYPED =
      List.of(
          "shop-numeric", "shop-date", "shop-null", "shop-text", "shop-temporal",
          "shop-temporal-micro");

  /** What a fixture is compared without on an engine: the column left out, and why. */
  private static final Map<String, List<String>> LEFT_OUT =
      Map.of(
          "postgres:shop-temporal", List.of("observed_at", "Postgres holds no nanoseconds"),
          "sqlite:shop-null", List.of("all_null", "a column of no value is integers in memory"));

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
        "duckdb | HUGEINT | user_id * 1000 | Int(64, true)",
        "postgres | NUMERIC | user_id * 1.5 | FloatingPoint(DOUBLE)"
      })
  void eachFetchHoldsAColumnInTheTypeItWasDescribedIn(
      String database, String type, String value, String held) throws Exception {
    try (Connection connection = users(database);
        BufferAllocator allocator = new RootAllocator()) {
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
      try (ArrowReader context = request.context().read(allocator);
          ArrowReader predict = request.predict().read(allocator)) {
        for (ArrowReader rows : List.of(context, predict)) {
          assertEquals(
              held, rows.getVectorSchemaRoot().getSchema().findField("wide").getType().toString());
        }
      }
    }
  }

  @ParameterizedTest
  @CsvSource(
      delimiter = '|',
      value = {
        "no-index |",
        "an-id-of-text | SELECT 'new' AS user_id, 'US' AS country",
        "a-fraction | SELECT 1.5::DOUBLE AS user_id, 'US' AS country",
        "a-whole-float | SELECT 1.0::DOUBLE AS user_id, 'US' AS country"
      })
  void whatTheRowsInMemoryScoreIsScoredTheSame(String name, String scoring) throws Exception {
    List<Long> indices = scoring == null ? List.of() : null;
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      Schema source = inSource(DuckDbSource.of(connection));
      String memory =
          outcome(inMemory(connection, source, allocator), indices, scoring, connection, allocator);
      assertTrue(memory.endsWith(" to score"), memory);
      assertEquals(memory, outcome(source, indices, scoring, connection, allocator), name);
    }
  }

  @ParameterizedTest
  @CsvSource(
      delimiter = '|',
      value = {
        "country | NULL WHERE user_id = 1 | 1",
        "country | NULL WHERE age IS NOT NULL | 8",
        "country | NULL WHERE age IS NOT NULL | 1",
        "spend | NULL WHERE age IS NOT NULL | 1",
        "spend | 'n/a' WHERE user_id > 4 | 1",
        "zip | 'K1A' WHERE age IS NULL | 1"
      })
  void aColumnSqliteTypesByEachFetchIsSentAsItsRowsInMemoryAre(
      String column, String held, long scored) throws Exception {
    try (Connection connection = users("sqlite");
        BufferAllocator allocator = new RootAllocator();
        TabularTest.Endpoint endpoint = new TabularTest.Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      try (Statement statement = connection.createStatement()) {
        statement.execute("ALTER TABLE users ADD COLUMN spend REAL");
        statement.execute("UPDATE users SET spend = user_id + 0.5");
        statement.execute("ALTER TABLE users ADD COLUMN zip NUMERIC");
        statement.execute("UPDATE users SET zip = 90000 + user_id");
        statement.execute("UPDATE users SET " + column + " = " + held);
      }
      Schema source =
          inSource(Shop.source("sqlite", connection)).withStype("users", "country", "text");
      for (Schema schema : List.of(source, inMemory(connection, source, allocator))) {
        client.predict(
            asked(schema, List.of(scored), null, connection, allocator), SdmClient.KUMO_TABULAR);
      }
      assertEquals(posted(endpoint.calls.get(1)), posted(endpoint.calls.get(0)), column);
    }
  }

  /** Ids to score, each in a type of its own, and the number or the text each is. */
  private static final Map<String, List<String>> IDS =
      Map.ofEntries(
          Map.entry("tinyint", List.of("1::TINYINT", "1")),
          Map.entry("bigint", List.of("1::BIGINT", "1")),
          Map.entry("ubigint", List.of("9223372036854775809::UBIGINT", "9223372036854775809")),
          Map.entry("hugeint", List.of("170141183460469231731687303715884105727::HUGEINT", "-1")),
          Map.entry("float", List.of("1::FLOAT", "1")),
          Map.entry("float-fraction", List.of("2.5::FLOAT", "2.5")),
          Map.entry("double", List.of("1::DOUBLE", "1")),
          Map.entry("double-fraction", List.of("2.5::DOUBLE", "2.5")),
          Map.entry("double-near", List.of("1.0000000001::DOUBLE", "-1")),
          Map.entry("double-past-float", List.of("16777217::DOUBLE", "16777217")),
          Map.entry("decimal", List.of("1::DECIMAL(18, 2)", "1")),
          Map.entry("decimal-fraction", List.of("2.5::DECIMAL(18, 2)", "2.5")),
          Map.entry("text", List.of("'new'", "'new'")),
          Map.entry("digits", List.of("'1'", "'1'")),
          Map.entry("fraction-digits", List.of("'2.5'", "'2.5'")),
          Map.entry("another-spelling", List.of("'01'", "'01'")));

  /**
   * Whether a row holds the id {@code worth} writes, by its exact value: a number among numeric
   * keys, text among text keys, and text never a number. The keys are 0 to 7 with {@code second}
   * in place of 2.
   */
  private static boolean held(String type, String second, String worth) {
    boolean text = worth.startsWith("'");
    if (text != type.equals("VARCHAR")) return false;
    String value = text ? worth.substring(1, worth.length() - 1) : worth;
    return value.equals(second) || (value.length() == 1 && "0134567".contains(value));
  }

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
  void aSuppliedIdLeavesOutOfTheContextTheRowHoldingItsExactValue(String type, String second)
      throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      try (Statement statement = connection.createStatement()) {
        statement.execute(
            "CREATE OR REPLACE TABLE users AS SELECT CASE user_id WHEN 2 THEN CAST("
                + second
                + " AS "
                + type
                + ") ELSE CAST(user_id AS "
                + type
                + ") END AS user_id, * EXCLUDE (user_id) FROM users");
      }
      Recording recording = new Recording(DuckDbSource.of(connection));
      Schema source = inSource(recording);
      PredictiveQuery query = PredictiveQuery.parse(QUERY);
      for (Map.Entry<String, List<String>> id : IDS.entrySet()) {
        String cell = type + " key, " + id.getKey() + " id";
        boolean held = held(type, second, id.getValue().get(1));
        int eligible = held ? 7 : 8;
        try (org.apache.arrow.vector.table.Table rows =
            Readers.readQuery(
                connection,
                "SELECT " + id.getValue().get(0) + " AS user_id, 'US' AS country",
                allocator)) {
          for (Integer wanted : Arrays.asList(null, 1, 7)) {
            recording.asked.clear();
            Request request =
                query.materialize(source, rows, sized(wanted).build());
            int expected = wanted == null ? eligible : Math.min(wanted, eligible);
            assertEquals(expected, request.contextRows(), cell + ", " + wanted);
            assertEquals(1, request.predictRows(), cell);
            recording.asked.removeIf(name -> name.equals("describe") || name.equals("preview"));
            assertEquals(
                held
                    ? List.of("lookup", "count_rows", "sample_entities")
                    : List.of("count_rows", "sample_entities"),
                recording.asked.stream().filter(name -> held || !name.equals("lookup")).toList(),
                cell + ", " + wanted);
            assertTrue(Collections.frequency(recording.asked, "lookup") <= 1, cell);
          }
        }
      }
    }
  }

  @Test
  void anIdHeldAsADictionaryLeavesItsRowOut() throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      try (Statement statement = connection.createStatement()) {
        statement.execute(
            "CREATE OR REPLACE TABLE users AS SELECT 'u' || user_id AS user_id, * EXCLUDE"
                + " (user_id) FROM users");
      }
      Schema source = inSource(DuckDbSource.of(connection));
      DictionaryProvider.MapDictionaryProvider dictionaries =
          new DictionaryProvider.MapDictionaryProvider();
      try (VarCharVector values = new VarCharVector("values", allocator);
          VarCharVector plain = new VarCharVector("user_id", allocator);
          VarCharVector country = new VarCharVector("country", allocator)) {
        values.allocateNew();
        values.setSafe(0, "u1".getBytes(StandardCharsets.UTF_8));
        values.setValueCount(1);
        plain.allocateNew();
        plain.setSafe(0, "u1".getBytes(StandardCharsets.UTF_8));
        plain.setValueCount(1);
        country.allocateNew();
        country.setSafe(0, "US".getBytes(StandardCharsets.UTF_8));
        country.setValueCount(1);
        Dictionary dictionary =
            new Dictionary(values, new DictionaryEncoding(1L, false, null));
        dictionaries.put(dictionary);
        try (FieldVector encoded = (FieldVector) DictionaryEncoder.encode(plain, dictionary);
            org.apache.arrow.vector.table.Table rows =
                new org.apache.arrow.vector.table.Table(
                    List.of(encoded, country), 1, dictionaries)) {
          Request request = PredictiveQuery.parse(QUERY).materialize(source, rows, tabular().build());
          assertEquals(7, request.contextRows());
        }
      }
    }
  }

  @Test
  void anIdThatIsNoKeysTypeIsRefusedAsItIsInMemory() throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      Schema source = inSource(DuckDbSource.of(connection));
      String scoring = "SELECT true AS user_id, 'US' AS country";
      String memory =
          outcome(inMemory(connection, source, allocator), null, scoring, connection, allocator);
      assertTrue(memory.startsWith("INVALID_REQUEST"), memory);
      assertEquals(memory, outcome(source, null, scoring, connection, allocator));
    }
  }

  @ParameterizedTest
  @ValueSource(
      strings = {
        "PREDICT users.agee FOR EACH users.user_id", "PREDICT users.age FOR EACH users.country"
      })
  void aQueryTheTableCannotAnswerIsRefusedForItsRowsAsItIsInMemory(String text) throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator();
        org.apache.arrow.vector.table.Table rows =
            Readers.readQuery(
                connection, "SELECT user_id, country FROM users WHERE user_id = 1", allocator)) {
      Schema source = inSource(DuckDbSource.of(connection));
      Schema held = inMemory(connection, source, allocator);
      PredictiveQuery query = PredictiveQuery.parse(text);
      MaterializeOptions options = tabular().build();
      StructuredDataException memory =
          assertThrows(StructuredDataException.class, () -> query.materialize(held, rows, options));
      StructuredDataException refused =
          assertThrows(
              StructuredDataException.class, () -> query.materialize(source, rows, options));
      assertEquals(memory.code() + memory.getMessage(), refused.code() + refused.getMessage());
    }
  }

  @Test
  void aMissingIdLeavesNothingOutAndIsNotRefused() throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      try (Statement statement = connection.createStatement()) {
        statement.execute("UPDATE users SET user_id = NULL WHERE user_id = 3");
      }
      Schema source = inSource(DuckDbSource.of(connection));
      try (org.apache.arrow.vector.table.Table rows =
          Readers.readQuery(
              connection,
              "SELECT * FROM (VALUES (NULL::BIGINT, 'US'), (1, 'DE')) t(user_id, country)",
              allocator)) {
        Request request = PredictiveQuery.parse(QUERY).materialize(source, rows, tabular().build());
        assertEquals(7, request.contextRows());
        assertEquals(2, request.predictRows());
      }
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"null", "1,null"})
  void anIndexThatIsMissingIsRefusedAsItIsInMemory(String asked) throws Exception {
    List<Object> indices = new ArrayList<>();
    for (String index : asked.split(",")) indices.add(index.equals("null") ? null : Long.valueOf(index));
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      Recording recording = new Recording(DuckDbSource.of(connection));
      Schema source = inSource(recording);
      recording.asked.clear();
      PredictiveQuery query = PredictiveQuery.parse(QUERY);
      MaterializeOptions options = tabular().indices(indices).build();
      StructuredDataException memory =
          assertThrows(
              StructuredDataException.class,
              () -> query.materialize(inMemory(connection, source, allocator), options));
      StructuredDataException refused =
          assertThrows(StructuredDataException.class, () -> query.materialize(source, options));
      assertEquals(memory.code() + memory.getMessage(), refused.code() + refused.getMessage());
      assertEquals(List.of(), recording.asked);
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
  void anIndexAskedTwiceIsScoredTwice() throws Exception {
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

  /** A whole number a double rounds is asked as itself beside a float, as the Python host asks. */
  @ParameterizedTest
  @ValueSource(longs = {9007199254740993L, -9007199254740993L})
  void aWholeIndexADoubleRoundsNamesItsOwnRowBesideAFloat(long wide) throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      try (Statement statement = connection.createStatement()) {
        statement.execute(
            "UPDATE users SET user_id = "
                + Long.signum(wide)
                + " * (9007199254740990 + user_id) WHERE user_id > 1");
      }
      Request request =
          PredictiveQuery.parse(QUERY)
              .materialize(
                  inSource(DuckDbSource.of(connection)), tabular().indices(wide, 1.0).build());
      try (ArrowReader predict = request.predict().read(allocator)) {
        predict.loadNextBatch();
        FieldVector ids = predict.getVectorSchemaRoot().getVector("user_id");
        assertEquals(List.of(wide, 1L), List.of(ids.getObject(0), ids.getObject(1)));
      }
    }
  }

  /** A double written with an exponent beside such a whole number is no integer, as in Python. */
  @Test
  void aDoubleWrittenWithAnExponentBesideAWholeIndexADoubleRoundsIsNoInteger() throws Exception {
    try (Connection connection = users("duckdb")) {
      Schema source = inSource(DuckDbSource.of(connection));
      StructuredDataException refused =
          assertThrows(
              StructuredDataException.class,
              () ->
                  PredictiveQuery.parse(QUERY)
                      .materialize(source, tabular().indices(9007199254740994L, 1e10).build()));
      assertEquals(
          "the entity at position 1 of indices cannot name a row of a key of int64",
          refused.getMessage());
    }
  }

  /** A NaN is a missing index beside text too, where its text would name the row keyed nan. */
  @Test
  void aNanIndexBesideTextNamesNoRow() throws Exception {
    try (Connection connection = users("duckdb")) {
      try (Statement statement = connection.createStatement()) {
        statement.execute(
            "CREATE OR REPLACE TABLE users AS SELECT * REPLACE (CASE WHEN user_id = 3 THEN 'nan'"
                + " ELSE CAST(user_id AS VARCHAR) END AS user_id) FROM users");
      }
      Schema source = inSource(DuckDbSource.of(connection));
      for (Object nan : List.<Object>of(Float.NaN, Double.NaN)) {
        StructuredDataException refused =
            assertThrows(
                StructuredDataException.class,
                () ->
                    PredictiveQuery.parse(QUERY)
                        .materialize(source, tabular().indices(nan, "1").build()));
        assertEquals("requested entity keys are not present", refused.getMessage());
      }
    }
  }

  /** Dates the rows hold as text become the time column once they are said to be timestamps. */
  @Test
  void theRequestSaysTheTimeColumnsItsSchemaDoes() throws Exception {
    try (Connection connection = users("duckdb")) {
      try (Statement statement = connection.createStatement()) {
        statement.execute(
            "CREATE OR REPLACE TABLE users AS SELECT *, CAST(DATE '2024-01-01' + CAST(user_id AS"
                + " INTEGER) AS VARCHAR) AS created_at, CAST(DATE '2025-01-01' + CAST(user_id AS"
                + " INTEGER) AS VARCHAR) AS expires_at FROM users");
      }
      Schema source = inSource(DuckDbSource.of(connection));
      for (Schema schema :
          List.of(
              source.withoutTimeColumn("users"),
              source
                  .withTimeColumn("users", "expires_at")
                  .withEndTimeColumn("users", "created_at"))) {
        Table held = schema.table("users");
        Table said =
            PredictiveQuery.parse(QUERY)
                .materialize(schema, tabular().indices(1L).build())
                .schema()
                .table("users");
        assertEquals(
            List.of(held.timeColumn(), held.endTimeColumn()),
            List.of(said.timeColumn(), said.endTimeColumn()));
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

  @ParameterizedTest
  @ValueSource(strings = {"indices", "table"})
  void aKeySeveralRowsHoldIsNotScoredAndTheWayOutWorks(String form) throws Exception {
    List<Long> indices = form.equals("indices") ? List.of(1L, 2L) : null;
    String scoring =
        indices != null ? null : "SELECT 1 AS user_id, 'US' AS country UNION ALL SELECT 2, 'DE'";
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      try (Statement statement = connection.createStatement()) {
        statement.execute("INSERT INTO users VALUES (1, 44, 'DE')");
      }
      Schema source = inSource(DuckDbSource.of(connection));
      StructuredDataException refused =
          assertThrows(
              StructuredDataException.class,
              () -> asked(source, indices, scoring, connection, allocator));
      assertEquals("INVALID_REQUEST", refused.code());
      assertTrue(
          refused.getMessage().startsWith("1 of the rows to score have a key that more than one"
              + " row of users holds: [1]."),
          refused.getMessage());
      assertTrue(refused.getMessage().contains("keep one row per value"), refused.getMessage());
      try (Statement statement = connection.createStatement()) {
        statement.execute(
            "CREATE VIEW once AS SELECT user_id, min(age) AS age, min(country) AS country"
                + " FROM users GROUP BY user_id");
      }
      Schema kept =
          Schema.fromSource(
              DuckDbSource.of(connection),
              FromSourceOptions.builder()
                  .table("users", "once")
                  .primaryKey("users", "user_id")
                  .checkKeys(false)
                  .build());
      assertEquals(2, asked(kept, indices, scoring, connection, allocator).predictRows());
    }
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

  @Test
  void aSchemaHoldingNoRowsAndNoSourceIsRefused() throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      Schema source = inSource(DuckDbSource.of(connection));
      Schema described =
          asked(inMemory(connection, source, allocator), List.of(1L), null, connection, allocator)
              .schema();
      StructuredDataException refused =
          assertThrows(
              StructuredDataException.class,
              () ->
                  PredictiveQuery.parse(QUERY)
                      .materialize(described, tabular().indices(1L).build()));
      assertEquals("UNSUPPORTED_REQUEST", refused.code());
    }
  }

  @Test
  void severalTablesInTheirSourceAreRefusedBeforeTheSourceIsRead() throws Exception {
    try (Connection connection = users("duckdb")) {
      Recording recording = new Recording(DuckDbSource.of(connection));
      Schema source =
          Schema.fromSource(
              recording,
              FromSourceOptions.builder()
                  .table("users")
                  .table("orders")
                  .relationships(List.of())
                  .build());
      recording.asked.clear();
      StructuredDataException refused =
          assertThrows(
              StructuredDataException.class,
              () ->
                  PredictiveQuery.parse(QUERY).materialize(source, tabular().indices(1L).build()));
      assertEquals(List.of(), recording.asked);
      assertEquals(
          "INVALID_REQUEST: Tabular needs one table; choose kumo-relational with indices for"
              + " related tables, or keep one table with Schema.fromSource(schema.source(),"
              + " FromSourceOptions.builder().table(name, schema.table(name).sourceName()).build())",
          refused.code() + ": " + refused.getMessage());
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"a-task-the-model-does-not-serve", "candidates", "an-anchor-time"})
  void whatTheOptionsAloneRefuseIsRefusedBeforeTheSourceIsAsked(String option) throws Exception {
    try (Connection connection = users("duckdb");
        BufferAllocator allocator = new RootAllocator()) {
      Recording recording = new Recording(DuckDbSource.of(connection));
      Schema source = inSource(recording);
      Schema held = inMemory(connection, source, allocator);
      MaterializeOptions.Builder asked = tabular().indices(1L);
      MaterializeOptions options =
          switch (option) {
            case "candidates" -> asked.candidates(List.of(1L)).build();
            case "an-anchor-time" -> asked.anchorTime(java.time.LocalDate.of(2024, 1, 1)).build();
            default -> asked.task("ranking").build();
          };
      PredictiveQuery query = PredictiveQuery.parse(QUERY);
      StructuredDataException memory =
          assertThrows(StructuredDataException.class, () -> query.materialize(held, options));
      recording.asked.clear();
      StructuredDataException refused =
          assertThrows(StructuredDataException.class, () -> query.materialize(source, options));
      assertEquals(List.of(), recording.asked);
      assertEquals(memory.code() + memory.getMessage(), refused.code() + refused.getMessage());
    }
  }

}
