<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Structured Data Models client for Java

The Java library uses the same Rust engine as Python, loaded from the JAR through JNI; see the [engine boundary diagrams](../docs/development/engine-boundaries.md).
It describes the tables of a DuckDB, SQLite, Postgres or Databricks database through the caller's own JDBC connection, gathers a predictive query's request from them, and predicts with a model endpoint, each on the core, as the Python client does.
Databricks metric views are read through `source.semanticModel(name)` (or `semanticModel(name, trustExpressions)`), a source of the same class, and `schema.conversionNotes()` explains their conversion in the core's words.
The library is built and tested in CI, but it is not released: there is no Maven publication and no release JAR. Build it from source as below.

## Read semantic predictions

`result.items()` returns immutable `PredictionItem` values in endpoint answer order, matching Python's `PredictionResult.items`.
Ranking `prediction()` contains candidate values; `rankings()` contains candidate/score mappings, so callers do not parse JSON or resolve positions.
Probability and quantile mappings, item metadata and explanations retain their keys and values.
`result.read(allocator)` remains the raw native Arrow layout for efficient column access, including its bookkeeping and encoded carriers.
The semantic view is decoded only when requested and is not cached alongside a second copy of the rows.

## Read explanations

`result.explanations()` returns an `Explanations` container:

- `gradients()` returns per-answer model gradients, empty when absent.
- `columns()` returns labelled-context associations, or null when not requested or unavailable.
  These describe correlations in the context, not causal effects.

`ColumnExplanations.rows()` provides immutable typed rows in engine order.
`toArrow(allocator)` exposes `table, hop, column, stype, cohort, class, share, mean`; close the returned root before the caller-owned allocator.
Mixed, decimal and wide class labels are lossless JSON strings identified by schema metadata `sdm.class_encoding=json`; ordinary strings, integers and booleans use their native Arrow types.
Rust computes the statistics once; these Java views do not regroup or recompute them.
The explicit `ColumnExplanations(payload)` constructor also runs that Rust analysis on a model request's labelled context.
`PredictionResult.merge(parts, columns)` supplies an explicit analysis; the default merge retains equal/sole analyses and rejects conflicting ones rather than choosing silently.

This pre-2.0 API change replaces the earlier direct gradient accessor: use `result.explanations().gradients()` where previous snapshots used `result.explanations()`.

## Draft PQL from a question

Use [Text2PQL](../docs/reference/text2pql.md#java) with a configured schema and
an OpenAI-compatible chat endpoint. The endpoint receives graph metadata
and can receive sampled filter values. Supply only authorized data.

```java
var result = SdmClient.text2pql("Predict total sales per customer for the next 30 days.", schema);
System.out.println(result.query() == null ? result.message() : result.query().text());
```

Review the query before prediction. When the status is `clarify`, pass
the user's answer to `result.clarify(answer, schema)` and check the new status.

## Check PQL before choosing IDs

Given an existing schema, validate relational PQL without reading rows or calling a model.

```java
var result = PredictiveQuery.parse(
    "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH (customers.gender, sales.promotion_id)"
).validate(schema);
if (result.valid()) {
  for (var column : result.entity().columns()) {
    System.out.println(column.table() + "." + column.name());
  }
  System.out.println(result.target().operation());
} else {
  System.out.println(result.errors());
}
```

Use the returned column order for scoring IDs. The example groups by gender and promotion.
An aggregation's `condition()` filters its input rows. A comparison like `COUNT(...) > 0`
has operation `>` and two `arguments()`, the count and the threshold.
Use `resolvedText()` for explicit paths and the aggregation's `timeColumn()` for its date.
The result also exposes `entity().ids()`, `assuming()`, `forecastSteps()` and `topK()`.
Optional clauses are null when omitted. A single prediction has one forecast step.
Rejected queries return errors without query details. Technical failures throw exceptions.
The client logs warnings through SLF4J.
See [query validation](../docs/reference/queries.md#inspect-a-query-before-choosing-ids)
for key ordering, literal values and what still needs to be checked at prediction time.

## Inspect request data

`request.context()` and `request.predict()` return a `RequestSplit` for either model.
Use `split.read(allocator)` for instance rows, `split.relatedTables()` for names and `split.readRelated(name, allocator)` for one related table.
Each returned Arrow reader is caller-owned and independent; close it before its allocator.
Inspection uses the held request, never resamples or contacts its source, and leaves prediction payloads unchanged.
Direct Tabular keeps its original Arrow types; gathered data uses the wire's declared types, including exact nullable int64 values and microsecond timestamps.

## Save and restore in-memory objects

`Schema.writeTo(OutputStream)` / `Schema.readFrom(InputStream)` and the same methods on `Request` save owned snapshots.
Streams remain caller-owned, including on failure.
The format has its own version, a small JSON manifest and length-framed binary Arrow/payload attachments; it uses neither Java object serialization nor Python pickle.
Each existing attachment is written once, without base64 or another retained row representation.
Restore checks framing, Arrow data and Rust schema/query contracts without sampling or making remote calls.
Direct requests pass through Rust preparation again; materialized payload semantics remain checked by Rust before prediction/session HTTP.
Original query, parts, options, schema frames and conversion notes survive restoration.
Live sources, open connections and fitted sessions cannot be saved.

## Read tables and files

Readers return an owned Arrow `Table`; callers close it before their `BufferAllocator`.

| API | Responsibility |
| --- | --- |
| `Readers.readTable(Connection, table, allocator)` | Read one named table on the caller's JDBC connection. |
| `Readers.readQuery(Connection, sql, allocator)` | Read the caller's SQL result on that same connection. |
| `Readers.read(URI, ReadOptions, allocator)` | Read local/file/S3 CSV or Parquet, including partitioned datasets. |
| `DatabricksSparkSource.of(SparkSession, catalog, schema)` | Execute Rust's existing Databricks SQL through the caller's Spark session. |

`Source` is the one source type: an interface that the built-in sources implement, and that your own source implements.
Each built-in source keeps its own getters, such as `connection()` or `session()`.
`Schema.source()` continues returning the actual `Source`.
Spark APIs use an optional/provided dependency; ordinary applications must work without Spark JARs.
Java owns driver/session access and lossless Arrow conversion; Rust keeps schema, sampling and prediction policy.
File readers require the caller-provided DuckDB JDBC driver; its S3 extensions download/load automatically on first use.
S3 reads accept native credential-chain profiles or explicit temporary credentials through `ReadOptions`.
The tested refreshed AWS CLI login profile is not understood by DuckDB's native profile provider; export temporary credentials in the caller's environment or supply them explicitly.
No subprocess or AWS CLI dependency is added to the library.
CSV keeps padded codes such as `007` and dates as text. Empty fields are missing.
Other strings, including `NA`, remain literal unless a named column uses them as missing markers.
For example, keep `NA` in `country` while allowing a missing amount.

```java
ReadOptions options = ReadOptions.builder()
    .csvTypes(Map.of("customer_id", ReadOptions.CsvType.STRING))
    .csvMissingValues(Map.of("amount", Set.of("NA", "NULL")))
    .build();
```

Use the same text type for linked IDs even in files with no padding. If a
previous export lost the zeros, reload the original data.
CSV keeps wide integers exact. If a column mixes fractional values with integers
that would lose precision in a double, it stays text.

CSV names include `.csv` and `.txt`; Parquet includes `.parquet`, `.parq`, `.pq` and directories.
CSV gzip/zstd compression is decoded by DuckDB; bzip2/xz and single-file ZIP/TAR archives use streaming decompression into private temporary data files.
Temporary files are removed on success or failure; archive entry paths are never extracted.
This bounds conversion memory but needs local disk space for decoded data (ZIP also needs a compressed spool for reliable directory inspection).
Reader operations close only resources they create, never the supplied connection/session.
Persistence is a separate package.

## In-memory Tabular

Tabular accepts Apache Arrow Java `Table` inputs, with the same context/scoring/target/task concepts as Python.

```java
Request request = new Request(context, scoring, "price", "regression");
// Optional explicit schema, table name and JSON-family request options:
RequestOptions options = RequestOptions.builder().entityTable("instance")
    .inference(Map.of("temperature", 0.5)).build();
Request configured = new Request(context, scoring, "price", "regression", options);
PredictionResult result = client.predict(request, SdmClient.KUMO_TABULAR);
try (FittedModel fitted = client.fit(request, SdmClient.KUMO_TABULAR)) {
  PredictionResult repeated = fitted.predict(request);
}
```

`context` and `scoring` are `org.apache.arrow.vector.table.Table` values; context includes the target and scoring omits it.
Request construction snapshots data, so callers can close their Arrow tables afterward.
This copies data into internal Arrow IPC storage; it is not zero-copy ingestion.
The client reuses those snapshots for subsequent calls; fitted prediction sends only scoring rows.
`fit` uploads examples, not model training; endpoint session support is required.
Use `fit(request, model, holdoutKeys)` to exclude entities that will be scored later.
A failed `FittedModel.close()` can be retried; close fitted objects before closing their client.

For single-table PQL, use `Schema.fromData(Map.of("data", table))`, then the existing `PredictiveQuery.parse(...).materialize(schema, options)` workflow.
Warehouse-backed schemas continue to use the Relational path.
Rust owns selection, validation and encoding in both paths; Java owns snapshots, HTTP and presentation.

Choose context independently with `MaterializeOptions.builder().indices(95L, 80L, 12L)`
`.contextIndices(76L, 77L, 80L, 82L, 83L).build()`; `contextIndices(List<?>)` is also available.
The allowed entities are selected before normal sampling. They still need usable labels and
must pass the query's filters. Static targets exclude every scored entity across all batches;
windowed queries can retain an entity's earlier labelled history. An empty usable selection
raises an error. Omitting the option keeps the default context selection in both models.

## In-memory Relational

Use `Schema.fromData(Map.of("users", users, "orders", orders))` with Arrow Tables.
For a pinned benchmark, use `Schema.fromRelbench("f1")`, or pass
`RelBenchOptions.builder().cacheDirectory(path).offline(true).build()` to reuse a verified cache without HTTP.
This matches Python `Schema.from_relbench("f1", cache_dir=path, offline=True)`.
Both preserve declared keys, time columns and relationships; model-specific type support still applies.

Existing schema key, time-column and relationship setters apply.

```java
try (RelationalMaterializer sampler = new RelationalMaterializer(schema)) {
  Request request = PredictiveQuery.parse("PREDICT users.value FOR EACH users.user_id")
      .materialize(sampler, MaterializeOptions.builder().indices(1L, 2L).build());
  PredictionResult result = client.predict(request, SdmClient.KUMO_RELATIONAL);
}
```

The reusable sampler owns the native graph and continuing RNG; close releases it.
Its calls and close are serialized, and completed requests survive its closure.
For a single call, select `.model(SdmClient.KUMO_RELATIONAL)` in the options passed to `materialize(schema, options)`.
Without an explicit selection, multiple tables or any relationship select Relational; a single unrelated table selects Tabular.
Static/temporal targets, links, ranking and forecasts use Rust sampling; ordinary requests also support `fit`, fitted `predict` and `close`.
Sessions require a compatible model endpoint and reject rewritten ranking/forecast requests.
Warehouse requests already gathered by `materialize` also support the same fitted-session lifecycle, without further warehouse reads.
Warehouse ranking and forecasts retain their complete Rust request state and use the same prediction merging as in-memory requests; fitted sessions still require one ordinary question.
Databricks Model Serving transport does not support sessions; use a compatible model HTTP endpoint.
If a later model call fails, `exception.answered(allocator)` returns any completed rows as an optional Arrow reader that the caller closes.

## Coordinates

| | |
|---|---|
| Group | `com.nvidia` |
| Artifact | `structured-data-models-client` |
| Version | the client's (`2.1.0rc1`); not released |
| Java package | `com.nvidia.sdm` |
| Bytecode | Java 17, tested on JDK 17 and 21 |
| Natives in the JAR | Linux x86_64 and aarch64 (glibc 2.17 or later), macOS arm64 and x86_64, Windows x86_64 |

The JAR depends on Arrow Java (`arrow-c-data`, `arrow-vector`, `arrow-memory-core`, and `arrow-memory-unsafe` at run time) and on the SLF4J 2 API, which it declares and does not bind: the application chooses its logger.
Everything else is optional: add it only for the feature that needs it, or the feature refuses with `INVALID_CONFIGURATION` naming what to add.

| Feature | Add |
|---|---|
| `s3://` files | `software.amazon.awssdk:s3`, `software.amazon.awssdk:url-connection-client` |
| `.zip`, `.tar`, `.bz2`, `.xz` files | `org.apache.commons:commons-compress` (and `org.tukaani:xz` for `.xz`) |
| `DatabricksServing.of(endpoint)` | `com.databricks:databricks-sdk-java` |
| A database source | its JDBC driver (below) |
Windows requires the Microsoft Visual C++ 2015–2022 x64 runtime.
Windows ARM64 is deferred because the published Arrow dependency does not provide its native DLL.
Native binary deployment targets do not establish support for older operating systems; the selected JDK, Arrow and connector drivers must also support the operating system.

## Runtime flags

Every JVM that loads the library runs with both of these flags, and every test of this repository does:

```
--enable-native-access=ALL-UNNAMED
--add-opens=java.base/java.nio=ALL-UNNAMED
```

The first allows the JAR's JNI library; JDK 17 and 21 do not ask for it, and JDK 24 and later warn without it and will later refuse.
The second is Arrow Java's: its C Data module reaches native memory through `java.nio`'s internals, and without it the first Arrow exchange with the core is refused as `INVALID_CONFIGURATION`, naming the flag; validation crosses no Arrow and runs without it.

## Use

```java
import com.nvidia.sdm.DuckDbSource;
import com.nvidia.sdm.MaterializeOptions;
import com.nvidia.sdm.PredictionResult;
import com.nvidia.sdm.PredictiveQuery;
import com.nvidia.sdm.Request;
import com.nvidia.sdm.Schema;
import com.nvidia.sdm.SdmClient;
import java.sql.Connection;
import java.sql.DriverManager;
import java.time.LocalDate;
import java.util.List;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.ipc.ArrowReader;

try (Connection connection = DriverManager.getConnection("jdbc:duckdb:shop.duckdb");
    SdmClient client = SdmClient.connect("http://localhost:8000");
    RootAllocator allocator = new RootAllocator()) {
  Schema schema = Schema.fromSource(DuckDbSource.of(connection))
      .withStype("users", "age", "categorical");
  Request request = PredictiveQuery
      .parse("PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id")
      .materialize(schema, MaterializeOptions.builder()
          .indices(List.of(1L, 2L))
          .anchorTime(LocalDate.of(2024, 3, 1))
          .build());
  PredictionResult result = client.predict(request, SdmClient.KUMO_RELATIONAL);
  try (ArrowReader rows = result.read(allocator)) {
    while (rows.loadNextBatch()) {
      System.out.println(rows.getVectorSchemaRoot().contentToTSVString());
    }
  }
}
```

The API mirrors Python's with Java names and plain data:

| Python | Java |
|---|---|
| `DuckDBSource(connection)`, `SQLiteSource`, `PostgresSource(connection, schema=)`, `DatabricksSource(connection, catalog=, schema=)` | `DuckDbSource.of(connection)`, `SqliteSource.of`, `PostgresSource.of(connection[, schema])`, `DatabricksSource.of(connection[, catalog, schema])`, each over a `java.sql.Connection` the caller keeps open |
| `Schema.from_source(source, tables, primary_keys=, unique_columns=, time_columns=, relationships=, check_keys=)` | `Schema.fromSource(source[, FromSourceOptions])` |
| `schema[t].primary_key = k`, `schema.with_unique_columns(t, [...])`, `.time_column = c`, `schema[t][c].stype = s`, `del schema[t][c]`, `schema.relationships = [...]` | `withPrimaryKey`, `withoutPrimaryKey`, `withUniqueColumns`, `withTimeColumn`, `withoutTimeColumn`, `withStype`, `withoutColumn`, `withRelationships`, `withRelationship`: each a new schema, checked and made by the core; a schema never changes, so `snapshot()` is the schema itself |
| `schema.tables`, `schema[t]`, `check_consistent()` | `tables()`, `table(name)`, `relationships()`, `checkConsistent()`; `Table` and `Column` |
| `Relationship(t, c, t2, c2)`, and for several columns `Relationship(t, {c: c2, ...}, t2)` | `new Relationship(t, c, t2, c2)`, and `Relationship.of(t, Map.of(c, c2, ...), t2)`; `columns()` holds the pairs, equal in any order |
| `query.accuracy_report(client, model=, held_back=100, random_seed=42, anchor_time=None, **options)` | `query.accuracyReport(client, schema, AccuracyOptions.builder(model).heldBack(100).randomSeed(42).anchorTime(...).materialize(MaterializeOptions))`, an `AccuracyReport` of `score`, `metric`, `heldBack`, `anchorTime`, `modelCalls` and `rows` |
| `PredictiveQuery(text, schema).materialize(indices=, anchor_time=, **options)` | `PredictiveQuery.parse(text).materialize(schema, MaterializeOptions)`; an option is a name and a plain value (`option("num_neighbors", List.of(8, 8))`), as a keyword argument |
| `Request.context`, `predict` and their instance/related tables | `context()`, `predict()` return `RequestSplit`: `read(allocator)`, `relatedTables()`, `readRelated(name, allocator)` |
| `Request.context_rows`, `predict_rows`, `payloads`, ... | `Request.contextRows()`, `predictRows()`, `payloads()`, `nothingToScore()`, `entityTable()`, ... |
| `SDMClient(url, api_key, timeout=, max_retries=)`, `capabilities(model)`, `predict(request, model=, outputs=)` | `SdmClient.connect(url[, ClientOptions])`, `capabilities(model)`, `predict(request, model[, outputs])` |
| `SDMClient.for_databricks_serving(endpoint, workspace_client=, timeout=)` | `SdmClient.forDatabricksServing(DatabricksServing.of(endpoint))`, or `DatabricksServing.of(workspaceClient, endpoint[, maxRequestBytes])` with the official SDK's unified authentication; `timeout(Duration)` bounds the call |
| `PredictionResult.items` | `PredictionResult.items()` returns typed immutable `PredictionItem` values, including restored ranking outputs |
| `PredictionResult.to_pandas()`, `absent()`, `explanation` | `PredictionResult.read(allocator)` (the core's rows as Arrow, ordered by `row_index`), `absent(requested)`, `explanation()` |

The JDBC drivers are the caller's: DuckDB's (`org.duckdb:duckdb_jdbc`), SQLite's (`org.xerial:sqlite-jdbc`), Postgres's (`org.postgresql:postgresql`) and Databricks's (`com.databricks:databricks-jdbc`); the JAR ships none.
Use DuckDB JDBC `2.0.0.0`, the version tested here, to preserve timezone-aware Parquet nanoseconds; `1.5.6.0` truncates them to microseconds.
What a driver gives reaches the core as the same Arrow Python's drivers give it, by the reviewed conversion table (`com.nvidia.sdm.internal.jdbc.ConversionTable`): DuckDB's own Arrow export; SQLite's columns typed as ADBC SQLite types them; Postgres's by type, as Python's provider types them through psycopg's registry, every value read in text as psycopg reads it; Databricks's by type, as the Databricks SQL connector gives Python's provider its Arrow.
DuckDB provider results stream directly into Rust; the reader owns its statement and duplicate cursor until consumption finishes, while the caller connection stays open.
For a single value larger than 2 GiB, enable DuckDB's `arrow_large_buffer_size` setting before describing the source, as in Python.
The model transport sends the core's call as the bytes the core wrote, over `java.net.http`, retrying a transient failure (429, 502, 503, 504, a dropped connection) as Python's transport does.

Every error is a `StructuredDataException`, as every Python error is a `StructuredDataError`: `code()` is the contract's error code to branch on (`INVALID_REQUEST`, `UNSUPPORTED_REQUEST`, `INTERNAL_ERROR`, ...), and `details()` holds the structured fields the core gave.
A platform the JAR holds no native library for is refused as `UNSUPPORTED_REQUEST`, naming the platform.
The model endpoint's own refusal is a `ModelEndpointException`, with the endpoint's status, code, words and other fields, as Python's `NimRequestError`.
A Databricks serving endpoint's refusal is a `ModelEndpointException` too, under the endpoint's status and its own code, in the core's words, as Python's serving client raises it.
A panic inside the core is contained: the call raises `INTERNAL_ERROR` with `details().get("panic") == true`, and the JVM goes on.

The core's log events reach SLF4J under the loggers its crates name (`sdm_core`, `sdm_host`, `sdm_sql` and their modules), and its warnings under `com.nvidia.sdm.warnings`, at `WARN`.

## Your own source

To read data through your own code instead of a database connection, implement `com.nvidia.sdm.Source`.
The core sends it typed requests (`DataRequest`), never SQL, and it answers each with Arrow rows.
Every source answers `describe` and `scan`; it declares any other request it answers in its `Capabilities`, and the core answers the rest in memory from `scan` when a fallback is declared.
`Capabilities` also describes the source to the core, each default a plain source of tables: its namespace and whether to ask for it first, upper-cased name retries, column types that are only affinities, its engine, its semantic model, and the other traits the built-in sources declare.

```java
Source source = new MySource();                    // implements Source
Schema schema = Schema.fromSource(source, options);
```

The built-in sources are reached the same way: `capabilities()`, read as each operation starts, opens the operation's answers, and `answer(request, expected, allocator)` asked directly returns exactly what an operation over the source receives.
Each value in a request is a `DataRequest.Value`, the plain Java value with the Arrow type the core holds it as.

With `Capabilities.maxKeysPerRequest(n)`, a `neighbors` or `lookup` with more than `n` seeds reaches the source as several requests of at most `n` seeds each, whose answers the core joins.
Python takes the same source.
[Your own source](../docs/reference/data-providers.md) covers both languages, with a complete example in each: the Java one is [`InMemoryProviderExampleTest.java`](src/test/java/com/nvidia/sdm/InMemoryProviderExampleTest.java).

## Build

The natives are built by cargo and copied into `target/natives/<platform>/` before Maven packages the JAR (`<platform>` is `linux-x86_64`, `linux-aarch64`, `macos-aarch64`, `macos-x86_64` or `windows-x86_64`):

```
cargo build --release --manifest-path rust/Cargo.toml -p sdm-jni
mkdir -p java/target/natives/linux-x86_64
cp rust/target/release/libsdm_jni.so java/target/natives/linux-x86_64/
mvn -f java/pom.xml package
```

`mvn -Pall-natives package` refuses to build a JAR missing any platform's native; CI builds the JAR that way, from the natives each platform's job built.
`mvn package` also copies the runtime dependencies into `target/lib`, which the contract runner and the JAR-load test put on the class path.

The tests load a library built with the test-only operations, packaged as the JAR packages its natives (or named by `-Dsdm.native.library`); `scripts/rust_core/java_build.py verify` builds it, puts it there, and runs every Java test:

```
cargo build --manifest-path rust/Cargo.toml -p sdm-jni --features test-ops
cp rust/target/debug/libsdm_jni.so java/target/natives/linux-x86_64/
mvn -f java/pom.xml verify
```

The resource-heavy `DuckDbLargeValueTest` is opt-in with `-Dsdm.test.giant=true`; it needs roughly 9 GiB of available memory and verifies description, automatic binary-column omission, and prediction with a value larger than 2 GiB.

The contract cases run on the Java host through `contract/runners/run_java.py` (`--database duckdb|sqlite|postgres` for the S1 cases), which hands `contract/runners/java/ContractRunner.java` the calls to make and writes the observations the comparator judges; `mvn package` copies the JDBC drivers it opens the databases with into `target/jdbc`.

PQL can select entity keys through `MaterializeOptions`, or score a supplied Arrow table:

```java
Schema schema = Schema.fromData(Map.of("data", context));
Request request = PredictiveQuery.parse("PREDICT data.price FOR EACH data.id")
    .materialize(schema, predict);
```

`Schema.fromData` accepts named Arrow tables; Tabular requires one unrelated table.
Warehouse-backed schemas retain their existing Relational workflow.

## Installed-client parity checks

The opt-in `ParityRunnerTest` reads the shared [parity manifest](../tests/compatibility/README.md) and launches a JVM using the built client JAR and its recorded native artifact.
It records raw reader output, materialized requests, model results and Rust operation witnesses; local mode cannot certify live model parity.
The test-only `parity-connect-pom.xml` resolves Databricks Connect for `sdm.parity.connect.classpath`, without adding it to the client's dependencies.
The caller supplies private connection/endpoint configuration and a build provenance sidecar; missing configuration stays incomplete.

### Snowflake

`SnowflakeSource.of(connection, database, schema)` uses a caller-owned JDBC connection.
Either namespace argument may be null to use its current value.
Use `.semanticModel(name)` for an existing semantic view; Rust interprets its schema and writes sampling SQL.
The caller supplies `net.snowflake:snowflake-jdbc:4.4.0` and authentication.
No connection settings are changed, and closing schemas or requests does not close the connection.

`Readers.readTable(connection, name, allocator)` and `Readers.readQuery(connection, sql, allocator)` return owned Arrow tables usable with Tabular or Relational `Schema.fromData`.
Raw Snowflake `NUMBER` columns retain their declared decimal precision and scale, including integers beyond 64 bits and fractions that Python's connector converts to doubles.
Rust applies the existing warehouse numeric conversion rules when these values enter source-backed Relational sampling.
Timestamp values retain their precision; zoned timestamps carry the connection's current session timezone, read without changing it.
`TIME` retains nanoseconds, improving on the Python connector's microsecond truncation.
