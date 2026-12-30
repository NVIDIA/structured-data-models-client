// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.nvidia.sdm.internal.ArrowData;
import com.nvidia.sdm.internal.Trace;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Java S1 end to end: a query materialized on the core over each database, the request's
 * attributes, its prediction through the model transport over {@code java.net.http}, the result
 * read as Arrow and inspected, and the transport sending the core's call as the bytes the core
 * wrote (design choice 10, "Model calls"; the brief's exit 4).
 */
class PredictTest {
  private static final String BINARY =
      "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id";
  private static final String REGRESSION =
      "PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id";
  private static final String MULTICLASS = "PREDICT users.country FOR EACH users.user_id";

  private static MaterializeOptions twoUsers() {
    return MaterializeOptions.builder().indices(List.of(0L, 1L)).anchorTime(LocalDate.of(2024, 3, 1)).build();
  }

  /** The bodies of the model calls the core wrote, as the listener is told them. */
  static final class Calls implements Trace {
    final List<byte[]> bodies = Collections.synchronizedList(new ArrayList<>());
    private Integer asked;

    @Override
    public void stepped(Map<String, Object> step) {
      asked = "call_model".equals(step.get("step")) ? ((Number) step.get("body")).intValue() : null;
    }

    @Override
    public void taken(int id, Object value, boolean arrow) {
      if (asked != null && asked == id && !arrow) {
        bodies.add((byte[]) value);
      }
      asked = null;
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"duckdb", "sqlite", "postgres"})
  void eachKindOfQueryIsMaterializedAndPredicted(String database) throws Exception {
    try (Connection connection = Shop.open(database);
        Shop.Endpoint endpoint = new Shop.Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Schema schema = Schema.fromSource(Shop.source(database, connection));
      for (String query : List.of(BINARY, REGRESSION, MULTICLASS)) {
        Request request = PredictiveQuery.parse(query).materialize(schema, twoUsers());
        assertEquals("users", request.entityTable());
        assertEquals(2, request.predictRows());
        assertTrue(request.contextRows() > 0);
        assertFalse(request.nothingToScore());
        assertTrue(request.isRelational());
        assertEquals(1, request.payloads().size());
        assertEquals(query.contains("COUNT") || query.contains("SUM"), request.targetMovesWithTime());

        PredictionResult result = client.predict(request, SdmClient.KUMO_RELATIONAL);
        assertEquals("kumo-relational", result.model());
        assertEquals(2, result.rows());
        try (ArrowReader reader = result.read(ArrowData.allocator())) {
          assertTrue(reader.loadNextBatch());
          VectorSchemaRoot rows = reader.getVectorSchemaRoot();
          assertEquals(2, rows.getRowCount());
          assertEquals(0L, ((Number) rows.getVector("row_index").getObject(0)).longValue());
          assertTrue(rows.getSchema().findField("prediction") != null);
        }
        assertEquals(List.of(), result.absent(List.of("prediction")));
        assertEquals(List.of("explanation"), result.absent(List.of("explanation")));
        assertNull(result.explanation());
      }
    }
  }

  @Test
  void aCalculatedFeatureReportsBothInfinitiesBeforePrediction() throws Exception {
    try (Connection connection = Shop.open("duckdb");
        var statement = connection.createStatement()) {
      statement.execute("ALTER TABLE users ADD COLUMN rate DOUBLE");
      statement.execute("UPDATE users SET rate = (1 - 2 * user_id) / 0.0 WHERE user_id IN (0, 1)");
      Schema schema = Schema.fromSource(DuckDbSource.of(connection));
      StructuredDataException error = assertThrows(StructuredDataException.class,
          () -> PredictiveQuery.parse(MULTICLASS).materialize(schema, twoUsers()));
      assertEquals("INVALID_REQUEST", error.code());
      assertTrue(error.getMessage().contains("users.rate"));
      assertEquals(2, ((Number) error.details().get("count")).intValue());
    }
  }

  @Test
  void aFiniteLagPastDoubleRangeKeepsTheCoreRulesForStaticAndTemporalQueries() throws Exception {
    try (Connection connection = Shop.open("duckdb")) {
      Schema schema = Schema.fromSource(DuckDbSource.of(connection));
      MaterializeOptions options = MaterializeOptions.builder()
          .indices(List.of(0L, 1L)).anchorTime(LocalDate.of(2024, 3, 1))
          .option("lag_timesteps", new BigDecimal("1e400")).build();
      Request request = PredictiveQuery.parse("PREDICT users.age FOR EACH users.user_id")
          .materialize(schema, options);
      assertEquals(1, request.payloads().size());
      StructuredDataException temporal = assertThrows(StructuredDataException.class,
          () -> PredictiveQuery.parse(REGRESSION).materialize(schema, options));
      assertEquals("INVALID_REQUEST", temporal.code());
      assertEquals("lag_timesteps", temporal.details().get("field"));
      assertEquals("not_a_whole_number", temporal.details().get("reason"));
    }
  }

  @Test
  void nonfiniteEstimatorsUseTheSharedRefusalWithoutParsingThemAsOrdinaryJson() throws Exception {
    try (Connection connection = Shop.open("duckdb")) {
      Schema schema = Schema.fromSource(DuckDbSource.of(connection));
      for (String query : List.of(REGRESSION, BINARY)) {
        for (double value : new double[] {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
          MaterializeOptions options = MaterializeOptions.builder()
              .indices(List.of(0L, 1L)).anchorTime(LocalDate.of(2024, 3, 1))
              .option("inference_config", Map.of("num_estimators", value)).build();
          StructuredDataException refused = assertThrows(StructuredDataException.class,
              () -> PredictiveQuery.parse(query).materialize(schema, options));
          assertEquals("INVALID_REQUEST", refused.code());
          assertEquals("inference_config", refused.details().get("field"));
          assertEquals("num_estimators", refused.details().get("key"));
          assertTrue(refused.getMessage().contains("must be a finite number"));
          assertFalse(refused.getMessage().contains("the core said"));
        }
      }
      MaterializeOptions finite = MaterializeOptions.builder()
          .indices(List.of(0L, 1L)).anchorTime(LocalDate.of(2024, 3, 1))
          .option("inference_config", Map.of("num_estimators", new BigDecimal("1e400"))).build();
      StructuredDataException range = assertThrows(StructuredDataException.class,
          () -> PredictiveQuery.parse(REGRESSION).materialize(schema, finite));
      assertEquals("not_a_whole_number", range.details().get("reason"));
    }
  }

  @Test
  void anExplanationIsReadFromTheResult() throws Exception {
    try (Connection connection = Shop.open("duckdb");
        Shop.Endpoint endpoint = new Shop.Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Request request =
          PredictiveQuery.parse(BINARY)
              .materialize(
                  Schema.fromSource(DuckDbSource.of(connection)),
                  MaterializeOptions.builder().indices(List.of(0L)).anchorTime(LocalDate.of(2024, 3, 1)).build());
      PredictionResult result =
          client.predict(request, SdmClient.KUMO_RELATIONAL, List.of("prediction", "explanation"));
      assertEquals(List.of(), result.absent(List.of("prediction", "explanation")));
      assertEquals("scripted", result.explanation().get("format"));
      assertEquals(List.of("prediction", "explanation"), result.outputs());
    }
  }

  /** The scripted answer with an empty quantiles mapping on each prediction. */
  @SuppressWarnings("unchecked")
  private static byte[] withEmptyQuantiles(byte[] answer) {
    try {
      Map<String, Object> read =
          new java.util.LinkedHashMap<>((Map<String, Object>) com.nvidia.sdm.internal.Json.read(answer));
      List<Object> predictions = new ArrayList<>();
      for (Object item : (List<Object>) read.get("predictions")) {
        Map<String, Object> each = new java.util.LinkedHashMap<>((Map<String, Object>) item);
        each.put("quantiles", new java.util.LinkedHashMap<>());
        predictions.add(each);
      }
      read.put("predictions", predictions);
      return com.nvidia.sdm.internal.Json.write(read);
    } catch (com.nvidia.sdm.internal.Json.JsonException e) {
      throw new IllegalStateException(e);
    }
  }

  /**
   * Codex r1 P0-3: what the answer left out is the core's reading of it, as Python's
   * {@code absent} reads it: an empty quantiles mapping on every row is absent, each name
   * once, in the order named, and a name the result does not look for is carried.
   */
  @Test
  void whatTheAnswerLeftOutIsTheCoresReadingOfIt() throws Exception {
    try (Connection connection = Shop.open("duckdb");
        Shop.Endpoint endpoint =
            new Shop.Endpoint(body -> Map.entry(200, withEmptyQuantiles(Shop.scripted(body))));
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Request request =
          PredictiveQuery.parse(REGRESSION)
              .materialize(Schema.fromSource(DuckDbSource.of(connection)), twoUsers());
      PredictionResult result =
          client.predict(request, SdmClient.KUMO_RELATIONAL, List.of("prediction", "quantiles"));
      assertEquals(2, result.rows());
      assertEquals(
          List.of("quantiles"),
          result.absent(List.of("quantiles", "prediction", "quantiles", "no_such_output")));
      assertEquals(
          List.of("explanation", "quantiles"), result.absent(List.of("explanation", "quantiles")));
    }
  }

  @Test
  void theTransportSendsTheCoresBytesUnchanged() throws Exception {
    Calls calls = new Calls();
    try (Connection connection = Shop.open("duckdb");
        Shop.Endpoint endpoint = new Shop.Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Schema schema = Schema.fromSource(DuckDbSource.of(connection));
      Request request =
          PredictiveQuery.parse(BINARY)
              .materialize(
                  schema,
                  MaterializeOptions.builder()
                      .indices(List.of(0L, 1L, 2L, 3L, 4L))
                      .anchorTime(LocalDate.of(2024, 3, 1))
                      .rowsPerCall(2)
                      .build());
      assertEquals(3, request.payloads().size());
      Trace.install(calls);
      try {
        assertEquals(5, client.predict(request, SdmClient.KUMO_RELATIONAL).rows());
      } finally {
        Trace.install(null);
      }
      assertEquals(3, calls.bodies.size());
      assertEquals(calls.bodies.size(), endpoint.received.size());
      for (int at = 0; at < calls.bodies.size(); at++) {
        assertArrayEquals(calls.bodies.get(at), endpoint.received.get(at), "call " + at);
      }
    }
  }

  @Test
  void anEndpointsRefusalIsRaisedWithItsStatusAndWords() throws Exception {
    byte[] refusal =
        "{\"code\": \"BAD_INPUT\", \"detail\": \"the endpoint's own words\", \"field\": \"x\"}"
            .getBytes(StandardCharsets.UTF_8);
    try (Connection connection = Shop.open("duckdb");
        Shop.Endpoint endpoint = new Shop.Endpoint(body -> Map.entry(400, refusal));
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Request request =
          PredictiveQuery.parse(BINARY).materialize(Schema.fromSource(DuckDbSource.of(connection)), twoUsers());
      StructuredDataException raised =
          assertThrows(StructuredDataException.class, () -> client.predict(request, SdmClient.KUMO_RELATIONAL));
      ModelEndpointException refused = assertInstanceOf(ModelEndpointException.class, raised);
      assertEquals(400, refused.status());
      assertEquals("BAD_INPUT", refused.code());
      assertEquals("the endpoint's own words", refused.getMessage());
      assertEquals("x", refused.details().get("field"));
    }
  }

  @Test
  void anAnswerThatIsNotJsonIsATransportError() throws Exception {
    try (Connection connection = Shop.open("duckdb");
        Shop.Endpoint endpoint =
            new Shop.Endpoint(body -> Map.entry(200, "not json".getBytes(StandardCharsets.UTF_8)));
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Request request =
          PredictiveQuery.parse(BINARY).materialize(Schema.fromSource(DuckDbSource.of(connection)), twoUsers());
      StructuredDataException raised =
          assertThrows(StructuredDataException.class, () -> client.predict(request, SdmClient.KUMO_RELATIONAL));
      assertEquals("TRANSPORT_ERROR", raised.code());
    }
  }

  @Test
  void anAnswerNestedPastTheReaderIsTheCoresToRefuse() throws Exception {
    byte[] deep = ("{\"a\": " + "[".repeat(5_000) + "]".repeat(5_000) + "}").getBytes(StandardCharsets.UTF_8);
    try (Connection connection = Shop.open("duckdb");
        Shop.Endpoint endpoint = new Shop.Endpoint(body -> Map.entry(200, deep));
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Request request =
          PredictiveQuery.parse(BINARY).materialize(Schema.fromSource(DuckDbSource.of(connection)), twoUsers());
      StructuredDataException raised =
          assertThrows(StructuredDataException.class, () -> client.predict(request, SdmClient.KUMO_RELATIONAL));
      assertEquals("INVALID_RESPONSE", raised.code());
    }
  }

  @Test
  void anUnreachableEndpointIsATransportError() throws Exception {
    String url;
    try (Shop.Endpoint gone = new Shop.Endpoint()) {
      url = gone.url();
    }
    try (Connection connection = Shop.open("duckdb");
        SdmClient client =
            SdmClient.connect(url, ClientOptions.builder().maxRetries(0).build())) {
      Request request =
          PredictiveQuery.parse(BINARY).materialize(Schema.fromSource(DuckDbSource.of(connection)), twoUsers());
      StructuredDataException raised =
          assertThrows(StructuredDataException.class, () -> client.predict(request, SdmClient.KUMO_RELATIONAL));
      assertEquals("TRANSPORT_ERROR", raised.code());
    }
  }

  @Test
  void theModelsCapabilitiesAreTheCoresTable() {
    try (SdmClient client = SdmClient.connect("http://localhost:1")) {
      ModelCapabilities relational = client.capabilities(SdmClient.KUMO_RELATIONAL);
      assertEquals("kumo-relational", relational.model());
      assertTrue(relational.tasks().contains("binary_classification"));
      assertTrue(relational.outputs().contains("prediction"));
      assertTrue(relational.multipleTables() && relational.relationships() && relational.singleTable());
      assertEquals("sdk", relational.source());
      assertFalse(client.capabilities("kumo-tabular").relationships());
      assertEquals("UNKNOWN_MODEL", assertThrows(StructuredDataException.class, () -> client.capabilities("nope")).code());
      assertEquals("http://localhost:1", client.url());
    }
  }

  @Test
  void aUrlThatIsNoBaseEndpointIsRefused() {
    for (String url : List.of("ftp://host", "http://", "http://host/?api_key=x")) {
      assertEquals(
          "INVALID_CONFIGURATION",
          assertThrows(StructuredDataException.class, () -> SdmClient.connect(url)).code(),
          url);
    }
    assertEquals(
        "INVALID_CONFIGURATION",
        assertThrows(
                StructuredDataException.class,
                () -> SdmClient.connect("http://example.com", ClientOptions.builder().apiKey("k").build()))
            .code());
  }

  @Test
  void materializeNeedsTheEntities() throws Exception {
    try (Connection connection = Shop.open("duckdb")) {
      Schema schema = Schema.fromSource(DuckDbSource.of(connection));
      assertEquals(
          "INVALID_REQUEST",
          assertThrows(
                  StructuredDataException.class,
                  () -> PredictiveQuery.parse(BINARY).materialize(schema, MaterializeOptions.builder().build()))
              .code());
      assertEquals(
          "INVALID_REQUEST",
          assertThrows(
                  StructuredDataException.class,
                  () ->
                      PredictiveQuery.parse(BINARY)
                          .materialize(schema, MaterializeOptions.builder().indices(0L).option("no_such_option", 1).build()))
              .code());
    }
  }
}
