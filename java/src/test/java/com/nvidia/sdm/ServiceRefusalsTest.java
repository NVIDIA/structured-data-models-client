// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * What this client adds to a refusal by the Kumo Relational service: a cardinality refusal names
 * the keys and features over the limit, a refused semantic type names the columns of that type, and
 * a request refused for its size says what it held. The cases and payloads of the Python tests in
 * {@code test_options_and_explanations.py} and {@code test_adapter_and_result.py}; the advice is
 * spelled in Java.
 */
class ServiceRefusalsTest {
  // --- a refusal that names the columns, whichever way it is worded ---------------------------

  /** A map holding {@code pairs}, a name then its value, in order. */
  static Map<String, Object> ordered(Object... pairs) {
    Map<String, Object> map = new LinkedHashMap<>();
    for (int at = 0; at < pairs.length; at += 2) map.put((String) pairs[at], pairs[at + 1]);
    return map;
  }

  /** {@code count} rows of {@code row}, given each row's number. */
  static List<Object> rows(int count, java.util.function.IntFunction<Object> row) {
    List<Object> rows = new ArrayList<>();
    for (int i = 0; i < count; i++) rows.add(row.apply(i));
    return rows;
  }

  /**
   * What the service's guard counts is the columns of strings only, across the predict half as
   * well as the context: 120 street addresses, two cities and 120 numeric keys in {@code biz}.
   */
  static Map<String, Object> countedPayload() {
    return ordered(
        "schema", ordered(
            "instance_table", ordered(
                "columns", ordered("id", ordered("dtype", "int64", "stype", "ID")),
                "primary_key", "id"),
            "related_tables", ordered("biz", ordered(
                "columns", ordered(
                    "bid", ordered("dtype", "int64", "nullable", false),
                    "addr", ordered("dtype", "string", "stype", "text"),
                    "city", ordered("dtype", "string", "stype", "categorical")),
                "primary_key", List.of("instance_id", "bid")))),
        "context", ordered(
            "instance_table", ordered("columns", List.of("id"), "rows", rows(50, i -> List.of(i))),
            "related_tables", ordered("biz", ordered(
                "columns", List.of("bid", "addr", "city"),
                "rows", rows(120, i -> List.of(i, i + " Main St", i % 2 == 1 ? "PHL" : "NYC"))))),
        "predict", ordered("instance_table", ordered("columns", List.of("id"), "rows", List.of(List.of(0)))));
  }

  /** The service's refusal saying {@code message}, with {@code status}. */
  static ModelEndpointException refusal(String message, int status) {
    return refusal(message, status, "UNSUPPORTED_SHAPE");
  }

  /** The service's refusal saying {@code message}, with {@code status} and {@code code}. */
  static ModelEndpointException refusal(String message, int status, String code) {
    try {
      return ModelEndpointException.of(status, Json.write(ordered("code", code, "detail", message)));
    } catch (Json.JsonException e) {
      throw new AssertionError(e);
    }
  }

  /** {@code refused}, explained over {@code payload} as Kumo Relational's refusal of it. */
  static ModelEndpointException explained(ModelEndpointException refused, Map<String, Object> payload, long sent) {
    try {
      return SdmClient.explained(SdmClient.KUMO_RELATIONAL, refused, Json.write(payload), sent);
    } catch (Json.JsonException e) {
      throw new AssertionError(e);
    }
  }

  /** The explained cardinality refusal the checks below are about. */
  static ModelEndpointException countedRefusal() {
    return explained(refusal("categorical cardinality 120 exceeds limit 100.", 422), countedPayload(), 0);
  }

  /**
   * A cardinality refusal names the feature over the limit, and not the one under it or a numeric
   * key.
   *
   * <p>Assumptions: {@code biz.addr} holds 120 values, {@code biz.city} two, {@code biz.bid} is a
   * number.
   */
  @Test void aCardinalityRefusalNamesTheColumnsThatAreOver() {
    String said = countedRefusal().getMessage();
    assertTrue(said.contains("the feature biz.addr holds 120 distinct values"), said);
    assertFalse(said.contains("biz.city"), said);
    assertFalse(said.contains("biz.bid"), said);
  }

  /**
   * A cardinality refusal advises leaving the column out, not making it categorical, which would
   * change nothing.
   *
   * <p>Assumptions: the columns over the limit are features.
   */
  @Test void aCardinalityRefusalAdvisesSomethingThatHelps() {
    String said = countedRefusal().getMessage();
    assertTrue(said.contains("exclude_cols_dict"), said);
    assertFalse(said.contains("withStype"), said);
  }

  /**
   * An explained refusal keeps the service's status and code.
   *
   * <p>Assumptions: the service refused with 422 and {@code UNSUPPORTED_SHAPE}.
   */
  @Test void aRefusalKeepsItsStatusAndCode() {
    ModelEndpointException explained = countedRefusal();
    assertEquals(422, explained.status());
    assertEquals("UNSUPPORTED_SHAPE", explained.code());
  }

  /**
   * A refusal of another kind is left as the service gave it.
   *
   * <p>Assumptions: the service failed with 500 and words of its own.
   */
  @Test void anUnrelatedErrorIsReturnedUntouched() {
    ModelEndpointException error = refusal("Unexpected server error.", 500);
    assertSame(error, explained(error, countedPayload(), 0));
  }

  /**
   * A numeric column is not named, however many values it holds: the service counts strings.
   *
   * <p>Assumptions: {@code biz.bid} holds 120 numbers.
   */
  @Test void aNumericColumnIsNotNamedHoweverManyValuesItHolds() {
    assertFalse(countedRefusal().getMessage().contains("bid"));
  }

  /**
   * A refusal whose limit no column is over is left as the service gave it.
   *
   * <p>Assumptions: the largest count is 120, the limit 100,000.
   */
  @Test void aPayloadWithNothingOverTheLimitIsLeftAlone() {
    ModelEndpointException error = refusal("categorical cardinality 120 exceeds limit 100000.", 422);
    assertSame(error, explained(error, countedPayload(), 0));
  }

  // --- a refused semantic type ----------------------------------------------------------------

  /** A schema declaring {@code biz.addr} as text, and the examples' key as an ID. */
  static Map<String, Object> namedPayload() {
    return ordered("schema", ordered(
        "instance_table", ordered("columns", ordered("id", ordered("stype", "ID"))),
        "related_tables", ordered("biz", ordered("columns", ordered("addr", ordered("stype", "text"))))));
  }

  /**
   * The service names the type it refuses and not the column; the refusal names the request's
   * columns of that type and how to set a supported type, spelled in Java.
   *
   * <p>Assumptions: only {@code biz.addr} is declared text.
   */
  @Test void theStypeWordingStillNamesItsColumns() {
    ModelEndpointException explained = explained(refusal("semantic type 'text' is unsupported", 422),
        namedPayload(), 0);
    assertEquals("semantic type 'text' is unsupported. In this request that is biz.addr. Set a supported type"
        + " on each, e.g. schema.withStype(\"biz\", \"addr\", \"categorical\")", explained.getMessage());
  }

  /**
   * A refused semantic type names the related column declared with it, keeping the service's status.
   *
   * <p>Assumptions: {@code orders.note} is declared text; the examples' label is categorical.
   */
  @Test void anUnsupportedDtypeRefusalNamesTheColumns() {
    Map<String, Object> payload = ordered(
        "task", ordered("kind", "classification", "target", ordered("column_name", "TARGET")),
        "schema", ordered(
            "instance_table", ordered("columns", ordered("TARGET", ordered("dtype", "string", "stype", "categorical"))),
            "related_tables", ordered("orders", ordered("columns",
                ordered("note", ordered("dtype", "string", "stype", "text"))))),
        "context", ordered("instance_table", ordered("columns", List.of("TARGET"),
            "rows", rows(50, i -> List.of("class-" + i % 3)))),
        "predict", ordered("instance_table", ordered("columns", List.of("TARGET"), "rows", List.of(List.of("x")))));
    ModelEndpointException explained = explained(
        refusal("semantic type 'text' is unsupported", 422, "UNSUPPORTED_DTYPE"), payload, 0);
    assertTrue(explained.getMessage().contains("orders.note"), explained.getMessage());
    assertTrue(explained.getMessage().contains("schema.withStype(\"orders\", \"note\", \"categorical\")"),
        explained.getMessage());
    assertEquals(422, explained.status());
  }

  // --- a key or a feature over the limit, as the request declares it --------------------------

  /** The service's refusal these tests explain: 120 rows a table is over it. */
  static final String OVER = "categorical cardinality 120 exceeds limit 100";
  static final int ROWS = 120;

  /** The key {@code (order_id, line_no)} folded into one column, each name's UTF-8 in hexadecimal. */
  static final String FOLDED = "__kumo_key_" + hex("order_id") + "_" + hex("line_no");

  static String hex(String text) {
    return HexFormat.of().formatHex(text.getBytes(StandardCharsets.UTF_8));
  }

  /** The {@code i}th of 120 instants, as ISO text, as a request sends a timestamp. */
  static String stamp(int i) {
    return String.format("2024-01-01T00:%02d:%02d.000000Z", i / 60, i % 60);
  }

  /** A table a request sends: its columns as its schema declares them, its key, and its rows. */
  record Sent(Map<String, Object> declared, List<String> key, List<Object> rows) {}

  /** {@code members}, keyed by an email: 120 keys, each joined at its own instant. */
  static Sent members() {
    return new Sent(ordered(
        "email", ordered("dtype", "string", "nullable", false),
        "joined", ordered("dtype", "timestamp[us]", "stype", "timestamp")),
        List.of("email"), rows(ROWS, i -> List.of("m" + i + "@example.com", stamp(i))));
  }

  /** {@code visits}, keyed by a number, each at its own instant: 120 instants. */
  static Sent visits() {
    return new Sent(ordered(
        "vid", ordered("dtype", "int64", "nullable", false),
        "at", ordered("dtype", "timestamp[us]", "stype", "timestamp")),
        List.of("vid"), rows(ROWS, i -> List.of(i, stamp(i))));
  }

  /** {@code shops}, keyed by a number, with 120 street addresses and two cities. */
  static Sent shops() {
    return new Sent(ordered(
        "sid", ordered("dtype", "int64", "nullable", false),
        "addr", ordered("dtype", "string", "stype", "text"),
        "city", ordered("dtype", "string", "stype", "categorical")),
        List.of("sid"), rows(ROWS, i -> List.of(i, i + " Main St", i % 2 == 1 ? "PHL" : "NYC")));
  }

  /** {@code lines}, keyed by {@code (order_id, line_no)} folded into one column: 120 keys of 60 orders. */
  static Sent lines() {
    return new Sent(ordered(
        "order_id", ordered("dtype", "string", "stype", "ID"),
        "line_no", ordered("dtype", "int64", "stype", "ID"),
        FOLDED, ordered("dtype", "string", "nullable", false)),
        List.of(FOLDED), rows(ROWS, i -> List.of("o" + i / 2, i % 2, "so" + i / 2 + "\u001fi" + i % 2)));
  }

  /** A request holding {@code name}'s table in its context, as its schema declares it. */
  static Map<String, Object> sent(String name, Sent table) {
    List<Object> key = new ArrayList<>(List.of("instance_id"));
    key.addAll(table.key());
    return ordered(
        "task", ordered("entity_table_names", List.of("members")),
        "schema", ordered(
            "instance_table", ordered(
                "columns", ordered("instance_id", ordered("dtype", "int64", "stype", "ID")),
                "primary_key", "instance_id"),
            "related_tables", ordered(name, ordered("columns", table.declared(), "primary_key", key))),
        "context", ordered(
            "instance_table", ordered("columns", List.of("instance_id"), "rows", List.of(List.of(0))),
            "related_tables", ordered(name, ordered(
                "columns", new ArrayList<>(table.declared().keySet()), "rows", table.rows()))));
  }

  /** The message of {@link #OVER} explained over {@code payload}. */
  static String explainedOver(Map<String, Object> payload) {
    return explained(refusal(OVER, 422), payload, 0).getMessage();
  }

  /**
   * A key of strings over the limit is named as its table's key, with what makes a request hold
   * fewer keys, and not as a column to leave out: a key cannot be left out.
   *
   * <p>Assumptions: {@code members} is keyed by its 120 emails; its 120 days joined are a
   * timestamp, which the service does not count.
   */
  @Test void aStringKeyOverTheLimitIsNamedAsItsTablesKey() {
    assertEquals(OVER + ". In this request, the key of members, email, holds 120 distinct values. The"
        + " request holds more than 100 distinct keys of members, and a key cannot be left out: ask for"
        + " fewer entities per call (rows_per_call), fewer context examples (num_context_samples) or"
        + " fewer hops (num_hops).", explainedOver(sent("members", members())));
  }

  /**
   * A timestamp travels as text, but the request declares it a timestamp, which the service does
   * not count, so it is never named: the refusal is left as the service gave it.
   *
   * <p>Assumptions: {@code visits} is keyed by a number; its 120 instants are the one column over
   * the limit.
   */
  @Test void aTimestampColumnIsNotNamedHoweverManyValuesItHolds() {
    ModelEndpointException error = refusal(OVER, 422);
    assertSame(error, explained(error, sent("visits", visits()), 0));
  }

  /**
   * A feature of strings over the limit is named as a feature, with the {@code exclude_cols_dict}
   * that leaves it out, spelled in Java. One under the limit is not.
   *
   * <p>Assumptions: {@code shops} holds 120 street addresses and two cities; its key is a number.
   */
  @Test void aStringFeatureOverTheLimitIsNamedWithTheWayToLeaveItOut() {
    assertEquals(OVER + ". In this request, the feature shops.addr holds 120 distinct values. Leave it"
        + " out with MaterializeOptions.builder().option(\"exclude_cols_dict\", Map.of(\"shops\","
        + " List.of(\"addr\"))), or replace it with something coarser.",
        explainedOver(sent("shops", shops())));
  }

  /**
   * A key of several columns, folded into one column of strings, is named as its columns, never by
   * the folded column's name. The column linking each line to its order is no key or feature, and
   * is not named.
   *
   * <p>Assumptions: {@code lines} is keyed by {@code (order_id, line_no)}: 120 keys of 60 orders.
   */
  @Test void aKeyOfSeveralColumnsIsShownAsItsColumns() {
    String said = explainedOver(sent("lines", lines()));
    assertTrue(said.contains("the key of lines, (order_id, line_no), holds 120 distinct"), said);
    assertFalse(said.contains("__kumo_") || said.contains("lines.order_id"), said);
    assertFalse(said.contains("exclude_cols_dict"), said);
  }

  // --- a request refused for its size ---------------------------------------------------------

  /** The service's refusal of a body over its limit, as it words it. */
  static final String TOO_LARGE = "request body exceeds configured limit 31457280 bytes";

  /** What a request the client makes for a group is called on the wire: a table of values and a membership table. */
  static final List<String> GROUP_TABLES = List.of(
      "__kumo_values_" + hex("customers") + "_" + hex("city"),
      "__kumo_members_" + String.join("_", hex("customers"), hex("gender"), hex("sales"), hex("id")));

  /** What every refusal for size advises. */
  static final String SMALLER = "Ask for fewer entities per call (rows_per_call), fewer context examples"
      + " (num_context_samples), fewer hops (num_hops) or fewer rows per hop (num_neighbors).";

  /** A table of {@code count} rows. */
  static Map<String, Object> table(int count) {
    return ordered("columns", List.of("k"), "rows", rows(count, i -> List.of(i)));
  }

  /** A half of {@code examples} examples, its related tables of {@code rows} rows each. */
  static Map<String, Object> half(int examples, int... rows) {
    List<String> names = new ArrayList<>(List.of("customers", "orders", "order_lines"));
    names.addAll(GROUP_TABLES);
    Map<String, Object> related = new LinkedHashMap<>();
    for (int at = 0; at < rows.length; at++) related.put(names.get(at), table(rows[at]));
    return ordered("instance_table", table(examples), "related_tables", related);
  }

  /**
   * A request of 3 entities and 5 context examples. Over both halves, {@code order_lines} holds 120
   * rows, {@code orders} 60 and {@code customers} 8, and the group's own two tables 80.
   */
  static Map<String, Object> heavy() {
    return ordered("context", half(5, 5, 40, 90, 30, 20), "predict", half(3, 3, 20, 30, 20, 10));
  }

  /** The service's refusal of a body over its limit. */
  static ModelEndpointException tooLarge() {
    try {
      return ModelEndpointException.of(413, Json.write(ordered("code", "PAYLOAD_TOO_LARGE", "detail", TOO_LARGE)));
    } catch (Json.JsonException e) {
      throw new AssertionError(e);
    }
  }

  /** {@code bytes} in megabytes to one decimal, as Python's {@code f'{x:.1f}'} writes it. */
  static String megabytes(long bytes) {
    return new BigDecimal(bytes / 1_000_000.0).setScale(1, RoundingMode.HALF_EVEN).toPlainString();
  }

  /**
   * A request refused as too large keeps the service's sentence, then says how large it was, its
   * entities and context examples, its three largest tables, and what makes a request smaller.
   *
   * <p>Assumptions: the transport sent 41,836,520 bytes; the tables a group's request is given go by
   * {@code the group's own tables}, never by their internal names.
   */
  @Test void aRequestRefusedForItsSizeSaysWhatItHeld() {
    ModelEndpointException explained = explained(tooLarge(), heavy(), 41_836_520);
    assertEquals(TOO_LARGE + ". This request was 41.8 MB. It held 3 entities and 5 context examples. Its"
        + " largest tables were order_lines (120 rows), the group's own tables (80 rows) and orders (60"
        + " rows). " + SMALLER, explained.getMessage());
    assertEquals(413, explained.status());
    assertEquals("PAYLOAD_TOO_LARGE", explained.code());
    assertFalse(explained.getMessage().contains("__kumo_"));
  }

  /**
   * A refusal that is not of the request's size is left alone, however large the request.
   *
   * <p>Assumptions: the same request as {@link #aRequestRefusedForItsSizeSaysWhatItHeld}.
   */
  @Test void aRefusalOfAnotherKindIsLeftAsTheServiceGaveIt() {
    ModelEndpointException error = refusal("Unexpected server error.", 500);
    assertSame(error, explained(error, heavy(), 41_836_520));
  }

  /** The endpoint's answer to every call: a 413 in the service's words. */
  static Map.Entry<Integer, byte[]> refusingEveryCall(byte[] body) {
    try {
      return Map.entry(413, Json.write(ordered("code", "PAYLOAD_TOO_LARGE", "detail", TOO_LARGE)));
    } catch (Json.JsonException e) {
      throw new AssertionError(e);
    }
  }

  /** Two users' binary question, materialized on the DuckDB shop. */
  static Request twoUsers(Connection connection) {
    return PredictiveQuery.parse("PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id")
        .materialize(Schema.fromSource(DuckDbSource.of(connection)), MaterializeOptions.builder()
            .indices(List.of(0L, 1L)).anchorTime(LocalDate.of(2024, 3, 1)).build());
  }

  /**
   * Over HTTP, the size said is that of the body the client sent.
   *
   * <p>Assumptions: the endpoint refuses every call with a 413 and the service's words.
   */
  @Test void theSizeSaidIsThatOfTheBodySent() throws Exception {
    try (Connection connection = Shop.open("duckdb");
        Shop.Endpoint endpoint = new Shop.Endpoint(ServiceRefusalsTest::refusingEveryCall);
        SdmClient client = SdmClient.connect(endpoint.url(), ClientOptions.builder().maxRetries(0).build())) {
      Request request = twoUsers(connection);
      ModelEndpointException refused = assertThrows(ModelEndpointException.class,
          () -> client.predict(request, SdmClient.KUMO_RELATIONAL));
      long sent = endpoint.received.get(endpoint.received.size() - 1).length;
      assertTrue(refused.getMessage().startsWith(TOO_LARGE + ". This request was " + megabytes(sent)
          + " MB. It held 2 entities and "), refused.getMessage());
      assertTrue(refused.getMessage().endsWith(SMALLER), refused.getMessage());
    }
  }

  /**
   * A fit refused for its size says what its session's context held, as Python's fit says it: the
   * size of the body sent, and what makes a request smaller.
   *
   * <p>Assumptions: the endpoint refuses the session's creation with a 413 and the service's words.
   */
  @Test void aFitRefusedForItsSizeSaysWhatItHeld() throws Exception {
    try (Connection connection = Shop.open("duckdb");
        Shop.Endpoint endpoint = new Shop.Endpoint(ServiceRefusalsTest::refusingEveryCall);
        SdmClient client = SdmClient.connect(endpoint.url(), ClientOptions.builder().maxRetries(0).build())) {
      Request request = twoUsers(connection);
      ModelEndpointException refused = assertThrows(ModelEndpointException.class,
          () -> client.fit(request, SdmClient.KUMO_RELATIONAL));
      long sent = endpoint.received.get(endpoint.received.size() - 1).length;
      assertTrue(refused.getMessage().startsWith(TOO_LARGE + ". This request was " + megabytes(sent)
          + " MB. It held "), refused.getMessage());
      assertTrue(refused.getMessage().endsWith(SMALLER), refused.getMessage());
    }
  }
}
