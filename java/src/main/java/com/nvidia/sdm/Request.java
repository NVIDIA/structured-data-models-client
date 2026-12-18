// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.internal.Json;
import com.nvidia.sdm.internal.ArrowTabular;
import com.nvidia.sdm.internal.Host;
import com.nvidia.sdm.internal.Results;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * A request the core gathered for one query ({@link PredictiveQuery#materialize}), as Python's
 * {@code Request}: its payloads, one per call the endpoint is asked, and what the core resolved of
 * the query. It holds what {@link SdmClient#predict} hands back to the core, and is plain data:
 * the schema it was gathered from never changes under it.
 */
public final class Request {
  private SanitizationReport sanitizationReport = SanitizationReport.unavailable();

  /** Row exclusions observed when this request's graph was prepared. */
  public SanitizationReport sanitizationReport() { return sanitizationReport; }

  Request withSanitizationReport(SanitizationReport report) {
    this.sanitizationReport = report;
    return this;
  }

  private ContextReport contextReport = ContextReport.unavailable();

  /** How the context examples were drawn from the source. */
  public ContextReport contextReport() { return contextReport; }

  private List<PredictionWindow> predictionWindows = List.of();

  /** UTC intervals in forecast step or candidate order. Empty without a resolved PQL window. */
  public List<PredictionWindow> predictionWindows() { return predictionWindows; }

  Request withReports(Object context) {
    contextReport = ContextReport.reported(context);
    if (context instanceof List<?> parts) {
      predictionWindows = parts.stream()
          .map(part -> ((Map<?, ?>) part).get("prediction_window"))
          .filter(java.util.Objects::nonNull)
          .map(PredictionWindow::read)
          .toList();
      if (!predictionWindows.isEmpty() && predictionWindows.size() != parts.size()) {
        throw new IllegalArgumentException("incomplete prediction windows");
      }
    }
    return this;
  }

  private byte[] contextData;
  private byte[] predictData;
  private Map<String, Object> direct;
  private com.nvidia.sdm.internal.MaterializedRequest materialized;
  private List<String> via = List.of();
  private String windowOn;

  Request withQueryOptions(PredictiveQuery asked) {
    via = asked.via();
    windowOn = asked.windowOn();
    return this;
  }

  private PredictiveQuery question(String text) {
    PredictiveQuery asked = PredictiveQuery.parse(text).via(via);
    return windowOn == null ? asked : asked.windowOn(windowOn);
  }

  /** A Tabular request from Arrow tables. The constructor takes an owned snapshot. */
  public Request(org.apache.arrow.vector.table.Table context,
      org.apache.arrow.vector.table.Table predict, String target, String task) {
    this(context, predict, target, task, RequestOptions.builder().build());
  }

  /** Direct Tabular request with optional explicit schema and entity-table name. */
  public Request(org.apache.arrow.vector.table.Table context,
      org.apache.arrow.vector.table.Table predict, String target, String task, RequestOptions options) {
    this(ArrowTabular.snapshot(context), ArrowTabular.snapshot(predict),
        directOptions(target, task, options), "");
    this.inference = options.inference();
    this.taskOptions = options.taskOptions();
  }

  private Map<String, Object> inference = Map.of();
  private Map<String, Object> taskOptions = Map.of();
  public Map<String, Object> inference() { return inference; }
  public Map<String, Object> taskOptions() { return taskOptions; }

  private static Map<String, Object> directOptions(String target, String task, RequestOptions options) {
    Map<String, Object> input = ArrowTabular.request(target, task, options.entityTable(),
        options.schema() == null ? null : options.schema().toHeld());
    input.put("inference", com.nvidia.sdm.internal.DirectOptions.encode(options.inference()));
    input.put("task_options", com.nvidia.sdm.internal.DirectOptions.encode(options.taskOptions()));
    return input;
  }

  Request(byte[] context, byte[] predict, Map<String, Object> request, String query) {
    this.sanitizationReport = SanitizationReport.notApplicable();
    this.contextData = context;
    this.predictData = predict;
    try (Host.Finished finished = ArrowTabular.run("prepare", request,
        Map.of("context", context, "predict", predict), null)) {
      Map<String, Object> description = ArrowTabular.value(finished);
      this.schema = Schema.held(description.get("schema"), null);
      this.direct = new java.util.LinkedHashMap<>(request);
      this.direct.put("target", description.get("target"));
      this.direct.put("task", description.get("task"));
      this.direct.put("entity_table", description.get("entity_table"));
      this.direct.put("schema", description.get("schema"));
    }
    if (!query.isEmpty()) {
      this.direct.put("query", query);
      try {
        byte[] digest = java.security.MessageDigest.getInstance("SHA-256").digest(context);
        this.direct.put("context_identity", new java.math.BigInteger(1, digest).toString());
      } catch (java.security.NoSuchAlgorithmException error) { throw new IllegalStateException(error); }
    }
    this.payloads = List.of();
    this.query = query;
    this.inferenceAsked = List.of();
    this.facts = null;
  }

  /** The held context rows and related tables; inspection never samples again. */
  public RequestSplit context() { return new RequestSplit(this, "context"); }

  /** The held prediction rows and related tables; each reader is independently owned. */
  public RequestSplit predict() { return new RequestSplit(this, "predict"); }

  boolean direct() { return direct != null; }
  Map<String, Object> directInput() { return direct; }
  byte[] contextData() { return contextData; }
  byte[] predictData() { return predictData; }

  private final Schema schema;
  private final List<byte[]> payloads;
  private final String query;
  private final Results.RequestFacts facts;
  private final List<String> inferenceAsked;

  Request(Schema schema, com.nvidia.sdm.internal.MaterializedRequest materialized, String query,
      Results.RequestFacts facts, List<String> inferenceAsked) {
    if (schema.source() != null) {
      sanitizationReport = new SanitizationReport("unavailable", List.of(),
          schema.tables().stream().map(Table::name).toList());
    }
    this.schema = schema; this.materialized = materialized; this.payloads = materialized.payloads();
    this.query = query; this.facts = facts; this.inferenceAsked = List.copyOf(inferenceAsked);
  }

  com.nvidia.sdm.internal.MaterializedRequest materialized() { return materialized; }

  /** Save an in-memory request's owned snapshots; leaves the caller's stream open. */
  public void writeTo(java.io.OutputStream output) throws java.io.IOException {
    Snapshots.Writer writer = new Snapshots.Writer();
    Map<String, Object> saved = new java.util.LinkedHashMap<>();
    saved.put("sanitization_report", sanitizationReport.saved());
    saved.put("context_report", contextReport.saved());
    if (!predictionWindows.isEmpty()) {
      saved.put("prediction_windows", predictionWindows.stream().map(PredictionWindow::saved).toList());
    }
    saved.put("schema", schema.saved(writer));
    if(facts instanceof Results.ExampleFacts e) saved.put("example_facts", Map.of("entity_table",e.entityTable(),"kind",e.problemType(),"windowed",e.windowed(),"num_forecasts",e.numForecasts()));
    saved.put("query", query); saved.put("inference", inference); saved.put("task_options", taskOptions);
    if (!via.isEmpty()) saved.put("query_via", via);
    if (windowOn != null) saved.put("query_window_on", windowOn);
    if (direct()) {
      saved.put("kind", "direct_request"); saved.put("input", direct);
      saved.put("context", writer.blob(contextData)); saved.put("predict", writer.blob(predictData));
    } else {
      saved.put("kind", "materialized_request"); saved.put("state", materialized.snapshotState());
      saved.put("inference_asked", inferenceAsked);
      List<Object> attached = new ArrayList<>();
      materialized.attachments().forEach((id, bytes) -> attached.add(Map.of("id", id, "blob", writer.blob((byte[]) bytes))));
      saved.put("attachments", attached);
    }
    writer.write(saved, output);
  }

  /** Restore snapshots without sampling or HTTP; core validation still governs prediction. */
  public static Request readFrom(java.io.InputStream input) throws java.io.IOException {
    Snapshots.Reader reader = Snapshots.read(input);
    Map<String, Object> saved = reader.manifest;
    String kind = Snapshots.text(saved.get("kind"));
    if (!kind.equals("direct_request") && !kind.equals("materialized_request")) {
      throw Snapshots.invalid("snapshot is not a request", null);
    }
    Schema schema = Schema.restored(saved.get("schema"), reader);
    String query = Snapshots.text(saved.get("query"));
    List<String> via = saved.containsKey("query_via") ? Snapshots.texts(saved.get("query_via")) : List.of();
    String windowOn = saved.containsKey("query_window_on") ? Snapshots.text(saved.get("query_window_on")) : null;
    PredictiveQuery asked = query.isEmpty() ? null : PredictiveQuery.parse(query).via(via);
    if (asked != null && windowOn != null) asked = asked.windowOn(windowOn);
    Map<String, Object> inference = com.nvidia.sdm.internal.DirectOptions.snapshot(Snapshots.object(saved.get("inference")));
    Map<String, Object> taskOptions = com.nvidia.sdm.internal.DirectOptions.snapshot(Snapshots.object(saved.get("task_options")));
    Request request;
    if (kind.equals("direct_request")) {
      byte[] context = reader.blob(saved.get("context")), predict = reader.blob(saved.get("predict"));
      Snapshots.validateArrow(context); Snapshots.validateArrow(predict);
      Map<String, Object> direct = Snapshots.object(saved.get("input"));
      Map<String, Object> empty = Map.of("entries", List.of());
      if (!java.util.Objects.equals(direct.getOrDefault("inference", empty), com.nvidia.sdm.internal.DirectOptions.encode(inference))
          || !java.util.Objects.equals(direct.getOrDefault("task_options", empty), com.nvidia.sdm.internal.DirectOptions.encode(taskOptions))) {
        throw Snapshots.invalid("snapshot option metadata disagrees with its request", null);
      }
      request = new Request(context, predict, direct, query);
      if (!request.schema().toHeld().equals(schema.toHeld())) throw Snapshots.invalid("snapshot schema disagrees with its request", null);
    } else {
      Map<String, Object> state = Snapshots.object(saved.get("state"));
      int version = Snapshots.integer(state.get("version"));
      Object supportedVersion = com.nvidia.sdm.internal.NativeCore.load().get("request_state_version");
      if (!(supportedVersion instanceof Number supportedNumber)) {
        throw new StructuredDataException("native library does not support request restoration", "UNSUPPORTED_REQUEST", Map.of(), null);
      }
      int supported = supportedNumber.intValue();
      if (version != supported) throw Snapshots.invalid("unsupported materialized request state version", null);
      Map<Integer, byte[]> attachments = new java.util.LinkedHashMap<>();
      for (Object item : Snapshots.list(saved.get("attachments"))) {
        Map<String, Object> entry = Snapshots.object(item);
        int id = Snapshots.integer(entry.get("id"));
        if (id < 0 || attachments.putIfAbsent(id, reader.blob(entry.get("blob"))) != null) {
          throw Snapshots.invalid("duplicate or invalid request attachment id", null);
        }
      }
      validateStateAttachments(state, attachments);
      if(saved.containsKey("example_facts")) {
        Results.ExampleFacts ef=Results.exampleFacts(saved.get("example_facts"));
        if(ef==null) throw Snapshots.invalid("snapshot example metadata is missing", null);
        validateExampleFacts(ef,state,attachments);
        request=new Request(schema, com.nvidia.sdm.internal.MaterializedRequest.restored(state, attachments),query,ef,Snapshots.texts(saved.get("inference_asked")));
      } else {
      Map<String, Object> operation = Map.of("op", "validate_query", "query", 1, "schema", 2,
          "profile", Map.of("name", "RELATIONAL"));
      try (Host.Finished finished = Host.run(operation,
          Map.of(1, Host.attachment(asked == null ? query : asked.question()), 2, Host.attachment(schema.toHeld())))) {
        Results.Validated result = (Results.Validated) Results.expect(finished.result(), "validate_query");
        if (!result.accepted() || result.query() == null) throw Snapshots.invalid("snapshot query is not accepted", null);
        request = new Request(schema, com.nvidia.sdm.internal.MaterializedRequest.restored(state, attachments),
            query, result.query(), Snapshots.texts(saved.get("inference_asked")));
      }
      }
    }
    if (saved.containsKey("sanitization_report")) {
      request.sanitizationReport = SanitizationReport.restored(saved.get("sanitization_report"));
    }
    if (saved.containsKey("context_report")) {
      request.contextReport = ContextReport.restored(saved.get("context_report"));
    }
    if (saved.containsKey("prediction_windows")) {
      try {
        request.predictionWindows = Snapshots.list(saved.get("prediction_windows")).stream()
            .map(PredictionWindow::read).toList();
      } catch (IllegalArgumentException e) {
        throw Snapshots.invalid("invalid prediction windows", e);
      }
      int expected = request.asked().isPresent() ? request.payloads.size() : 1;
      if (!request.targetMovesWithTime() || request.predictionWindows.size() != expected) {
        throw Snapshots.invalid("prediction windows disagree with request", null);
      }
    }
    request.inference = inference;
    request.taskOptions = taskOptions;
    if (asked != null) request.withQueryOptions(asked);
    reader.complete();
    return request;
  }

  private static void validateExampleFacts(Results.ExampleFacts facts, Map<String,Object> state,
      Map<Integer,byte[]> attachments) throws java.io.IOException {
    if(state.containsKey("forecast") || state.containsKey("ranking"))
      throw Snapshots.invalid("supplied examples cannot contain query decomposition", null);
    List<Map<String,Object>> parts=new ArrayList<>();
    parts.add(state);
    if(state.containsKey("batches"))
      for(Object part:Snapshots.list(state.get("batches"))) parts.add(Snapshots.object(part));
    Map<String,Object> firstTask=null;
    for(Map<String,Object> part:parts) {
      Map<String,Object> payload;
      try { payload=Snapshots.object(Json.read(attachments.get(Snapshots.integer(part.get("payload"))))); }
      catch(Json.JsonException malformed) { throw Snapshots.invalid("invalid request payload JSON", malformed); }
      Map<String,Object> task=Snapshots.object(payload.get("task"));
      long horizon=task.containsKey("num_forecasts") ? Results.exampleCount(task.get("num_forecasts")):1;
      List<?> entities=Snapshots.list(task.get("entity_table_names"));
      if(!facts.problemType().equals(task.get("kind")) || facts.numForecasts()!=horizon
          || entities.isEmpty() || !facts.entityTable().equals(entities.get(0))
          || (firstTask!=null && !firstTask.equals(task)))
        throw Snapshots.invalid("snapshot example metadata disagrees with its request", null);
      firstTask=task;
    }
  }

  /** Framing and JSON shapes only; native RequestState remains the semantic authority. */
  private static void validateStateAttachments(Map<String, Object> state, Map<Integer, byte[]> attachments)
      throws java.io.IOException {
    List<Map<String, Object>> parts = new ArrayList<>(); parts.add(state);
    int decompositions = 0;
    for (String name : List.of("forecast", "batches")) {
      if (state.containsKey(name)) {
        decompositions++;
        for (Object item : Snapshots.list(state.get(name))) parts.add(Snapshots.object(item));
      }
    }
    if (state.containsKey("ranking")) {
      decompositions++;
      Map<String, Object> ranking = Snapshots.object(state.get("ranking"));
      for (Object item : Snapshots.list(ranking.get("parts"))) parts.add(Snapshots.object(item));
    }
    if (decompositions > 1) throw Snapshots.invalid("snapshot contains conflicting request decompositions", null);
    java.util.Set<Integer> used = new java.util.HashSet<>();
    for (Map<String, Object> part : parts) {
      int payload = Snapshots.integer(part.get("payload"));
      byte[] bytes = attachments.get(payload);
      if (bytes == null) throw Snapshots.invalid("snapshot request is missing its payload", null);
      used.add(payload);
      try { Snapshots.object(Json.read(bytes)); }
      catch (Json.JsonException malformed) { throw Snapshots.invalid("invalid request payload JSON", malformed); }
      if (part == state || !state.containsKey("batches")) {
        int query = Snapshots.integer(part.get("query"));
        byte[] text = attachments.get(query);
        if (text == null) throw Snapshots.invalid("snapshot request is missing its query", null);
        used.add(query);
        try { Snapshots.text(Json.read(text)); }
        catch (Json.JsonException malformed) { throw Snapshots.invalid("invalid request query JSON", malformed); }
      }
    }
    if (!used.equals(attachments.keySet())) throw Snapshots.invalid("snapshot has unreferenced request attachments", null);
  }

  /** The schema the request was gathered from. */
  public Schema schema() {
    return schema;
  }

  /** The query the request answers, as the core resolved it. */
  public String query() {
    return query;
  }

  /**
   * Each call's payload as it is sent, as JSON text, in the order the calls are made: without the
   * {@code client_} keys the client keeps beside a payload for itself, as the Python host shows it.
   */
  public List<String> payloads() {
    List<String> texts = new ArrayList<>();
    for (byte[] payload : payloads) {
      texts.add(new String(sent(payload), StandardCharsets.UTF_8));
    }
    return texts;
  }

  /** {@code payload} without its client-only keys; the core's text itself where it has none. */
  private static byte[] sent(byte[] payload) {
    try {
      if (Json.read(payload) instanceof Map<?, ?> envelope
          && envelope.keySet().stream().anyMatch(Request::clientOnly)) {
        Map<Object, Object> kept = new java.util.LinkedHashMap<>(envelope);
        kept.keySet().removeIf(Request::clientOnly);
        return Json.write(kept);
      }
    } catch (Json.JsonException e) {
      return payload;
    }
    return payload;
  }

  private static boolean clientOnly(Object key) {
    return key instanceof String name && name.startsWith("client_");
  }

  /** The table whose entities the query is about. */
  public String entityTable() {
    return direct() ? (String) direct.get("entity_table") : facts.entityTable();
  }

  /** The task the query is, as the core resolved it, when it resolved one. */
  public Optional<String> problemType() {
    return direct() ? Optional.of((String) direct.get("task")) : Optional.ofNullable(facts.problemType());
  }

  /** Original query when this request is decomposed into candidate or forecast questions. */
  public Optional<String> asked() {
    return !direct() && materialized.inParts() ? Optional.of(query) : Optional.empty();
  }

  /** Each independent candidate/forecast request, without sampling again. */
  public Optional<List<Request>> parts() {
    if (direct() || !materialized.inParts()) return Optional.empty();
    List<Request> result = new ArrayList<>();
    for (com.nvidia.sdm.internal.MaterializedRequest part : materialized.questions()) {
      String text = part.query();
      PredictiveQuery asked = question(text);
      Map<String, Object> operation = Map.of("op", "validate_query", "query", 1, "schema", 2,
          "profile", Map.of("name", "RELATIONAL"));
      try (Host.Finished finished = Host.run(operation,
          Map.of(1, Host.attachment(asked.question()), 2, Host.attachment(schema.toHeld())))) {
        Results.Validated validated = (Results.Validated) Results.expect(finished.result(), "validate_query");
        if (!validated.accepted() || validated.query() == null)
          throw new StructuredDataException("core produced an invalid request part", "INTERNAL_ERROR", Map.of(), null);
        Request child = new Request(schema, part, text, validated.query(), inferenceAsked)
            .withQueryOptions(asked)
            .withSanitizationReport(sanitizationReport);
        child.contextReport = contextReport;
        if (!predictionWindows.isEmpty()) {
          child.predictionWindows = List.of(predictionWindows.get(result.size()));
        }
        result.add(child);
      }
    }
    return Optional.of(List.copyOf(result));
  }

  /** Whether the answer is a window rather than a standing value, as Python's attribute. */
  public boolean targetMovesWithTime() {
    return !direct() && facts.windowed();
  }

  /**
   * Whether the request needs a model that reads related tables, as Python's attribute: its
   * context carries related tables, or its schema holds a relationship or more than one table.
   */
  public boolean isRelational() {
    if (direct()) return false;
    if (schema.tables().size() > 1 || !schema.relationships().isEmpty()) {
      return true;
    }
    for (byte[] payload : payloads) {
      try {
        if (Json.read(payload) instanceof Map<?, ?> envelope
            && envelope.get("context") instanceof Map<?, ?> context
            && context.get("related_tables") instanceof Map<?, ?> related
            && !related.isEmpty()) {
          return true;
        }
      } catch (Json.JsonException e) {
        return false;
      }
    }
    return false;
  }

  /** How many rows the model learns the answer from, across every call. */
  public long contextRows() {
    return direct() ? directRows(contextData) : rows("context");
  }

  /** How many rows are asked about, across every call. */
  public long predictRows() {
    return direct() ? directRows(predictData) : rows("predict");
  }

  /** Whether the request is known to ask about no row at all. */
  public boolean nothingToScore() {
    if (direct()) return predictRows() == 0;
    for (byte[] payload : payloads) {
      Long rows = rows(payload, "predict");
      if (rows == null || rows != 0) {
        return false;
      }
    }
    return true;
  }

  private static long directRows(byte[] data) {
    try (org.apache.arrow.vector.ipc.ArrowReader reader =
        com.nvidia.sdm.internal.ArrowData.reader(data, com.nvidia.sdm.internal.ArrowData.allocator())) {
      long rows = 0;
      while (reader.loadNextBatch()) rows += reader.getVectorSchemaRoot().getRowCount();
      return rows;
    } catch (java.io.IOException e) { throw new IllegalStateException(e); }
  }

  private long rows(String half) {
    long total = 0;
    for (byte[] payload : payloads) {
      Long rows = rows(payload, half);
      total += rows == null ? 0 : rows;
    }
    return total;
  }

  /** How many instance rows one payload carries in {@code half}, or null when it cannot say. */
  private static Long rows(byte[] payload, String half) {
    try {
      Object read = Json.read(payload);
      if (read instanceof Map<?, ?> envelope
          && envelope.get(half) instanceof Map<?, ?> part
          && part.get("instance_table") instanceof Map<?, ?> table
          && table.get("rows") instanceof List<?> rows) {
        return (long) rows.size();
      }
    } catch (Json.JsonException e) {
      return null;
    }
    return null;
  }

  List<byte[]> payloadBytes() {
    return payloads;
  }

  List<String> inferenceAsked() {
    return inferenceAsked;
  }

  @Override
  public String toString() {
    return "Request(" + query + ", " + predictRows() + " rows to predict, " + contextRows()
        + " context rows in " + payloads.size() + " call(s))";
  }
}
