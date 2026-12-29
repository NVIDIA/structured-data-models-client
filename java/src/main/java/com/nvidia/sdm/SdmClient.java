// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.internal.Host;
import com.nvidia.sdm.internal.ArrowTabular;
import com.nvidia.sdm.internal.HttpTransport;
import com.nvidia.sdm.internal.Json;
import com.nvidia.sdm.internal.NativeCore;
import com.nvidia.sdm.internal.RelationalRefusals;
import com.nvidia.sdm.internal.Results;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * A connection to one model endpoint, as Python's {@code SDMClient}: {@link #predict} answers a
 * request the core gathered, on the core, sending the core's call to the endpoint as the bytes it
 * wrote, over {@code java.net.http} (design choice 10, "Model calls"). No request is made until a
 * prediction. Close it, or use it in a try-with-resources.
 *
 * <pre>{@code
 * try (SdmClient client = SdmClient.connect("http://localhost:8000")) {
 * PredictionResult result = client.predict(request, SdmClient.KUMO_RELATIONAL);
 * }
 * }</pre>
 */
public final class SdmClient implements AutoCloseable {
  /** The relational model's id, as Python's {@code KumoRelational} names it. */
  public static final String KUMO_RELATIONAL = "kumo-relational";
  public static final String KUMO_TABULAR = "kumo-tabular";

  private static final SecureRandom IDS = new SecureRandom();

  /** Draft and validate relational PQL using the configured chat model and five calls. */
  public static Text2PqlResult text2pql(String question, Schema schema) {
    return text2pql(question, schema, null, 5);
  }

  /** Supply optional business definitions that the schema cannot express. */
  public static Text2PqlResult text2pql(String question, Schema schema, String context) {
    return text2pql(question, schema, context, 5);
  }

  /**
   * Draft a prediction query without executing it. Only a ready result contains a query.
   * The configured chat service receives the question, definitions, graph metadata and
   * bounded observations of filter columns. Supply only data approved for this service.
   *
   * @param maxSteps maximum chat calls per turn, from 3 through 10
   */
  public static Text2PqlResult text2pql(
      String question, Schema schema, String context, int maxSteps) {
    return new Text2Pql(question, context, maxSteps, List.of(), Text2PqlChat::complete).run(schema);
  }

  private final HttpTransport transport;
  private final DatabricksServing serving;
  private volatile boolean closed;
  private final java.util.Set<FittedModel> sessions = java.util.concurrent.ConcurrentHashMap.newKeySet();

  private SdmClient(HttpTransport transport, DatabricksServing serving) {
    this.transport = transport;
    this.serving = serving;
  }

  /**
   * A client of the endpoint at {@code url}, its base URL (for example {@code
   * http://localhost:8000}).
   *
   * @throws StructuredDataException {@code INVALID_CONFIGURATION} for a URL that is not a base
   * endpoint, or a credential over plaintext HTTP to another host
   */
  public static SdmClient connect(String url) {
    return connect(url, ClientOptions.defaults());
  }

  /** A client of the endpoint at {@code url}, reached as {@code options} say. */
  public static SdmClient connect(String url, ClientOptions options) {
    Objects.requireNonNull(options, "options");
    return new SdmClient(
        new HttpTransport(
            url,
            options.apiKey(),
            options.timeout(),
            options.maxRetries(),
            options.exactUrl(),
            options.bearerToken()),
        null);
  }

  /**
   * A client of a Databricks Model Serving endpoint, as Python's {@code
   * SDMClient.for_databricks_serving}: {@link #predict} works, and the core writes the
   * endpoint's envelope and reads its every answer and failure.
   */
  public static SdmClient forDatabricksServing(DatabricksServing serving) {
    return new SdmClient(null, Objects.requireNonNull(serving, "serving"));
  }

  /** Where this client sends requests: a URL, or {@code databricks-serving:<endpoint>}. */
  public String url() {
    return serving != null ? serving.url() : transport.url();
  }

  /** Model ids advertised by the endpoint, not the SDK's capability registry. */
  public List<String> models() {
    requireOpen();
    if (serving != null) throw new StructuredDataException(
        "Databricks serving does not list models; name the model on predict", "UNSUPPORTED_REQUEST", Map.of(), null);
    try { return transport.models(); }
    catch (HttpTransport.Failed e) { throw discoveryFailure(); }
  }

  /** Whether the endpoint reports readiness. */
  public boolean healthReady() {
    requireOpen();
    try { return serving == null ? transport.healthReady() : serving.healthReady(); }
    catch (HttpTransport.Failed | Host.TransportFailed e) { throw discoveryFailure(); }
    catch (Host.EndpointFailed e) {
      throw new StructuredDataException("serving readiness check failed", "TRANSPORT_ERROR",
          Map.of("status_code", e.status()), null);
    }
  }

  private static StructuredDataException discoveryFailure() {
    return new StructuredDataException("endpoint discovery failed", "TRANSPORT_ERROR", Map.of(), null);
  }

  /**
   * What {@code model} supports, as far as this client knows: the core's table of the models, not
   * the endpoint's answer, as Python's {@code capabilities}.
   *
   * @throws StructuredDataException {@code UNKNOWN_MODEL} for a model the contract does not carry
   */
  @SuppressWarnings("unchecked")
  public ModelCapabilities capabilities(String model) {
    Map<String, Object> table;
    try {
      table = (Map<String, Object>) Json.read(NativeCore.capabilities());
    } catch (Json.JsonException e) {
      throw new StructuredDataException(
          "the core's table of models cannot be read", "INTERNAL_ERROR", Map.of(), null);
    }
    for (Object item : (List<Object>) table.get("models")) {
      Map<String, Object> each = (Map<String, Object>) item;
      if (each.get("model").equals(model)) {
        return new ModelCapabilities(
            (String) each.get("model"),
            (List<String>) each.get("tasks"),
            (List<String>) each.get("outputs"),
            Boolean.TRUE.equals(each.get("single_table")),
            Boolean.TRUE.equals(each.get("multiple_tables")),
            Boolean.TRUE.equals(each.get("relationships")),
            (List<String>) each.get("explanation_formats"),
            Boolean.TRUE.equals(each.get("sessions")),
            (String) each.get("source"));
      }
    }
    throw new StructuredDataException(
        "unknown model " + model, "UNKNOWN_MODEL", Map.of("model", String.valueOf(model)), null);
  }

  /** The answer to {@code request} by {@code model}, with the outputs the model gives by default. */
  public PredictionResult predict(Request request, String model) {
    return predict(request, model, null);
  }

  /**
   * The answer to {@code request} by {@code model}, asking for {@code outputs} (null: what the
   * model gives for this task by default), predicted on the core as Python predicts a request
   * materialized on the core: the core checks the model and the outputs, makes each call the
   * request is asked as, reads each answer and lays out the result.
   *
   * @throws StructuredDataException the core's refusal ({@code UNKNOWN_MODEL}, {@code
   * UNSUPPORTED_REQUEST} naming the rule, {@code INVALID_RESPONSE} for an answer it cannot
   * read), {@code TRANSPORT_ERROR} when the endpoint could not be reached; a {@link
   * ModelEndpointException} when the endpoint refused a call
   */
  public PredictionResult predict(Request request, String model, List<String> outputs) {
    Objects.requireNonNull(request, "request");
    Objects.requireNonNull(model, "model");
    if (closed) {
      throw new StructuredDataException(
          "this client was closed", "INVALID_CONFIGURATION", Map.of(), null);
    }
    if (request.direct()) {
      try (Host.Finished finished = ArrowTabular.run("predict", predictionInput(request, model, outputs),
          Map.of("context", request.contextData(), "predict", request.predictData()), modelCalls(model, false))) {
        return predicted(finished);
      }
    }
    Map<String, Object> operation = new LinkedHashMap<>();
    operation.put("op", "predict");
    operation.put("supports_sessions", servesSessions());
    operation.put("state", request.materialized().predictionState(SdmClient::requestId));
    operation.put("model", model); operation.put("request_id", requestId());
    operation.put("outputs", outputs == null ? List.of() : List.copyOf(outputs));
    operation.put("default_outputs", outputs == null);
    operation.put("inference_asked", request.inferenceAsked());
    if (serving != null) operation.put("model_endpoint", serving.modelEndpoint());
    try (Host.Finished finished = Host.run(operation, request.materialized().attachments(),
        new Host.Call(null, modelCalls(model, false), request.materialized().held()))) {
      Results.Predicted value = (Results.Predicted) Results.expect(finished.result(), "predict");
      return new PredictionResult(value.model(), value.requestId(),
          withQuery(read(finished.bytes(value.metadata())), request.resultQuery()), value.outputs(),
          finished.arrow(value.result()), request.materialized().candidates(value.unscoredCandidates()),
          request.materialized().candidateValues());
    }
  }

  /** {@code metadata} saying what its query was ({@code query}), where the core did not say it itself. */
  private static Object withQuery(Object metadata, Map<String, Object> query) {
    if (query == null) return metadata;
    Map<String, Object> said = new LinkedHashMap<>();
    if (metadata instanceof Map<?, ?> read) read.forEach((name, value) -> said.put((String) name, value));
    said.putIfAbsent("query", query);
    return said;
  }

  /** Score a ranking with at most 200 distinct candidates and a five-minute budget. */
  public PredictionResult predictCandidates(PredictiveQuery query, Schema schema, MaterializeOptions options) {
    return predictCandidates(query, schema, options, 200, java.time.Duration.ofMinutes(5), null);
  }

  /**
   * Score candidates one at a time using the existing binary model and sampling rules.
   * For unranked temporal LIST_DISTINCT, threshold selects labels independently and inclusively.
   * Threshold results retain every score; rankings retain the best k. Unscorable values stay unknown.
   * Each scorable value costs one model call. The scoring budget is checked before and after
   * each candidate materialization and model call, and after result assembly. Queue waits and
   * initial schema preparation are excluded. Materialization can finish several reads between
   * checks; blocking I/O retains its source/client timeout. Failures throw rather
   * than returning incomplete predictions. Choose a threshold using historical validation.
   */
  public PredictionResult predictCandidates(PredictiveQuery query, Schema schema, MaterializeOptions options,
      int maxCandidates, java.time.Duration timeLimit, Double threshold) {
    requireOpen();
    Objects.requireNonNull(query, "query"); Objects.requireNonNull(schema, "schema");
    Objects.requireNonNull(options, "options"); Objects.requireNonNull(timeLimit, "timeLimit");
    if (maxCandidates < 1 || maxCandidates > 5000 || timeLimit.isNegative() || timeLimit.isZero()
        || timeLimit.compareTo(java.time.Duration.ofDays(1)) > 0
        || (threshold != null && (!Double.isFinite(threshold) || threshold < 0 || threshold > 1)))
      throw new StructuredDataException("Use 1 to 5000 candidates, a positive time budget of at most one day, and a threshold between 0 and 1.",
          "INVALID_REQUEST", Map.of(), null);
    if (options.indices() == null || options.candidates() == null)
      throw new StructuredDataException("Supply indices and candidates for candidate prediction", "INVALID_REQUEST", Map.of(), null);
    if (options.model() != null && !KUMO_RELATIONAL.equals(options.model()))
      throw new StructuredDataException("Candidate prediction requires kumo-relational", "INVALID_REQUEST", Map.of(), null);
    Map<String, Object> scoring = new LinkedHashMap<>();
    scoring.put("model", KUMO_RELATIONAL); scoring.put("request_id", requestId());
    scoring.put("max_candidates", maxCandidates);
    scoring.put("time_limit_ms", Math.max(1, (timeLimit.toNanos() + 999999) / 1000000));
    scoring.put("threshold", threshold == null ? null : Map.of("t", "f64", "v", threshold.toString()));
    scoring.put("model_endpoint", serving == null ? null : serving.modelEndpoint());
    try {
      if (!schema.data().isEmpty()) {
        try (RelationalMaterializer materializer = new RelationalMaterializer(schema);
            Host.Finished finished = materializer.gather(query, options, scoring, modelCalls(KUMO_RELATIONAL, false))) {
          return candidateResult(finished, options.candidates());
        }
      }
      try (Host.Finished finished = query.gatherSource(schema, options, scoring, modelCalls(KUMO_RELATIONAL, false))) {
        return candidateResult(finished, options.candidates());
      }
    } catch (StructuredDataException error) {
      Map<String, Object> details = new LinkedHashMap<>(error.details());
      if (!details.containsKey("candidate") && !details.containsKey("candidates")) throw error;
      if (details.get("candidate") instanceof Number at)
        details.put("candidate", options.candidates().get(at.intValue()));
      if (details.get("candidates") instanceof List<?> positions)
        details.put("candidates", positions.stream()
            .map(at -> options.candidates().get(((Number) at).intValue())).toList());
      throw new StructuredDataException(error.getMessage(), error.code(), details,
          error.kind(), error.retryable(), error.reason().orElse(null), error);
    }
  }

  private PredictionResult candidateResult(Host.Finished finished, List<Object> candidates) {
    Results.Predicted value = (Results.Predicted) Results.expect(finished.result(), "predict");
    Map<Long, Object> originals = new LinkedHashMap<>();
    for (int i = 0; i < candidates.size(); i++) originals.put((long) i, candidates.get(i));
    return new PredictionResult(value.model(), value.requestId(), read(finished.bytes(value.metadata())),
        value.outputs(), finished.arrow(value.result()),
        value.unscoredCandidates().stream().map(i -> candidates.get(Math.toIntExact(i))).toList(), originals);
  }

  Map<String, Object> predictionInput(Request request, String model, List<String> outputs) {
    Map<String, Object> value = new LinkedHashMap<>();
    value.put("request", request.directInput()); value.put("model", model);
    value.put("outputs", outputs); value.put("request_id", requestId());
    value.put("endpoint", serving == null ? null : serving.modelEndpoint());
    return value;
  }

  void requireOpen() {
    if (closed) throw new StructuredDataException("this client was closed", "INVALID_CONFIGURATION", Map.of(), null);
  }

  /** Whether the endpoint can pin a context: not a serving endpoint, nor an exact predictions URL. */
  private boolean servesSessions() {
    return serving == null && transport.servesSessions();
  }

  Host.Model tabularTransport() {
    return modelCalls(null, false);
  }

  /**
   * The core's model calls through the transport. A refusal of a call to {@code model} (null: none
   * named) is explained as Python's adapter for that model explains it: a prediction's, and with
   * {@code creation} a session's creation, as Python's sessions of a fit explain it.
   */
  Host.Model modelCalls(String model, boolean creation) {
    return new Host.Model() {
      public byte[] call(byte[] body) throws Host.TransportFailed, Host.Refused, Host.EndpointFailed {
        return SdmClient.this.call(model, body);
      }
      public byte[] call(Object endpoint, byte[] body) throws Host.TransportFailed, Host.Refused, Host.EndpointFailed {
        requireOpen();
        if ("predict".equals(endpoint)) return call(body);
        if (!servesSessions()) throw new StructuredDataException("this transport does not support sessions",
            "SESSIONS_UNSUPPORTED", Map.of(), null);
        try { return transport.call(endpoint, body); }
        catch (HttpTransport.Failed e) { throw new Host.TransportFailed(); }
        catch (ModelEndpointException e) {
          ModelEndpointException said =
              creation && "create_session".equals(endpoint) ? explained(model, e, body, body.length) : e;
          throw new Host.Refused(said::with, said.status());
        }
      }
    };
  }

  /**
   * {@code refused}, saying more where {@code model} is Kumo Relational, as Python's relational
   * adapter does: what a request refused for its size held, or the keys and features over a
   * cardinality limit, read from the request's {@code body}; {@code sent} the bytes the transport
   * sent, which posts the body as it is.
   */
  static ModelEndpointException explained(String model, ModelEndpointException refused, byte[] body, long sent) {
    if (!KUMO_RELATIONAL.equals(model)) return refused;
    return RelationalRefusals.explained(refused.status(), refused.code(), refused.getMessage(), body, sent)
        .map(refused::reworded)
        .orElse(refused);
  }

  static PredictionResult predicted(Host.Finished finished) {
    Results.Predicted value = (Results.Predicted) Results.expect(finished.result(), "predict");
    return new PredictionResult(value.model(), value.requestId(), read(finished.bytes(value.metadata())),
        value.outputs(), finished.arrow(value.result()));
  }

  /** Upload examples once for repeated predictions. This does not train the model. */
  public FittedModel fit(Request request, String model) { return fit(request, model, List.of()); }

  /** Upload examples, excluding these entity keys from the pinned context. */
  public FittedModel fit(Request request, String model, List<?> holdout) {
    return fit(request, model, holdout, null);
  }

  /** Upload examples with the requested outputs retained for subsequent session predictions. */
  public synchronized FittedModel fit(Request request, String model, List<?> holdout, List<String> outputs) {
    requireOpen();
    Objects.requireNonNull(request, "request");
    Objects.requireNonNull(model, "model");
    Objects.requireNonNull(holdout, "holdout");
    if (!servesSessions()) throw new StructuredDataException("this transport does not support sessions",
        "SESSIONS_UNSUPPORTED", Map.of(), null);
    if (!request.direct()) {
      FittedModel fitted = RelationalSessions.fit(this, request, model, holdout, outputs);
      sessions.add(fitted);
      return fitted;
    }
    List<Object> keys = new ArrayList<>();
    for (Object key : holdout) {
      Map<String, Object> part = ArrowTabular.key(key);
      keys.add(List.of(part));
    }
    Map<String, Object> input = Map.of("prediction", predictionInput(request, model, outputs),
        "holdout", Map.of("rows", keys));
    try (Host.Finished finished = ArrowTabular.run("fit", input,
        Map.of("context", request.contextData(), "predict", request.predictData()), tabularTransport())) {
      FittedModel fitted = new FittedModel(this, ArrowTabular.value(finished));
      sessions.add(fitted);
      return fitted;
    }
  }

  /**
   * One call of the core's to {@code model}, through the transport, its refusal explained and kept
   * for the run's end; to a serving endpoint, its failure handed to the core, which names it.
   */
  private byte[] call(String model, byte[] body)
      throws Host.TransportFailed, Host.Refused, Host.EndpointFailed {
    if (serving != null) {
      return serving.post(body);
    }
    try {
      return transport.predict(body);
    } catch (HttpTransport.Failed failed) {
      throw new Host.TransportFailed();
    } catch (ModelEndpointException refused) {
      ModelEndpointException said = explained(model, refused, body, body.length);
      throw new Host.Refused(said::with, said.status());
    }
  }

  /** A call's id, as the adapter draws one: {@code sdm-} and twelve hexadecimal digits. */
  static String requestId() {
    byte[] random = new byte[6];
    IDS.nextBytes(random);
    return "sdm-" + HexFormat.of().formatHex(random);
  }

  private static Object read(byte[] json) {
    try {
      return Json.read(json);
    } catch (Json.JsonException e) {
      throw new StructuredDataException(
          "the core answered JSON this host cannot read", "INTERNAL_ERROR", Map.of(), null);
    }
  }

  /** Closes the client; a later prediction is refused. */
  @Override
  public synchronized void close() {
    if (closed) return;
    RuntimeException failure = null;
    try {
      for (FittedModel session : List.copyOf(sessions)) {
        try { session.close(); } catch (RuntimeException error) {
          if (failure == null) failure = error; else failure.addSuppressed(error);
        }
      }
    } finally { closed = true; sessions.clear(); }
    if (failure != null) throw failure;
  }

  void released(FittedModel session) { sessions.remove(session); }

  @Override
  public String toString() {
    return "SdmClient(" + url() + ")";
  }
}
