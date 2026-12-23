// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.internal.Profile;
import com.nvidia.sdm.internal.QueryValidation;
import com.nvidia.sdm.internal.Results;
import com.nvidia.sdm.internal.Wording;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.complex.StructVector;
import org.apache.arrow.vector.table.Table;
import org.apache.arrow.vector.util.Text;

/**
 * One accuracy report's steps, as Python's {@code _HeldBack}: draw rows with a known answer, gather
 * and predict them with their answers hidden, and compare.
 */
final class HeldBack {
  private final PredictiveQuery query;
  private final SdmClient client;
  private final Schema schema;
  private final AccuracyOptions options;

  HeldBack(PredictiveQuery query, SdmClient client, Schema schema, AccuracyOptions options) {
    this.query = query;
    this.client = client;
    this.schema = schema;
    this.options = options;
  }

  /** The rows drawn: each entity, its anchor and its known answer. */
  private record Drawn(List<Object> ids, List<Object> answers, LocalDateTime anchor) {}

  /** What the core says of a request left with no context row: its sentences no_context_rows and direct_empty. */
  private static final List<String> NO_CONTEXT = List.of("no_context_rows", "direct_empty").stream()
      .map(sentence -> Wording.said(Map.of("sentence", sentence, "fields", Map.of()))).toList();

  AccuracyReport report() {
    boolean windowed = windowed();
    Drawn drawn = draw(windowed);
    Request request;
    try {
      request = query.materialize(schema, options.materialize().forRows(
          options.model(), drawn.ids(), windowed ? drawn.anchor() : null));
    } catch (StructuredDataException error) {
      if (windowed || !NO_CONTEXT.contains(error.getMessage())) throw error;
      throw tooMany(options.heldBack(), drawn.ids().size());
    }
    PredictionResult result = client.predict(request, options.model());
    Map<Object, Object> predicted = new LinkedHashMap<>();
    for (PredictionItem item : result.items()) predicted.put(item.id(), item.prediction());
    List<AccuracyReport.Row> rows = new ArrayList<>();
    for (int at = 0; at < drawn.ids().size(); at++) {
      Object id = drawn.ids().get(at);
      rows.add(new AccuracyReport.Row(id, drawn.answers().get(at), predicted.get(id)));
    }
    boolean number = "regression".equals(request.taskKind());
    // A gathered request is one call per payload; one built from frames, the Tabular route's, is one call.
    int calls = request.payloadBytes().size();
    return new AccuracyReport(number ? meanAbsoluteError(rows) : shareCorrect(rows),
        number ? AccuracyReport.MEAN_ABSOLUTE_ERROR : AccuracyReport.SHARE_CORRECT, rows.size(),
        windowed ? drawn.anchor() : null, calls == 0 ? 1 : calls, rows);
  }

  /** Why a forecast or a ranking is refused: a part of the query the report does not serve. */
  private static final String UNSUPPORTED_THEME = "unsupported_theme";

  /**
   * Whether the query counts a window; a forecast or a ranking is refused here, before any source
   * is read. A query the core refuses is left to the draw, which refuses it in its own words.
   */
  private boolean windowed() {
    Results.QueryFacts facts = QueryValidation.facts(query.text(), schema.toHeld(), Profile.RELATIONAL);
    if (facts == null) return false;
    if ("rank".equals(facts.problemType())) {
      throw new StructuredDataException("accuracy_report does not score a ranking: it compares one known "
          + "answer per held-back row, and a ranking has no such answer to compare",
          "UNSUPPORTED_REQUEST", Map.of(), null, false, UNSUPPORTED_THEME, null);
    }
    if ("forecast".equals(facts.problemType()) || facts.numForecasts() > 1) {
      throw new StructuredDataException("accuracy_report does not score a forecast: it compares one known "
          + "answer per held-back row at one past date, and a forecast answers several periods",
          "UNSUPPORTED_REQUEST", Map.of(), null, false, UNSUPPORTED_THEME, null);
    }
    return facts.windowed() || hasWindow(facts.preview().entity().condition());
  }

  private static boolean hasWindow(QueryValidationResult.Expression expression) {
    return expression != null && (expression.window() != null || hasWindow(expression.condition())
        || expression.arguments().stream().anyMatch(HeldBack::hasWindow));
  }

  /** The held-back rows: a sample of those with a known answer, drawn by the query's labels. */
  private Drawn draw(boolean windowed) {
    LabelsOptions.Builder labels = LabelsOptions.builder(options.heldBack()).randomSeed(options.randomSeed());
    if (windowed) labels.accuracyCoverage(options.materialize().options().get("data_coverage"));
    if (options.anchorTime() != null) labels.anchorTime(options.anchorTime());
    List<Object> ids = new ArrayList<>();
    List<Object> answers = new ArrayList<>();
    LocalDateTime anchor = null;
    try (Table table = query.labels(schema, labels.build());
        FieldVector entities = table.getVectorCopy("ENTITY");
        FieldVector anchors = table.getVectorCopy("ANCHOR_TIMESTAMP");
        FieldVector targets = table.getVectorCopy("TARGET")) {
      int rows = Math.toIntExact(table.getRowCount());
      for (int row = 0; row < rows; row++) {
        ids.add(entityId(entities, row));
        answers.add(plain(targets.getObject(row)));
        if (row == 0) anchor = (LocalDateTime) anchors.getObject(row);
      }
    }
    if (ids.isEmpty()) {
      throw new StructuredDataException("no row of this query has a known answer, so none can be held back",
          "INVALID_REQUEST", Map.of(), null);
    }
    return new Drawn(ids, answers, anchor);
  }

  private static Object entityId(FieldVector entities, int row) {
    if (entities instanceof StructVector tuple) {
      return tuple.getChildrenFromFields().stream().map(part -> plain(part.getObject(row))).toList();
    }
    return plain(entities.getObject(row));
  }

  /** A value read from Arrow as plain Java: text as a {@code String}. */
  private static Object plain(Object value) {
    return value instanceof Text text ? text.toString() : value;
  }

  /**
   * The refusal of a {@code heldBack} that leaves the model no row with a known answer to learn
   * from. {@code drawn} short of {@code heldBack} is every such row, so their number is known.
   */
  private static StructuredDataException tooMany(int heldBack, int drawn) {
    String known = drawn < heldBack
        ? "; " + drawn + " rows have a known answer, so hold back fewer than " + drawn : "";
    Map<String, Object> details = new LinkedHashMap<>();
    details.put("field", "held_back");
    details.put("held_back", heldBack);
    details.put("known", drawn < heldBack ? drawn : null);
    return new StructuredDataException("holding back " + heldBack + " rows leaves no row with a known answer "
        + "for the model to learn from: pass a smaller held_back" + known, "INVALID_REQUEST", details, null);
  }

  /** The mean absolute error of the predictions; NaN where a prediction is missing. */
  private static double meanAbsoluteError(List<AccuracyReport.Row> rows) {
    double total = 0;
    for (AccuracyReport.Row row : rows) {
      if (!(row.predicted() instanceof Number predicted)) return Double.NaN;
      total += Math.abs(predicted.doubleValue() - ((Number) row.actual()).doubleValue());
    }
    return total / rows.size();
  }

  /** The share of rows whose prediction names the answer's class; a missing prediction is wrong. */
  private static double shareCorrect(List<AccuracyReport.Row> rows) {
    long right = rows.stream()
        .filter(row -> row.predicted() != null && className(row.predicted()).equals(className(row.actual())))
        .count();
    return (double) right / rows.size();
  }

  /** The class {@code value} names, as a request writes its classes: a yes or no as true or false. */
  private static String className(Object value) {
    if (value instanceof Boolean yes) return yes ? "true" : "false";
    String text = Objects.toString(value);
    return text.equalsIgnoreCase("true") || text.equalsIgnoreCase("false") ? text.toLowerCase(java.util.Locale.ROOT) : text;
  }
}
