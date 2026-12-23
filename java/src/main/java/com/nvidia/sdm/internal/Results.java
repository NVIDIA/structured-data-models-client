// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import com.nvidia.sdm.QueryValidationResult;
import com.nvidia.sdm.QueryValidationResult.Column;
import com.nvidia.sdm.QueryValidationResult.Entity;
import com.nvidia.sdm.QueryValidationResult.Expression;
import com.nvidia.sdm.QueryValidationResult.Window;
import com.nvidia.sdm.StructuredDataException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * The core's results, as this host reads them (the structure design's fix D, rule 10): every
 * result a run finishes with (the contract's {@code OperationResult}) decoded once into the
 * records here, with the same fields as the Python host's ({@code sdm_client._rust.results}); a
 * result of another operation or shape than the contract's is the core's defect, {@code
 * INTERNAL_ERROR}, never read as it is. Not part of the API.
 */
public final class Results {
  private Results() {}

  public interface RequestFacts { String entityTable(); String problemType(); boolean windowed(); long numForecasts(); }
  public record ExampleFacts(String entityTable, String problemType, boolean windowed, long numForecasts) implements RequestFacts {}
  public static ExampleFacts exampleFacts(Object value) {
    if(value==null)return null;
    if (!(value instanceof Map<?, ?> data)) throw invalidExamples();
    String entity=data.get("entity_table") instanceof String e ? e : null;
    String kind=data.get("kind") instanceof String k ? k : null;
    Object window=data.get("windowed");
    long count=exampleCount(data.get("num_forecasts"));
    if(entity==null || entity.isBlank() || kind==null
        || !java.util.Set.of("regression","binary_classification","multiclass_classification","temporal_link_prediction","forecasting").contains(kind)
        || !(window instanceof Boolean temporal)
        || temporal != (kind.equals("forecasting") || kind.equals("temporal_link_prediction"))
        || (!kind.equals("forecasting") && count!=1)) throw invalidExamples();
    return new ExampleFacts(entity,kind,(Boolean)window,count);
  }

  /** Decode an exact positive contract u32, including when reading a saved request. */
  public static long exampleCount(Object value) {
    long count;
    try {
      if(value instanceof Integer n) count=n.longValue();
      else if(value instanceof Long n) count=n;
      else if(value instanceof java.math.BigInteger n) count=n.longValueExact();
      else throw invalidExamples();
    } catch(ArithmeticException error) { throw invalidExamples(); }
    if(count<1 || count>0xffff_ffffL) throw invalidExamples();
    return count;
  }

  private static StructuredDataException invalidExamples() {
    return new StructuredDataException("invalid supplied example metadata", "INVALID_REQUEST", Map.of(), null);
  }

  /**
   * What the core resolved of a query (the contract's {@code QueryFacts}); {@code resultQuery} is
   * what a result says of it (the contract's {@code ResultQuery}), as a plain object.
   */
  public record QueryFacts(
      String entityTable, String problemType, boolean windowed, long numForecasts, String text, boolean compositeEntity,
      Map<String, Object> resultQuery, QueryValidationResult preview) implements RequestFacts {
    /** These facts, saying {@code said} of the query: a saved request's, with its anchor. */
    public QueryFacts saying(Object said) {
      return new QueryFacts(entityTable, problemType, windowed, numForecasts, text, compositeEntity, saidOfQuery(said), preview);
    }

    /** These facts, saying nothing of the query: a request's that materialize did not describe. */
    public QueryFacts unsaid() {
      return new QueryFacts(entityTable, problemType, windowed, numForecasts, text, compositeEntity, null, preview);
    }
  }

  /** One diagnostic and its suggested correction, when available. */
  public record Diagnostic(
      String code, String message, String severity, Map<String, Object> remedy) {}

  /** {@code validate_query}'s result. */
  public record Validated(boolean accepted, List<Diagnostic> diagnostics, QueryFacts query) {}

  /** {@code describe_source}'s result: the attachment of the {@code SourceDescription}. */
  public record Described(int description, List<ViewNote> notes) {}

  /** A view conversion's core-owned sentence, and which table or time it describes. */
  public record ViewNote(
      String sentence, Map<String, Object> fields, String table, String timeColumn) {}

  /** {@code edit_schema}'s result: the attachment of the schema edited. */
  public record Edited(int schema, Map<String, Object> declared) {}

  /** A later call of a request asked in several: its payload's attachment and rows. */
  public record Batch(int payload, long rows) {}

  /** The request state {@code materialize} wrote, its attachments by id. */
  public record State(
      long version, int payload, int query, List<Batch> batches, boolean inParts) {}

  /** {@code materialize}'s result. */
  public record Gathered(State state, QueryFacts query, ExampleFacts examples) {}

  /** {@code predict}'s result. */
  public record Predicted(
      int result,
      String model,
      String requestId,
      int metadata,
      List<String> outputs,
      List<Long> unscoredCandidates) {}

  public record ItemField(String name, String encoding) {}
  public record ItemSegment(int table, List<ItemField> fields) {}
  public record Items(List<ItemSegment> segments) {}

  private static Items items(Map<String, Object> result) {
    List<ItemSegment> segments = new ArrayList<>();
    for (Object value : list(result.get("segments"))) {
      Map<String, Object> segment = map(value);
      List<ItemField> fields = new ArrayList<>();
      java.util.Set<String> names = new java.util.HashSet<>();
      for (Object raw : list(segment.get("fields"))) {
        Map<String, Object> field = map(raw);
        String name = text(field, "name"), encoding = text(field, "encoding");
        if (!names.add(name) || !java.util.Set.of("native", "entity", "value", "mapping", "mappings", "candidate_list", "candidate_rankings").contains(encoding))
          throw new IllegalArgumentException("invalid projected item field");
        fields.add(new ItemField(name, encoding));
      }
      segments.add(new ItemSegment(count(segment, "table"), List.copyOf(fields)));
    }
    if (segments.isEmpty()) throw new IllegalArgumentException("item projection has no segments");
    return new Items(List.copyOf(segments));
  }

  /** Read-only request data attachments; null IDs denote unselected tables. */
  public record Split(Integer instance, List<SplitTable> relatedTables) {}
  public record SplitTable(String name, Integer data) {}

  private static Split split(Map<String, Object> result) {
    List<SplitTable> related = new ArrayList<>();
    for (Object value : list(result.get("related_tables"))) {
      Map<String, Object> table = map(value);
      related.add(new SplitTable(text(table, "name"), table.get("data") == null ? null : count(table, "data")));
    }
    return new Split(result.get("instance") == null ? null : count(result, "instance"), List.copyOf(related));
  }

  /** {@code result}, the result of {@code op}, decoded. */
  public static Object expect(Map<String, Object> result, String op) {
    try {
      if (result == null || !op.equals(result.get("op"))) {
        throw new IllegalArgumentException("another operation than the one started");
      }
      return switch (op) {
        case "result_items" -> items(result);
        case "request_split" -> split(result);
        case "validate_query" -> validated(result);
        case "describe_source" -> described(result);
        case "edit_schema" -> new Edited(count(result, "schema"), map(result.get("declared")));
        case "materialize" -> new Gathered(state(map(result.get("state"))), facts(result.get("query")), exampleFacts(result.get("examples")));
        case "predict" -> predicted(result);
        default -> throw new IllegalArgumentException("an operation this host does not know");
      };
    } catch (IllegalArgumentException | ClassCastException | NullPointerException e) {
      throw new StructuredDataException(
          "the core answered a result this host does not read: " + e.getMessage(),
          "INTERNAL_ERROR",
          Map.of(),
          null);
    }
  }

  private static Described described(Map<String, Object> read) {
    List<ViewNote> notes = new ArrayList<>();
    if (read.get("notes") != null) {
      for (Object item : list(read.get("notes"))) {
        Map<String, Object> note = map(item);
        Map<String, Object> fields = note.get("fields") == null ? Map.of() : map(note.get("fields"));
        notes.add(new ViewNote(text(note, "sentence"), Map.copyOf(fields),
            (String) note.get("table"), (String) note.get("time_column")));
      }
    }
    return new Described(count(read, "description"), List.copyOf(notes));
  }

  private static Validated validated(Map<String, Object> read) {
    List<Diagnostic> diagnostics = new ArrayList<>();
    for (Object item : list(read.get("diagnostics"))) {
      Map<String, Object> each = map(item);
      diagnostics.add(
          new Diagnostic(
              text(each, "code"),
              text(each, "message"),
              text(each, "severity"),
              map(each.get("remedy"))));
    }
    return new Validated(
        Boolean.TRUE.equals(read.get("accepted")), List.copyOf(diagnostics), facts(read.get("query")));
  }

  private static QueryFacts facts(Object value) {
    if (value == null) {
      return null;
    }
    Map<String, Object> read = map(value);
    Map<String, Object> resolved = saidOfQuery(read.get("result_query"));
    long steps = ((Number) read.get("num_forecasts")).longValue();
    return new QueryFacts(
        text(read, "entity_table"),
        (String) read.get("problem_type"),
        Boolean.TRUE.equals(read.get("windowed")),
        steps,
        (String) read.get("text"), Boolean.TRUE.equals(read.get("composite_entity")),
        resolved,
        read.get("preview") == null ? null
            : preview(map(read.get("preview")), text(resolved, "text"), steps));
  }

  private static Column column(Object value) {
    Map<String, Object> source = map(value);
    return new Column(text(source, "table"), text(source, "column"));
  }

  private static int integer(Object value) {
    if (value instanceof Integer number) return number;
    if (value instanceof Long number && number.intValue() == number.longValue()) {
      return number.intValue();
    }
    throw new IllegalArgumentException("expected an integer in the query description");
  }

  private static Expression expression(List<Expression> nodes, Object reference) {
    int index = integer(reference);
    if (index < 0 || index >= nodes.size()) {
      throw new IllegalArgumentException("invalid query expression reference");
    }
    return nodes.get(index);
  }

  private static Expression optionalExpression(List<Expression> nodes, Object reference) {
    return reference == null ? null : expression(nodes, reference);
  }

  private static QueryValidationResult preview(
      Map<String, Object> data, String resolvedText, long steps) {
    List<Expression> nodes = new ArrayList<>();
    for (Object raw : list(data.get("expressions"))) {
      Map<String, Object> node = map(raw);
      Map<String, Object> span = map(node.get("window"));
      Window window = span == null ? null : new Window(
          span.get("start") == null ? null : integer(span.get("start")),
          integer(span.get("end")), text(span, "unit"));
      nodes.add(new Expression(
          text(node, "operation"),
          node.get("column") == null ? null : column(node.get("column")),
          (String) node.get("value"),
          window,
          optionalExpression(nodes, node.get("condition")),
          list(node.get("arguments")).stream().map(i -> expression(nodes, i)).toList(),
          node.get("time_column") == null ? null : column(node.get("time_column"))));
    }
    Entity entity = new Entity(
        list(data.get("columns")).stream().map(Results::column).toList(),
        optionalExpression(nodes, data.get("entity_filter")),
        optionalExpression(nodes, data.get("entity_ids")));
    return new QueryValidationResult(
        true, List.of(), entity, expression(nodes, data.get("target")), resolvedText, steps,
        (String) data.get("top_k"), optionalExpression(nodes, data.get("assuming")));
  }

  /** The contract's {@code ResultQuery}, checked field by field. */
  private static Map<String, Object> saidOfQuery(Object value) {
    if (!(value instanceof Map<?, ?>)) throw new IllegalArgumentException("result_query is not an object");
    Map<String, Object> read = map(value);
    if (!read.keySet().equals(java.util.Set.of("text", "entity", "filters", "window", "on", "anchor_time")))
      throw new IllegalArgumentException("result_query has other fields than a result query's");
    text(read, "text");
    text(read, "entity");
    for (String field : List.of("filters", "on"))
      if (!(read.get(field) instanceof List<?> items) || !items.stream().allMatch(String.class::isInstance))
        throw new IllegalArgumentException(field + " is not a list of text");
    if (!(read.get("window") instanceof List<?> windows) || !windows.stream().allMatch(w -> w instanceof Map<?, ?> each
        && each.keySet().equals(java.util.Set.of("start", "end", "unit"))))
      throw new IllegalArgumentException("window is not a list of windows");
    if (read.get("anchor_time") != null) text(read, "anchor_time");
    return DirectOptions.snapshot(read);
  }

  private static State state(Map<String, Object> read) {
    List<Batch> batches = null;
    if (read.get("batches") != null) {
      batches = new ArrayList<>();
      for (Object item : list(read.get("batches"))) {
        Map<String, Object> each = map(item);
        batches.add(new Batch(count(each, "payload"), ((Number) each.get("rows")).longValue()));
      }
      batches = List.copyOf(batches);
    }
    boolean inParts = read.get("forecast") != null || read.get("ranking") != null;
    return new State(
        ((Number) read.get("version")).longValue(),
        count(read, "payload"),
        count(read, "query"),
        batches,
        inParts);
  }

  private static Predicted predicted(Map<String, Object> read) {
    List<String> outputs = new ArrayList<>();
    for (Object item : list(read.get("outputs"))) {
      outputs.add((String) item);
    }
    List<Long> unscored = new ArrayList<>();
    if (read.get("unscored_candidates") != null) {
      for (Object item : list(read.get("unscored_candidates"))) {
        unscored.add(((Number) item).longValue());
      }
    }
    return new Predicted(
        count(read, "result"),
        text(read, "model"),
        text(read, "request_id"),
        count(read, "metadata"),
        List.copyOf(outputs),
        List.copyOf(unscored));
  }

  @SuppressWarnings("unchecked")
  private static Map<String, Object> map(Object value) {
    return value == null ? null : (Map<String, Object>) value;
  }

  private static List<?> list(Object value) {
    return (List<?>) value;
  }

  private static int count(Map<String, Object> read, String field) {
    return ((Number) read.get(field)).intValue();
  }

  private static String text(Map<String, Object> read, String field) {
    Object value = read.get(field);
    if (!(value instanceof String text)) {
      throw new IllegalArgumentException(field + " is not text");
    }
    return text;
  }
}
