// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.internal.ArrowData;
import com.nvidia.sdm.internal.ArrowTabular;
import com.nvidia.sdm.internal.Host;
import com.nvidia.sdm.internal.Indices;
import com.nvidia.sdm.internal.Json;
import com.nvidia.sdm.internal.ReadTables;
import com.nvidia.sdm.internal.Results;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.util.Text;

/**
 * A Tabular request over one table left in its source, as Python's {@code from_source} gathers
 * it: the core looks the rows to score up by key and has the source filter and reduce the
 * context, and the rows that arrive are then asked as an in-memory table's are. Not part of the
 * API.
 */
final class TabularSource {
  private static final String KEEP_ONE_TABLE =
      "keep one table with Schema.fromSource(schema.source(),"
          + " FromSourceOptions.builder().table(name, schema.table(name).sourceName()).build())";

  private TabularSource() {}

  /**
   * The request for {@code indices}, or for the rows of {@code predict} when it is given, over
   * {@code schema}'s one table.
   */
  static Request gather(
      PredictiveQuery query,
      Schema schema,
      List<Object> indices,
      org.apache.arrow.vector.table.Table predict,
      MaterializeOptions options) {
    SourceRun chosen = SourceRun.of(schema.source());
    if (chosen.chosen().readsSemanticModel() && schema.tables().size() != 1) {
      throw new StructuredDataException(
          "this semantic model gives " + schema.tables().size() + " tables and how they join,"
              + " which the relational model reads, and the tabular model reads one table. Use"
              + " kumo-relational with indices, or "
              + KEEP_ONE_TABLE,
          "INVALID_REQUEST",
          Map.of(),
          null);
    }
    if (schema.tables().size() != 1) {
      throw new StructuredDataException(
          "Tabular needs one table; choose kumo-relational with indices for related tables, or "
              + KEEP_ONE_TABLE,
          "INVALID_REQUEST",
          Map.of(),
          null);
    }
    if (indices != null && indices.stream().anyMatch(Objects::isNull)) {
      throw new StructuredDataException(
          "missing entity keys cannot be requested", "INVALID_REQUEST", Map.of(), null);
    }
    if (options.task() != null && !List.of("classification", "regression").contains(options.task())) {
      throw new StructuredDataException(
          "target is not supported by Tabular", "INVALID_REQUEST", Map.of(), null);
    }
    String entity = predict == null ? null : column(query.text(), schema, "entity");
    if (predict != null && entity == null) {
      throw new StructuredDataException(
          "PQL is not valid for this table and Tabular model", "INVALID_REQUEST", Map.of(), null);
    }
    byte[] ids = predict == null ? null : ids(predict, entity);
    if (predict != null && ids == null) {
      throw new StructuredDataException("entity column absent", "INVALID_REQUEST", Map.of(), null);
    }
    List<Object> keys = indices != null ? indices : keys(ids);
    Map<String, Object> call = new LinkedHashMap<>();
    call.put("query", query.text());
    call.put("supplied", predict != null);
    call.put("num_context_samples", options.numContextSamples());
    Map<String, Object> operation = new LinkedHashMap<>();
    operation.put("op", "tabular_source");
    operation.put("provider", chosen.choice());
    operation.put("schema", 1);
    operation.put("input", 2);
    Map<Integer, Object> attachments = new LinkedHashMap<>();
    attachments.put(1, Host.attachment(schema.toHeld()));
    attachments.put(2, Host.attachment(call));
    if (keys.stream().anyMatch(Objects::nonNull)) {
      operation.put("scored", 3);
      attachments.put(
          3,
          ids != null
              ? ArrowData.reader(ids, ArrowData.allocator())
              : Indices.column(keys, ArrowData.allocator()));
    }
    try (Host.Finished finished =
        Host.run(operation, attachments, new Host.Call(chosen.provider(), null, chosen.held()))) {
      Map<String, Object> found = finished.result();
      Table table = schema.tables().get(0);
      if ("missing".equals(found.get("kind"))) {
        throw new StructuredDataException(
            "requested entity keys are not present", "INVALID_REQUEST", Map.of(), null);
      }
      if ("repeated".equals(found.get("kind"))) {
        throw repeated(table.name(), keys, (List<?>) found.get("positions"));
      }
      String target = column(query.text(), schema, "target");
      try (org.apache.arrow.vector.table.Table context = rows(finished, found.get("context"));
          org.apache.arrow.vector.table.Table scored = rows(finished, found.get("scored"));
          org.apache.arrow.vector.table.Table none = without(context, 0, target);
          org.apache.arrow.vector.table.Table asked =
              predict != null || scored == null
                  ? null
                  : without(scored, Math.toIntExact(scored.getRowCount()), target)) {
        Schema typed = Schema.fromData(Map.of(table.name(), context));
        Request laid =
            query.inMemory(
                said(table, typed, context.getRowCount()),
                typed.data().get(table.name()),
                null,
                none,
                options);
        return predict == null && asked == null
            ? laid
            : laid.scoring(ArrowTabular.snapshot(predict != null ? predict : asked));
      }
    } catch (IOException error) {
      throw new StructuredDataException(
          "could not read the rows of the source", "INTERNAL_ERROR", Map.of(), error);
    }
  }

  /**
   * The column {@code text} names over {@code schema} as its {@code role}, the entity or the
   * target, or none when it resolves to none.
   */
  private static String column(String text, Schema schema, String role) {
    Map<String, Object> operation =
        Map.of("op", "validate_query", "query", 1, "schema", 2, "profile", Map.of("name", "TABULAR"));
    try (Host.Finished finished =
        Host.run(
            operation,
            Map.of(1, Host.attachment(text), 2, Host.attachment(schema.queryShape())))) {
      return finished.result().get("query") instanceof Map<?, ?> facts
              && facts.get("columns") instanceof Map<?, ?> columns
              && columns.get(role) instanceof Map<?, ?> named
          ? (String) named.get("column")
          : null;
    }
  }

  /**
   * The {@code entity} column of {@code predict} alone, in the type it is held in, so the core
   * compares each id by its value, or none when {@code predict} has no such column.
   */
  private static byte[] ids(org.apache.arrow.vector.table.Table predict, String entity) {
    for (int at = 0; at < predict.getVectorCount(); at++) {
      if (!predict.getSchema().getFields().get(at).getName().equals(entity)) continue;
      try (FieldVector column = predict.getVectorCopy(at);
          org.apache.arrow.vector.table.Table alone =
              new org.apache.arrow.vector.table.Table(
                  List.of(column), column.getValueCount(), predict.getDictionaryProvider())) {
        return ArrowTabular.snapshot(alone);
      }
    }
    return null;
  }

  /** The id each row of {@code ids} holds, null where it has none, to name one in a refusal. */
  private static List<Object> keys(byte[] ids) {
    List<Object> keys = new ArrayList<>();
    if (ids == null) return keys;
    try (org.apache.arrow.vector.table.Table plain =
            ReadTables.collect(
                ArrowData.reader(ids, ArrowData.allocator()), ArrowData.allocator())) {
      for (long row = 0; row < plain.getRowCount(); row++) keys.add(null);
      for (int at = 0; at < plain.getVectorCount(); at++) {
        try (FieldVector column = plain.getVectorCopy(at)) {
          for (int row = 0; row < column.getValueCount(); row++) {
            Object value = column.getObject(row);
            if (value != null) keys.set(row, value instanceof Text text ? text.toString() : value);
          }
        }
      }
    } catch (IOException error) {
      throw new StructuredDataException(
          "Arrow table cannot be imported", "INVALID_REQUEST", Map.of(), error);
    }
    return keys;
  }

  private static StructuredDataException repeated(String table, List<Object> keys, List<?> positions) {
    List<Object> values = new ArrayList<>(new LinkedHashSet<>(
        positions.stream().map(at -> keys.get(((Number) at).intValue())).toList()));
    List<Object> shown = values.subList(0, Math.min(10, values.size()));
    return new StructuredDataException(
        values.size() + " of the rows to score have a key that more than one row of " + table
            + " holds: " + shown + (shown.size() == values.size() ? "" : ", ...")
            + ". A row is scored and left out of the context by its key, so keep one row per value,"
            + " or key the table on a column that identifies a row",
        "INVALID_REQUEST",
        Map.of(),
        null);
  }

  /** The Arrow attachment {@code id} names as an owned table, or none for no attachment. */
  private static org.apache.arrow.vector.table.Table rows(Host.Finished finished, Object id)
      throws IOException {
    return id == null
        ? null
        : ReadTables.collect(
            finished.arrowReader(((Number) id).intValue(), ArrowData.allocator()),
            ArrowData.allocator());
  }

  /**
   * The first {@code count} of the rows the core looked up, one for each index asked, in the order
   * asked, without {@code target}: the rows to score, as a caller's own table of them is. No index
   * asked is no row of the context's columns.
   */
  private static org.apache.arrow.vector.table.Table without(
      org.apache.arrow.vector.table.Table rows, int count, String target) {
    List<FieldVector> vectors = new ArrayList<>();
    try {
      for (int at = 0; at < rows.getVectorCount(); at++) {
        if (!rows.getSchema().getFields().get(at).getName().equals(target)) {
          FieldVector kept = rows.getVectorCopy(at);
          kept.setValueCount(count);
          vectors.add(kept);
        }
      }
      return new org.apache.arrow.vector.table.Table(vectors, count);
    } finally {
      vectors.forEach(FieldVector::close);
    }
  }

  /**
   * What {@code typed}, which {@code Schema.fromData} read of the rows gathered, holds, with each
   * column meaning what {@code table}, left in its source, says it means. The key is the source's:
   * the rows are a sample, so the core is told they hold it once and does not count them again. A
   * column the rows read as their key stops meaning an id once the key is the source's, so what it
   * means is said again. The time columns are the source's too, not the ones the rows read as
   * theirs, and the time column is said after what each column means, since a column said to be
   * a timestamp becomes the time column of a table that has none.
   */
  private static Map<String, Object> said(Table table, Schema typed, long rows) {
    String name = table.name();
    List<String> key = table.primaryKey();
    List<String> read = typed.table(name).primaryKey();
    Map<String, Object> held = typed.toHeld();
    if (!read.equals(key)) {
      held = edited(held, name, rows, "primary_key", "key", key.isEmpty() ? null : key);
    }
    for (Column column : table.columns()) {
      for (Column inferred : typed.table(name).columns()) {
        if (inferred.name().equals(column.name())
            && !key.contains(column.name())
            && column.stype() != null
            && (read.contains(column.name())
                || !Objects.equals(inferred.stype(), column.stype()))) {
          held = edited(held, name, rows, "stype", "stype", column.stype(), column.name());
        }
      }
    }
    held = edited(held, name, rows, "time_column", "column", table.timeColumn().orElse(null));
    if (!typed.table(name).endTimeColumn().equals(table.endTimeColumn())) {
      held =
          edited(held, name, rows, "end_time_column", "column", table.endTimeColumn().orElse(null));
    }
    return held;
  }

  /** {@code held} after one edit of {@code table}, made by the core as an in-memory schema's is. */
  @SuppressWarnings("unchecked")
  private static Map<String, Object> edited(
      Map<String, Object> held, String table, long rows, String kind, String field, Object value,
      String... column) {
    Map<String, Object> edit = new LinkedHashMap<>();
    edit.put("edit", kind);
    edit.put("table", table);
    if (column.length > 0) edit.put("column", column[0]);
    edit.put(field, FromSourceOptions.given(value));
    Map<String, Object> count = new LinkedHashMap<>();
    count.put("rows", rows);
    count.put("distinct", rows);
    count.put("missing", 0);
    count.put("missing_columns", List.of());
    count.put("example", null);
    Map<String, Object> operation = Map.of("op", "edit_schema", "schema", 1, "edit", 2, "context", 3);
    Map<Integer, Object> attachments =
        Map.of(
            1, Host.attachment(held),
            2, Host.attachment(edit),
            3, Host.attachment(Map.of("kind", "frames", "key_counts", Map.of(table, count))));
    try (Host.Finished finished = Host.run(operation, attachments)) {
      Results.Edited made = (Results.Edited) Results.expect(finished.result(), "edit_schema");
      return (Map<String, Object>) Json.read(finished.bytes(made.schema()));
    } catch (Json.JsonException error) {
      throw new StructuredDataException(
          "the core's schema is not JSON", "INTERNAL_ERROR", Map.of(), error);
    }
  }
}
