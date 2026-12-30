// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.internal.ArrowData;
import com.nvidia.sdm.internal.HostProviders;
import com.nvidia.sdm.internal.PythonText;
import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import com.nvidia.sdm.provider.OptionalRequest;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.time.Instant;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.LocalTime;
import java.time.ZoneId;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.apache.arrow.vector.BaseIntVector;
import org.apache.arrow.vector.DateDayVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.FloatingPointVector;
import org.apache.arrow.vector.UInt1Vector;
import org.apache.arrow.vector.UInt4Vector;
import org.apache.arrow.vector.UInt8Vector;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.util.Text;

/** Bounded observations of one approved column. An empty sample cannot establish absence. */
final class Text2PqlExplore {
  private Text2PqlExplore() {}

  private static final int PREVIEW = 256;
  private static final int SEARCH = 4096;
  private static final int BYTES = 256 * 1024;

  static Map<String, Object> explore(Schema schema, String table, String column, String equals) {
    Table selected = schema.table(table);
    Column field = selected.column(column);
    Object role = schema.approvedRoles().get(table) instanceof Map<?, ?> roles
        ? roles.get(column) : null;
    Source source = schema.source();
    int limit = equals == null ? PREVIEW : SEARCH;
    long budget = BYTES;
    try {
      // A matching-only grant never permits disclosing a key's raw values to the model.
      if (role != null && !"feature".equals(role)) throw new IllegalArgumentException();
      var allocator = ArrowData.allocator();
      ArrowReader rows;
      if (source == null) {
        rows = new ArrowStreamReader(new ByteArrayInputStream(schema.data().get(table)), allocator);
      } else {
        var caps = source.capabilities();
        // Only the engine can resolve a semantic model's current projections and row filters.
        if (caps.semanticModel().isPresent() || !selected.calculatedColumns().isEmpty()
            || field.source() == null) throw new IllegalArgumentException();
        var labels = source.columnSensitivity();
        Schema.checkSensitivity(labels);
        var tags = labels.getOrDefault(selected.sourceName(), Map.of());
        if (tags.containsValue("secret") || (tags.containsKey(column) && !"feature".equals(role)))
          throw new IllegalArgumentException();
        if (caps.fallback().isPresent()) {
          var fallback = caps.fallback().get();
          limit = (int) Math.min(limit, fallback.maxRows());
          budget = Math.min(budget, fallback.maxBytes());
        }
        var request = request(selected, field, equals, caps, limit);
        rows = source.answer(request, Optional.empty(), allocator);
      }
      try (rows) {
        return sample(rows, table, column, equals, source != null, "feature".equals(role), limit, budget);
      }
    } catch (Exception failure) {
      if (failure instanceof InterruptedException) Thread.currentThread().interrupt();
      // Driver errors and malformed replies can contain the actual data.
      throw new StructuredDataException("Column preview unavailable", "PROVIDER_ERROR", Map.of(), null);
    }
  }

  private static DataRequest request(Table table, Column column, String equals,
      Capabilities caps, int limit) {
    // Decode the stored relation with the SDK, preserving any projections or mandatory filters.
    var facts = column.source();
    var scan = (DataRequest.Scan) HostProviders.Requests.read(Map.of(
        "request", "scan", "table", facts.get("relation"), "columns", List.of(column.name()),
        "filters", List.of(), "limit", limit), id -> { throw new IllegalArgumentException(); });
    if (!scan.table().table().equals(table.sourceName())) throw new IllegalArgumentException();
    if (equals == null && caps.optional().contains(OptionalRequest.PREVIEW))
      return new DataRequest.Preview(scan.table(), scan.columns(), limit);
    if (equals != null && "string".equals(facts.get("dtype"))
        && caps.filters().contains(DataRequest.FilterKind.COMPARE)) {
      var value = new DataRequest.Value(equals, ArrowType.Utf8.INSTANCE);
      var match = new DataRequest.Compare(column.name(), DataRequest.CompareOp.EQ, value);
      return new DataRequest.Scan(scan.table(), scan.columns(), List.of(match), scan.limit());
    }
    return scan;
  }

  private static Map<String, Object> sample(ArrowReader reader, String table, String column,
      String equals, boolean projected, boolean approved, int limit, long budget) throws IOException {
    var schema = reader.getVectorSchemaRoot().getSchema();
    var field = schema.findField(column);
    if (field == null || (projected && schema.getFields().size() != 1))
      throw new IllegalArgumentException();
    for (var item : schema.getFields()) {
      String tag = item.getMetadata().get("sdm_sensitivity");
      if (tag != null && (!"personal".equals(tag) || (item.equals(field) && !approved)))
        throw new IllegalArgumentException();
    }
    var encoding = field.getDictionary();
    var type = encoding == null ? field.getType()
        : reader.lookup(encoding.getId()).getVector().getField().getType();
    switch (type.getTypeID()) {
      case Null, Bool, Int, FloatingPoint, Decimal, Utf8, LargeUtf8, Utf8View,
           Date, Time, Timestamp, Duration -> {}
      default -> throw new IllegalArgumentException();
    }
    Map<String, Integer> counts = new HashMap<>();
    long textBudget = budget;
    int read = 0;
    while (read < limit && reader.loadNextBatch()) {
      var root = reader.getVectorSchemaRoot();
      var vector = root.getVector(column);
      if (!schema.equals(root.getSchema()) || !field.equals(vector.getField())
          || vector.getValueCount() != root.getRowCount()) throw new IllegalArgumentException();
      int size = Math.min(limit - read, root.getRowCount());
      budget -= vector.getBufferSizeFor(size);
      // Decode dictionary entries individually. A small dictionary can expand far beyond the cap.
      var values = encoding == null ? vector : reader.lookup(encoding.getId()).getVector();
      if (encoding != null) budget -= values.getBufferSize();
      if (budget < 0 || !type.equals(values.getField().getType())) throw new IllegalArgumentException();
      for (int i = 0; i < size; i++) {
        if (vector.isNull(i)) continue;
        int row = encoding == null ? i : Math.toIntExact(((BaseIntVector) vector).getValueAsLong(i));
        if (row < 0 || row >= values.getValueCount()) throw new IllegalArgumentException();
        Object value = values.getObject(row);
        if (value instanceof Text text) {
          textBudget -= text.getLength();
          if (textBudget < 0) throw new IllegalArgumentException();
        }
        String spelling = spelling(values, row, value);
        // Even a Source that accepts Compare may return extra rows.
        if (spelling != null && (equals == null || equals.equals(spelling))
            && spelling.codePointCount(0, spelling.length()) <= 100)
          counts.merge(spelling, 1, Integer::sum);
      }
      read += size;
    }
    var top = counts.entrySet().stream()
        .sorted(Map.Entry.<String, Integer>comparingByValue().reversed()
            .thenComparing(entry -> entry.getKey().codePoints().toArray(), Arrays::compare))
        .limit(20).map(Map.Entry::getKey).toList();
    return Map.of("column", table + "." + column, "rows_read", read,
        "values", top, "counts", top.stream().map(counts::get).toList(), "sample", true);
  }

  private static String spelling(FieldVector vector, int row, Object value) {
    if (value == null) return null;
    if (value instanceof Boolean flag) return flag ? "True" : "False";
    if (vector instanceof FloatingPointVector floating) {
      double number = floating.getValueAsDouble(row);
      if (Double.isNaN(number)) return null;
      if (Double.isInfinite(number)) return number > 0 ? "inf" : "-inf";
      return PythonText.floatRepr(number);
    }
    if (vector instanceof UInt1Vector v) return v.getObjectNoOverflow(row).toString();
    if (vector instanceof UInt4Vector v) return v.getObjectNoOverflow(row).toString();
    if (vector instanceof UInt8Vector v) return v.getObjectNoOverflow(row).toString();
    if (value instanceof Character c) return Integer.toString(c);
    if (vector instanceof DateDayVector) return LocalDate.ofEpochDay((Integer) value).toString();
    var type = vector.getField().getType();
    if (value instanceof LocalDateTime date) {
      if (type instanceof ArrowType.Date) return date.toLocalDate().toString();
      if (type instanceof ArrowType.Time) return DateTimeFormatter.ISO_LOCAL_TIME.format(date);
      return DateTimeFormatter.ISO_LOCAL_DATE_TIME.format(date).replace('T', ' ');
    }
    if (value instanceof Number ticks && type instanceof ArrowType.Time time) {
      var clock = LocalTime.ofInstant(instant(ticks.longValue(), time.getUnit()), ZoneOffset.UTC);
      return DateTimeFormatter.ISO_LOCAL_TIME.format(clock);
    }
    if (value instanceof Long ticks && type instanceof ArrowType.Timestamp timestamp) {
      var date = instant(ticks, timestamp.getUnit()).atZone(ZoneId.of(timestamp.getTimezone()));
      return DateTimeFormatter.ISO_OFFSET_DATE_TIME.format(date).replace('T', ' ').replace("Z", "+00:00");
    }
    if (value instanceof Number || value instanceof Text || value instanceof java.time.Duration)
      return value.toString();
    throw new IllegalArgumentException();
  }

  private static Instant instant(long ticks, TimeUnit unit) {
    return switch (unit) {
      case SECOND -> Instant.ofEpochSecond(ticks);
      case MILLISECOND -> Instant.ofEpochMilli(ticks);
      case MICROSECOND -> Instant.ofEpochSecond(ticks / 1_000_000, ticks % 1_000_000 * 1000);
      case NANOSECOND -> Instant.ofEpochSecond(0, ticks);
    };
  }
}
