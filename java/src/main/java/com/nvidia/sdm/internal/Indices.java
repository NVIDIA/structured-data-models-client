// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import com.nvidia.sdm.StructuredDataException;
import com.nvidia.sdm.internal.jdbc.ArrowColumns;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.time.Instant;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;

/**
 * The entities a call names, as one Arrow column {@code indices}, of the type their Java values
 * are, as the Python host builds it of the type pyarrow infers from the values ({@code
 * _rust/materialize.py}'s {@code _indices}): whole numbers an {@code int64}, with a {@code Double}
 * among them a {@code double}, text {@code utf8}, booleans {@code bool}, dates {@code date32},
 * local and zoned timestamps preserving their precision and zone, decimals a {@code
 * decimal128} as wide as the widest needs, nulls alone the null type; values of more than one
 * kind, or a whole number past 64 bits, each as its text ({@link #text}), a null null. The core
 * casts the column to the key's type by its own rule table and refuses an entity that does not
 * cast; this decides nothing of it. Not part of the API.
 */
public final class Indices {
  private Indices() {}

  /** {@code values} as the one-column table the core reads. */
  public static ArrowReader column(List<Object> values, BufferAllocator allocator) {
    if (values.stream().anyMatch(List.class::isInstance)) {
      if (!(values.get(0) instanceof List<?> first) || first.size() < 2
          || values.stream().anyMatch(value ->
              !(value instanceof List<?> row) || row.size() != first.size())) {
        throw new StructuredDataException(
            "tuple indices must have a fixed width of at least two",
            "INVALID_REQUEST", Map.of(), null);
      }
      List<Field> fields = new ArrayList<>();
      List<Map<String, Object>> rows = new ArrayList<>();
      for (int row = 0; row < values.size(); row++) {
        rows.add(new LinkedHashMap<>());
      }
      for (int column = 0; column < first.size(); column++) {
        int at = column;
        String name = Integer.toString(column);
        List<Object> parts = values.stream()
            .map(value -> (Object) ((List<?>) value).get(at)).toList();
        ArrowType type = type(parts);
        fields.add(ArrowColumns.field(name, type, null));
        for (int row = 0; row < parts.size(); row++) {
          Object part = parts.get(row);
          rows.get(row).put(name, part == null ? null : cell(part, type));
        }
      }
      Field field = new Field("indices", FieldType.nullable(ArrowType.Struct.INSTANCE), fields);
      Schema schema = new Schema(List.of(field));
      VectorSchemaRoot batch = ArrowColumns.batch(schema, List.of(new ArrayList<>(rows)), allocator);
      return ArrowData.reader(schema, List.of(batch), allocator);
    }
    ArrowType type = type(values);
    List<Object> written = new ArrayList<>();
    for (Object value : values) {
      written.add(value == null ? null : cell(value, type));
    }
    Field field = ArrowColumns.field("indices", type, null);
    Schema schema = new Schema(List.of(field));
    VectorSchemaRoot batch = ArrowColumns.batch(schema, List.of(written), allocator);
    return ArrowData.reader(schema, List.of(batch), allocator);
  }

  private static boolean whole(Object value) {
    return value instanceof Long || value instanceof Integer || value instanceof Short
        || value instanceof Byte
        || value instanceof BigInteger big && big.bitLength() < 64;
  }

  /** Match the scalar type chosen for a batch of scoring IDs before spelling its holdout keys. */
  public static List<?> holdout(List<?> values) {
    if (values.size() < 2 || values.stream().anyMatch(List.class::isInstance)
        || values.stream().allMatch(String.class::isInstance)) {
      return values;
    }
    ArrowType type = type(values);
    if (type instanceof ArrowType.Decimal decimal) {
      return values.stream().map(v -> v == null ? null : ((BigDecimal) v).setScale(decimal.getScale())).toList();
    }
    if (type == ArrowColumns.FLOAT64 || type == ArrowColumns.UTF8) {
      return values.stream().map(v -> v == null ? null : cell(v, type)).toList();
    }
    return values;
  }

  private static ArrowType type(List<?> values) {
    boolean any = false;
    boolean wholes = true;
    boolean reals = true;
    boolean real = false;
    boolean singles = true;
    boolean wideSingle = false;
    boolean texts = true;
    boolean flags = true;
    boolean times = true;
    boolean dates = true;
    boolean instants = true;
    boolean nanos = false;
    String zone = null;
    boolean mixedZones = false;
    boolean decimals = true;
    int integers = 0;
    int scale = 0;
    for (Object value : values) {
      if (value == null) {
        continue;
      }
      any = true;
      wholes &= whole(value);
      reals &= whole(value) || value instanceof Double || value instanceof Float;
      real |= value instanceof Double || value instanceof Float;
      singles &= value instanceof Float;
      wideSingle |= value instanceof Float f && Math.abs(f) >= 0x1.0p24;
      texts &= value instanceof String;
      flags &= value instanceof Boolean;
      times &= value instanceof LocalDateTime;
      dates &= value instanceof LocalDate;
      boolean instant = value instanceof Instant || value instanceof OffsetDateTime
          || value instanceof ZonedDateTime;
      instants &= instant;
      if (value instanceof LocalDateTime local) nanos |= local.getNano() % 1000 != 0;
      if (instant) {
        nanos |= instant(value).getNano() % 1000 != 0;
        String next = value instanceof ZonedDateTime zoned ? zoned.getZone().getId()
            : value instanceof OffsetDateTime offset ? offset.getOffset().getId() : "UTC";
        if (zone != null && !zone.equals(next)) mixedZones = true;
        if (zone == null) zone = next;
      }
      decimals &= value instanceof BigDecimal;
      if (value instanceof BigDecimal decimal) {
        integers = Math.max(integers, decimal.precision() - decimal.scale());
        scale = Math.max(scale, decimal.scale());
      }
    }
    if (!any) {
      return ArrowColumns.NULL;
    }
    if (wholes) {
      return ArrowColumns.INT64;
    }
    if (singles) {
      return ArrowColumns.FLOAT32;
    }
    // Widening an already rounded single hides its original precision from the core.
    if (wideSingle) {
      throw new StructuredDataException(
          "Mixed indices contain an ambiguous integer ID in float32. "
              + "Supply original integers.",
          "INVALID_REQUEST", Map.of(), null);
    }
    if (reals && real) {
      return ArrowColumns.FLOAT64;
    }
    if (flags) {
      return ArrowColumns.BOOL;
    }
    if (dates) {
      return ArrowColumns.DATE32;
    }
    if (times || instants) {
      return new ArrowType.Timestamp(nanos ? TimeUnit.NANOSECOND : TimeUnit.MICROSECOND,
          instants ? (mixedZones ? "UTC" : zone) : null);
    }
    if (decimals) {
      int precision = Math.max(1, integers + scale);
      if (precision <= 38) {
        return ArrowColumns.decimal(precision, scale);
      }
    }
    return ArrowColumns.UTF8;
  }

  private static Object cell(Object value, ArrowType type) {
    if (type == ArrowColumns.INT64) {
      return ((Number) value).longValue();
    }
    if (type == ArrowColumns.FLOAT64) {
      return ((Number) value).doubleValue();
    }
    if (type == ArrowColumns.UTF8) {
      return text(value);
    }
    if (type instanceof ArrowType.Date) {
      return Math.toIntExact(((LocalDate) value).toEpochDay());
    }
    if (type instanceof ArrowType.Timestamp timestamp) {
      ChronoUnit unit = timestamp.getUnit() == TimeUnit.NANOSECOND ? ChronoUnit.NANOS : ChronoUnit.MICROS;
      return unit.between(Instant.EPOCH, instant(value));
    }
    return value;
  }

  private static Instant instant(Object value) {
    if (value instanceof Instant instant) return instant;
    if (value instanceof OffsetDateTime offset) return offset.toInstant();
    if (value instanceof ZonedDateTime zoned) return zoned.toInstant();
    return ((LocalDateTime) value).toInstant(ZoneOffset.UTC);
  }

  /**
   * A value as its text, a boolean as Arrow writes one and a float as the core writes a float
   * entity (pyarrow's cast of it to text, at its own width), so the core reads back the number
   * the host was given.
   */
  static String text(Object value) {
    if (value instanceof Boolean flag) {
      return flag ? "true" : "false";
    }
    if (value instanceof Float single) {
      return com.nvidia.sdm.internal.jdbc.ArrowColumns.floatText(single);
    }
    if (value instanceof Double real) {
      return com.nvidia.sdm.internal.jdbc.ArrowColumns.floatText(real);
    }
    return String.valueOf(value);
  }
}
