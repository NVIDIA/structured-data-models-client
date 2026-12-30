// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.math.BigDecimal;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.StringJoiner;
import java.util.regex.Pattern;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.LargeVarCharVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.ViewVarCharVector;

/** Review a text measure before converting it to float64. Row offsets start at zero. */
public final class NumericConversion {
  private static final String SPACE = "[\\p{IsWhite_Space}\\p{javaWhitespace}]*+";
  private static final Pattern DECIMAL = Pattern.compile(SPACE +
      "([+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?)?" + SPACE);
  private final String name;
  private final int blank;
  private final double[] values;
  private final Map<Integer, String> rejected = new LinkedHashMap<>();
  private final Map<Integer, String> rounded = new LinkedHashMap<>();

  /** Parse once. The caller keeps ownership of the original vector and may close it afterwards. */
  public NumericConversion(FieldVector column) {
    if (!(column instanceof VarCharVector || column instanceof LargeVarCharVector
        || column instanceof ViewVarCharVector)) {
      throw new IllegalArgumentException("Expected a text column");
    }
    name = column.getName();
    int missing = 0;
    values = new double[column.getValueCount()];
    for (int row = 0; row < values.length; row++) {
      values[row] = Double.NaN;
      if (column.isNull(row)) { missing++; continue; }
      String raw = column.getObject(row).toString();
      var match = DECIMAL.matcher(raw);
      if (!match.matches()) {
        rejected.put(row, raw);
        continue;
      }
      String token = match.group(1);
      if (token == null) { missing++; continue; }
      BigDecimal exact;
      try {
        exact = new BigDecimal(token);
      } catch (NumberFormatException e) {
        rejected.put(row, raw);
        continue;
      }
      double number = exact.doubleValue();
      if (!Double.isFinite(number)) {
        rejected.put(row, raw);
        continue;
      }
      if (exact.compareTo(new BigDecimal(number)) != 0) rounded.put(row, raw);
      values[row] = number == 0 && token.startsWith("-") ? -0.0 : number;
    }
    blank = missing;
  }

  /** Original text by row for invalid or overflowing values. */
  public Map<Integer, String> rejected() { return Collections.unmodifiableMap(rejected); }

  /** Original text by row for values that lose precision, including 0.1. */
  public Map<Integer, String> rounded() { return Collections.unmodifiableMap(rounded); }

  /** Show totals and up to five examples of each loss. */
  public String preview() {
    int exact = values.length - blank - rejected.size() - rounded.size();
    return exact + " exact, " + blank + " blank\n"
        + summary("rejected", rejected) + "\n" + summary("rounded", rounded);
  }

  private static String summary(String label, Map<Integer, String> entries) {
    var examples = new StringJoiner(", ", "[", "]");
    entries.entrySet().stream().limit(5).forEach(entry -> {
      String text = entry.getValue();
      examples.add(entry.getKey() + "=" + text.substring(0, Math.min(text.length(), 80))
          .replaceAll("\\p{Cntrl}", " "));
    });
    return entries.size() + " " + label + " " + examples;
  }

  /** Return a new vector owned by the caller. Approve missing values and rounding separately. */
  public Float8Vector accept(BufferAllocator allocator, boolean allowMissing, boolean allowRounding) {
    if (!allowMissing && !rejected.isEmpty()) {
      throw new IllegalStateException(rejected.size() + " rejected. Review before allowing missing values.");
    }
    if (!allowRounding && !rounded.isEmpty()) {
      throw new IllegalStateException(rounded.size() + " would lose precision. Review before allowing rounding.");
    }
    var result = new Float8Vector(name, allocator);
    try {
      result.allocateNew(values.length);
      for (int row = 0; row < values.length; row++) {
        if (Double.isNaN(values[row])) result.setNull(row);
        else result.set(row, values[row]);
      }
      result.setValueCount(values.length);
      return result;
    } catch (RuntimeException | Error failure) {
      result.close();
      throw failure;
    }
  }
}
