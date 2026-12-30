// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import com.nvidia.sdm.ReadOptions;
import com.nvidia.sdm.ReadOptions.CsvType;
import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Pattern;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;

/** Lossless CSV inference after DuckDB parses CSV quoting, compression and missing tokens. */
public final class CsvTypes {
  private CsvTypes() {}
  private static final BigInteger MAX_UNSIGNED = BigInteger.ONE.shiftLeft(64).subtract(BigInteger.ONE);

  private static final Pattern INTEGER = Pattern.compile("[+-]?[0-9]+");
  private static final Pattern DECIMAL = Pattern.compile(
      "[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?");

  public static Table infer(Table input, ReadOptions options, BufferAllocator allocator) {
    List<FieldVector> result = new ArrayList<>();
    Set<String> missing = new java.util.HashSet<>(options.csvTypes().keySet());
    missing.addAll(options.csvMissingValues().keySet());
    try {
      for (int column = 0; column < input.getVectorCount(); column++) {
        try (FieldVector raw = input.getVectorCopy(column)) {
          String name = raw.getName();
          missing.remove(name);
          Set<String> markers = options.csvMissingValues().getOrDefault(name, Set.of());
          CsvType type = options.csvTypes().get(name);
          if (type == null) type = infer(raw, markers);
          if (type == CsvType.STRING && markers.isEmpty()) {
            var transfer = raw.getTransferPair(allocator);
            result.add((FieldVector) transfer.getTo());
            transfer.transfer();
            continue;
          }
          FieldVector output = switch (type) {
            case STRING -> new VarCharVector(raw.getName(), allocator);
            case INT64 -> new BigIntVector(raw.getName(), allocator);
            case UINT64 -> new UInt8Vector(raw.getName(), allocator);
            case FLOAT64 -> new Float8Vector(raw.getName(), allocator);
            case BOOLEAN -> new BitVector(raw.getName(), allocator);
          };
          result.add(output);
          output.setInitialCapacity(raw.getValueCount());
          output.allocateNew();
          for (int row = 0; row < raw.getValueCount(); row++) {
            if (raw.isNull(row)) { output.setNull(row); continue; }
            String text = raw.getObject(row).toString();
            if (markers.contains(text)) { output.setNull(row); continue; }
            try {
              if (output instanceof VarCharVector v) v.copyFromSafe(row, row, raw);
              else if (output instanceof BigIntVector v) v.setSafe(row, Long.parseLong(text.strip()));
              else if (output instanceof UInt8Vector v) {
                BigInteger integer = new BigInteger(text.strip());
                if (integer.signum() < 0 || integer.compareTo(MAX_UNSIGNED) > 0) throw new IllegalArgumentException("CSV value exceeds uint64");
                v.setSafe(row, integer.longValue());
              } else if (output instanceof Float8Vector v) v.setSafe(row, floating(text));
              else if (output instanceof BitVector v) {
                if (!text.equalsIgnoreCase("true") && !text.equalsIgnoreCase("false")) throw new IllegalArgumentException("CSV value is not boolean");
                v.setSafe(row, text.equalsIgnoreCase("true") ? 1 : 0);
              }
            } catch (IllegalArgumentException unreadable) {
              String preview = text.length() > 80 ? text.substring(0, 80) + "..." : text;
              preview = preview.replaceAll("\\p{Cntrl}", " ");
              throw new IllegalArgumentException("CSV column '" + name + "' holds '" + preview + "' in data row "
                  + (row + 1) + ", which is not " + type + ". Name its missing markers in csvMissingValues,"
                  + " or read the column as STRING.", unreadable);
            }
          }
          output.setValueCount(raw.getValueCount());
        }
      }
      if (!missing.isEmpty()) throw new IllegalArgumentException("Unknown CSV columns: " + missing);
      return new Table(result, Math.toIntExact(input.getRowCount()));
    } finally {
      result.forEach(FieldVector::close);
    }
  }

  private static CsvType infer(FieldVector raw, Set<String> markers) {
    CsvType type = null;
    boolean negative = false, unsigned = false, floatWouldRound = false;
    for (int row = 0; row < raw.getValueCount(); row++) {
      if (raw.isNull(row)) continue;
      String text = raw.getObject(row).toString();
      if (markers.contains(text)) continue;
      if (text.equalsIgnoreCase("true") || text.equalsIgnoreCase("false")) {
        if (type != null && type != CsvType.BOOLEAN) return CsvType.STRING;
        type = CsvType.BOOLEAN;
        continue;
      }
      if (type == CsvType.BOOLEAN) return CsvType.STRING;
      String token = text.strip();
      if (INTEGER.matcher(token).matches()) {
        if (type == null) type = CsvType.INT64;
        int start = token.startsWith("-") || token.startsWith("+") ? 1 : 0;
        int digits = token.length() - start;
        if (digits > 1 && token.charAt(start) == '0') return CsvType.STRING;
        negative |= token.startsWith("-");
        if (digits > 20) return CsvType.STRING;
        if (digits >= 16) {
          BigInteger integer = new BigInteger(token);
          if (integer.compareTo(BigInteger.valueOf(Long.MIN_VALUE)) < 0
              || integer.compareTo(MAX_UNSIGNED) > 0) return CsvType.STRING;
          unsigned |= integer.compareTo(BigInteger.valueOf(Long.MAX_VALUE)) > 0;
          floatWouldRound |= integer.abs().compareTo(BigInteger.ONE.shiftLeft(53)) > 0;
        }
      } else {
        type = CsvType.FLOAT64;
        try { floating(token); } catch (NumberFormatException error) { return CsvType.STRING; }
      }
    }
    if (type == null) return CsvType.STRING;
    if (type == CsvType.BOOLEAN) return type;
    if (type == CsvType.FLOAT64) return floatWouldRound ? CsvType.STRING : type;
    if (unsigned && negative) return CsvType.STRING;
    return unsigned ? CsvType.UINT64 : CsvType.INT64;
  }

  private static double floating(String value) {
    return switch (value.strip().toLowerCase(java.util.Locale.ROOT)) {
      case "inf", "+inf", "infinity", "+infinity" -> Double.POSITIVE_INFINITY;
      case "-inf", "-infinity" -> Double.NEGATIVE_INFINITY;
      default -> {
        String decimal = value.strip();
        if (!DECIMAL.matcher(decimal).matches()) {
          throw new NumberFormatException("not a decimal CSV number");
        }
        double number = Double.parseDouble(decimal);
        if (!Double.isFinite(number)) throw new NumberFormatException("finite CSV number overflows float64");
        yield number;
      }
    };
  }
}
