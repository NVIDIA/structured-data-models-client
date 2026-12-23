// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * What this client adds to a refusal by the Kumo Relational service, as the Python client's
 * relational adapter adds it ({@code RelationalAdapter.explain_error}): a request refused for its
 * size says what it held ({@link TooLarge}); a refused semantic type names the columns declared with
 * it ({@link UnsupportedType}); a cardinality refusal names the keys and features over the limit
 * ({@link Cardinality}). The same sentences as Python's, the advice spelled in Java. Not part of the
 * API.
 */
public final class RelationalRefusals {
  /** The service's refusal of a semantic type, which names the type and not the column. */
  private static final Pattern UNSUPPORTED_STYPE = Pattern.compile("semantic type '([^']+)' is unsupported");

  /** The service's other wording, which counts rather than names. */
  private static final Pattern TOO_MANY_LABELS =
      Pattern.compile("cardinality (\\d+) exceeds limit (\\d+)", Pattern.CASE_INSENSITIVE);

  /** The dtypes a request's schema gives a column of strings, the columns the service counts. */
  private static final Set<String> STRINGS = Set.of("string", "stringlist");

  /** The prefix of every name this client makes for itself. */
  private static final String HIDDEN = "__kumo_";

  /** The prefix of a key of several columns folded into one. */
  private static final String FOLDED = "__kumo_key_";

  /** What a request does about a key holding too many values. */
  private static final String FEWER_KEYS =
      "ask for fewer entities per call (rows_per_call), fewer context examples"
          + " (num_context_samples) or fewer hops (num_hops)";

  /** What makes a request smaller. */
  private static final String SMALLER =
      "Ask for fewer entities per call (rows_per_call), fewer context examples"
          + " (num_context_samples), fewer hops (num_hops) or fewer rows per hop (num_neighbors).";

  private RelationalRefusals() {}

  /**
   * The sentence a refusal of {@code status} and {@code code}, saying {@code said}, is raised with
   * instead, given the request refused ({@code body}) and the bytes the transport sent ({@code
   * sent}); empty where there is nothing to add.
   */
  public static Optional<String> explained(int status, String code, String said, byte[] body, long sent) {
    boolean tooLarge = status == 413 || "PAYLOAD_TOO_LARGE".equals(code);
    Matcher typed = UNSUPPORTED_STYPE.matcher(said);
    boolean untyped = !tooLarge && typed.find();
    Matcher counted = TOO_MANY_LABELS.matcher(said);
    if (!tooLarge && !untyped && !counted.find()) return Optional.empty();
    Map<?, ?> payload;
    try {
      if (!(Json.read(body) instanceof Map<?, ?> read)) return Optional.empty();
      payload = read;
    } catch (Json.JsonException unread) {
      return Optional.empty();
    }
    if (tooLarge) return Optional.of(new TooLarge(payload, sent).message(said));
    if (untyped) return Optional.ofNullable(new UnsupportedType(payload, typed.group(1)).message(said));
    long limit;
    try {
      limit = Long.parseLong(counted.group(2));
    } catch (NumberFormatException past) {
      // A limit past any count: nothing is over it.
      return Optional.empty();
    }
    return Optional.ofNullable(new Cardinality(payload, limit).message(said));
  }

  /**
   * What a request refused for its size held: the size of the body sent, its entities and context
   * examples, and its largest tables by rows, both halves counted. The service's limit is not read;
   * its own sentence says it.
   */
  static final class TooLarge {
    /** How many of the largest tables a message names. */
    static final int SHOWN = 3;

    /** What the tables the client makes for a group go by. */
    static final String GROUP_TABLES = "the group's own tables";

    private final Map<?, ?> payload;
    private final long sent;

    TooLarge(Map<?, ?> payload, long sent) {
      this.payload = payload;
      this.sent = sent;
    }

    /** {@code said}, then what the request held and what makes a request smaller. */
    String message(String said) {
      List<String> sentences = new ArrayList<>();
      sentences.add(period(said));
      sentences.add("This request was " + megabytes(sent) + " MB.");
      List<String> held = new ArrayList<>();
      Integer entities = examples("predict");
      if (entities != null) held.add(counted(entities, "entity", "entities"));
      Integer context = examples("context");
      if (context != null) held.add(counted(context, "context example", "context examples"));
      if (!held.isEmpty()) sentences.add("It held " + listed(held) + ".");
      List<Map.Entry<String, Long>> largest = largest();
      if (!largest.isEmpty()) {
        List<String> named = new ArrayList<>();
        for (Map.Entry<String, Long> table : largest) {
          named.add(table.getKey() + " (" + counted(table.getValue(), "row", "rows") + ")");
        }
        sentences.add("Its largest " + (largest.size() == 1 ? "table was " : "tables were ")
            + listed(named) + ".");
      }
      sentences.add(SMALLER);
      return String.join(" ", sentences);
    }

    /** How many examples the request's {@code half} holds; null where it sends no such half. */
    private Integer examples(String half) {
      if (payload.get(half) instanceof Map<?, ?> section
          && section.get("instance_table") instanceof Map<?, ?> table
          && table.get("rows") instanceof List<?> rows) {
        return rows.size();
      }
      return null;
    }

    /** The largest tables by their rows in both halves, as the caller names them, most first. */
    private List<Map.Entry<String, Long>> largest() {
      Map<String, Long> rows = new LinkedHashMap<>();
      for (String half : List.of("context", "predict")) {
        if (!(payload.get(half) instanceof Map<?, ?> section)
            || !(section.get("related_tables") instanceof Map<?, ?> related)) {
          continue;
        }
        for (Map.Entry<?, ?> table : related.entrySet()) {
          if (!(table.getValue() instanceof Map<?, ?> wired)
              || !(wired.get("rows") instanceof List<?> held)) {
            continue;
          }
          String name = shown(String.valueOf(table.getKey()));
          rows.merge(name == null || name.isEmpty() ? GROUP_TABLES : name, (long) held.size(), Long::sum);
        }
      }
      List<Map.Entry<String, Long>> ranked = new ArrayList<>(rows.entrySet());
      ranked.sort(Map.Entry.<String, Long>comparingByValue().reversed());
      return ranked.subList(0, Math.min(SHOWN, ranked.size()));
    }
  }

  /**
   * The columns of a refused request declared with a semantic type the service does not support,
   * and how to set a supported one. The examples' table goes by its name on the wire, {@code
   * instance_table}: the request does not carry the entity table's name, so the advice names a
   * related table where one holds such a column, and no table otherwise.
   */
  static final class UnsupportedType {
    private final Map<?, ?> payload;
    private final String stype;

    UnsupportedType(Map<?, ?> payload, String stype) {
      this.payload = payload;
      this.stype = stype;
    }

    /** {@code said}, then the columns of the type and how to set a supported one; null for none. */
    String message(String said) {
      List<String> columns = columns();
      if (columns.isEmpty()) return null;
      String named = columns.stream().filter(column -> !column.startsWith("instance_table.")).findFirst().orElse(null);
      String suggestion;
      if (named != null) {
        int dot = named.indexOf('.');
        suggestion = "schema.withStype(" + quoted(named.substring(0, dot)) + ", "
            + quoted(named.substring(dot + 1)) + ", \"categorical\")";
      } else {
        String first = columns.get(0);
        suggestion = "schema.withStype(<the entity table>, " + quoted(first.substring(first.indexOf('.') + 1))
            + ", \"categorical\")";
      }
      return said + ". In this request that is " + String.join(", ", columns)
          + ". Set a supported type on each, e.g. " + suggestion;
    }

    /** Every {@code table.column} the request's schema declares as the type, sorted. */
    List<String> columns() {
      List<String> found = new ArrayList<>();
      if (!(payload.get("schema") instanceof Map<?, ?> schema)) return found;
      Map<Object, Object> tables = new LinkedHashMap<>();
      tables.put("instance_table", schema.get("instance_table"));
      if (schema.get("related_tables") instanceof Map<?, ?> related) tables.putAll(related);
      for (Map.Entry<Object, Object> table : tables.entrySet()) {
        if (!(table.getValue() instanceof Map<?, ?> spec) || !(spec.get("columns") instanceof Map<?, ?> columns)) {
          continue;
        }
        for (Map.Entry<?, ?> column : columns.entrySet()) {
          if (column.getValue() instanceof Map<?, ?> facts && stype.equals(facts.get("stype"))) {
            found.add(table.getKey() + "." + column.getKey());
          }
        }
      }
      found.sort(null);
      return found;
    }
  }

  /**
   * A key or feature of a request holding more distinct strings than the service's limit. Its
   * table and column are as the caller wrote them; a key's column is null where it cannot be shown.
   */
  record Crowded(String table, String column, int count, boolean key) {
    /** The column and its count, as a sentence names them. */
    String said() {
      if (!key) {
        return "the feature " + table + "." + column + " holds " + grouped(count) + " distinct values";
      }
      String shown = column == null || column.isEmpty() ? "" : ", " + column + ",";
      return "the key of " + table + shown + " holds " + grouped(count) + " distinct values";
    }
  }

  /**
   * The keys and features of a refused request that hold more distinct strings than the service's
   * limit, and what to do about each. The service counts the distinct values of each column of
   * strings, an item of a list each; a timestamp travels as text but is no column of strings. Only
   * a table's key and its features are named. A key cannot be left out of a request; a feature can.
   */
  static final class Cardinality {
    private final Map<?, ?> payload;
    private final long limit;

    Cardinality(Map<?, ?> payload, long limit) {
      this.payload = payload;
      this.limit = limit;
    }

    /** {@code said}, then the columns over the limit and the remedy for each kind; null for none. */
    String message(String said) {
      List<Crowded> crowded = crowded();
      if (crowded.isEmpty()) return null;
      List<String> sentences = new ArrayList<>();
      sentences.add(period(said));
      sentences.add("In this request, " + listed(crowded.stream().map(Crowded::said).toList()) + ".");
      Set<String> keys = new TreeSet<>();
      for (Crowded column : crowded) if (column.key()) keys.add(column.table());
      if (!keys.isEmpty()) {
        sentences.add("The request holds more than " + grouped(limit) + " distinct keys of "
            + listed(List.copyOf(keys)) + ", and a key cannot be left out: " + FEWER_KEYS + ".");
      }
      Map<String, List<String>> features = new LinkedHashMap<>();
      for (Crowded column : crowded) {
        if (!column.key() && column.column() != null) {
          features.computeIfAbsent(column.table(), table -> new ArrayList<>()).add(column.column());
        }
      }
      if (!features.isEmpty()) {
        String them = features.values().stream().mapToInt(List::size).sum() == 1 ? "it" : "them";
        sentences.add("Leave " + them + " out with " + excluding(features) + ", or replace " + them
            + " with something coarser.");
      }
      return String.join(" ", sentences);
    }

    /**
     * Each key or feature holding more distinct strings than the limit, most first. A table sent in
     * both halves counts in the half where it holds more.
     */
    List<Crowded> crowded() {
      Map<String, Declared> declared = declared();
      Map<List<String>, Integer> counts = new LinkedHashMap<>();
      for (String half : List.of("context", "predict")) {
        for (Map.Entry<String, Map<?, ?>> wired : sent(half).entrySet()) {
          Declared table = declared.get(wired.getKey());
          if (table == null
              || !(wired.getValue().get("columns") instanceof List<?> columns)
              || !(wired.getValue().get("rows") instanceof List<?> rows)) {
            continue;
          }
          for (int at = 0; at < columns.size(); at++) {
            if (!(columns.get(at) instanceof String column) || !table.kinds().containsKey(column)) {
              continue;
            }
            Set<String> distinct = new HashSet<>();
            for (Object row : rows) {
              if (row instanceof List<?> cells && at < cells.size()) distinct.addAll(strings(cells.get(at)));
            }
            if (distinct.size() > limit) {
              counts.merge(List.of(wired.getKey(), column), distinct.size(), Math::max);
            }
          }
        }
      }
      List<Crowded> found = new ArrayList<>();
      for (Map.Entry<List<String>, Integer> count : counts.entrySet()) {
        Declared table = declared.get(count.getKey().get(0));
        String column = count.getKey().get(1);
        boolean key = table.kinds().get(column);
        String shown = shown(column);
        if (shown == null && !key) continue;
        found.add(new Crowded(table.name(), shown, count.getValue(), key));
      }
      found.sort(Comparator.comparingInt(Crowded::count).reversed());
      return found;
    }

    /**
     * Each table the request's schema declares, by its name on the wire: its name as the caller knows
     * it, and its columns of strings that are its key or a feature, each as whether it is the key.
     * The examples' table is named as the entity table, its label left out.
     */
    private Map<String, Declared> declared() {
      if (!(payload.get("schema") instanceof Map<?, ?> schema)) return Map.of();
      Map<Object, Object> tables = new LinkedHashMap<>();
      tables.put("instance_table", schema.get("instance_table"));
      if (schema.get("related_tables") instanceof Map<?, ?> related) tables.putAll(related);
      Map<?, ?> task = payload.get("task") instanceof Map<?, ?> given ? given : Map.of();
      Object entity = task.get("entity_table_names");
      Object label = task.get("target") instanceof Map<?, ?> target ? target.get("column_name") : null;
      Map<String, Declared> declared = new LinkedHashMap<>();
      for (Map.Entry<Object, Object> table : tables.entrySet()) {
        String wire = String.valueOf(table.getKey());
        boolean examples = wire.equals("instance_table");
        String name = examples
            ? (entity instanceof List<?> names && !names.isEmpty() ? String.valueOf(names.get(0)) : null)
            : shown(wire);
        if (name == null || !(table.getValue() instanceof Map<?, ?> spec)) continue;
        Object primary = spec.get("primary_key");
        Set<Object> keys = new HashSet<>();
        if (primary instanceof String one) keys.add(one);
        else if (primary instanceof List<?> several) keys.addAll(several);
        Map<String, Boolean> kinds = new LinkedHashMap<>();
        if (spec.get("columns") instanceof Map<?, ?> columns) {
          for (Map.Entry<?, ?> column : columns.entrySet()) {
            String named = String.valueOf(column.getKey());
            if (!(column.getValue() instanceof Map<?, ?> facts)
                || !(facts.get("dtype") instanceof String dtype)
                || !STRINGS.contains(dtype)
                || named.equals("instance_id")) {
              continue;
            }
            Object stype = facts.get("stype");
            if (keys.contains(named)) {
              kinds.put(named, true);
            } else if (stype != null && !"ID".equals(stype) && !"timestamp".equals(stype)
                && !(examples && named.equals(label))) {
              kinds.put(named, false);
            }
          }
        }
        declared.put(wire, new Declared(name, kinds));
      }
      return declared;
    }

    /** Each table of the request's {@code half}, by its name on the wire. */
    private Map<String, Map<?, ?>> sent(String half) {
      Map<String, Map<?, ?>> tables = new LinkedHashMap<>();
      if (!(payload.get(half) instanceof Map<?, ?> section)) return tables;
      Map<Object, Object> all = new LinkedHashMap<>();
      all.put("instance_table", section.get("instance_table"));
      if (section.get("related_tables") instanceof Map<?, ?> related) all.putAll(related);
      for (Map.Entry<Object, Object> table : all.entrySet()) {
        if (table.getValue() instanceof Map<?, ?> sent) tables.put(String.valueOf(table.getKey()), sent);
      }
      return tables;
    }

    /** {@code MaterializeOptions.builder().option("exclude_cols_dict", ...)} leaving out {@code features}. */
    private static String excluding(Map<String, List<String>> features) {
      List<String> pairs = new ArrayList<>();
      for (Map.Entry<String, List<String>> table : features.entrySet()) {
        List<String> columns = table.getValue().stream().map(RelationalRefusals::quoted).toList();
        pairs.add(quoted(table.getKey()) + ", List.of(" + String.join(", ", columns) + ")");
      }
      return "MaterializeOptions.builder().option(\"exclude_cols_dict\", Map.of("
          + String.join(", ", pairs) + "))";
    }
  }

  /** A table the request's schema declares: its name as the caller knows it, and its counted columns. */
  private record Declared(String name, Map<String, Boolean> kinds) {}

  /**
   * {@code name} as the caller wrote it: a key of several columns folded into one as {@code (a, b)},
   * a key folded alone as its column; null for any other name this client makes.
   */
  static String shown(String name) {
    if (name.startsWith(FOLDED)) {
      List<String> parts = new ArrayList<>();
      for (String part : name.substring(FOLDED.length()).split("_", -1)) {
        String text = unhexed(part);
        if (text == null) return null;
        parts.add(text);
      }
      return parts.size() == 1 ? parts.get(0) : "(" + String.join(", ", parts) + ")";
    }
    if (name.startsWith(HIDDEN) || name.startsWith("\u001f")) return null;
    return name;
  }

  /** The text whose UTF-8 {@code part} writes in hexadecimal, two digits a byte; null for any other. */
  private static String unhexed(String part) {
    if (part.isEmpty() || part.length() % 2 != 0) return null;
    try {
      byte[] bytes = HexFormat.of().parseHex(part);
      return StandardCharsets.UTF_8.newDecoder()
          .onMalformedInput(CodingErrorAction.REPORT)
          .onUnmappableCharacter(CodingErrorAction.REPORT)
          .decode(ByteBuffer.wrap(bytes))
          .toString();
    } catch (IllegalArgumentException | CharacterCodingException notHex) {
      return null;
    }
  }

  /** The strings a cell adds to its column's count: the cell, or each string of a list. */
  private static List<String> strings(Object cell) {
    if (cell instanceof String text) return List.of(text);
    if (cell instanceof List<?> items) {
      List<String> out = new ArrayList<>();
      for (Object item : items) if (item instanceof String text) out.add(text);
      return out;
    }
    return List.of();
  }

  /** {@code items} as a sentence lists them: {@code a}, {@code a and b}, {@code a, b and c}. */
  static String listed(List<String> items) {
    if (items.size() < 2) return String.join("", items);
    return String.join(", ", items.subList(0, items.size() - 1)) + " and " + items.get(items.size() - 1);
  }

  /** {@code said}, ended with a period where it has none. */
  private static String period(String said) {
    return said.endsWith(".") ? said : said + ".";
  }

  /** {@code count} with a comma between each group of three digits, as Python's {@code {:,}}. */
  private static String grouped(long count) {
    return String.format(Locale.ROOT, "%,d", count);
  }

  /** {@code count} of a thing, its name singular for one: {@code 1 row}, {@code 1,200 rows}. */
  private static String counted(long count, String one, String many) {
    return grouped(count) + " " + (count == 1 ? one : many);
  }

  /** {@code bytes} in megabytes to one decimal, rounded as Python's {@code {:.1f}} rounds. */
  private static String megabytes(long bytes) {
    return new BigDecimal(bytes / 1_000_000.0).setScale(1, RoundingMode.HALF_EVEN).toPlainString();
  }

  /** {@code text} as a Java string literal. */
  private static String quoted(String text) {
    try {
      return Wording.literal(text);
    } catch (Wording.Unfilled never) {
      throw new IllegalStateException(never);
    }
  }
}
