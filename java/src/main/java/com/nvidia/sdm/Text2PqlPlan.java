// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static com.nvidia.sdm.Text2Pql.*;

import com.nvidia.sdm.QueryValidationResult.Expression;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/** A model proposal has no authority to add filters, reorder groups or change the output kind. */
record Text2PqlPlan(String target, String aggregate, List<String> groups, Map<String, String> filters,
    String series, Long topK, String comparison) {
  private static final Set<String> AGGREGATES = Set.of(
      "SUM", "COUNT", "AVG", "MIN", "MAX", "FIRST", "LAST", "COUNT_DISTINCT", "LIST_DISTINCT");

  static Text2PqlPlan parse(Map<String, Object> reply, Schema schema, String question) {
    fields(reply, "action", "target", "aggregate", "group_by", "filters", "series", "top_k", "comparison");
    require("plan".equals(reply.get("action")) && reply.containsKey("aggregate"),
        "Return a plan or ask for clarification.");
    String target = string(reply.get("target"));
    String aggregate = optional(reply.get("aggregate"));
    if (aggregate != null) {
      aggregate = aggregate.toUpperCase(Locale.ROOT);
      require(AGGREGATES.contains(aggregate), "Use a supported aggregation.");
    }
    require(reply.get("group_by") instanceof List<?>, "List the output dimensions in order.");
    List<String> groups = ((List<?>) reply.get("group_by")).stream().map(Text2Pql::string).toList();
    var filters = strings(reply.get("filters"));
    require(aggregate != null || filters.isEmpty(), "Static targets cannot have event filters.");
    Set<String> columns = new HashSet<>();
    for (Table table : schema.tables()) {
      for (Column column : table.columns()) columns.add(table.name() + "." + column.name());
      List<String> keys = table.primaryKey().stream().map(k -> table.name() + "." + k).toList();
      if (keys.size() > 1 && Set.copyOf(keys).equals(Set.copyOf(groups)))
        require(keys.equals(groups), "Keep composite keys in declared order.");
    }
    require(!groups.isEmpty() && new HashSet<>(groups).size() == groups.size()
        && columns.containsAll(groups) && columns.containsAll(filters.keySet()), "Check grouping and filters.");
    for (String name : groups) qualified(name);
    if (aggregate != null) checkPopulation(schema, groups, question);
    for (String name : filters.keySet()) qualified(name);
    qualified(target);
    require(columns.contains(target) || ("COUNT".equals(aggregate) && target.endsWith(".*")
        && columns.stream().anyMatch(n -> n.startsWith(table(target) + "."))), "Unknown measure.");
    for (String value : filters.values())
      require(cites(question, value), "Quote the phrase requesting each filter.");
    filters.replaceAll((name, term) -> filterTerm(question, term));
    String series = optional(reply.get("series"));
    if (series != null && (!Text2PqlTime.hasCadence(series) || !hasCadence(question, groups))) series = null;
    require(series == null || aggregate != null && cites(question, series), "Quote the requested cadence.");
    Object top = reply.get("top_k");
    require("LIST_DISTINCT".equals(aggregate) ? Text2PqlTime.rankingSize(withoutLiterals(question), top) : top == null,
        "Use the requested list size only for ranking.");
    return new Text2PqlPlan(target, aggregate, groups, filters, series, (Long) top,
        optional(reply.get("comparison")));
  }

  /** A foreign key only covers observed values. A link role alone cannot redefine the population. */
  private static void checkPopulation(Schema schema, List<String> groups, String question) {
    String source = table(groups.get(0));
    if (groups.stream().anyMatch(g -> !table(g).equals(source))) return;
    var columns = Set.copyOf(groups.stream().map(Text2Pql::column).toList());
    if (columns.equals(Set.copyOf(schema.table(source).primaryKey()))) return;
    for (Relationship link : schema.relationships()) {
      if (!source.equals(link.sourceTable()) || !columns.equals(link.columns().keySet())) continue;
      String field = source + "." + (columns.size() == 1 ? link.sourceColumn()
          : "(" + String.join(", ", link.columns().keySet()) + ")");
      var explicit = java.util.regex.Pattern.compile("(?iU)\\b(?:per|by|for each)\\s+(?:observed values? of\\s+|(?:distinct\\s+)?"
          + java.util.regex.Pattern.quote(field) + "(?!\\w))");
      require(explicit.matcher(withoutLiterals(question)).find(),
          field + " only covers observed values. For each entity use the primary key of "
              + link.targetTable() + " and use " + field + " for the relationship. "
              + "If the intended population is unclear, ask which groups to include.");
    }
  }

  private static void qualified(String name) {
    require(name.indexOf('.') > 0 && name.indexOf('.') == name.lastIndexOf('.'), "Use table.column names.");
  }

  String event() { return table(target); }

  boolean count() { return "COUNT".equals(aggregate); }

  String draftTarget(Schema schema) {
    return count() && schema.table(event()).primaryKey().equals(List.of(column(target)))
        ? event() + ".*" : target;
  }

  private static final java.util.regex.Pattern GROUP = java.util.regex.Pattern.compile(
      "(?iU)\\b(per|by|for each)\\s+(\\w+(?:\\.\\w+)?)(?:\\s+(and|or)\\s+(\\w+(?:\\.\\w+)?))?"
          + "(?=[.,?!]|$|\\s+(?:in|for|over|during|next|with|where|together)\\b)");

  private static final String GROUP_QUESTION = "Which column should define each prediction group?";

  private String combinedGroup(Schema schema, String first, String second) {
    var fields = schema.table(table(groups.get(0))).columns();
    if (fields.stream().noneMatch(c -> c.name().equalsIgnoreCase(first))
        || fields.stream().noneMatch(c -> c.name().equalsIgnoreCase(second))) return null;
    String label = first + " and " + second;
    return fields.stream().map(Column::name).filter(name -> words(name).equalsIgnoreCase(label))
        .findFirst().orElse(null);
  }

  private static List<String> requestedGroups(String first, String second, List<Map<String, String>> turns) {
    if (second == null) return List.of(first);
    var labels = List.of(first, second);
    for (int i = turns.size() - 1; i >= 0; i--) {
      var turn = turns.get(i);
      String prompt = turn.get("prompt");
      if (!GROUP_QUESTION.equals(prompt) && !labels.stream().allMatch(name -> mentions(prompt, column(name)))) continue;
      String answer = turn.get("answer").strip().replaceFirst("[.?!]+$", "");
      var chosen = labels.stream().filter(name ->
          answer.equalsIgnoreCase(name) || answer.equalsIgnoreCase(column(name))).toList();
      if (chosen.size() == 1) return chosen;
    }
    return labels;
  }

  String groupingQuestion(Schema schema, String question, String context, List<Map<String, String>> turns) {
    question = withoutLiterals(question);
    if (groups.size() == 1) {
      String group = groups.get(0);
      String field = column(group);
      boolean identity = schema.table(table(group)).primaryKey().equals(List.of(field))
          || schema.linkReport().links().stream().anyMatch(link ->
              (link.sourceTable() + "." + link.sourceColumn()).equals(group));
      if (!identity && !namesAttribute(question, field) && !namesAttribute(withoutLiterals(context), field))
        return GROUP_QUESTION;
    } else if (aggregate != null) {
      // A unit in the measure name is not a second grouping request.
      String measure = words(column(target));
      String text = words(question);
      String outside = text.replaceAll("(?U)(?<!\\w)" + java.util.regex.Pattern.quote(measure) + "(?!\\w)", " ");
      if (!outside.equals(text)) {
        for (String group : groups) {
          String label = words(column(group)).replaceFirst(" (id|key)$", "");
          if (cites(measure, label) && !cites(outside, label)) return GROUP_QUESTION;
        }
      }
    }
    Set<String> clocks = new HashSet<>();
    if (aggregate != null && question.toLowerCase(Locale.ROOT).contains("for each")) {
      for (Table t : schema.tables()) {
        var dates = new HashSet<>(t.laterTimeColumns());
        t.timeColumn().ifPresent(dates::add);
        for (String date : dates) {
          String field = t.name() + "." + date;
          if (java.util.regex.Pattern.compile("(?i)(?<!group )\\bby\\s+"
              + java.util.regex.Pattern.quote(field) + "\\b").matcher(question).find()) {
            String prompt = "Should " + field + " define the time window or a separate group?";
            String answer = clarification(turns, prompt);
            boolean separate = Set.of("a separate group", "separate group", "separate", "group").contains(answer);
            boolean clock = Set.of("", "the time window", "time window", "window", "clock").contains(answer);
            if (separate != groups.contains(field) || !(clock || separate)) return prompt;
            clocks.add(field);
          }
        }
      }
    }
    var lines = question.lines().toList();
    for (int i = lines.size() - 1; i >= 0; i--) {
      var match = GROUP.matcher(lines.get(i));
      if (!match.find()) continue;
      do {
        String first = match.group(2), second = match.group(4);
        if ("and".equalsIgnoreCase(match.group(3))) {
          String combined = combinedGroup(schema, first, second);
          if (combined != null) {
            String prompt = "Should I use the combined column " + combined
                + " or group by " + first + " and " + second + " separately?";
            String answer = clarification(turns, prompt);
            String prefix = table(groups.get(0)) + ".";
            if (answer.equals("combined") || answer.equalsIgnoreCase(combined)) {
              if (!groups.equals(List.of(prefix + combined))) return prompt;
            } else if (!Set.of("separate", "separately", "separate columns").contains(answer)
                || groups.size() != 2 || !groups.get(0).equalsIgnoreCase(prefix + first)
                || !groups.get(1).equalsIgnoreCase(prefix + second)) return prompt;
            continue;
          }
        }
        for (String label : requestedGroups(first, second, turns)) {
          var named = schema.tables().stream().flatMap(t -> t.columns().stream()
              .filter(c -> label.equalsIgnoreCase(c.name()) || label.equalsIgnoreCase(t.name() + "." + c.name()))
              .map(c -> t.name() + "." + c.name())).toList();
          if (named.size() != 1 || groups.contains(named.get(0))) continue;
          if ("by".equalsIgnoreCase(match.group(1)) && (named.get(0).equals(target) || clocks.contains(named.get(0)))) continue;
          if (schema.linkReport().links().stream().noneMatch(l ->
              named.get(0).equals(l.sourceTable() + "." + l.sourceColumn())
                  && groups.equals(List.of(l.targetTable() + "." + l.targetColumn())))) return GROUP_QUESTION;
        }
      } while (match.find());
      break;
    }
    return null;
  }

  static boolean namesAttribute(String text, String field) {
    String label = words(field).replaceFirst(" (id|key)$", "");
    return mentions(text, field) || mentions(words(text), label);
  }

  /** Frequency words inside a grouping label do not request a time series. */
  static boolean hasCadence(String question, List<String> groups) {
    // Keep identifiers intact. Splitting "weekly_reports" invents a cadence.
    String text = withoutLiterals(question).replaceAll("(?U)\\b\\w+\\.\\w+\\b", " ").toLowerCase(Locale.ROOT);
    for (String group : groups) {
      String label = words(column(group));
      if (label.contains(" ") && Text2PqlTime.hasCadence(label))
        text = text.replaceAll("(?U)\\b(?:per|by|each)\\s+" + java.util.regex.Pattern.quote(label) + "(?!\\w)", " ");
    }
    return Text2PqlTime.hasCadence(text);
  }

  private static String words(String text) {
    return text.replaceAll("([a-z])([A-Z])", "$1 $2").replace('_', ' ').toLowerCase(Locale.ROOT);
  }

  static final String COUNT_QUESTION = "Should I count rows or sum the values in the column?";

  /** A named total and a row count can disagree even when both model calls agree. */
  boolean countConflict(Schema schema, String question, List<Map<String, String>> turns) {
    for (var turn : turns) {
      if (COUNT_QUESTION.equals(turn.get("prompt")) && turn.get("answer").strip()
          .matches("(?i)(?:count )?(?:individual )?(?:rows|records)[.!]?")) return !count();
    }
    if (!count()) return false;
    String text = withoutLiterals(question);
    var total = java.util.regex.Pattern.compile(
        "(?iU)\\b(?:sum|total)(?:\\s+of)?(?:\\s+the)?\\s+(?:(\\w+)\\.)?(\\w+)").matcher(text);
    while (total.find()) {
      if (total.group(1) != null && !event().equalsIgnoreCase(total.group(1))) continue;
      String label = words(text.substring(total.start(2))).replaceAll("\\s+", " ");
      for (Column column : schema.table(event()).columns()) {
        if (column.name().equalsIgnoreCase(total.group(2))) return true;
        String field = words(column.name()).strip();
        if (field.isEmpty()) continue;
        if (label.startsWith(field) && (label.length() == field.length()
            || !Character.isLetterOrDigit(label.codePointAt(field.length())))) return true;
      }
    }
    return false;
  }

  boolean namedMeasure(Schema schema, String question) {
    if (count()) return false;
    question = withoutLiterals(question);
    String field = column(target);
    if (mentions(question, target)) return true;
    return mentions(question, field) && (mentions(question, event())
        || schema.tables().stream().flatMap(t -> t.columns().stream())
            .filter(c -> c.name().equalsIgnoreCase(field)).count() == 1);
  }

  /** Validate the plan against typed native facts, never model-provided descriptions of the PQL. */
  Expression verify(QueryValidationResult facts, Schema schema) {
    require(facts.valid(), String.join(" ", facts.errors()));
    var entity = facts.entity();
    require(entity != null && entity.condition() == null && entity.ids() == null && facts.assuming() == null,
        "Do not add training filters, IDs or assumptions.");
    require(entity.columns().stream().map(Text2Pql::name).toList().equals(groups),
        "Preserve every group_by dimension in order.");
    require((facts.forecastSteps() > 1) == (series != null), "Keep the requested number of forecast steps.");
    require(java.util.Objects.equals(facts.topK(), topK == null ? null : topK.toString()),
        "Preserve RANK TOP and the requested list size.");
    var metric = facts.target();
    String condition = null;
    if (metric.column() == null) {
      var args = metric.arguments();
      require(args.size() == 2 && args.get(1).value() != null, "Keep the planned comparison.");
      condition = metric.operation() + args.get(1).value();
      metric = args.get(0);
    }
    require(sameComparison(comparison, condition), "Keep the planned result comparison.");
    require(draftTarget(schema).equals(name(metric.column()))
        && (aggregate == null ? "COLUMN" : aggregate).equals(metric.operation()),
        "Preserve the planned target and aggregation.");
    return metric;
  }

  static boolean sameComparison(String a, String b) {
    return java.util.Objects.equals(a == null ? null : a.replaceAll("\\s+", ""),
        b == null ? null : b.replaceAll("\\s+", ""));
  }
}
