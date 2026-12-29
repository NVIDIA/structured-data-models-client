// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.QueryValidationResult.Expression;
import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Pattern;

/** Per-turn evidence. Never retry a denied column or treat a sampled value as a user choice. */
final class Text2PqlEvidence {
  private static final Pattern NUMBER = Pattern.compile("(?U)(?<![\\w.])-?\\d+(?:\\.\\d+)?(?!\\w|\\.\\d)");

  private record Lookup(String name, String equals) {}

  private final Set<Lookup> attempted = new HashSet<>();
  private final Set<String> denied = new HashSet<>();
  private final Map<String, String> filters;
  private final String question;
  private final Schema schema;
  final Map<String, Set<String>> seen = new LinkedHashMap<>();
  final List<String> reads = new ArrayList<>();
  int rows;

  Text2PqlEvidence(Schema schema, Map<String, String> filters, String question) {
    this.schema = schema;
    this.filters = filters;
    this.question = question;
  }

  Map<String, Object> lookup(String name, String equals) {
    if (!filters.containsKey(name) || denied.contains(name))
      return Map.of("error", "This column cannot be explored. Ask for clarification.");
    if (!attempted.add(new Lookup(name, equals)))
      return Map.of("error", "Already explored. Reuse the earlier result.");
    reads.add(name);
    String[] parts = name.split("\\.", 2);
    try {
      var result = Text2PqlExplore.explore(schema, parts[0], parts[1], equals);
      rows += ((Number) result.get("rows_read")).intValue();
      var values = seen.computeIfAbsent(name, ignored -> new TreeSet<>());
      for (Object value : (List<?>) result.get("values")) values.add((String) value);
      return result;
    } catch (StructuredDataException deniedRead) {
      denied.add(name);
      return Map.of("error", "Preview unavailable. Ask for clarification.");
    }
  }

  private boolean exact(String phrase) {
    return question.contains("'" + phrase + "'") || question.contains("\"" + phrase + "\"")
        || question.contains("‘" + phrase + "’") || question.contains("“" + phrase + "”")
        || Pattern.compile("(?i)\\b(?:case[- ]sensitive|exact(?:ly)?)\\b").matcher(question).find();
  }

  private List<String> matching(String name) {
    return seen.getOrDefault(name, Set.of()).stream().filter(filters.get(name)::equalsIgnoreCase).toList();
  }

  private boolean isText(String name) {
    String[] parts = name.split("\\.", 2);
    return schema.table(parts[0]).column(parts[1]).dtype().equals("string");
  }

  void preview(Map<String, Object> task) {
    var previews = new ArrayList<Map<String, Object>>();
    int count = 0;
    for (var entry : filters.entrySet()) {
      if (++count > 4) break;
      String name = entry.getKey(), term = entry.getValue();
      // Numeric cutoffs are supplied by the question, never by sampled rows.
      if (!isText(name) && NUMBER.matcher(term).find()) continue;
      Map<String, Object> sample = new LinkedHashMap<>(lookup(name, null));
      sample.put("column", name);
      previews.add(sample);
      if (!seen.containsKey(name) || !isText(name) || term.length() > 100
          || seen.get(name).contains(term) || !exact(term) && (term.contains(" ") || !matching(name).isEmpty()))
        continue;
      Map<String, Object> search = new LinkedHashMap<>(lookup(name, term));
      search.put("column", name);
      search.put("equals", term);
      previews.add(search);
    }
    task.put("previews", previews);
    spellings(task);
  }

  void spellings(Map<String, Object> task) {
    Map<String, String> spellings = new LinkedHashMap<>();
    filters.forEach((key, term) -> {
      List<String> matches = matching(key);
      if (!exact(term) && matches.size() == 1 && !term.equals(matches.get(0)))
        spellings.put(key, matches.get(0));
    });
    if (!spellings.isEmpty()) task.put("stored_spellings", spellings);
  }

  private String requestedOperator(String name, String phrase) {
    String text = Text2Pql.withoutLiterals(question);
    var explicit = Pattern.compile("(?iU)(?<![\\w.])" + Pattern.quote(name) + "\\s*(<=|>=|!=|<>|=|<|>)")
        .matcher(text);
    if (explicit.find()) return explicit.group(1);
    // A result threshold and an event filter can use the same number.
    var values = NUMBER.matcher(phrase).results().map(m -> m.group()).toList();
    if (values.size() != 1 || NUMBER.matcher(text).results().filter(m -> m.group().equals(values.get(0))).count() != 1)
      return null;
    var match = Pattern.compile("(?iU)\\b(?:(no|not|never|\\w+n['’]t)\\s+)?"
        + "(above|below|greater than|more than|less than|at least|at most)\\s+"
        + Pattern.quote(values.get(0)) + "(?!\\w|\\.\\d)").matcher(text);
    if (!match.find()) return null;
    boolean negate = match.group(1) != null;
    return switch (match.group(2).toLowerCase(java.util.Locale.ROOT)) {
      case "above", "greater than", "more than" -> negate ? "<=" : ">";
      case "below", "less than" -> negate ? ">=" : "<";
      case "at least" -> negate ? "<" : ">=";
      case "at most" -> negate ? ">" : "<=";
      default -> null;
    };
  }

  void verify(Expression condition, String context) {
    var used = new LinkedHashMap<String, Set<String>>();
    var operators = new LinkedHashMap<String, List<String>>();
    if (condition != null) collect(condition, used, operators, context);
    Text2Pql.require(used.keySet().equals(filters.keySet()), "Keep exactly the planned event filters.");
    filters.forEach((name, phrase) -> {
      var values = used.get(name);
      // The right value can still appear under an inverted or broader predicate.
      var requested = requestedOperator(name, phrase);
      if (requested != null)
        Text2Pql.require(operators.get(name).equals(List.of(requested)),
            "Preserve the explicit comparison on the requested column.");
      if (isText(name)) {
        if (exact(phrase) && !Text2Pql.cites(context, phrase))
          Text2Pql.require(values.contains(phrase), "Keep the requested exact spelling.");
        else {
          var matches = matching(name);
          Text2Pql.require(matches.size() <= 1, "Several spellings match. Ask which one to use.");
          if (matches.size() == 1)
            Text2Pql.require(values.contains(matches.get(0)), "Use the observed spelling.");
        }
      } else {
        var numbers = NUMBER.matcher(phrase).results().map(m -> m.group()).toList();
        if (numbers.size() == 1)
          Text2Pql.require(values.contains(decimal(numbers.get(0))), "Preserve the numeric threshold.");
      }
    });
  }

  private static String decimal(String value) {
    return new BigDecimal(value).stripTrailingZeros().toString();
  }

  private void collect(Expression condition, Map<String, Set<String>> used,
      Map<String, List<String>> operators, String context) {
    var args = condition.arguments();
    if (condition.operation().equals("AND") || condition.operation().equals("OR")) {
      for (var arg : args) collect(arg, used, operators, context);
      return;
    }
    Text2Pql.require(!args.isEmpty() && args.get(0).operation().equals("COLUMN"),
        "Use a filter on a planned column.");
    String name = Text2Pql.name(args.get(0).column());
    Text2Pql.require(filters.containsKey(name), "Do not add an event filter.");
    operators.computeIfAbsent(name, ignored -> new ArrayList<>()).add(condition.operation());
    var values = used.computeIfAbsent(name, ignored -> new HashSet<>());
    for (Expression literal : args.subList(1, args.size())) {
      String value = literal.value();
      Text2Pql.require(value != null, "Use a literal filter value.");
      if (literal.operation().equals("STRING")) {
        Text2Pql.require(seen.getOrDefault(name, Set.of()).contains(value),
            "Explore the exact column before using a quoted value.");
        values.add(value);
      } else if (value.matches("-?\\d+(?:\\.\\d+)?")) {
        if (condition.operation().equals("IN"))
          Text2Pql.require(Text2Pql.cites(filters.get(name) + " " + context, value),
              "Do not replace a threshold with a list of sampled numbers.");
        values.add(decimal(value));
      }
    }
  }
}
