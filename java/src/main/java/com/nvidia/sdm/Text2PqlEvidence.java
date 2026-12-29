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
    return Text2Pql.quoted(question, phrase)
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

  private static final Pattern EXCLUSION = Pattern.compile(
      "(?iU)\\b(?:exclud(?:e|ing)|except|without|omit(?:ting)?)\\s+(?:\\w+\\s+)?(?:(?:with|where|whose)\\s+)?$");
  private static final Map<String, String> INVERSE = Map.of(
      "=", "!=", "!=", "=", ">", "<=", "<", ">=", ">=", "<", "<=", ">");

  private String requestedOperator(String phrase) {
    String text = Text2PqlTime.withoutPeriods(Text2Pql.withoutLiterals(question));
    // A result threshold and an event filter can use the same number.
    var values = NUMBER.matcher(phrase).results().map(m -> m.group()).toList();
    if (values.size() != 1 || NUMBER.matcher(text).results().filter(m -> m.group().equals(values.get(0))).count() != 1)
      return null;
    var match = Pattern.compile("(?iU)\\b(?:(no|not|never|\\w+n['’]t)\\s+(?:(?:be|ever)\\s+)?)?"
        + "(above|below|greater than|more than|less than|at least|at most)\\s+"
        + Pattern.quote(values.get(0)) + "(?!\\w|\\.\\d)").matcher(text);
    if (!match.find()) return null;
    boolean negate = match.group(1) != null || EXCLUSION.matcher(text.substring(0, match.start())).find();
    return switch (match.group(2).toLowerCase(java.util.Locale.ROOT)) {
      case "above", "greater than", "more than" -> negate ? "<=" : ">";
      case "below", "less than" -> negate ? ">=" : "<";
      case "at least" -> negate ? "<" : ">=";
      case "at most" -> negate ? ">" : "<=";
      default -> null;
    };
  }

  private record Test(String operation, Object value) {}

  private static List<Expression> literals(Expression predicate) {
    var args = predicate.arguments();
    if (args.size() == 2 && args.get(1).operation().equals("ARRAY")) return args.get(1).arguments();
    return args.subList(1, args.size());
  }

  /** Check operator/value pairs together, including both ends of a range. */
  private boolean matchesFilter(String name, String phrase, Expression condition, List<Expression> predicates) {
    // Skip quoted text so a stored value cannot supply a second condition.
    var pattern = Pattern.compile("(?iU)" + Text2Pql.LITERAL.pattern() + "|(?<![\\w.])" + Pattern.quote(name)
        + "\\s*(<=|>=|!=|<>|=|<|>)\\s*(" + Text2Pql.LITERAL.pattern() + "|" + NUMBER.pattern() + ")");
    var match = pattern.matcher(question);
    Set<Test> expected = new HashSet<>();
    int end = -1;
    while (match.find()) {
      if (match.group(1) == null) continue;
      if (end >= 0) {
        String join = question.substring(end, match.start()).strip();
        if (!join.equalsIgnoreCase(condition.operation())
            && !(join.equalsIgnoreCase("OR") && condition.operation().equals("IN"))) return false;
      }
      String op = match.group(1).equals("<>") ? "!=" : match.group(1);
      String prefix = Text2Pql.withoutLiterals(question.substring(0, match.start()));
      if (EXCLUSION.matcher(prefix).find() || Pattern.compile("(?i)\\bnot\\s+$").matcher(prefix).find())
        op = INVERSE.get(op);
      String token = match.group(2);
      expected.add(new Test(op, Text2Pql.LITERAL.matcher(token).matches()
          ? token.substring(1, token.length() - 1) : new BigDecimal(token).stripTrailingZeros()));
      end = match.end();
    }
    if (expected.isEmpty()) {
      String requested = requestedOperator(phrase);
      return requested == null || predicates.size() == 1 && requested.equals(predicates.get(0).operation());
    }
    if (expected.size() == 1 && (predicates.size() != 1 || predicates.get(0).operation().equals("IN"))) return false;
    Set<Test> actual = new HashSet<>();
    for (Expression predicate : predicates) {
      String op = predicate.operation().equals("IN") ? "=" : predicate.operation();
      for (var literal : literals(predicate)) {
        if (literal.value() == null) return false;
        if (literal.operation().equals("STRING")) actual.add(new Test(op, literal.value()));
        else if (NUMBER.matcher(literal.value()).matches())
          actual.add(new Test(op, new BigDecimal(literal.value()).stripTrailingZeros()));
        else return false;
      }
    }
    return actual.equals(expected);
  }

  void verify(Expression condition, String context) {
    var used = new LinkedHashMap<String, Set<String>>();
    var predicates = new LinkedHashMap<String, List<Expression>>();
    if (condition != null) collect(condition, used, predicates, context);
    Text2Pql.require(used.keySet().equals(filters.keySet()), "Keep exactly the planned event filters.");
    filters.forEach((name, phrase) -> {
      var values = used.get(name);
      // The right value can still appear under an inverted or broader predicate.
      Text2Pql.require(matchesFilter(name, phrase, condition, predicates.get(name)),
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
      Map<String, List<Expression>> predicates, String context) {
    var args = condition.arguments();
    if (condition.operation().equals("AND") || condition.operation().equals("OR")) {
      for (var arg : args) collect(arg, used, predicates, context);
      return;
    }
    Text2Pql.require(!args.isEmpty() && args.get(0).operation().equals("COLUMN"),
        "Use a filter on a planned column.");
    String name = Text2Pql.name(args.get(0).column());
    Text2Pql.require(filters.containsKey(name), "Do not add an event filter.");
    predicates.computeIfAbsent(name, ignored -> new ArrayList<>()).add(condition);
    var values = used.computeIfAbsent(name, ignored -> new HashSet<>());
    for (Expression literal : literals(condition)) {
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
