// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.QueryValidationResult.Expression;
import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Pattern;

/** Per-turn evidence. Never retry a denied column or treat a sampled value as a user choice. */
final class Text2PqlEvidence {
  private static final Pattern NUMBER = Pattern.compile("(?U)(?<![\\w.])-?\\d+(?:,\\d{3})*+(?:\\.\\d+)?(?!\\w|\\.\\d)");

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

  private static final Map<String, String> INVERSE = Map.of(
      "=", "!=", "!=", "=", ">", "<=", "<", ">=", ">=", "<", "<=", ">");
  private static final Map<String, String> OPERATORS = Map.of(
      "above", ">", "below", "<", "greater than", ">", "more than", ">", "less than", "<",
      "at least", ">=", "at most", "<=");
  private static final String BOUND = "(" + String.join("|", OPERATORS.keySet()) + ")\\s+(" + NUMBER.pattern() + ")";
  private static final Pattern COMPARISON = Pattern.compile(
      "(?iU)\\b(?:(no|not|never|\\w+n['’]t)\\s+(?:(?:be|ever)\\s+)?)?" + BOUND
          + "(?:\\s+(and|or)\\s+" + BOUND + ")?");

  private static boolean excluded(String prefix) {
    String[] clauses = prefix.split("(?iU)\\b(?:and|or|but|including)\\b|[,;?!\\n]|\\.(?=\\s)", -1);
    return Text2Pql.negated(clauses[clauses.length - 1]);
  }

  /** Bind a quoted number to its whole comparison, even for a two-sided range. */
  private Set<Test> spokenTests(String phrase, String name, Expression condition) {
    String text = Text2PqlTime.withoutPeriods(Text2Pql.withoutLiterals(question)).toLowerCase(Locale.ROOT);
    // Never transfer an aggregate threshold onto an event with the same number.
    Map<String, Integer> counts = new HashMap<>();
    NUMBER.matcher(text).results().forEach(m -> counts.merge(m.group(), 1, Integer::sum));
    var cited = NUMBER.matcher(phrase).results().map(m -> m.group())
        .filter(n -> counts.getOrDefault(n, 0) == 1).toList();
    var match = COMPARISON.matcher(text);
    while (match.find()) {
      if (!cited.contains(match.group(3)) && (match.group(6) == null || !cited.contains(match.group(6)))) continue;
      boolean exclude = excluded(text.substring(0, match.start()));
      String op = OPERATORS.get(match.group(2));
      if ((match.group(1) != null) != exclude) op = INVERSE.get(op);
      Set<Test> tests = new HashSet<>();
      tests.add(new Test(op, decimal(match.group(3))));
      if (match.group(4) != null) {
        checkJoin(condition, name, name, match.group(4).toUpperCase(Locale.ROOT), exclude);
        String other = OPERATORS.get(match.group(5));
        tests.add(new Test(exclude ? INVERSE.get(other) : other, decimal(match.group(6))));
      }
      return tests;
    }
    return Set.of();
  }

  private static boolean containsField(Expression condition, String name) {
    if (condition.column() != null) return name.equalsIgnoreCase(Text2Pql.name(condition.column()));
    return condition.arguments().stream().anyMatch(arg -> containsField(arg, name));
  }

  /** Locate the connective of a pair even inside a larger filter. */
  private static String joiningOperation(Expression condition, String first, String second) {
    if (condition.operation().equals("AND") || condition.operation().equals("OR")) {
      for (var child : condition.arguments()) {
        if (containsField(child, first) && containsField(child, second)) {
          var op = joiningOperation(child, first, second);
          if (op != null) return op;
        }
      }
      return condition.operation();
    }
    return condition.operation().equals("IN") ? "OR" : null;
  }

  private static void checkJoin(Expression condition, String first, String second, String join, boolean exclude) {
    // De Morgan's law also applies to the connective of an excluded range.
    if (exclude) join = join.equals("OR") ? "AND" : "OR";
    Text2Pql.require(join.equals(joiningOperation(condition, first, second)),
        "Preserve the logic between the requested filters.");
  }

  private record Test(String operation, String value) {}

  private static List<Expression> literals(Expression predicate) {
    var args = predicate.arguments();
    if (args.size() == 2 && args.get(1).operation().equals("ARRAY")) return args.get(1).arguments();
    return args.subList(1, args.size());
  }

  /** Read explicit comparisons together so AND and OR cannot be swapped. */
  private Map<String, Set<Test>> explicitTests(Expression condition) {
    String fields = filters.keySet().stream().map(Pattern::quote).collect(java.util.stream.Collectors.joining("|"));
    var pattern = Pattern.compile("(?iU)" + Text2Pql.LITERAL.pattern() + "|(?<![\\w.])(" + fields
        + ")\\s*(<=|>=|!=|<>|=|<|>)\\s*(" + Text2Pql.LITERAL.pattern() + "|" + NUMBER.pattern() + ")");
    var match = pattern.matcher(question);
    Map<String, Set<Test>> tests = new java.util.TreeMap<>(String.CASE_INSENSITIVE_ORDER);
    int end = 0;
    String previous = null;
    boolean exclude = false;
    while (match.find()) {
      String name = match.group(1);
      if (name == null) continue;
      String prefix = Text2Pql.withoutLiterals(question.substring(end, match.start()));
      String join = prefix.replace("(", " ").replace(")", " ").strip().toUpperCase(Locale.ROOT);
      if (previous != null && (join.equals("AND") || join.equals("OR")))
        checkJoin(condition, previous, name, join, exclude);
      else exclude = excluded(prefix);
      String op = match.group(2).equals("<>") ? "!=" : match.group(2);
      if (exclude) op = INVERSE.get(op);
      String token = match.group(3);
      tests.computeIfAbsent(name, ignored -> new HashSet<>()).add(new Test(op, Text2Pql.LITERAL.matcher(token).matches()
          ? token.substring(1, token.length() - 1) : decimal(token)));
      end = match.end();
      previous = name;
    }
    return tests;
  }

  /** Check operator/value pairs together, including both ends of a range. */
  private static boolean matchesFilter(Set<Test> expected, List<Expression> predicates) {
    if (expected.isEmpty()) return true;
    if (expected.size() == 1 && (predicates.size() != 1 || predicates.get(0).operation().equals("IN"))) return false;
    Set<Test> actual = new HashSet<>();
    for (Expression predicate : predicates) {
      String op = predicate.operation().equals("IN") ? "=" : predicate.operation();
      for (var literal : literals(predicate)) {
        if (literal.value() == null) return false;
        if (literal.operation().equals("STRING")) actual.add(new Test(op, literal.value()));
        else if (NUMBER.matcher(literal.value()).matches())
          actual.add(new Test(op, decimal(literal.value())));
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
    if (condition == null) return;
    var explicit = explicitTests(condition);
    filters.forEach((name, phrase) -> {
      var values = used.get(name);
      // The right value can still appear under an inverted or broader predicate.
      var expected = explicit.get(name);
      if (expected == null) expected = spokenTests(phrase, name, condition);
      Text2Pql.require(matchesFilter(expected, predicates.get(name)),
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
    return new BigDecimal(value.replace(",", "")).stripTrailingZeros().toString();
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
