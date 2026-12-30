// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.QueryValidationResult.Expression;
import java.math.BigDecimal;
import java.util.ArrayDeque;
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
  private final String event;
  private final Schema schema;
  final Map<String, Set<String>> seen = new LinkedHashMap<>();
  final List<String> reads = new ArrayList<>();
  int rows;

  Text2PqlEvidence(Schema schema, Text2PqlPlan plan, String question) {
    this.schema = schema;
    this.filters = plan.filters();
    this.event = plan.event();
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
  private static final String BOUND = "(?:(no|not|never|cannot|\\w+n['’]t)\\s+(?:(?:be|ever)\\s+)?)?("
      + String.join("|", OPERATORS.keySet()) + ")\\s+(" + NUMBER.pattern() + ")";
  private static final Pattern COMPARISON = Pattern.compile(
      "(?iU)\\b" + BOUND + "(?:\\s+(and|or|but)\\s+" + BOUND + ")?");
  // Only invert the clause introduced by the exclusion, never an unrelated earlier negation.
  private static final Pattern EXCLUSION = Pattern.compile(
      "(?iU)(?<![\\w.])(?:(?:exclud|ignor|remov)(?:e|ing)|except(?: for)?|without|"
          + "omit(?:ting)?|filter(?:ing)? out|leav(?:e|ing) out)\\s+([\\w.\\s]*)$");
  private static final Pattern PASSIVE_EXCLUSION = Pattern.compile(
      "(?iU)[\\s)]*(?:(?:should|must|will)\\s+not\\s+be\\s+included|"
          + "(?:(?:should|must|will)\\s+be|is|are)\\s+"
          + "(?:excluded|ignored|removed|omitted|filtered out|left out|not included))\\b");
  // Use the same membership operators when verifying values and masking
  // filter keys so a predicate cannot serve as evidence for a grouping link.
  private static final String MEMBERSHIP = "(?:not\\s+)?(?:in|one\\s+of)";
  // In a membership list commas separate values, even without spaces.
  private static final Pattern LIST_VALUE = Pattern.compile(Text2Pql.LITERAL.pattern() + "|-?\\d+(?:\\.\\d+)?");
  private static final String LIST_ITEM = "(?:" + LIST_VALUE.pattern() + ")";
  private static final Pattern CONNECTOR = Pattern.compile("(?U)[\\s)]*(?:,\\s*)?(and|or|but)\\b[\\s(]*(?:not\\b[\\s(]*)?");
  private static final Pattern OPEN = Pattern.compile("(?U)\\bnot\\b\\s*\\(|\\(");
  private static final Pattern LOCAL_NOT = Pattern.compile("(?U)\\bnot\\s+$");
  private static final Set<String> FUNCTION_WORDS = Set.of(
      "a", "an", "the", "any", "all", "where", "with", "whose", "is");

  private enum Scope { INCLUDE, EXCLUDE, UNRESOLVED }

  private Scope scope(String prefix, String name) {
    // An aside can separate an exclusion from its condition.
    var match = EXCLUSION.matcher(prefix.replaceAll("\\([^()]*\\)", " "));
    if (!match.find()) return Text2Pql.negated(prefix) ? Scope.UNRESOLVED : Scope.INCLUDE;
    var words = name.replaceAll("([a-z])([A-Z])", "$1 $2").toLowerCase(Locale.ROOT);
    var allowed = new HashSet<>(List.of(words.split("[._ ]+")));
    allowed.add(event.toLowerCase(Locale.ROOT));
    allowed.addAll(List.of(name.toLowerCase(Locale.ROOT).split("\\.")));
    return Pattern.compile("(?U)\\w+").matcher(match.group(1)).results()
        .allMatch(m -> allowed.contains(m.group()) || FUNCTION_WORDS.contains(m.group()))
        ? Scope.EXCLUDE : Scope.UNRESOLVED;
  }

  private sealed interface Filter permits Test, Junction {}
  private record Test(String op, String name, Object value) implements Filter {}
  private record Junction(String op, Set<Filter> terms) implements Filter {}
  private record Operator(int priority, String op) {}

  private static Test comparison(String name, String op, String token) {
    Object value = Text2Pql.LITERAL.matcher(token).matches() ? token.substring(1, token.length() - 1) : decimal(token);
    return new Test(op.equals("<>") ? "!=" : op, name, value);
  }

  private static Filter join(String op, List<Filter> parts) {
    // Associativity and order are immaterial. Never flatten across AND/OR.
    Set<Filter> terms = new HashSet<>();
    for (Filter part : parts) {
      if (part instanceof Junction j && j.op().equals(op)) terms.addAll(j.terms());
      else terms.add(part);
    }
    return terms.size() == 1 ? terms.iterator().next() : new Junction(op, terms);
  }

  private static Filter invert(Filter filter) {
    if (filter instanceof Test t)
      return new Test(INVERSE.getOrDefault(t.op(), "unknown"), t.name(), t.value());
    var j = (Junction) filter;
    return join(j.op().equals("AND") ? "OR" : "AND", j.terms().stream().map(Text2PqlEvidence::invert).toList());
  }

  private static List<Expression> literals(Expression predicate) {
    var args = predicate.arguments();
    if (args.size() == 2 && args.get(1).operation().equals("ARRAY")) return args.get(1).arguments();
    return args.subList(1, args.size());
  }

  /** Project the native predicate onto the fields of one explicit clause. */
  private static Filter nativeFilter(Expression condition, Set<String> fields) {
    String op = condition.operation();
    if (op.equals("NOT") && condition.arguments().size() == 1) {
      Filter child = nativeFilter(condition.arguments().get(0), fields);
      return child == null ? null : invert(child);
    }
    List<Filter> parts = new ArrayList<>();
    if (op.equals("AND") || op.equals("OR")) {
      for (Expression child : condition.arguments()) {
        Filter part = nativeFilter(child, fields);
        if (part != null) parts.add(part);
      }
      return parts.isEmpty() ? null : join(op, parts);
    }
    String name = Text2Pql.name(condition.arguments().get(0).column());
    if (!fields.contains(name)) return null;
    for (Expression literal : literals(condition)) {
      String value = literal.value();
      boolean text = literal.operation().equals("STRING");
      Text2Pql.require(text || NUMBER.matcher(value).matches(), "Use a literal in the comparison.");
      parts.add(new Test(op.equals("IN") ? "=" : op, name, text ? value : decimal(value)));
    }
    Text2Pql.require(!parts.isEmpty() && (!op.equals("IN") || parts.size() >= 2), "Preserve the comparison.");
    return join("OR", parts);
  }

  private void verifySpoken(Expression condition, String text, String phrase, String name) {
    // Never transfer an aggregate threshold onto an event with the same number.
    Map<String, Integer> counts = new HashMap<>();
    NUMBER.matcher(text).results().forEach(m -> counts.merge(m.group(), 1, Integer::sum));
    var cited = NUMBER.matcher(phrase).results().map(m -> m.group())
        .filter(n -> counts.getOrDefault(n, 0) == 1).toList();
    if (cited.isEmpty()) return;
    var matches = COMPARISON.matcher(text).results().limit(2).toList();
    if (matches.size() != 1) return; // Do not enforce a partial reading.
    var match = matches.get(0);
    if (cited.stream().anyMatch(n -> !n.equals(match.group(3)) && !n.equals(match.group(7)))) return;
    Scope scope = scope(text.substring(0, match.start()), name);
    if (PASSIVE_EXCLUSION.matcher(text).region(match.end(), text.length()).lookingAt())
      scope = scope == Scope.INCLUDE ? Scope.EXCLUDE : Scope.UNRESOLVED;
    String left = OPERATORS.get(match.group(2));
    Filter test = new Test(match.group(1) != null ? INVERSE.get(left) : left, name, decimal(match.group(3)));
    if (match.group(4) != null) {
      // "not below X or above Y" excludes both tails of the range.
      boolean or = match.group(4).equals("or");
      boolean negateBoth = match.group(1) != null && or && match.group(5) == null;
      String right = OPERATORS.get(match.group(6));
      var second = new Test((match.group(5) != null) != negateBoth ? INVERSE.get(right) : right,
          name, decimal(match.group(7)));
      test = join(or && !negateBoth ? "OR" : "AND", List.of(test, second));
    }
    check(condition, scope == Scope.EXCLUDE ? invert(test) : test, Set.of(name), scope);
  }

  private static void check(Expression condition, Filter expected, Set<String> names, Scope scope) {
    Filter actual = nativeFilter(condition, names);
    // Even if scope is unclear, only a full complement preserves the bounds.
    Text2Pql.require(expected.equals(actual) || scope == Scope.UNRESOLVED && invert(expected).equals(actual),
        "Preserve the requested comparisons and their AND/OR grouping.");
  }

  private static void reduceTo(int priority, ArrayDeque<Operator> operators, ArrayDeque<Filter> operands) {
    while (!operators.isEmpty() && operators.peek().priority() >= priority)
      operands.push(join(operators.pop().op(), List.of(operands.pop(), operands.pop())));
  }

  /** A literal test on a foreign key neither selects nor rejects its link. */
  String roleQuestion() {
    if (filters.isEmpty()) return question;
    var names = new HashSet<>(filters.keySet());
    filters.keySet().forEach(name -> names.add(Text2Pql.column(name)));
    // Only the use as a predicate is masked. A separate mention can still select the link.
    var predicate = filterPattern(names,
        "(?=\\s*(?:[=<>]|!=|(?:is|equals?|between|" + String.join("|", OPERATORS.keySet())
            + ")\\b|" + MEMBERSHIP + "\\s*\\())");
    return predicate.matcher(question)
        .replaceAll(m -> m.group(1) == null ? java.util.regex.Matcher.quoteReplacement(m.group()) : " ");
  }

  private static Pattern filterPattern(Set<String> names, String predicate) {
    // Skip quoted strings so a stored value cannot masquerade as a predicate.
    String fields = names.stream().map(Pattern::quote).collect(java.util.stream.Collectors.joining("|"));
    return Pattern.compile("(?iU)" + Text2Pql.LITERAL.pattern() + "|(?<![\\w.])(" + fields + ")(?!\\w)" + predicate);
  }

  /** Keep alternatives together in "A, but B or C should be excluded". */
  private Set<Integer> exclusionBoundaries(Pattern pattern) {
    var boundaries = new HashSet<Integer>();
    var match = pattern.matcher(question);
    int start = 0, end = 0;
    while (match.find()) {
      if (match.group(1) == null) continue;
      String prefix = Text2Pql.withoutLiterals(question.substring(end, match.start())).toLowerCase(Locale.ROOT);
      var join = CONNECTOR.matcher(prefix);
      if (!join.matches()) start = 0;
      else if (join.group(1).equals("but") || (join.group(1).equals("and") && prefix.contains(",")))
        start = match.start();
      end = match.end();
      if (start > 0 && PASSIVE_EXCLUSION.matcher(question).region(end, question.length()).lookingAt())
        boundaries.add(start);
    }
    return boundaries;
  }

  /** Check symbolic clauses as a whole, including parentheses and precedence. */
  private void verifyComparisons(Expression condition) {
    var names = new java.util.TreeMap<String, String>(String.CASE_INSENSITIVE_ORDER);
    filters.keySet().forEach(name -> names.put(name, name));
    var pattern = filterPattern(filters.keySet(), "\\s*(?:(<=|>=|!=|<>|=|<|>)\\s*("
        + Text2Pql.LITERAL.pattern() + "|" + NUMBER.pattern() + ")|(?:is\\s+)?(" + MEMBERSHIP + ")\\s*\\(\\s*("
        + LIST_ITEM + "(?:\\s*,\\s*" + LIST_ITEM + ")*+)\\s*\\))");
    var boundaries = exclusionBoundaries(pattern);
    var match = pattern.matcher(question);
    var explicit = new HashSet<String>();
    var block = new HashSet<String>();
    var operands = new ArrayDeque<Filter>();
    var operators = new ArrayDeque<Operator>();
    int end = 0, depth = 0;
    Scope scope = Scope.INCLUDE;
    var negated = new ArrayDeque<Integer>();
    while (match.find()) {
      if (match.group(1) == null) continue;
      String name = names.get(match.group(1));
      String prefix = Text2Pql.withoutLiterals(question.substring(end, match.start())).toLowerCase(Locale.ROOT);
      var connector = CONNECTOR.matcher(prefix);
      if (!operands.isEmpty() && connector.matches()) {
        depth -= (int) prefix.chars().filter(c -> c == ')').count();
        while (!negated.isEmpty() && negated.peek() > depth) negated.pop();
        // Within parentheses a clause boundary binds below OR, then AND.
        boolean or = connector.group(1).equals("or");
        int priority = 3 * depth;
        if (!boundaries.contains(match.start())) priority += or ? 1 : 2;
        reduceTo(priority, operators, operands);
        operators.push(new Operator(priority, or != (negated.size() % 2 != 0) ? "OR" : "AND"));
        prefix = prefix.substring(connector.end(1));
      } else {
        reduceTo(Integer.MIN_VALUE, operators, operands);
        if (!operands.isEmpty()) check(condition, operands.pop(), block, scope);
        block.clear();
        depth = 0;
        negated.clear();
        // A local NOT is handled below. "Excluding ... where (A OR B) AND C"
        // excludes the full clause, not just the first group.
        String before = prefix.replaceFirst("[ (]+$", "").replaceFirst("\\bnot$", "").stripTrailing();
        scope = scope(before + " ", name);
        prefix = prefix.substring(prefix.lastIndexOf(')') + 1);
        if (scope == Scope.EXCLUDE) {
          boolean clause = Pattern.compile("\\b(?:where|with|whose)$").matcher(before).find();
          negated.push(!clause && prefix.stripTrailing().endsWith("(") ? 1 : 0);
        }
      }
      var open = OPEN.matcher(prefix);
      while (open.find()) {
        depth++;
        if (open.group().startsWith("not")) negated.push(depth);
      }
      boolean localNot = LOCAL_NOT.matcher(prefix).find();
      boolean exclude = negated.size() % 2 != 0;
      Filter test;
      if (match.group(4) != null) {
        // Keep the entire list as one operand so its parentheses cannot
        // change the scope of a surrounding exclusion.
        var values = new ArrayList<Filter>();
        LIST_VALUE.matcher(match.group(5)).results().forEach(v -> values.add(comparison(name, "=", v.group())));
        test = join("OR", values);
        localNot ^= match.group(4).toLowerCase(Locale.ROOT).startsWith("not");
      } else {
        test = comparison(name, match.group(2), match.group(3));
      }
      operands.push(exclude != localNot ? invert(test) : test);
      block.add(name);
      explicit.add(name);
      end = match.end();
      var passive = PASSIVE_EXCLUSION.matcher(question).region(end, question.length());
      if (passive.lookingAt()) {
        // Exclude a closed group or the alternatives after a boundary.
        // In "(A) or (B) should be excluded" both alternatives matter.
        int closed = (int) passive.group().chars().filter(c -> c == ')').count();
        // An unmatched close means part of the group escaped parsing.
        // Inverting just the recognized terms would change its meaning.
        Text2Pql.require(closed <= depth, "Clarify which conditions to exclude as a group.");
        int alternatives = 3 * (depth - closed) + 1;
        reduceTo(closed > 0 ? alternatives + 2 : alternatives, operators, operands);
        if (!operators.isEmpty() && operators.peek().op().equals("OR")) reduceTo(alternatives, operators, operands);
        operands.push(invert(operands.pop()));
      }
    }
    reduceTo(Integer.MIN_VALUE, operators, operands);
    if (!operands.isEmpty()) check(condition, operands.pop(), block, scope);
    String text = Text2PqlTime.withoutPeriods(Text2Pql.withoutLiterals(question)).toLowerCase(Locale.ROOT);
    filters.forEach((name, phrase) -> {
      if (!explicit.contains(name)) verifySpoken(condition, text, phrase, name);
    });
  }

  void verify(Expression condition, String context) {
    var used = new LinkedHashMap<String, Set<String>>();
    if (condition != null) collect(condition, used, context);
    Text2Pql.require(used.keySet().equals(filters.keySet()), "Keep exactly the planned event filters.");
    if (condition == null) return;
    verifyComparisons(condition);
    filters.forEach((name, phrase) -> {
      var values = used.get(name);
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
        var numbers = NUMBER.matcher(Text2PqlTime.withoutPeriods(phrase));
        while (numbers.find())
          Text2Pql.require(values.contains(decimal(numbers.group()).toString()), "Preserve the numeric threshold.");
      }
    });
  }

  private static BigDecimal decimal(String value) {
    return new BigDecimal(value.replace(",", "")).stripTrailingZeros();
  }

  private void collect(Expression condition, Map<String, Set<String>> used,
      String context) {
    var args = condition.arguments();
    if (condition.operation().equals("AND") || condition.operation().equals("OR")
        || condition.operation().equals("NOT") && args.size() == 1) {
      for (var arg : args) collect(arg, used, context);
      return;
    }
    Text2Pql.require(!args.isEmpty() && args.get(0).operation().equals("COLUMN"),
        "Use a filter on a planned column.");
    String name = Text2Pql.name(args.get(0).column());
    Text2Pql.require(filters.containsKey(name), "Do not add an event filter.");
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
          Text2Pql.require(NUMBER.matcher(filters.get(name) + " " + context).results()
                  .anyMatch(m -> decimal(m.group()).equals(decimal(value))),
              "Do not replace a threshold with a list of sampled numbers.");
        values.add(decimal(value).toString());
      }
    }
  }
}
