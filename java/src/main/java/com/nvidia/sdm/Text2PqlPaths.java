// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static com.nvidia.sdm.Text2Pql.*;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;

/** Bounded relationship suggestions. The native validator is authoritative about legal paths. */
final class Text2PqlPaths {
  private final Map<String, String> targets = new LinkedHashMap<>();
  private final Map<String, List<String>> outgoing = new LinkedHashMap<>();
  private final Map<String, List<List<String>>> paths = new LinkedHashMap<>();
  private final Map<Set<String>, String> composite = new LinkedHashMap<>();
  private int visits;

  Text2PqlPaths(Schema schema, Text2PqlPlan plan) {
    for (var link : schema.linkReport().links()) {
      String key = link.sourceTable() + "." + link.sourceColumn();
      outgoing.computeIfAbsent(link.sourceTable(), k -> new ArrayList<>()).add(key);
      targets.put(key, link.targetTable() + "." + link.targetColumn());
    }
    for (Relationship link : schema.relationships()) {
      if (link.columns().size() == 1) continue;
      String prefix = link.sourceTable() + ".";
      var parts = link.columns().keySet().stream().map(c -> prefix + c).toList();
      composite.put(Set.copyOf(parts), prefix + "(" + String.join(", ", link.columns().keySet()) + ")");
    }
    for (String group : plan.groups()) {
      String goal = table(group);
      if (!goal.equals(plan.event()) && !paths.containsKey(goal)) {
        // An entity reaches its static attribute in the opposite direction.
        paths.put(goal, plan.aggregate() == null
            ? routes(goal, plan.event()) : routes(plan.event(), goal));
      }
    }
  }

  private List<List<String>> routes(String from, String to) {
    var result = new ArrayList<List<String>>();
    visit(from, to, new HashSet<>(), new ArrayList<>(), result);
    return result;
  }

  private void visit(String from, String to, Set<String> seen, List<String> chain, List<List<String>> result) {
    seen.add(from);
    for (String key : outgoing.getOrDefault(from, List.of())) {
      String next = table(targets.get(key));
      if (seen.contains(next)) continue;
      require(++visits <= 4096 && result.size() < 64, "Which relationship should define the groups?");
      chain.add(key);
      if (next.equals(to)) result.add(List.copyOf(chain));
      else if (chain.size() < 6) visit(next, to, seen, chain, result);
      else checkBeyondLimit(next, to, seen);
      chain.remove(chain.size() - 1);
    }
    seen.remove(from);
  }

  // Do not present a short path as unique if a longer route reaches the same group.
  private void checkBeyondLimit(String start, String goal, Set<String> ancestors) {
    var seen = new HashSet<>(ancestors);
    seen.add(start);
    var pending = new ArrayDeque<String>();
    pending.add(start);
    while (!pending.isEmpty()) {
      for (String key : outgoing.getOrDefault(pending.remove(), List.of())) {
        String next = table(targets.get(key));
        if (!seen.add(next)) continue;
        require(++visits <= 4096 && !next.equals(goal), "Which relationship should define the groups?");
        pending.add(next);
      }
    }
  }

  List<List<String>> chains() { return paths.values().stream().flatMap(List::stream).toList(); }

  Map<String, String> destinations(Iterable<String> keys) {
    var result = new LinkedHashMap<String, String>();
    for (String key : keys) if (targets.containsKey(key)) result.put(key, targets.get(key));
    return result;
  }

  private List<String> parallel(String key) {
    String end = table(targets.get(key));
    return outgoing.get(table(key)).stream().filter(k -> table(targets.get(k)).equals(end)).toList();
  }

  // The preview has typed measures, dates and dimensions. Explicit relationship choices
  // are retained only in resolvedText. Skip quoted values before locating those choices.
  private static final String ID = "(?:\u0060[^\u0060]+\u0060|[\\p{L}\\p{N}_]+)";
  private static final Pattern TOKENS = Pattern.compile(
      "'(?:[^'\\\\]|\\\\.)*+'|\"(?:[^\"\\\\]|\\\\.)*+\"|(" + ID
          + ")\\s*\\.\\s*(" + ID + "|\\([^)]*\\)|\\*)\\s*(->)?|\\b(?:WHERE|ON|FOR)\\b",
      Pattern.CASE_INSENSITIVE);

  private String field(String name, String col) {
    String prefix = name.replace("`", "") + ".";
    String value = col.replace("`", "");
    if (!value.startsWith("(")) return prefix + value;
    var parts = new HashSet<String>();
    for (String part : value.substring(1, value.length() - 1).split(",")) parts.add(prefix + part.trim());
    return composite.getOrDefault(parts, prefix + value);
  }

  /** Resolve the links in each clause separately. A date path is not a grouping choice. */
  private record Written(Set<String> target, Map<String, Set<String>> groups, Set<String> clock,
      Set<String> filters, List<List<String>> related, Set<String> reverse) {}

  private Written written(String text, String event) {
    var written = new Written(new LinkedHashSet<>(), new LinkedHashMap<>(),
        new LinkedHashSet<>(), new LinkedHashSet<>(), new ArrayList<>(), new LinkedHashSet<>());
    String clause = "target";
    var path = new ArrayList<String>();
    var matcher = TOKENS.matcher(text);
    while (matcher.find()) {
      if (matcher.group(1) == null) {
        if (!matcher.group().startsWith("'") && !matcher.group().startsWith("\""))
          clause = matcher.group().toUpperCase(java.util.Locale.ROOT);
        continue;
      }
      String key = field(matcher.group(1), matcher.group(2));
      if (matcher.group(3) != null) {
        path.add(key);
        continue;
      }
      if (path.isEmpty()) continue;
      if (clause.equals("ON") || clause.equals("WHERE")) {
        var route = new ArrayList<>(path);
        route.add(key);
        written.related.add(route);
      }
      switch (clause) {
        case "FOR" -> written.groups.put(key, Set.copyOf(path));
        case "ON" -> written.clock.addAll(path);
        case "WHERE" -> {
          var direct = outgoing.getOrDefault(event, List.of()).stream()
              .filter(k -> table(targets.get(k)).equals(table(key))).toList();
          require(direct.isEmpty() || direct.contains(path.get(0)),
              "Use the direct relationship to the filter column or clarify.");
          written.filters.addAll(path);
        }
        default -> {
          written.target.addAll(path);
          for (int i = 1; i < path.size(); i++)
            if (path.get(i).equals(targets.get(path.get(i - 1)))) written.reverse.add(path.get(i - 1));
        }
      }
      path.clear();
    }
    return written;
  }

  /** Graph routes run from event to group. Aggregate paths use the opposite direction. */
  List<String> groupingChoices(List<List<String>> routes, Text2PqlPlan plan, Schema schema, String target) {
    if (plan.aggregate() == null || routes.isEmpty() || (routes.size() == 1 && routes.get(0).size() == 1)
        || !groupsByEntity(plan, schema)) return List.of();
    return routes.stream().map(path -> {
      var parts = new ArrayList<String>();
      parts.add(path.get(path.size() - 1));
      for (int i = path.size() - 2; i >= 0; i--) {
        String key = path.get(i);
        parts.add(targets.get(key));
        parts.add(key);
      }
      parts.add(target);
      return String.join(" -> ", parts);
    }).toList();
  }

  private static boolean groupsByEntity(Text2PqlPlan plan, Schema schema) {
    String group = table(plan.groups().get(0));
    return schema.table(group).primaryKey().stream().map(c -> group + "." + c).toList().equals(plan.groups());
  }

  void checkDraft(String text, Text2PqlPlan plan, Schema schema) {
    if (plan.aggregate() == null || !text.contains("->")) return;
    var written = written(text, plan.event());
    require(!groupsByEntity(plan, schema) || written.groups.isEmpty(),
        "Keep the entity primary key alone in FOR EACH. Put the relationship inside the aggregate "
            + "to include entities without events.");
  }

  record Choice(List<String> selected, Map<String, List<String>> roles) {}

  private static final Pattern NEGATIVE = Pattern.compile(
      "(?iU)\\b(?:not|never|avoid|exclud(?:e|ing)|ignor(?:e|ing)|without|except|other than|instead of|rather than)\\b|n['’]t\\b");

  static boolean affirmed(String question, String phrase) {
    String text = withoutLiterals(question);
    for (String clause : text.split("(?iU)[;!?\\n]|\\.(?=\\s|$)|(?=\\b(?:rather than|instead of)\\b)"))
      if (mentions(clause, phrase) && !NEGATIVE.matcher(clause).find()) return true;
    return false;
  }

  /** A shared calendar needs evidence tying a specific link to a clause. */
  private static boolean dateRoles(String question, List<String> options, Written written) {
    var named = new HashSet<String>();
    var assigned = new HashSet<String>();
    for (String key : options) {
      if (!affirmed(question, key)) continue;
      named.add(key);
      var roles = Pattern.compile("(?iU)(?<!\\w)" + Pattern.quote(key)
          + "\\s+(?:for|as)\\s+(?:the\\s+)?(?:time\\s+)?(window|period|clock|filter)\\b"
          + "|\\b(window|period|clock|filter)\\s+(?:follows|uses|using|on|by|is)\\s+" + Pattern.quote(key) + "(?!\\w)")
          .matcher(withoutLiterals(question));
      while (roles.find()) {
        String role = roles.group(1) == null ? roles.group(2) : roles.group(1);
        var used = role.equalsIgnoreCase("filter") ? written.filters : written.clock;
        if (!used.contains(key)) return false;
        assigned.add(key);
      }
    }
    var selected = new HashSet<>(options);
    selected.removeIf(k -> !written.clock.contains(k) && !written.filters.contains(k));
    if (selected.stream().anyMatch(written.clock::contains) && selected.stream().anyMatch(written.filters::contains))
      return !assigned.isEmpty() && ((options.size() == 2 && selected.size() == 2) || assigned.equals(selected));
    return (assigned.isEmpty() ? named : assigned).equals(selected);
  }

  /** Do not infer the filter or clock branch from a different relationship used for grouping. */
  private void checkRelated(Written written, String event, String question) {
    Map<String, List<List<String>>> byDestination = new LinkedHashMap<>();
    for (var route : written.related) {
      String destination = table(route.get(route.size() - 1));
      if (destination.equals(event)) continue;
      var options = byDestination.computeIfAbsent(destination, to -> routes(event, to));
      for (String key : route) {
        // Direct parallel links are checked separately for each clause.
        if (options.size() <= 1 || options.stream().allMatch(p -> p.size() == 1)) break;
        var alternatives = options.stream().map(p -> p.get(0)).distinct().toList();
        if (!alternatives.contains(key)) continue;
        if (alternatives.size() > 1) {
          var named = alternatives.stream().filter(k -> affirmed(question, k)).toList();
          if (named.isEmpty()) named = options.stream().filter(p -> p.size() == 1).map(p -> p.get(0)).toList();
          require(named.equals(List.of(key)), ask(alternatives));
        }
        options = options.stream().filter(p -> p.size() > 1 && p.get(0).equals(key))
            .map(p -> p.subList(1, p.size())).toList();
      }
    }
  }

  Choice choices(String text, Text2PqlPlan plan, String question) {
    var written = written(text, plan.event());
    checkRelated(written, plan.event(), question);
    Set<String> grouping = new LinkedHashSet<>(plan.groups());
    grouping.addAll(written.target);
    written.groups.values().forEach(grouping::addAll);
    composite.forEach((parts, name) -> {
      if (plan.groups().containsAll(parts)) grouping.add(name);
    });
    var selected = new LinkedHashSet<String>();
    var roles = new LinkedHashMap<String, List<String>>();
    var related = new LinkedHashSet<>(written.clock);
    related.addAll(written.filters);
    for (String key : related) {
      if (!targets.containsKey(key)) continue;
      var options = parallel(key);
      if (options.size() == 1) continue;
      // A grouping link can also select events or filter them.
      require(dateRoles(question, options, written), ask(options));
    }
    for (String key : grouping) {
      if (targets.containsKey(key) && parallel(key).size() > 1) roles.put(key, parallel(key));
    }
    if (plan.aggregate() != null && !written.reverse.isEmpty()) {
      for (String key : written.reverse)
        require(affirmed(question, table(key)) || affirmed(question, key),
            "Which table should connect these records? Name the table, for example " + table(key) + ".");
      for (String key : written.target) if (targets.containsKey(key)) selected.add(key);
    }
    for (String group : plan.groups()) {
      if (plan.aggregate() != null && !written.reverse.isEmpty()) break;
      var candidates = paths.get(table(group));
      if (candidates == null || candidates.isEmpty()) continue;
      Set<String> explicit = new HashSet<>(candidates.stream().flatMap(List::stream).toList());
      explicit.retainAll(written.groups.getOrDefault(group, written.target));
      var matching = candidates.stream().filter(p -> p.containsAll(explicit)).toList();
      if (matching.size() != 1) {
        var alternatives = matching.isEmpty() ? candidates : matching;
        throw new Rejected(pathQuestion(alternatives));
      }
      var path = matching.get(0);
      selected.addAll(path);
      for (int i = 0; i < path.size(); i++) {
        Set<String> options = new LinkedHashSet<>();
        for (var option : candidates)
          if (option.size() > i && path.subList(0, i).equals(option.subList(0, i))) options.add(option.get(i));
        if (options.size() > 1) roles.put(path.get(i), List.copyOf(options));
      }
    }
    related.addAll(grouping);
    related.addAll(selected);
    for (String key : related) {
      if (mentions(question, key) && !affirmed(question, key))
        throw new Rejected(roles.containsKey(key) ? ask(roles.get(key))
            : "Which relationship should I use instead of " + key + "?");
    }
    roles.entrySet().removeIf(entry -> {
      var named = entry.getValue().stream().filter(k -> !written.clock.contains(k)
          && !written.filters.contains(k) && affirmed(question, k)).toList();
      require(named.size() != 1 || entry.getKey().equals(named.get(0)), ask(entry.getValue()));
      return named.size() == 1;
    });
    return new Choice(List.copyOf(selected), roles);
  }

  private static String pathQuestion(List<List<String>> alternatives) {
    int length = alternatives.stream().mapToInt(List::size).min().orElse(0);
    for (int i = 0; i < length; i++) {
      var keys = new LinkedHashSet<String>();
      for (var route : alternatives) keys.add(route.get(i));
      if (keys.size() > 1) return ask(List.copyOf(keys));
    }
    return "Which relationship should define this group?";
  }

  static String ask(List<String> names) {
    return "Which relationship should I use, " + String.join(" or ", names) + "?";
  }

  /** Include configured clocks along the selected path, resolving linked dates to physical fields. */
  Set<String> clocks(Schema schema, String clock, Text2PqlPlan plan, Choice choice) {
    var result = new LinkedHashSet<String>();
    if (clock.isEmpty()) return result;
    result.add(clock);
    var tables = new LinkedHashSet<String>();
    tables.add(table(clock));
    tables.add(plan.event());
    for (String group : plan.groups()) tables.add(table(group));
    for (String link : choice.selected()) tables.add(table(link));
    for (String name : tables) {
      var metadata = schema.table(name);
      metadata.timeColumn().ifPresent(c -> result.add(resolveClock(name, c)));
      for (String later : metadata.laterTimeColumns()) result.add(resolveClock(name, later));
    }
    return result;
  }

  private String resolveClock(String owner, String field) {
    while (field.contains(".")) {
      String target = targets.get(owner + "." + table(field));
      require(target != null, "Which date should define the prediction window?");
      owner = table(target);
      field = column(field);
    }
    return owner + "." + field;
  }

  void confirm(Choice choice, Map<String, String> roles, String question,
      String interval, Text2PqlPlan plan) {
    for (var entry : choice.roles().entrySet()) {
      var key = entry.getKey();
      var quote = roles.getOrDefault(key, "").replace("\"", "").trim();
      var options = entry.getValue();
      require(!quote.isEmpty() && affirmed(question, quote) && !Text2PqlTime.intervalOnly(question, quote)
          && options.stream().filter(roles::containsKey).count() == 1, ask(options));
      // The event defining the time window does not by itself assign records to a group.
      require(!mentions(interval, quote) || mentions(question, key), ask(options));
      var words = terms(Text2PqlTime.withoutPeriods(quote));
      words.removeAll(Set.of("the", "total", "sum", "count", "for", "each", "per", "by"));
      words.removeAll(terms(column(plan.target())));
      for (String value : plan.filters().values()) words.removeAll(terms(value));
      for (String group : plan.groups()) {
        if (options.contains(group)) continue;
        require(!mentions(quote, group) && !mentions(group, quote), ask(options));
        words.removeAll(terms(group));
      }
      if (!Text2PqlPlan.namesAttribute(quote, column(key))) words.removeAll(terms(plan.event()));
      require(supportsRole(words, key, options), ask(options));
    }
  }

  /** A word must distinguish the selected key or its destination from other branches. */
  private boolean supportsRole(Set<String> words, String key, List<String> links) {
    var supported = new HashSet<String>();
    for (String word : words) {
      var matching = links.stream().filter(link -> terms(column(link) + " " + table(targets.get(link))).stream().anyMatch(k ->
          word.equals(k) || k.length() >= 3 && (word.equals(k + "ed") || word.equals(k + "ing")
              || word.equals(k + k.charAt(k.length() - 1) + "ing")
              || !k.matches(".*[aeiou].*") && word.replaceAll("[aeiou]", "").startsWith(k)))).toList();
      if (matching.size() == 1) supported.add(matching.get(0));
    }
    return supported.equals(Set.of(key));
  }
}
