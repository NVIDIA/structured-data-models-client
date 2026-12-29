// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static com.nvidia.sdm.Text2Pql.*;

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
        paths.put(goal, new ArrayList<>());
        visit(plan.event(), goal, new HashSet<>(), new ArrayList<>());
      }
    }
  }

  private void visit(String from, String to, Set<String> seen, List<String> chain) {
    seen.add(from);
    for (String key : outgoing.getOrDefault(from, List.of())) {
      String next = table(targets.get(key));
      if (seen.contains(next)) continue;
      require(++visits <= 4096 && paths.get(to).size() < 64, "Which relationship should define the groups?");
      chain.add(key);
      if (next.equals(to)) paths.get(to).add(List.copyOf(chain));
      else if (chain.size() < 6) visit(next, to, seen, chain);
      chain.remove(chain.size() - 1);
    }
    seen.remove(from);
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
      "'(?:[^'\\\\]|\\\\.)*'|\"(?:[^\"\\\\]|\\\\.)*\"|(" + ID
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
      Set<String> filters) {}

  private Written written(String text, String event) {
    var written = new Written(new LinkedHashSet<>(), new LinkedHashMap<>(),
        new LinkedHashSet<>(), new LinkedHashSet<>());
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
        default -> written.target.addAll(path);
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

  Choice choices(String text, Text2PqlPlan plan, String question) {
    var written = written(text, plan.event());
    Set<String> grouping = new LinkedHashSet<>(plan.groups());
    grouping.addAll(written.target);
    written.groups.values().forEach(grouping::addAll);
    composite.forEach((parts, name) -> {
      if (plan.groups().containsAll(parts)) grouping.add(name);
    });
    var selected = new LinkedHashSet<String>();
    var roles = new LinkedHashMap<String, List<String>>();
    for (var used : List.of(written.clock, written.filters)) {
      var other = used == written.clock ? written.filters : written.clock;
      for (String key : used) {
        if (!targets.containsKey(key)) continue;
        List<String> options = parallel(key);
        var cited = options.stream().filter(k -> !grouping.contains(k) && !other.contains(k)
            && mentions(question, k)).toList();
        require(cited.size() != 1 || key.equals(cited.get(0)), ask(options));
      }
    }
    for (String key : grouping) {
      if (targets.containsKey(key) && parallel(key).size() > 1) roles.put(key, parallel(key));
    }
    for (String group : plan.groups()) {
      var candidates = paths.get(table(group));
      if (candidates == null || candidates.isEmpty()) continue;
      Set<String> explicit = new HashSet<>(candidates.stream().flatMap(List::stream).toList());
      explicit.retainAll(written.groups.getOrDefault(group, written.target));
      var matching = candidates.stream().filter(p -> p.containsAll(explicit)).toList();
      require(matching.size() == 1, "Which relationship should define this group?");
      var path = matching.get(0);
      selected.addAll(path);
      for (int i = 0; i < path.size(); i++) {
        Set<String> options = new LinkedHashSet<>();
        for (var option : candidates)
          if (option.size() > i && path.subList(0, i).equals(option.subList(0, i))) options.add(option.get(i));
        if (options.size() > 1) roles.put(path.get(i), List.copyOf(options));
      }
    }
    roles.entrySet().removeIf(entry -> {
      var named = entry.getValue().stream().filter(k -> !written.clock.contains(k)
          && !written.filters.contains(k) && mentions(question, k)).toList();
      require(named.size() != 1 || entry.getKey().equals(named.get(0)), ask(entry.getValue()));
      return named.size() == 1;
    });
    return new Choice(List.copyOf(selected), roles);
  }

  private static String ask(List<String> names) {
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

  void confirm(Choice choice, Map<String, String> roles, String question, String context,
      String interval, Text2PqlPlan plan) {
    for (var entry : choice.roles().entrySet()) {
      var key = entry.getKey();
      var quote = roles.getOrDefault(key, "").replace("\"", "").trim();
      var options = entry.getValue();
      require(!quote.isEmpty() && (mentions(question, quote) || mentions(context, quote))
          && options.stream().filter(roles::containsKey).count() == 1, ask(options));
      // The event defining the time window does not by itself assign records to a group.
      require(!mentions(interval, quote) || mentions(question, key), ask(options));
      var words = terms(Text2PqlTime.withoutPeriods(quote));
      words.removeAll(Set.of("the", "total", "sum", "count", "for", "each", "per", "by"));
      words.removeAll(terms(column(plan.target())));
      for (String group : plan.groups()) {
        if (options.contains(group)) continue;
        require(!mentions(quote, group) && !mentions(group, quote), ask(options));
        words.removeAll(terms(group));
      }
      if (!Text2PqlPlan.namesAttribute(quote, column(key))) words.removeAll(terms(plan.event()));
      var links = parallel(key);
      if (links.size() > 1) {
        words.removeAll(terms(table(targets.get(key))));
        require(supportsRole(words, key, links), ask(options));
      }
      require(!words.isEmpty(), ask(options));
    }
  }

  /** Only words distinguishing exactly one of the parallel links count as evidence. */
  private static boolean supportsRole(Set<String> words, String key, List<String> links) {
    var supported = new HashSet<String>();
    for (String word : words) {
      var matching = links.stream().filter(link -> terms(column(link)).stream().anyMatch(k ->
          word.equals(k) || k.length() >= 3 && (word.equals(k + "ed") || word.equals(k + "ing")
              || word.equals(k + k.charAt(k.length() - 1) + "ing")
              || !k.matches(".*[aeiou].*") && word.replaceAll("[aeiou]", "").startsWith(k)))).toList();
      if (matching.size() == 1) supported.add(matching.get(0));
    }
    return supported.equals(Set.of(key));
  }
}
