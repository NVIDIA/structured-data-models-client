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
  private record Written(List<String> target, Map<String, List<String>> groups, Set<String> clock,
      Set<String> filters, List<List<String>> related) {}

  private Written written(String text, String event) {
    var written = new Written(new ArrayList<>(), new LinkedHashMap<>(),
        new LinkedHashSet<>(), new LinkedHashSet<>(), new ArrayList<>());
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
        case "FOR" -> written.groups.put(key, List.copyOf(path));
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

  private static String[] linkClauses(String question) {
    return withoutLiterals(question).split("(?iU)[;!?\\n]|\\.(?=\\s|$)|(?=\\b(?:rather than|instead of)\\b)");
  }

  static boolean affirmed(String question, String phrase) {
    for (String clause : linkClauses(question))
      if (mentions(clause, phrase) && !negated(clause)) return true;
    return false;
  }

  private static final String DATE_ROLE = "(?:the\\s+)?(?:\\w+\\s+)?(window|period|clock|filter)\\b";
  private static final String DATE_ROLES = "(?:both\\s+)?" + DATE_ROLE + "(?:\\s+and\\s+" + DATE_ROLE + ")?";

  /** Check each requested use of a link, including roles absent from the draft. */
  private static void dateRoles(String question, List<String> options, Written written,
      List<Map<String, String>> turns) {
    var window = new HashSet<>(options);
    window.retainAll(written.clock);
    var where = new HashSet<>(options);
    where.retainAll(written.filters);
    var selected = new HashSet<>(window);
    selected.addAll(where);
    String alternatives = String.join(" or ", options.stream().sorted().toList()) + "?";
    var prompts = Map.of("window", "Which relationship should I use for the window, " + alternatives,
        "filter", "Which relationship should I use for the filter, " + alternatives);
    var assigned = new HashSet<String>();
    var resolved = new HashSet<String>();
    for (String role : List.of("window", "filter")) {
      String reply = clarification(turns, prompts.get(role));
      for (String key : options) {
        if (!key.equalsIgnoreCase(reply)) continue;
        require((role.equals("filter") ? where : window).contains(key), prompts.get(role));
        assigned.add(key);
        resolved.add(role);
      }
    }
    var named = new HashSet<String>();
    String[] clauses = linkClauses(question);
    for (String key : options) {
      var pattern = Pattern.compile("(?iU)(?<!\\w)" + Pattern.quote(key) + "\\s+(?:for|as)\\s+" + DATE_ROLES
          + "|\\b" + DATE_ROLES + "\\s+(?:follows?|uses?|using|on|by|is|are)\\s+" + Pattern.quote(key) + "(?!\\w)");
      for (String clause : clauses) {
        if (!mentions(clause, key)) continue;
        boolean negative = negated(clause);
        if (!negative) named.add(key);
        var roles = pattern.matcher(clause);
        while (roles.find()) {
          for (int i = 1; i <= roles.groupCount(); i++) {
            if (roles.group(i) == null) continue;
            String role = roles.group(i).equalsIgnoreCase("filter") ? "filter" : "window";
            if (resolved.contains(role)) continue;
            var used = role.equals("filter") ? where : window;
            require(used.contains(key) != negative, prompts.get(role));
            if (!negative) assigned.add(key);
          }
        }
      }
    }
    if (selected.isEmpty()) return;
    if (!window.isEmpty() && !where.isEmpty()) {
      require(!assigned.isEmpty() && ((options.size() == 2 && selected.size() == 2) || assigned.equals(selected)),
          prompts.get(assigned.containsAll(window) ? "filter" : "window"));
    } else {
      require((assigned.isEmpty() ? named : assigned).equals(selected), prompts.get(window.isEmpty() ? "filter" : "window"));
    }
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

  /** FOR EACH runs from event to group. An aggregate spells that route backwards. */
  private boolean crossesBridge(List<String> path, boolean fromEvent, String question) {
    boolean bridge = false;
    for (int i = 1; i < path.size(); i++) {
      String key = path.get(fromEvent ? i : i - 1);
      String parent = path.get(fromEvent ? i - 1 : i);
      if (!parent.equals(targets.get(key))) continue;
      require(affirmed(question, table(key)) || affirmed(question, key),
          "Which table should connect these records? Name the table, for example " + table(key) + ".");
      bridge = true;
    }
    return bridge;
  }

  Choice choices(String text, Text2PqlPlan plan, String question) {
    return choices(text, plan, question, List.of());
  }

  Choice choices(String text, Text2PqlPlan plan, String request, List<Map<String, String>> turns) {
    // A literal test on a foreign key neither selects nor rejects its link.
    String question = plan.filters().isEmpty() ? request
        : Text2PqlEvidence.comparisons(plan.filters().keySet()).matcher(request)
            .replaceAll(m -> m.group(1) == null ? java.util.regex.Matcher.quoteReplacement(m.group()) : " ");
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
    // Check explicit roles even when the draft omits the link or only groups on it.
    var calendars = new LinkedHashSet<>(related);
    String lower = question.toLowerCase(java.util.Locale.ROOT);
    for (String key : targets.keySet())
      if (lower.contains(key.toLowerCase(java.util.Locale.ROOT))) calendars.add(key);
    var checked = new HashSet<String>();
    for (String key : calendars) {
      if (!targets.containsKey(key) || checked.contains(key)) continue;
      var options = parallel(key);
      if (options.size() == 1) continue;
      checked.addAll(options);
      // A grouping link can also select events or filter them.
      dateRoles(question, options, written, turns);
    }
    for (String key : grouping) {
      if (targets.containsKey(key) && parallel(key).size() > 1) roles.put(key, parallel(key));
    }
    boolean targetBridge = plan.aggregate() != null && crossesBridge(written.target, false, question);
    if (targetBridge) selected.addAll(destinations(written.target).keySet());
    for (String group : plan.groups()) {
      var dimension = written.groups.get(group);
      if (plan.aggregate() != null && dimension != null && crossesBridge(dimension, true, question)) {
        selected.addAll(destinations(dimension).keySet());
        continue;
      }
      if (targetBridge) continue;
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
