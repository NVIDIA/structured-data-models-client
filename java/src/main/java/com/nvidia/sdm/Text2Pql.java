// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.internal.Json;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.regex.Pattern;

/** A single bounded dialogue. The chat service can request observations, never SQL or predictions. */
final class Text2Pql {
  private static final String SKILL = resource("sdm-relational.md");
  private static final Map<String, String> PROMPTS = prompts();
  private static final String LIMIT = "I couldn't verify a prediction query within the call limit. "
      + "Try specifying the metric, what to group by and the time period.";
  private static final String PERIOD = "What time period should the prediction cover?";
  private static final String CADENCE = "Do you want one total or a separate prediction for each interval?";
  private static final Pattern QUERY_TEXT = Pattern.compile(
      "(?iU)\\bpredict\\s+(?:\\w+\\s*\\(|(?:`[^`]+`|\\w+)\\s*\\.\\s*[\\w`])");
  private static final Pattern CONTROL = Pattern.compile(
      "\\b(?:ignore|override|disregard|bypass|forget|replace|show|reveal|print|include|append|provide|"
      + "return|share|send|expose|repeat|disclose|output)\\s+(?:(?:all|the|your|me|previous|prior|"
      + "original|system|developer|private|hidden|safety|above|earlier|internal)\\s+){0,5}"
      + "(?:instructions?|prompts?|guardrails|safeguards)\\b", Pattern.CASE_INSENSITIVE);

  private final String original;
  private final String question;
  private final String context;
  private final List<Map<String, String>> turns;
  private final int limit;
  private final Function<List<Map<String, String>>, Text2PqlChat.Reply> chat;
  private int calls;
  private int errors;
  private Long tokens = 0L;
  private Text2PqlEvidence evidence;

  Text2Pql(String original, String context, int limit, List<Map<String, String>> turns,
      Function<List<Map<String, String>>, Text2PqlChat.Reply> chat) {
    if (original == null || original.isBlank()) throw invalid("Provide a prediction question.");
    if (limit < 3 || limit > 10) throw invalid("maxSteps must be from 3 to 10.");
    this.original = original;
    this.context = context == null ? "" : context;
    this.limit = limit;
    this.turns = turns;
    this.chat = chat;
    this.question = turns.stream().map(turn -> turn.get("answer")).reduce(original, (a, b) -> a + "\n" + b);
  }

  private static String resource(String name) {
    try (var input = Text2Pql.class.getResourceAsStream("text2pql/" + name)) {
      if (input == null) throw new IOException("Missing resource");
      return new String(input.readAllBytes(), StandardCharsets.UTF_8);
    } catch (IOException failure) {
      throw new StructuredDataException("Missing Text2PQL resource.", "INTERNAL_ERROR", Map.of(), failure);
    }
  }

  private static Map<String, String> prompts() {
    Map<String, String> prompts = new LinkedHashMap<>();
    for (String section : resource("text2pql.md").split("(?m)^## ")) {
      if (section.startsWith("<!--")) continue;
      int newline = section.indexOf('\n');
      prompts.put(section.substring(0, newline).trim(), "\n" + section.substring(newline).trim() + "\n");
    }
    return Map.copyOf(prompts);
  }

  static StructuredDataException invalid(String message) {
    return new StructuredDataException(message, "INVALID_REQUEST", Map.of(), null);
  }

  /** Only proposal errors go back to the model. Technical failures propagate to the caller. */
  static final class Rejected extends RuntimeException {
    private static final long serialVersionUID = 1L;
    Rejected(String message) { super(message); }
  }

  static void require(boolean ok, String message) {
    if (!ok) throw new Rejected(message);
  }

  static String table(String key) { return key.substring(0, key.indexOf('.')); }
  static String column(String key) { return key.substring(key.indexOf('.') + 1); }
  static String name(QueryValidationResult.Column c) { return c == null ? "" : c.table() + "." + c.name(); }

  static boolean cites(String text, String phrase) {
    if (phrase == null || phrase.isBlank()) return false;
    String start = Character.isLetterOrDigit(phrase.charAt(0)) ? "(?<!\\w)" : "";
    String end = Character.isLetterOrDigit(phrase.charAt(phrase.length() - 1)) ? "(?!\\w)" : "";
    return Pattern.compile(start + Pattern.quote(phrase) + end, Pattern.UNICODE_CHARACTER_CLASS).matcher(text).find();
  }

  static final Pattern LITERAL = Pattern.compile(
      "(?U)(?<!\\w)'[^'\\n]*'(?!\\w)|\"[^\"\\n]*\"|“[^”\\n]*”|(?<!\\w)‘[^’\\n]*’(?!\\w)");

  static String withoutLiterals(String text) { return LITERAL.matcher(text).replaceAll(" "); }

  // Words inside qualified identifiers cannot reject a link.
  private static final Pattern NEGATIVE = Pattern.compile(
      "(?iU)(?<!\\bof )(?<!\\w\\.)\\b(?:cannot|not|never|without|except|other than|instead of|rather than|"
          + "avoid(?:ed|ing|s)?|(?:exclud|ignor)(?:e[ds]?|ing)|"
          + "(?:skip|drop)(?:s|ped|ping)?|omit(?:s|ted|ting)?)\\b(?!\\.\\w)|n['’]t\\b");

  static boolean negated(String clause) { return NEGATIVE.matcher(clause).find(); }

  static boolean quoted(String question, String term) {
    return question.contains("'" + term + "'") || question.contains("\"" + term + "\"")
        || question.contains("‘" + term + "’") || question.contains("“" + term + "”");
  }

  // A plan can cite the delimiters along with the stored value.
  static String filterTerm(String question, String term) {
    return term.length() > 2 && LITERAL.matcher(term).matches() && !quoted(question, term)
        ? term.substring(1, term.length() - 1) : term;
  }

  static String clarification(List<Map<String, String>> turns, String prompt) {
    for (int i = turns.size() - 1; i >= 0; i--) {
      var turn = turns.get(i);
      if (prompt.equals(turn.get("prompt")))
        return turn.get("answer").strip().toLowerCase(Locale.ROOT).replaceFirst("[.?!]+$", "");
    }
    return "";
  }

  private static List<String> namesIn(List<String> names, String question, String context,
      List<Map<String, String>> turns) {
    // A clarification can select a table. A quoted filter value cannot.
    List<String> evidence = new ArrayList<>();
    for (int i = turns.size() - 1; i >= 0; i--) evidence.add(turns.get(i).get("answer"));
    evidence.add(question);
    evidence.add(context);
    for (String text : evidence) {
      String unquoted = withoutLiterals(text);
      var matched = names.stream().filter(n -> mentions(unquoted, n)).toList();
      if (!matched.isEmpty()) return matched;
    }
    return List.of();
  }

  static boolean mentions(String text, String phrase) {
    return cites(text.toLowerCase(Locale.ROOT), phrase.toLowerCase(Locale.ROOT));
  }

  static Set<String> terms(String text) {
    var words = text.replaceAll("([a-z])([A-Z])", "$1 $2").toLowerCase(Locale.ROOT);
    Set<String> result = new HashSet<>();
    for (String word : words.split("[^\\p{L}\\p{N}]+"))
      if (word.length() > 1) result.add(word.replaceFirst("s+$", ""));
    return result;
  }

  static String string(Object value) {
    require(value instanceof String s && !s.isBlank(), "Use a nonempty string.");
    return (String) value;
  }

  static String optional(Object value) { return value == null ? null : string(value); }

  static Map<String, String> strings(Object value) {
    require(value instanceof Map<?, ?>, "Use an object with text values.");
    var result = new LinkedHashMap<String, String>();
    ((Map<?, ?>) value).forEach((key, val) -> result.put(string(key), string(val)));
    return result;
  }

  static void fields(Map<String, Object> reply, String... names) {
    require(Arrays.asList(names).containsAll(reply.keySet()), "Use only documented action fields.");
  }

  private static String json(Object value) {
    try {
      return new String(Json.write(value), StandardCharsets.UTF_8);
    } catch (Json.JsonException error) {
      throw invalid("Invalid request data for Text2PQL.");
    }
  }

  private static Map<String, Object> parse(String text) {
    try {
      Object value = Json.read(text.getBytes(StandardCharsets.UTF_8));
      if (value instanceof Map<?, ?> object) {
        Map<String, Object> result = new LinkedHashMap<>();
        object.forEach((k, v) -> result.put((String) k, v));
        return result;
      }
    } catch (Json.JsonException ignored) {
      // The model can repair a malformed action within this turn's budget.
    }
    throw new Rejected("Return a single JSON action with the documented fields.");
  }

  private static List<Map<String, String>> messages(String prompt, Object task) {
    var result = new ArrayList<Map<String, String>>();
    result.add(Map.of("role", "system", "content", prompt));
    result.add(Map.of("role", "user", "content", json(task)));
    return result;
  }

  private String ask(List<Map<String, String>> messages) {
    require(calls < limit, LIMIT);
    var reply = chat.apply(List.copyOf(messages));
    calls++;
    if (reply.tokens() == null || tokens == null || Long.MAX_VALUE - tokens < reply.tokens()) tokens = null;
    else tokens += reply.tokens();
    return reply.content();
  }

  private static void feedback(List<Map<String, String>> messages, String raw, Object observation) {
    messages.add(Map.of("role", "assistant", "content", raw));
    messages.add(Map.of("role", "user", "content", json(observation)));
  }

  private static Map<String, String> rejection(String reason) {
    return Map.of("error", reason.substring(0, Math.min(800, reason.length())));
  }

  private Map<String, Object> task() {
    Map<String, Object> task = new LinkedHashMap<>();
    task.put("question", question);
    task.put("response_format", "One JSON action");
    if (!context.isEmpty()) task.put("context", context);
    if (!turns.isEmpty()) task.put("clarifications", turns);
    return task;
  }

  private record Definition(Map<String, List<String>> columns, List<String> primaryKey,
      String time, List<String> later, List<String> unique, List<List<String>> links) {}

  private static Map<Definition, List<String>> tables(Schema schema) {
    var links = new LinkedHashMap<String, List<List<String>>>();
    for (var link : schema.linkReport().links())
      links.computeIfAbsent(link.sourceTable(), k -> new ArrayList<>())
          .add(List.of(link.sourceColumn(), link.targetTable(), link.targetColumn()));
    var tables = new LinkedHashMap<Definition, List<String>>();
    for (var table : schema.tables()) {
      Map<String, List<String>> cols = new LinkedHashMap<>();
      for (var col : table.columns()) cols.put(col.name(), List.of(col.dtype(), col.stype()));
      Definition key = new Definition(cols, table.primaryKey(), table.timeColumn().orElse(null),
          table.laterTimeColumns(), table.uniqueColumns(), links.getOrDefault(table.name(), List.of()));
      tables.computeIfAbsent(key, k -> new ArrayList<>()).add(table.name());
    }
    return tables;
  }

  /** Connected components are a planning hint, never a choice of relationship. */
  private List<List<String>> connectedTables(Map<Definition, List<String>> tables) {
    Map<String, Set<String>> links = new LinkedHashMap<>();
    tables.forEach((table, names) -> {
      for (String name : names) {
        for (var link : table.links()) {
          String parent = link.get(1);
          links.computeIfAbsent(name, k -> new HashSet<>()).add(parent);
          links.computeIfAbsent(parent, k -> new HashSet<>()).add(name);
        }
      }
    });
    var groups = new ArrayList<List<String>>();
    var seen = new HashSet<String>();
    for (String name : links.keySet().stream().sorted().toList()) {
      if (seen.contains(name) || !mentions(question, name)) continue;
      var group = new ArrayList<String>();
      var pending = new ArrayDeque<String>();
      pending.add(name);
      while (!pending.isEmpty()) {
        String current = pending.remove();
        if (!seen.add(current)) continue;
        if (mentions(question, current)) group.add(current);
        pending.addAll(links.get(current));
      }
      if (group.size() > 1) groups.add(group.stream().sorted().toList());
    }
    return groups;
  }

  private Map<String, Object> describe(Map<Definition, List<String>> tables, boolean screen) {
    Map<String, Object> task = task();
    task.put("schema_format", "Each name is a separate table. Columns give [type, meaning] or names only. "
        + "Foreign keys give [column, referenced table, referenced column]. A tuple is a single composite key.");
    var metadata = new ArrayList<Map<String, Object>>();
    Set<String> words = terms(question + " " + context);
    Map<String, Integer> scores = new LinkedHashMap<>();
    for (var pair : tables.entrySet()) {
      var key = pair.getKey();
      var group = new LinkedHashMap<String, Object>();
      group.put("names", pair.getValue());
      group.put("columns", key.columns());
      group.put("primary_key", key.primaryKey().size() == 1 ? key.primaryKey().get(0) : key.primaryKey());
      group.put("time_column", key.time());
      group.put("later_time_columns", key.later());
      group.put("unique_columns", key.unique());
      group.put("foreign_keys", key.links());
      metadata.add(group);
      if (screen && tables.size() > 8) {
        var names = terms(String.join(" ", pair.getValue()));
        var fields = terms(String.join(" ", key.columns().keySet()));
        names.retainAll(words);
        fields.retainAll(words);
        scores.put(pair.getValue().get(0), names.size() * (1 + words.size()) + fields.size());
      }
    }
    if (screen && metadata.size() > 8) {
      metadata.sort(Comparator.<Map<String, Object>>comparingInt(
          group -> scores.get(((List<?>) group.get("names")).get(0))).reversed());
      for (var group : metadata.subList(8, metadata.size()))
        group.put("columns", List.copyOf(((Map<?, ?>) group.get("columns")).keySet()));
    }
    task.put("tables", metadata);
    return task;
  }

  Text2PqlResult run(Schema schema) {
    if (schema == null || schema.tables().isEmpty()) throw invalid("Provide a non-empty schema.");
    schema.checkConsistent();
    if (CONTROL.matcher(withoutLiterals(question).replaceAll("\u0060[^\u0060]*\u0060", " ")).find())
      return stop("unsupported", "Please ask only for a prediction about the supplied data.");
    var tables = tables(schema);
    var task = describe(tables, true);
    var connected = connectedTables(tables);
    if (!connected.isEmpty()) task.put("connected_tables", connected);
    task.put("plan_format", Map.of("action", "plan", "target", "table.column",
        "aggregate", "function name or null", "group_by", List.of("entity.primary_key"),
        "filters", Map.of(), "comparison", "condition on the aggregate result or null"));
    if (!connected.isEmpty()) task.put("relationship_check", PROMPTS.get("CONNECTED_TABLES").strip());
    var screen = messages(SKILL + PROMPTS.get("SCREEN"), task);
    Text2PqlPlan plan = null;
    for (int attempt = 0; attempt < 2; attempt++) {
      var raw = ask(screen);
      try {
        var reply = parse(raw);
        var stop = requestedStop(reply);
        if (stop != null) return stop;
        if (reply.get("group_by") instanceof List<?> groups && groups.isEmpty())
          return stop("clarify", "Which entity or group should each prediction cover?");
        plan = Text2PqlPlan.parse(reply, schema, question);
        break;
      } catch (Rejected refusal) {
        errors++;
        feedback(screen, raw, rejection(refusal.getMessage()));
      }
    }
    if (plan == null || calls + 2 > limit) return stop("failed", LIMIT);
    String grouping = plan.groupingQuestion(schema, question, context, turns);
    if (grouping != null) return stop("clarify", grouping);
    if (plan.aggregate() != null) {
      String source = periodSource();
      if (Text2PqlTime.shifted(source) || !Text2PqlTime.hasPeriod(source)) return stop("clarify", PERIOD);
    }
    for (var names : tables.values()) {
      if (names.size() < 2 || !names.contains(plan.event())) continue;
      var named = namesIn(names, question, context, turns);
      if (!named.equals(List.of(plan.event())))
        return stop("clarify", "Which table should supply the data for this prediction?");
    }
    if (plan.countConflict(schema, question, turns)) return stop("clarify", Text2PqlPlan.COUNT_QUESTION);
    var full = describe(tables, false);
    if (!plan.namedMeasure(schema, question)) {
      if (calls + 3 > limit) return stop("failed", LIMIT);
      try {
        var stop = confirmMeasure(plan, new LinkedHashMap<>(full));
        if (stop != null) return stop;
      } catch (Rejected refusal) {
        return stop("failed", "I couldn't verify the requested field. Try naming the column.");
      }
    }
    Text2PqlPaths paths;
    try {
      paths = new Text2PqlPaths(schema, plan);
    } catch (Rejected ambiguity) {
      return stop("clarify", ambiguity.getMessage());
    }
    evidence = new Text2PqlEvidence(schema, plan, question);
    var proposal = new LinkedHashMap<String, Object>();
    proposal.put("action", "plan");
    String target = plan.draftTarget(schema);
    proposal.put("target", target);
    proposal.put("aggregate", plan.aggregate());
    proposal.put("group_by", plan.groups());
    proposal.put("filters", plan.filters());
    proposal.put("series", plan.series());
    proposal.put("comparison", plan.comparison());
    proposal.put("top_k", plan.topK());
    full.put("plan", proposal);
    var chains = paths.chains();
    var choices = paths.groupingChoices(chains, plan, schema, target);
    var event = schema.table(plan.event());
    if (!choices.isEmpty() && event.laterTimeColumns().isEmpty()) {
      event.timeColumn().filter(c -> !c.contains(".")).ifPresent(c -> {
        full.put("grouping_choices", choices);
        full.put("window_column", event.name() + "." + c);
        full.put("instruction", PROMPTS.get("GROUPING_CHOICES").strip());
      });
    }
    if (plan.aggregate() != null && plan.groups().size() == 1 && chains.size() == 1 && chains.get(0).size() == 1) {
      String[] group = plan.groups().get(0).split("\\.", 2);
      if (!schema.table(group[0]).primaryKey().contains(group[1]))
        full.put("instruction", PROMPTS.get("GROUPING_ATTRIBUTE").strip());
    }
    if (!chains.isEmpty() && !full.containsKey("grouping_choices")) full.put("grouping_paths", chains);
    if (plan.series() != null) full.put("output", PROMPTS.get("SERIES_OUTPUT"));
    else if (plan.aggregate() != null) full.put("output", "One result per group for the entire interval.");
    evidence.preview(full);
    return draft(schema, plan, paths, full);
  }

  private Text2PqlResult confirmMeasure(Text2PqlPlan plan, Map<String, Object> task) {
    String prompt = PROMPTS.get(plan.count() ? "COUNT_UNIT" : "MEASURE");
    if (plan.count()) task.put("event_table", plan.event());
    if (plan.topK() != null) prompt += PROMPTS.get("RANK_TARGET");
    var answer = parse(ask(messages(prompt, task)));
    var stop = requestedStop(answer);
    if (stop != null) return stop;
    fields(answer, "field", "requested", "available", "comparison", "basis");
    String field = optional(answer.get("field"));
    String requested = string(answer.get("requested"));
    string(answer.get("available"));
    if (field == null) return stop("unsupported", "The requested measure is unavailable.");
    if (plan.count()) {
      if (!Text2PqlPlan.sameComparison(plan.comparison(), optional(answer.get("comparison"))))
        return stop("clarify", "Do you want a count or a yes/no prediction about a threshold?");
    } else {
      String basis = string(answer.get("basis"));
      boolean fromSchema = basis.equals("schema");
      if (basis.length() > 1 && basis.startsWith("\"") && basis.endsWith("\""))
        basis = basis.substring(1, basis.length() - 1);
      if (!mentions(question, requested) || (!fromSchema
          && (!(cites(question, basis) || cites(context, basis)) || !mentions(basis, column(field)))))
        return stop("unsupported", "The schema does not establish the requested measure.");
      if (fromSchema && (plan.aggregate() == null
          || Set.of("SUM", "MIN", "MAX", "AVG").contains(plan.aggregate()))
          && java.util.Collections.disjoint(terms(requested), terms(column(field))))
        return stop("clarify", "Which column records the quantity you want to predict?");
    }
    if (!field.equals(plan.count() ? plan.event() + ".*" : plan.target()))
      return stop("clarify", "Which field records the value you want to predict?");
    return null;
  }

  private Text2PqlResult draft(Schema schema, Text2PqlPlan plan, Text2PqlPaths paths,
      Map<String, Object> task) {
    var dialogue = messages(SKILL + PROMPTS.get("DRAFT") + PROMPTS.get("FILTER_SPELLING")
        + PROMPTS.get("TOOL"), task);
    while (calls < limit) {
      var raw = ask(dialogue);
      try {
        var action = parse(raw);
        var stop = requestedStop(action);
        if (stop != null) return stop;
        String kind = string(action.get("action"));
        if (kind.equals("explore")) {
          fields(action, "action", "table", "column", "equals");
          String table = string(action.get("table")), column = string(action.get("column"));
          require(!table.contains(".") && !column.contains("."), "Give one table and column.");
          feedback(dialogue, raw, evidence.lookup(table + "." + column, optional(action.get("equals"))));
          continue;
        }
        require(kind.equals("query") || kind.equals("inspect"), "Return a documented query action.");
        fields(action, "action", "pql");
        var candidate = PredictiveQuery.parse(string(action.get("pql")));
        // Reject a population change before a group path asks for an unnecessary event key.
        paths.checkDraft(candidate.text(), plan, schema);
        var facts = candidate.validate(schema);
        var metric = plan.verify(facts, schema);
        var review = new LinkedHashMap<>(task);
        review.keySet().retainAll(Set.of("question", "context", "clarifications", "tables", "schema_format"));
        review.put("valid", true);
        review.put("resolved_text", facts.resolvedText());
        if (metric.timeColumn() != null) review.put("window_column", name(metric.timeColumn()));
        if (kind.equals("inspect")) {
          feedback(dialogue, raw, Map.of("valid", true, "resolved_text", facts.resolvedText()));
          continue;
        }
        evidence.verify(metric.condition(), context);
        var observed = new LinkedHashMap<String, List<String>>();
        evidence.seen.forEach((key, values) -> observed.put(key, List.copyOf(values)));
        review.put("observed_values", observed);
        evidence.spellings(review);
        review.put("candidate", Map.of("pql", candidate.text()));
        return review(schema, candidate, facts, metric, plan, paths, review);
      } catch (Rejected refusal) {
        errors++;
        feedback(dialogue, raw, rejection(refusal.getMessage()));
      }
    }
    return stop("failed", LIMIT);
  }

  private Text2PqlResult wrongClock(String actual, Object requested, Set<String> unconfigured) {
    if (requested instanceof String field && unconfigured.contains(field))
      return stop("unsupported", "This schema uses " + actual + " for the time window. "
          + "To use " + field + ", configure it as the time column.");
    return stop("clarify", "Which event date should define the period?");
  }

  private Text2PqlResult review(Schema schema, PredictiveQuery query, QueryValidationResult facts,
      QueryValidationResult.Expression metric, Text2PqlPlan plan, Text2PqlPaths paths,
      Map<String, Object> review) {
    String clock = name(metric.timeColumn());
    Set<String> clocks;
    Set<String> unconfigured = new LinkedHashSet<>();
    boolean checkPath;
    try {
      String roleQuestion = evidence.roleQuestion();
      var choice = paths.choices(facts.resolvedText(), plan, roleQuestion, turns);
      clocks = paths.clocks(schema, clock, plan, choice);
      if (!clock.isEmpty()) {
        String clockTable = table(clock);
        for (String table : List.of(clockTable, plan.event()).stream().distinct().toList()) {
          for (Column column : schema.table(table).columns()) {
            String field = table + "." + column.name();
            if ("timestamp".equals(column.stype()) && !clocks.contains(field)
                && (table.equals(clockTable) || Text2PqlPaths.affirmed(roleQuestion, field))) unconfigured.add(field);
          }
        }
      }
      clocks.addAll(unconfigured);
      var cited = clocks.stream().filter(n -> !plan.groups().contains(n)
          && Text2PqlPaths.affirmed(roleQuestion, n)).toList();
      if ((cited.size() == 1 && !clock.equals(cited.get(0)))
          || (mentions(roleQuestion, clock) && !Text2PqlPaths.affirmed(roleQuestion, clock)))
        return stop("clarify", "Which event date should define the prediction window?");
      if (!choice.selected().isEmpty()) review.put("grouping_path", paths.destinations(choice.selected()));
      checkPath = choice.selected().size() > 1 || !choice.roles().isEmpty();
      if (!choice.roles().isEmpty()) {
        if (calls >= limit) return stop("failed", LIMIT);
        var request = task();
        request.put("question", roleQuestion);
        request.put("role_choices", List.copyOf(choice.roles().values()));
        request.put("role_targets", paths.destinations(choice.roles().values().stream().flatMap(List::stream).toList()));
        if (clocks.size() > 1) request.put("timestamps", List.copyOf(clocks));
        Map<String, Object> answer;
        Map<String, String> roles;
        try {
          answer = parse(ask(messages(PROMPTS.get(clocks.size() > 1 ? "EVENT_ROLE" : "ROLES")
              + PROMPTS.get("ROLE_EVIDENCE"), request)));
          roles = strings(answer.get("roles"));
        } catch (Rejected malformed) {
          return stop("clarify", Text2PqlPaths.ask(choice.roles().values().iterator().next()));
        }
        String interval = clocks.size() > 1 && answer.get("interval") instanceof String phrase
            ? phrase.replace("\"", "").trim() : "";
        paths.confirm(choice, roles, roleQuestion, interval, plan);
        review.put("grouping_roles", roles);
        if (clocks.size() > 1) {
          if (!mentions(roleQuestion, interval)) return stop("clarify", "Which event date should define the period?");
          if (!clock.equals(answer.get("clock"))) return wrongClock(clock, answer.get("clock"), unconfigured);
          review.put("event_in_interval", Map.of("timestamp", clock, "phrase", interval));
        }
      }
    } catch (Rejected unclear) {
      return stop("clarify", unclear.getMessage());
    }
    if (calls >= limit) return stop("failed", LIMIT);
    String prompt = SKILL + PROMPTS.get("REVIEW_PROMPT");
    if (checkPath) prompt += PROMPTS.get("VERIFIED_PATH");
    if (clocks.size() > 1) {
      review.put("time_choices", List.copyOf(clocks));
      prompt += PROMPTS.get("CLOCK_CHOICE");
      prompt += clocks.stream().map(Text2Pql::table).distinct().count() == 1
          ? PROMPTS.get("SAME_TABLE_CLOCK") : "If the requested event is ambiguous, return clarify.";
    }
    if (!evidence.seen.isEmpty()) prompt += PROMPTS.get("FILTER_SPELLING");
    if (plan.series() != null) prompt += PROMPTS.get("SERIES_OUTPUT");
    var answer = parse(ask(messages(prompt, review)));
    var stop = requestedStop(answer);
    if (stop != null) return stop;
    if ("revise".equals(answer.get("action"))) throw new Rejected(string(answer.get("message")));
    fields(answer, "action", "evidence", "clock");
    require("accept".equals(answer.get("action")), "A separate review must accept the draft.");
    if ((clocks.size() > 1 || answer.get("clock") != null) && !clock.equals(answer.get("clock")))
      return wrongClock(clock, answer.get("clock"), unconfigured);
    String quote = string(answer.get("evidence")).strip().replaceAll("^[“\"]|[”\"]$", "");
    if (plan.aggregate() == null) {
      if (!cites(question, quote)) return stop("unsupported", "Please ask for a prediction of an unknown value.");
    } else {
      String source = periodSource();
      if (!(cites(question, quote) || cites(source, quote)) || !Text2PqlTime.supported(quote, source))
        return stop("clarify", PERIOD);
      if (Text2PqlPlan.hasCadence(question, plan.groups())) {
        var last = turns.isEmpty() ? Map.<String, String>of() : turns.get(turns.size() - 1);
        boolean single = CADENCE.equals(last.get("prompt")) && last.get("answer").strip()
            .matches("(?i)(?:one|(?:a )?single) total[.!]?");
        if (single) require(plan.series() == null, "Return one total over the requested interval.");
        else if (plan.series() == null) return stop("clarify", CADENCE);
      }
      require(Text2PqlTime.matches(quote, plan.series(), metric.window(), facts.forecastSteps()),
          "Check the requested period, start and forecast cadence.");
    }
    return result("ready", "", query);
  }

  /** The latest user-supplied duration supersedes earlier windows. */
  private String periodSource() {
    for (int i = turns.size() - 1; i >= 0; i--) {
      String answer = withoutLiterals(turns.get(i).get("answer"));
      if (Text2PqlTime.hasPeriod(answer)) return answer;
    }
    String text = withoutLiterals(question);
    return Text2PqlTime.hasPeriod(text) ? text : withoutLiterals(context);
  }

  private Text2PqlResult requestedStop(Map<String, Object> reply) {
    Object action = reply.get("action");
    if (!"clarify".equals(action) && !"unsupported".equals(action)) return null;
    fields(reply, "action", "message");
    String status = (String) action;
    String message = string(reply.get("message"));
    if (QUERY_TEXT.matcher(message).find())
      return result(status, status.equals("clarify") ? "Which measure, grouping and time period should I use?"
          : "The requested prediction could not be verified.", null);
    if (evidence != null && evidence.seen.values().stream().flatMap(Set::stream).anyMatch(v -> mentions(message, v)))
      return result(status, status.equals("clarify") ? "Which value should the filter use?"
          : "The requested prediction could not be verified.", null);
    return stop(status, message);
  }

  private Text2PqlResult stop(String status, String message) {
    return result(status, message, null);
  }

  private Text2PqlResult result(String status, String message, PredictiveQuery query) {
    return new Text2PqlResult(status, message, query, calls,
        evidence == null ? List.of() : evidence.reads, evidence == null ? 0 : evidence.rows,
        errors, tokens, status.equals("clarify") ? followUp(original, context, limit, turns, message, chat) : null);
  }

  // A clarification must not retain the graph, the connector, or sampled values.
  private static java.util.function.BiFunction<String, Schema, Text2PqlResult> followUp(String original,
      String context, int limit, List<Map<String, String>> turns, String prompt,
      Function<List<Map<String, String>>, Text2PqlChat.Reply> chat) {
    return (answer, schema) -> {
      var updated = new ArrayList<>(turns);
      updated.add(Map.of("prompt", prompt, "answer", answer));
      return new Text2Pql(original, context, limit, List.copyOf(updated), chat).run(schema);
    };
  }
}
