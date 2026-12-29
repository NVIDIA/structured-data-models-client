// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.util.HashSet;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Ground a reviewer's interval quote in a user answer and compare it with the native window. */
final class Text2PqlTime {
  private Text2PqlTime() {}

  private static final String ONES = "one|two|three|four|five|six|seven|eight|nine";
  private static final String TEENS = "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen";
  private static final String TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety";
  private static final String NUMBER = "(?:\\d{1,9}|(?:" + TENS + ")[ -](?:" + ONES + ")|"
      + ONES + "|" + TEENS + "|" + TENS + "|an?)";
  private static final String UNIT = "(second|minute|hour|day|week|month|quarter|year)s?\\b";
  private static final Pattern PERIOD = Pattern.compile(
      "\\b(?<!\\d[.,])(?<!every )(?<!each )(?<!per )(?<!last )(?<!past )(?<!previous )(?:(fortnight)|"
          + "(?:(?:next|coming|following|upcoming)(?:[ -]+(" + NUMBER + "))?|(" + NUMBER
          + "))[ -]*" + UNIT + ")", Pattern.CASE_INSENSITIVE);
  private static final Pattern CADENCE = Pattern.compile(
      "\\b(?:(hourly|daily|weekly|monthly|quarterly|yearly)\\b|(?:per|every|each|by)\\s+"
          + "(?:(?:of (?:the )?next " + NUMBER + "|(" + NUMBER + "))\\s+)?" + UNIT + ")",
      Pattern.CASE_INSENSITIVE);
  private static final Pattern SIZE = Pattern.compile("\\b(top[ -]+)?(" + NUMBER + ")\\b(?!\\.\\d|\\s*%)");
  private static final Map<String, Long> FACTOR = Map.of(
      "second", 1L, "minute", 60L, "hour", 3600L, "day", 86400L, "week", 604800L,
      "month", 1L, "quarter", 3L, "year", 12L);

  private static long number(String text) {
    if (text == null || text.equals("a") || text.equals("an")) return 1;
    if (Character.isDigit(text.charAt(0))) return Long.parseLong(text);
    long sum = 0;
    for (String part : text.split("[ -]")) {
      int offset = java.util.List.of((ONES + "|" + TEENS).split("\\|")).indexOf(part);
      sum += offset >= 0 ? offset + 1 : 10L * (2 + java.util.List.of(TENS.split("\\|")).indexOf(part));
    }
    return sum;
  }

  static boolean rankingSize(String question, Object size) {
    if (!(size instanceof Long k) || k <= 0) return false;
    Matcher match = SIZE.matcher(PERIOD.matcher(question.toLowerCase(Locale.ROOT))
        .replaceAll(" ").replaceAll("(?<=\\d),(?=\\d{3}\\b)", ""));
    Set<Long> explicit = new HashSet<>();
    Set<Long> others = new HashSet<>();
    while (match.find()) {
      if (!match.group(2).matches("an?"))
        (match.group(1) == null ? others : explicit).add(number(match.group(2)));
    }
    return (explicit.isEmpty() ? others : explicit).contains(k);
  }

  // Months and quarters must never be approximated by fixed day counts.
  private record Duration(boolean calendar, long amount) {}

  private static Duration duration(long count, String unit) {
    String name = unit.replaceFirst("s$", "");
    return new Duration(Set.of("month", "quarter", "year").contains(name),
        Math.multiplyExact(count, FACTOR.getOrDefault(name, 0L)));
  }

  private static Set<Duration> periods(String text) {
    Matcher match = PERIOD.matcher(text.toLowerCase(Locale.ROOT));
    Set<Duration> result = new HashSet<>();
    while (match.find()) {
      if (match.group(1) != null) result.add(duration(14, "day"));
      else result.add(duration(number(match.group(2) == null ? match.group(3) : match.group(2)), match.group(4)));
    }
    return result;
  }

  static String withoutPeriods(String text) { return PERIOD.matcher(text).replaceAll(" "); }

  static boolean intervalOnly(String question, String quote) {
    if (hasPeriod(quote)) return true;
    String text = Text2Pql.withoutLiterals(question);
    Matcher match = Pattern.compile(Pattern.quote(quote), Pattern.CASE_INSENSITIVE).matcher(text);
    while (match.find()) {
      String after = text.substring(match.end()).stripLeading()
          .replaceFirst("(?i)^(?:(?:for|over|in|during|within)\\s+)?(?:the\\s+)?", "");
      if (!PERIOD.matcher(after).lookingAt()) return false;
    }
    return true;
  }

  static boolean shifted(String text) {
    return Pattern.compile("(?iU)\\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|quarters?|years?)\\s+"
        + "(?:after|before|starting|from (?:next|this|the next)|and (?:a )?half)\\b"
        + "|\\bhalf (?:a |an )?" + UNIT).matcher(text).find();
  }

  static boolean hasPeriod(String text) { return PERIOD.matcher(text).find(); }

  static boolean hasCadence(String text) { return CADENCE.matcher(text).find(); }

  static boolean supported(String evidence, String source) {
    var cited = periods(evidence);
    return cited.size() == 1 && periods(source).containsAll(cited);
  }

  static boolean matches(String evidence, String series, QueryValidationResult.Window window, long steps) {
    if (window == null || !Integer.valueOf(0).equals(window.start()) || window.end() <= 0) return false;
    try {
      if (!periods(evidence).contains(duration(Math.multiplyExact(window.end(), steps), window.unit())))
        return false;
      if (series == null) return steps == 1;
      Matcher cadence = CADENCE.matcher(series.toLowerCase(Locale.ROOT));
      if (!cadence.find() || steps <= 1) return false;
      String unit = cadence.group(1) == null ? cadence.group(3)
          : cadence.group(1).replace("daily", "day").replaceFirst("ly$", "");
      return duration(number(cadence.group(2)), unit).equals(duration(window.end(), window.unit()));
    } catch (ArithmeticException overflow) {
      return false;
    }
  }
}
