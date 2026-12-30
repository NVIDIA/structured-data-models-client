// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.util.List;
import java.util.function.BiFunction;

/** One turn of a Text2PQL conversation. Keep a clarification private to its caller. */
public final class Text2PqlResult {
  private final String status;
  private final String message;
  private final PredictiveQuery query;
  private final int calls;
  private final List<String> lookups;
  private final int rowsRead;
  private final int validationErrors;
  private final Long tokens;
  private final BiFunction<String, Schema, Text2PqlResult> followUp;

  Text2PqlResult(String status, String message, PredictiveQuery query, int calls,
      List<String> lookups, int rowsRead, int validationErrors, Long tokens,
      BiFunction<String, Schema, Text2PqlResult> followUp) {
    this.status = status;
    this.message = message;
    this.query = query;
    this.calls = calls;
    this.lookups = List.copyOf(lookups);
    this.rowsRead = rowsRead;
    this.validationErrors = validationErrors;
    this.tokens = tokens;
    this.followUp = followUp;
  }

  /** One of ready, clarify, unsupported and failed. */
  public String status() { return status; }

  /** A question to ask or the reason the turn stopped. Empty on success. */
  public String message() { return message; }

  /** A validated draft for review, or null unless ready. */
  public PredictiveQuery query() { return query; }

  /** Model calls made during this turn, excluding transport retries. */
  public int calls() { return calls; }

  /** Filter columns requested in order, including failed reads. */
  public List<String> lookups() { return lookups; }

  /** Rows returned by successful lookups, including repeats. */
  public int rowsRead() { return rowsRead; }

  /** Rejected plans and drafts during this turn. */
  public int validationErrors() { return validationErrors; }

  /** Total tokens for this turn, or null when the model did not report usage. */
  public Long tokens() { return tokens; }

  /** Answer a clarification. The SDK retains the conversation and rechecks the supplied graph. */
  public Text2PqlResult clarify(String answer, Schema schema) {
    if (followUp == null) throw Text2Pql.invalid("Only a clarification can be answered.");
    if (answer == null || answer.isBlank()) throw Text2Pql.invalid("Provide a non-empty answer.");
    return followUp.apply(answer, schema);
  }
}
