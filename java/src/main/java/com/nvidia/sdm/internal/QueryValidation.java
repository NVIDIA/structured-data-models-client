// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import com.nvidia.sdm.QueryValidationResult;
import com.nvidia.sdm.StructuredDataException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * The core's validation of a query against a schema, for a profile ({@code validate_query}): what
 * {@code PredictiveQuery.materialize} asks first, as Python's materialize resolves a query on the
 * core route, and the contract runner's S0 leg.
 */
public final class QueryValidation {
  private QueryValidation() {}

  /**
   * The core's validation of {@code text} against {@code schema}, the contract's {@code
   * HeldSchema} as JSON (the schema as the host holds it), for {@code profile}. A query the core refuses is answered, not thrown:
   * {@link Validation#accepted} is false and {@link Validation#reasons} says why. The query text
   * and the schema travel as attachments, so neither meets the control cap.
   */
  public static Validation validate(String text, Map<String, Object> schema, Profile profile) {
    try (Host.Finished finished = run(text, schema, profile, false)) {
      Results.Validated validated =
          (Results.Validated) Results.expect(finished.result(), "validate_query");
      List<Validation.Diagnostic> diagnostics = new ArrayList<>();
      for (Results.Diagnostic each : validated.diagnostics()) {
        diagnostics.add(new Validation.Diagnostic(each.code(), each.message(), each.severity()));
      }
      List<Validation.Warning> given = new ArrayList<>();
      for (Map<String, Object> warning : finished.warnings()) {
        Map<String, Object> fields = new LinkedHashMap<>();
        if (warning.get("fields") instanceof Map<?, ?> map) {
          map.forEach((name, value) -> fields.put((String) name, Messages.detail(value)));
        }
        given.add(
            new Validation.Warning(
                (String) warning.get("code"), (String) warning.get("message"), fields));
      }
      Results.QueryFacts query = validated.query();
      return new Validation(
          validated.accepted(),
          diagnostics,
          given,
          validated.accepted() && query != null ? query.text() : null, query != null && query.compositeEntity());
    }
  }

  /** What the core resolved of {@code text} over {@code schema}; null where it refuses the query. */
  public static Results.QueryFacts facts(String text, Map<String, Object> schema, Profile profile) {
    try (Host.Finished finished = run(text, schema, profile, false)) {
      Results.Validated validated =
          (Results.Validated) Results.expect(finished.result(), "validate_query");
      return validated.accepted() ? validated.query() : null;
    }
  }

  private static QueryValidationResult refused(List<String> errors) {
    return new QueryValidationResult(false, errors, null, null, null, null, null, null);
  }

  /** Validate against the schema without reading any source rows. */
  public static QueryValidationResult preview(String text, Map<String, Object> schema) {
    try (Host.Finished finished = run(text, schema, Profile.RELATIONAL, true)) {
      Results.Validated result =
          (Results.Validated) Results.expect(finished.result(), "validate_query");
      if (!result.accepted()) {
        List<String> errors = new ArrayList<>();
        String remedy = null;
        for (Results.Diagnostic diagnostic : result.diagnostics()) {
          if (!diagnostic.severity().equals("error")) continue;
          errors.add(diagnostic.message());
          if (remedy == null && diagnostic.remedy() != null) {
            remedy = Wording.said(diagnostic.remedy());
          }
        }
        if (remedy != null) errors.set(0, errors.get(0) + " " + remedy);
        return refused(errors);
      }
      if (result.query() == null || result.query().preview() == null) {
        throw new StructuredDataException(
            "Missing validated query description", "INTERNAL_ERROR", Map.of(), null);
      }
      return result.query().preview();
    } catch (StructuredDataException error) {
      if (!"query".equals(error.details().get("field"))
          || !("INVALID_REQUEST".equals(error.code()) || "UNSUPPORTED_REQUEST".equals(error.code()))) {
        throw error;
      }
      return refused(List.of(error.getMessage()));
    }
  }

  private static Host.Finished run(
      String text, Map<String, Object> schema, Profile profile, boolean preview) {
    Objects.requireNonNull(text, "text");
    Objects.requireNonNull(schema, "schema");
    Objects.requireNonNull(profile, "profile");
    Map<String, Object> operation = new LinkedHashMap<>();
    operation.put("op", "validate_query");
    if (preview) operation.put("preview", true);
    operation.put("query", 1);
    operation.put("schema", 2);
    operation.put("profile", Contract.profile(profile));
    Map<Integer, Object> attachments = new LinkedHashMap<>();
    attachments.put(1, Host.attachment(text));
    attachments.put(2, Host.attachment(schema));
    return Host.run(operation, attachments);
  }
}
