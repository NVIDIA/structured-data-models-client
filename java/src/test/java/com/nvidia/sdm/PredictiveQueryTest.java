// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.nvidia.sdm.internal.Host;
import com.nvidia.sdm.internal.Profile;
import com.nvidia.sdm.internal.QueryValidation;
import com.nvidia.sdm.internal.Validation;
import com.nvidia.sdm.internal.NativeCore;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** S0 through the public API: the core's validation, as Python's core route asks it. */
class PredictiveQueryTest {
  /** S0's shop base as the schema a host holds: users, and orders linked to them. */
  private static final Map<String, Object> SHOP =
      Map.of(
          "tables",
          List.of(
              Map.of(
                  "name", "orders",
                  "source", Map.of("source", List.of("orders")),
                  "columns",
                  List.of(
                      Map.of("name", "order_id", "dtype", "int", "stype", "ID"),
                      Map.of("name", "user_id", "dtype", "int", "stype", "ID"),
                      Map.of("name", "price", "dtype", "float", "stype", "numerical"),
                      Map.of("name", "ts", "dtype", "time", "stype", "timestamp")),
                  "primary_key", List.of("order_id"),
                  "time_column", "ts"),
              Map.of(
                  "name", "users",
                  "source", Map.of("source", List.of("users")),
                  "columns",
                  List.of(
                      Map.of("name", "user_id", "dtype", "int", "stype", "ID"),
                      Map.of("name", "age", "dtype", "int", "stype", "numerical"),
                      Map.of("name", "country", "dtype", "string", "stype", "categorical")),
                  "primary_key", List.of("user_id"))),
          "links",
          List.of(
              List.of(
                  Map.of("table", "orders", "column", "user_id"),
                  Map.of("table", "users", "column", "user_id"))));

  private static final String COUNT =
      "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id";

  @Test
  void anAcceptedQueryIsAnsweredAccepted() {
    Validation validation =
        QueryValidation.validate(COUNT, SHOP, Profile.RELATIONAL);
    assertTrue(validation.accepted());
    assertEquals(List.of(), validation.reasons());
  }

  @Test
  void aRefusedQueryIsAnsweredWithItsReasonsNotThrown() {
    Validation validation =
        QueryValidation.validate("PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.nope", SHOP, Profile.RELATIONAL);
    assertFalse(validation.accepted());
    assertFalse(validation.reasons().isEmpty());
    assertTrue(validation.diagnostics().stream().anyMatch(Validation.Diagnostic::isError));
  }

  @Test
  void anEmptyQueryIsRefusedAtParseAsPythonsConstructorRefusesIt() {
    for (String text : new String[] {null, "", "   \n"}) {
      StructuredDataException refused =
          assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(text));
      assertEquals("INVALID_REQUEST", refused.code());
    }
  }

  @Test
  void textOutsideAsciiCrossesWhole() {
    // Non-ASCII, a character outside the BMP and a NUL in a string literal:
    // control messages and attachments cross JNI as UTF-8 bytes, never as
    // JNI's modified UTF-8.
    for (String value : new String[] {"Zürich", "😀", "a\u0000b", "中文"}) {
      Validation validation =
          QueryValidation.validate(
                  "PREDICT users.country = '" + value + "' FOR EACH users.user_id", SHOP, Profile.RELATIONAL);
      assertTrue(validation.accepted(), value);
    }
  }

  @Test
  void anUnpairedSurrogateIsRefusedAsPythonsTransportRefusesIt() {
    StructuredDataException refused =
        assertThrows(
            StructuredDataException.class,
            () ->
                QueryValidation.validate("PREDICT users.country = '\uD83D' FOR EACH users.user_id", SHOP, Profile.RELATIONAL));
    assertEquals("INVALID_REQUEST", refused.code());
  }

  @Test
  void aQueryPastTheControlCapTravelsAsAnAttachment() {
    String padded = COUNT + " ".repeat(70 * 1024);
    assertTrue(padded.length() > Host.CONTROL_CAP);
    assertTrue(QueryValidation.validate(padded, SHOP, Profile.RELATIONAL).accepted());
  }

  @Test
  void theContractVersionIsTheLibrarys() {
    assertEquals(
        ((Number) NativeCore.load().get("contract")).intValue(), Host.contract());
    assertTrue(Host.contract() > 0);
  }

  @Test
  void everyErrorCodeOfTheContractIsKnown() {
    @SuppressWarnings("unchecked")
    List<String> codes = (List<String>) NativeCore.load().get("error_codes");
    assertTrue(codes.contains("INVALID_REQUEST"));
    assertTrue(codes.contains("INTERNAL_ERROR"));
  }

  @Test
  void anExceptionPrintsItsCode() {
    StructuredDataException error =
        new StructuredDataException("it failed", "INVALID_REQUEST", null, null);
    assertTrue(error.toString().endsWith(": [INVALID_REQUEST] it failed"));
    assertEquals("it failed", error.getMessage());
  }
}
