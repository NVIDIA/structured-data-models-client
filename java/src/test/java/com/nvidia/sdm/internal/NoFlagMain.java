// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import com.nvidia.sdm.PredictiveQuery;
import com.nvidia.sdm.StructuredDataException;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.ipc.ArrowReader;

/**
 * A JVM started without Arrow Java's flag: validation, which crosses no Arrow, works, and the
 * first Arrow exchange is refused by name.
 */
public final class NoFlagMain {
  private NoFlagMain() {}

  public static void main(String[] arguments) throws Exception {
    Map<String, Object> schema =
        Map.of(
            "tables",
            List.of(
                Map.of(
                    "name", "users",
                    "source", Map.of("source", List.of("users")),
                    "columns",
                    List.of(
                        Map.of("name", "id", "dtype", "int", "stype", "ID"),
                        Map.of("name", "age", "dtype", "float", "stype", "numerical")),
                    "primary_key", List.of("id"))),
            "links", List.of());
    boolean accepted =
        QueryValidation.validate("PREDICT users.age FOR EACH users.id", schema, Profile.RELATIONAL)
            .accepted();
    System.out.println("validated accepted=" + accepted);
    try (BufferAllocator allocator = new RootAllocator();
        ArrowReader empty =
            new ArrowReader(allocator) {
              @Override
              public boolean loadNextBatch() {
                return false;
              }

              @Override
              public long bytesRead() {
                return 0;
              }

              @Override
              protected void closeReadSource() {}

              @Override
              protected org.apache.arrow.vector.types.pojo.Schema readSchema() {
                return new org.apache.arrow.vector.types.pojo.Schema(List.of());
              }
            }) {
      ArrowExchange.export(allocator, empty).close();
      System.out.println("exported");
    } catch (StructuredDataException refused) {
      System.out.println(refused.code() + " " + refused.details().get("flag"));
    }
  }
}
