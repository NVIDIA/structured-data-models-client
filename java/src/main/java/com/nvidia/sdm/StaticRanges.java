// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import com.nvidia.sdm.internal.Host;
import java.util.Map;
import org.apache.arrow.vector.table.Table;

/** Host ownership adapter for explicit range labels. */
final class StaticRanges {
  private StaticRanges() {}

  static Table labels(Schema schema, StaticRangeTarget target) {
    if (target == null)
      throw new StructuredDataException("target is required", "INVALID_REQUEST", Map.of(), null);
    RelationalMaterializer owner = null;
    try {
      Map<String, Object> source;
      Object schemaInput;
      Host.Call call;
      if (schema.source() == null) {
        owner = new RelationalMaterializer(schema);
        schemaInput = owner.graph();
        source = Map.of("source", "frames", "graph", 1);
        call = Host.Call.none();
      } else {
        SourceRun chosen = SourceRun.of(schema.source());
        schemaInput = Host.attachment(schema.toHeld());
        source = Map.of("source", "sql", "provider", chosen.choice(), "schema", 1);
        call = new Host.Call(chosen.provider(), null, chosen.held());
      }
      try (Host.Finished finished = Host.run(
          Map.of("op", "static_range_labels", "source", source, "input", 2),
          Map.of(1, schemaInput, 2, Host.attachment(target.input())), call)) {
        return PredictiveQuery.labelTable(finished);
      }
    } finally { if (owner != null) owner.close(); }
  }
}
