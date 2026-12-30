// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

/**
 * A column's existing type descriptors, and whether its semantic type was inferred ({@code false}:
 * the caller gave it); {@code stypeInferred} is null where that is not known.
 */
public record ColumnMetadata(String name, String dtype, String stype, Boolean stypeInferred) {
  /** A column whose type's origin is not known. */
  public ColumnMetadata(String name, String dtype, String stype) {
    this(name, dtype, stype, null);
  }

  /** {@code name: dtype, stype}, and where the type came from, where that is known. */
  String said() {
    String said = name + ": " + dtype + ", " + stype;
    if (stypeInferred == null) return said;
    return said + (stypeInferred ? ", type inferred" : ", type declared");
  }
}
