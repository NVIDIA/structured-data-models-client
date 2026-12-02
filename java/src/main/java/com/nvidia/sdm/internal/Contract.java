// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * The API's plain data as the contract's JSON values, written in one place, so what a call sends
 * is what the contract runner records it sent. Not part of the API.
 */
public final class Contract {
  private Contract() {}

  /** {@code profile} as the contract's {@code ProfileSpec}: one of the named five, no model. */
  public static Map<String, Object> profile(Profile profile) {
    Map<String, Object> spec = new LinkedHashMap<>();
    spec.put("name", profile.name());
    spec.put("model", null);
    return spec;
  }
}
