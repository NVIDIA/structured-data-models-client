// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.util.Text;
import org.junit.jupiter.api.Test;

class NumericConversionTest {
  @Test void approvalUsesTheReviewedValuesAndKeepsTheOriginals() {
    try (var allocator = new RootAllocator()) {
      NumericConversion review;
      try (var raw = new VarCharVector("Amount", allocator)) {
        String[] values = {"\u00a0+12.5 ", "\u00a0", "bad", "-.25e1", "9007199254740993", "0.1", null};
        for (int row = 0; row < values.length; row++) {
          if (values[row] == null) raw.setNull(row);
          else raw.setSafe(row, new Text(values[row]));
        }
        raw.setValueCount(values.length);
        review = new NumericConversion(raw);
        assertEquals("bad", raw.getObject(2).toString());
        assertEquals("9007199254740993", raw.getObject(4).toString());
      }
      assertEquals(Map.of(2, "bad"), review.rejected());
      assertTrue(review.preview().contains("2 exact") && review.preview().contains("2 blank"));
      assertEquals(Map.of(4, "9007199254740993", 5, "0.1"), review.rounded());
      assertThrows(IllegalStateException.class, () -> review.accept(allocator, false, true));
      assertThrows(IllegalStateException.class, () -> review.accept(allocator, true, false));
      try (var clean = review.accept(allocator, true, true)) {
        assertEquals("Amount", clean.getName());
        assertEquals(7, clean.getValueCount());
        assertEquals(3, clean.getNullCount());
        assertTrue(clean.isNull(1) && clean.isNull(2) && clean.isNull(6));
        assertEquals(10.0, clean.get(0) + clean.get(3));
        assertEquals(9007199254740992.0, clean.get(4));
        assertEquals(0.1, clean.get(5));
      }
    }
  }

  @Test void previewLimitsDisplayOnlyAndRejectsNonDecimalOrInfiniteText() {
    try (var allocator = new RootAllocator();
        var raw = new VarCharVector("Amount", allocator)) {
      String[] values = {"NA", "NaN", "inf", "0x1p2", "1e309", "hidden", "1e-2147483648", "1e-999", "9007199254740992"};
      for (int i = 0; i < values.length; i++) raw.setSafe(i, new Text(values[i]));
      raw.setValueCount(values.length);
      var review = new NumericConversion(raw);
      assertEquals(7, review.rejected().size());
      assertEquals("hidden", review.rejected().get(5));
      assertEquals(Map.of(7, "1e-999"), review.rounded());
      assertThrows(UnsupportedOperationException.class, () -> review.rejected().clear());
      String preview = review.preview();
      assertTrue(preview.contains("7 rejected") && preview.contains("1 rounded"));
      assertTrue(preview.contains("1e309") && !preview.contains("hidden"));
    }
  }
}
