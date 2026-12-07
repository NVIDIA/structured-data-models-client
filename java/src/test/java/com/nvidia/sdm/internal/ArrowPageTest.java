// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ViewVarCharVector;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;

class ArrowPageTest {
  private static final long DICTIONARY = 7L;
  private static final Schema SCHEMA = new Schema(List.of(new Field("color",
      new FieldType(true, ArrowType.Utf8.INSTANCE,
          new DictionaryEncoding(DICTIONARY, false, new ArrowType.Int(32, true))), null)));

  /** Deliberately reuses and overwrites both its data and dictionary vectors. */
  private static ArrowReader reader(BufferAllocator allocator) {
    return new ArrowReader(allocator) {
      int next;
      @Override public boolean loadNextBatch() throws IOException {
        if (next == 2) return false;
        var root = getVectorSchemaRoot();
        var color = (IntVector) root.getVector(0);
        color.setSafe(0, next);
        root.setRowCount(1);
        var words = (VarCharVector) lookup(DICTIONARY).getVector();
        words.setSafe(0, (next == 0 ? "red" : "tan").getBytes(StandardCharsets.UTF_8));
        words.setSafe(1, "blue".getBytes(StandardCharsets.UTF_8));
        words.setValueCount(2);
        next++;
        return true;
      }
      @Override public long bytesRead() { return 0; }
      @Override protected void closeReadSource() { }
      @Override protected Schema readSchema() { return SCHEMA; }
    };
  }

  @Test void retainedPagesSurviveMutableDataAndDictionaryReplacement() throws Exception {
    try (var allocator = new RootAllocator(); var source = reader(allocator)) {
      assertTrue(source.loadNextBatch());
      try (var first = ArrowPage.snapshot(source, true, allocator)) {
        assertTrue(source.loadNextBatch());
        try (var second = ArrowPage.snapshot(source, true, allocator)) {
          assertTrue(first.loadNextBatch());
          assertEquals(0, ((IntVector) first.getVectorSchemaRoot().getVector(0)).get(0));
          assertEquals("red", first.lookup(DICTIONARY).getVector().getObject(0).toString());
          assertFalse(first.loadNextBatch());
          assertTrue(second.loadNextBatch());
          assertEquals(1, ((IntVector) second.getVectorSchemaRoot().getVector(0)).get(0));
          assertEquals("tan", second.lookup(DICTIONARY).getVector().getObject(0).toString());
          assertFalse(second.loadNextBatch());
        }
      }
      assertFalse(source.loadNextBatch());
      try (var eof = ArrowPage.snapshot(source, false, allocator)) {
        assertEquals(source.getVectorSchemaRoot().getSchema(), eof.getVectorSchemaRoot().getSchema());
        assertFalse(eof.loadNextBatch());
      }
    }
  }

  @Test void viewArraysKeepTheirVariadicBuffers() throws Exception {
    var schema = new Schema(List.of(Field.nullable("text", ArrowType.Utf8View.INSTANCE)));
    String text = "a string longer than the inline view capacity";
    try (var allocator = new RootAllocator()) {
      var root = VectorSchemaRoot.create(schema, allocator);
      ((ViewVarCharVector) root.getVector(0)).setSafe(0, text.getBytes(StandardCharsets.UTF_8));
      root.setRowCount(1);
      try (var source = ArrowData.reader(schema, List.of(root), allocator)) {
        assertTrue(source.loadNextBatch());
        try (var page = ArrowPage.snapshot(source, true, allocator)) {
          assertTrue(page.loadNextBatch());
          assertEquals(text, page.getVectorSchemaRoot().getVector(0).getObject(0).toString());
        }
      }
    }
  }

  @Test void dictionaryPagesCrossTheRealHostAndNativeBoundary() throws Exception {
    TestOps.required();
    try (var allocator = new RootAllocator();
        var result = Host.run(Map.of("op", "test", "test", "fetch", "fetch", 1),
            Map.of(1, TestOps.json(TestOps.fetch(true))),
            new Host.Call((step, keys, supplied) -> reader(allocator), null, Map.of()));
        var back = result.arrowReader(1, allocator)) {
      assertEquals(2, ((Number) result.result().get("rows")).intValue());
      List<String> values = new ArrayList<>();
      while (back.loadNextBatch()) {
        var vector = back.getVectorSchemaRoot().getVector(0);
        var dictionary = vector.getField().getDictionary();
        for (int i = 0; i < vector.getValueCount(); i++) {
          Object value = vector.getObject(i);
          if (dictionary != null)
            value = back.lookup(dictionary.getId()).getVector().getObject(((Number) value).intValue());
          values.add(value.toString());
        }
      }
      assertEquals(List.of("red", "blue"), values);
    }
  }
}
