// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.nvidia.sdm.InMemoryProviderExampleTest.InMemorySource;
import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;

/**
 * A source reads a key set as often as it needs, in any order: the documented in-memory source
 * reads each {@code KeyIn} key set once per row it tests, and the sources here read it again
 * before that, whole and interleaved.
 */
class KeySetRereadTest {

  /** The documented source, after reading each key set {@code twice} or interleaved. */
  static final class Rereading implements Source {
    private final InMemorySource source = new InMemorySource();
    private final boolean interleaved;
    final AtomicInteger keySets = new AtomicInteger();

    Rereading(boolean interleaved) {
      this.interleaved = interleaved;
    }

    /** The documented source's, declaring {@code IN}, so the client's in-memory reads send keys. */
    @Override
    public Capabilities capabilities() {
      return source.capabilities().toBuilder().filters(DataRequest.FilterKind.IN).build();
    }

    @Override
    public ArrowReader answer(
        DataRequest request, Optional<Schema> expected, BufferAllocator allocator) throws Exception {
      if (request instanceof DataRequest.Scan scan) {
        for (DataRequest.Filter filter : scan.filters()) {
          if (filter instanceof DataRequest.KeyIn keyIn) {
            List<Object> first = InMemoryProviderExampleTest.keys(keyIn.keys());
            List<Object> second =
                interleaved ? interleaved(keyIn.keys()) : InMemoryProviderExampleTest.keys(keyIn.keys());
            assertFalse(first.isEmpty());
            assertEquals(first, second);
            keySets.incrementAndGet();
          }
        }
      }
      return source.answer(request, expected, allocator);
    }
  }

  /**
   * The key set's first column read by two readers at once: the first reader's first batch, then
   * all of a second reader, then the rest of the first; each reader's rows are the key set's.
   */
  static List<Object> interleaved(DataRequest.KeySet keys) throws Exception {
    List<Object> outer = new ArrayList<>();
    try (ArrowReader first = keys.openReader()) {
      boolean more = first.loadNextBatch();
      if (more) outer.addAll(column(first.getVectorSchemaRoot()));
      List<Object> inner = new ArrayList<>();
      try (ArrowReader second = keys.openReader()) {
        while (second.loadNextBatch()) inner.addAll(column(second.getVectorSchemaRoot()));
      }
      while (more && first.loadNextBatch()) outer.addAll(column(first.getVectorSchemaRoot()));
      assertEquals(outer, inner);
    }
    return outer;
  }

  static List<Object> column(VectorSchemaRoot root) {
    List<Object> values = new ArrayList<>();
    for (int at = 0; at < root.getRowCount(); at++) values.add(root.getVector(0).getObject(at));
    return values;
  }

  static Request materialize(Source source) {
    var schema =
        com.nvidia.sdm.Schema.fromSource(
                source,
                FromSourceOptions.builder()
                    .table("users")
                    .table("orders")
                    .primaryKey("users", "id")
                    .primaryKey("orders", "order_id")
                    .timeColumn("orders", "placed")
                    .build())
            .withRelationships(List.of(new Relationship("orders", "user_id", "users", "id")));
    return PredictiveQuery.parse(
            "PREDICT SUM(orders.amount, 0, 30, days) FOR EACH users.id WHERE users.age > 30")
        .materialize(schema, MaterializeOptions.builder().indices(List.of(2L, 3L)).build());
  }

  @Test
  void aSourceReadsEachKeySetTwiceThenOncePerRow() {
    Rereading source = new Rereading(false);
    Request request = materialize(source);
    assertTrue(source.keySets.get() > 0, "no scan carried a key set");
    assertEquals("available", request.contextReport().status());
    assertEquals(2, request.predictRows());
  }

  @Test
  void aSourceReadsEachKeySetWithTwoReadersAtOnce() {
    Rereading source = new Rereading(true);
    Request request = materialize(source);
    assertTrue(source.keySets.get() > 0, "no scan carried a key set");
    assertEquals("available", request.contextReport().status());
    assertEquals(2, request.predictRows());
  }

  @Test
  void aKeySetASourceBuildsReadsAsOftenAsTheOneTheClientSends() throws Exception {
    Schema schema = new Schema(List.of(new Field("key", FieldType.nullable(new ArrowType.Int(64, true)), null)));
    try (BufferAllocator allocator = new RootAllocator()) {
      List<VectorSchemaRoot> batches = new ArrayList<>();
      for (long start : new long[] {1, 4}) {
        VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
        BigIntVector key = (BigIntVector) root.getVector(0);
        key.allocateNew(3);
        for (int at = 0; at < 3; at++) key.set(at, start + at);
        root.setRowCount(3);
        batches.add(root);
      }
      DataRequest.KeySet keys =
          new DataRequest.KeySet(
              schema, com.nvidia.sdm.internal.ArrowData.reader(schema, batches, allocator));
      List<Object> all = List.of(1L, 2L, 3L, 4L, 5L, 6L);
      assertSame(keys.reader(), keys.reader(), "the legacy accessor must retain cursor identity");
      List<Object> legacy = new ArrayList<>();
      int batchCount = 0;
      while (keys.reader().loadNextBatch()) {
        assertTrue(++batchCount <= 2, "repeated accessor calls must advance the same stream");
        legacy.addAll(column(keys.reader().getVectorSchemaRoot()));
      }
      assertEquals(all, legacy);
      assertEquals(all, InMemoryProviderExampleTest.keys(keys));
      assertEquals(all, InMemoryProviderExampleTest.keys(keys));
      assertEquals(all, interleaved(keys));
      keys.reader().close();
      assertThrows(IllegalStateException.class, keys::openReader);
    }
  }
}
