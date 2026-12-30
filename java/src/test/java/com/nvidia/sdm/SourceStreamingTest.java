// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import com.nvidia.sdm.provider.OptionalRequest;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.TimeStampMicroVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Lazy representative custom Source readers; no external Pyramid integration is available. */
class SourceStreamingTest {
  static final class GeneratedSource implements Source, AutoCloseable {
    private BufferAllocator buffers;
    private final long libraryBytes =
        com.nvidia.sdm.internal.ArrowData.allocator().getAllocatedMemory();
    final boolean partial;
    final boolean fail;
    final long maxBytes;
    int generated;
    int opened;
    int closed;

    GeneratedSource(boolean partial, boolean fail, long maxBytes) {
      this.partial = partial;
      this.fail = fail;
      this.maxBytes = maxBytes;
    }

    @Override public Capabilities capabilities() {
      var builder = Capabilities.builder().fallback(100_000, maxBytes);
      if (partial) builder.answers(OptionalRequest.PREVIEW);
      return builder.build();
    }

    @Override public ArrowReader answer(DataRequest request,
        Optional<org.apache.arrow.vector.types.pojo.Schema> expected,
        BufferAllocator allocator) throws Exception {
      if (buffers == null) {
        buffers = allocator.newChildAllocator("generated-source", 0, Long.MAX_VALUE);
      }
      if (request instanceof DataRequest.Describe describe) {
        List<List<Object>> rows = new ArrayList<>();
        switch (describe.part()) {
          case TABLES -> rows.add(List.of("events"));
          case COLUMNS -> {
            rows.add(List.of("id", "Int(64, true)", false, false));
            rows.add(List.of("event_time", "Timestamp(MICROSECOND, null)", false, false));
          }
          default -> { }
        }
        return InMemoryProviderExampleTest.arrow(expected.orElseThrow(), rows, buffers);
      }
      List<String> columns;
      int count;
      if (request instanceof DataRequest.Scan scan) {
        columns = scan.columns();
        count = (int) Math.min(20_000, scan.limit().orElse(20_000));
      } else if (request instanceof DataRequest.Preview preview && partial) {
        columns = preview.columns();
        count = (int) Math.min(20_000, preview.limit());
      } else throw new UnsupportedOperationException(request.name());
      var schema = new org.apache.arrow.vector.types.pojo.Schema(columns.stream()
          .map(name -> new Field(name, FieldType.nullable(name.equals("id")
              ? new ArrowType.Int(64, true)
              : new ArrowType.Timestamp(TimeUnit.MICROSECOND, null)), null)).toList());
      opened++;
      return new ArrowReader(buffers) {
        private int next;

        @Override public boolean loadNextBatch() throws IOException {
          if (next == count) return false;
          if (fail && next > 0) throw new IOException("delayed source failure");
          VectorSchemaRoot root = getVectorSchemaRoot();
          root.allocateNew();
          int rows = Math.min(64, count - next);
          for (int i = 0; i < rows; i++) {
            for (String name : columns) {
              if (name.equals("id")) ((BigIntVector) root.getVector(name)).setSafe(i, next + i);
              else if (next + i < 1000)
                ((TimeStampMicroVector) root.getVector(name)).setSafe(i, next + i);
              else ((TimeStampMicroVector) root.getVector(name)).setNull(i);
            }
          }
          root.setRowCount(rows);
          generated += rows;
          next += rows;
          return true;
        }

        @Override public long bytesRead() { return 0; }
        @Override protected void closeReadSource() { closed++; }
        @Override protected org.apache.arrow.vector.types.pojo.Schema readSchema() { return schema; }
      };
    }

    @Override public void close() {
      try (var owned = buffers) {
        assertEquals(0, owned.getAllocatedMemory(), "the Source must release all its buffers");
      }
      // The shared allocator can release unrelated buffers while this read runs.
      long remaining = com.nvidia.sdm.internal.ArrowData.allocator().getAllocatedMemory();
      assertTrue(remaining <= libraryBytes,
          () -> "library buffers grew from " + libraryBytes + " to " + remaining + " bytes");
    }
  }

  static Schema describe(GeneratedSource source) {
    return Schema.fromSource(source, FromSourceOptions.builder()
        .primaryKey("events", "id").checkKeys(false).build());
  }

  @ParameterizedTest @ValueSource(booleans = {false, true})
  void sparseClockChecksEveryPageWithoutCollectingTheWholeTable(boolean partial) {
    try (var source = new GeneratedSource(partial, false, 48_000)) {
      var schema = describe(source);
      assertEquals(21_000, source.generated);
      assertEquals(2, source.opened, "continuations must reuse the original source reader");
      assertEquals(source.opened, source.closed);
      assertTrue(schema.table("events").timeColumn().isEmpty());
    }
  }

  @Test void byteRefusalStopsBeforeReadingTheNextBatchAndClosesTheReader() {
    try (var source = new GeneratedSource(false, false, 100)) {
      var error = assertThrows(StructuredDataException.class, () -> describe(source));
      assertEquals("UNSUPPORTED_REQUEST", error.code());
      assertEquals(64, source.generated);
      assertEquals(1, source.closed);
    }
  }

  @Test void delayedReaderFailureIsReportedAndClosesTheReader() {
    try (var source = new GeneratedSource(false, true, 48_000)) {
      var error = assertThrows(StructuredDataException.class, () -> describe(source));
      assertEquals("PROVIDER_ERROR", error.code());
      assertEquals(64, source.generated);
      assertEquals(1, source.closed);
    }
  }

  @Test void hostCancellationClosesAnUnfinishedSourceStream() {
    try (var source = new GeneratedSource(false, false, 48_000)) {
      com.nvidia.sdm.internal.Trace previous = com.nvidia.sdm.internal.Trace.installed();
      com.nvidia.sdm.internal.Trace.install(new com.nvidia.sdm.internal.Trace() {
        @Override public void stepped(java.util.Map<String, Object> step) {
          if (source.generated > 0) throw new IllegalStateException("cancelled by host");
        }
      });
      try {
        assertThrows(IllegalStateException.class, () -> describe(source));
        assertEquals(64, source.generated);
        assertEquals(1, source.closed);
      } finally { com.nvidia.sdm.internal.Trace.install(previous); }
    }
  }

  @Test void lazySourceCanRereadItsKeysOnEveryContinuation() {
    var source = new LazyKeysSource();
    var request = KeySetRereadTest.materialize(source);
    assertEquals(2, request.predictRows());
    assertTrue(source.readsWithKeys > 1);
    assertEquals(source.opened, source.closed);
  }

  /** Splits the documented Source's answers into mutable single-row batches. */
  static final class LazyKeysSource implements Source {
    final InMemoryProviderExampleTest.InMemorySource base =
        new InMemoryProviderExampleTest.InMemorySource();
    int readsWithKeys;
    int opened;
    int closed;

    @Override public Capabilities capabilities() {
      return base.capabilities().toBuilder().filters(DataRequest.FilterKind.IN).build();
    }

    @Override public ArrowReader answer(DataRequest request,
        Optional<org.apache.arrow.vector.types.pojo.Schema> expected,
        BufferAllocator allocator) throws Exception {
      ArrowReader answer = base.answer(request, expected, allocator);
      if (!(request instanceof DataRequest.Scan scan)) return answer;
      opened++;
      return new ArrowReader(allocator) {
        int at;
        @Override public boolean loadNextBatch() throws IOException {
          var from = answer.getVectorSchemaRoot();
          while (at == from.getRowCount()) {
            if (!answer.loadNextBatch()) return false;
            at = 0;
          }
          for (var filter : scan.filters()) {
            if (filter instanceof DataRequest.KeyIn keyIn) {
              try {
                assertFalse(InMemoryProviderExampleTest.keys(keyIn.keys()).isEmpty());
              } catch (Exception failure) { throw new IOException(failure); }
              readsWithKeys++;
            }
          }
          var root = getVectorSchemaRoot();
          for (int column = 0; column < root.getFieldVectors().size(); column++)
            root.getVector(column).copyFromSafe(at, 0, from.getVector(column));
          root.setRowCount(1);
          at++;
          return true;
        }
        @Override public long bytesRead() { return answer.bytesRead(); }
        @Override protected void closeReadSource() throws IOException { closed++; answer.close(); }
        @Override protected org.apache.arrow.vector.types.pojo.Schema readSchema() throws IOException {
          return answer.getVectorSchemaRoot().getSchema();
        }
      };
    }
  }
}
