// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import org.apache.arrow.memory.ArrowBuf;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.VectorLoader;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.VectorUnloader;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.message.ArrowDictionaryBatch;
import org.apache.arrow.vector.ipc.message.ArrowRecordBatch;
import org.apache.arrow.vector.types.pojo.Schema;
import org.apache.arrow.vector.util.DictionaryUtility;

/** One source batch, independently owned while Rust processes it and decides whether to continue. */
final class ArrowPage extends ArrowReader {
  private final Schema schema;
  private boolean available;

  private ArrowPage(Schema schema, boolean available, BufferAllocator allocator) {
    super(allocator);
    this.schema = schema;
    this.available = available;
  }

  static ArrowReader snapshot(ArrowReader source, boolean available, BufferAllocator allocator)
      throws IOException {
    Schema schema = source.getVectorSchemaRoot().getSchema();
    var dictionaryIds = new HashSet<Long>();
    var messageSchema = new Schema(schema.getFields().stream()
        .map(field -> DictionaryUtility.toMessageFormat(field, source, dictionaryIds)).toList(),
        schema.getCustomMetadata());
    ArrowPage page = new ArrowPage(messageSchema, available, allocator);
    try {
      page.getVectorSchemaRoot();
      if (available) {
        for (var entry : source.getDictionaryVectors().entrySet()) {
          var root = new VectorSchemaRoot(List.of(entry.getValue().getVector()));
          try (ArrowRecordBatch read = new VectorUnloader(root).getRecordBatch();
              ArrowDictionaryBatch dictionary =
                  new ArrowDictionaryBatch(entry.getKey(), copy(read, allocator), false)) {
            page.loadDictionary(dictionary);
          }
        }
        try (ArrowRecordBatch read = new VectorUnloader(source.getVectorSchemaRoot()).getRecordBatch();
            ArrowRecordBatch copied = copy(read, allocator)) {
          new VectorLoader(page.getVectorSchemaRoot()).load(copied);
        }
      }
      return page;
    } catch (IOException | RuntimeException | Error failure) {
      try { page.close(); } catch (Exception close) { failure.addSuppressed(close); }
      throw failure;
    }
  }

  /** Java readers may overwrite the same vectors on their next load; a retained page must not. */
  private static ArrowRecordBatch copy(ArrowRecordBatch batch, BufferAllocator allocator) {
    List<ArrowBuf> buffers = new ArrayList<>();
    try {
      for (ArrowBuf source : batch.getBuffers()) {
        long size = source.readableBytes();
        ArrowBuf buffer = allocator.buffer(Math.max(1, size));
        buffers.add(buffer);
        buffer.setBytes(0, source, 0, size);
        buffer.writerIndex(size);
      }
      return new ArrowRecordBatch(batch.getLength(), batch.getNodes(), buffers,
          batch.getBodyCompression(), batch.getVariadicBufferCounts(), true);
    } finally { buffers.forEach(ArrowBuf::close); }
  }

  @Override public boolean loadNextBatch() {
    boolean more = available;
    available = false;
    return more;
  }

  @Override public long bytesRead() { return 0; }
  @Override protected void closeReadSource() { }
  @Override protected Schema readSchema() { return schema; }
}
