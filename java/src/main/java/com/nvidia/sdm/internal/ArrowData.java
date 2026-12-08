// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm.internal;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.channels.Channels;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;
import org.apache.arrow.memory.ArrowBuf;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.VectorLoader;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.VectorUnloader;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.ipc.message.ArrowRecordBatch;
import org.apache.arrow.vector.ipc.message.ArrowDictionaryBatch;
import org.apache.arrow.vector.types.pojo.Schema;

/**
 * Arrow data in the host: the one allocator the library's Arrow lives in, an in-memory reader
 * over batches the host built, and an Arrow IPC stream's bytes, which the contract runner's
 * listener is told ({@link Trace}) and a result keeps. Not part of the API.
 */
public final class ArrowData {
  private ArrowData() {}

  /**
   * The allocator every Arrow buffer the host makes or imports comes from. It lives as long as
   * the library: an exported stream's buffers are the core's until it releases them, which may be
   * after the call that handed them over returns, so no shorter-lived allocator could be closed.
   */
  public static BufferAllocator allocator() {
    return Root.ROOT;
  }

  private static final class Root {
    static final BufferAllocator ROOT = new RootAllocator();

    private Root() {}
  }

  /** {@code reader}'s batches as the bytes of one Arrow IPC stream; the reader is closed. */
  public static byte[] ipc(ArrowReader reader) {
    try (reader) {
      ByteArrayOutputStream out = new ByteArrayOutputStream();
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      try (ArrowStreamWriter writer =
          new ArrowStreamWriter(root, null, Channels.newChannel(out))) {
        writer.start();
        while (reader.loadNextBatch()) {
          writer.writeBatch();
        }
        writer.end();
      }
      return out.toByteArray();
    } catch (IOException e) {
      throw Messages.internal("Arrow data could not be read whole: " + e.getMessage());
    }
  }

  /**
   * A reader of the Arrow IPC stream {@code bytes}, its buffers from {@code allocator}, each
   * buffer an allocation of its own: an IPC stream lays a batch's buffers out in one body at
   * 8-byte offsets, which is no alignment a 128-bit value (a decimal) may be read at across the C
   * Data interface, so each is copied to its own, which the allocator aligns.
   */
  public static ArrowReader reader(byte[] bytes, BufferAllocator allocator) {
    return new Aligned(new ArrowStreamReader(new ByteArrayInputStream(bytes), allocator), allocator);
  }

  /**
   * {@code reader}'s batches, read whole once, as a reader that opens more readers of them: itself
   * when it is one already, else its batches as IPC bytes in the library's allocator, the reader
   * closed.
   */
  public static Rereadable rereadable(ArrowReader reader) {
    return reader instanceof Rereadable already
        ? already
        : new Rereadable(ipc(reader), allocator());
  }

  /** The Arrow IPC stream {@code bytes} as a reader that opens more readers of it. */
  public static Rereadable rereadable(byte[] bytes, BufferAllocator allocator) {
    return new Rereadable(bytes, allocator);
  }

  /**
   * A reader of Arrow IPC bytes that reads them once itself and opens any number of other readers
   * of them ({@link #open}), each from the first batch and independent of the others, so they may
   * be read in any order, together. Closing it closes every reader it opened that is still open.
   */
  public static final class Rereadable extends Aligned {
    private final byte[] bytes;
    private final Set<ArrowReader> open =
        Collections.newSetFromMap(new IdentityHashMap<>());
    private boolean closed;

    private Rereadable(byte[] bytes, BufferAllocator allocator) {
      super(new ArrowStreamReader(new ByteArrayInputStream(bytes), allocator), allocator);
      this.bytes = bytes;
    }

    /** A new reader of the same batches, from the first; closing it is the caller's or this one's. */
    public synchronized ArrowReader open() {
      if (closed) {
        throw new IllegalStateException("a key set is read only while its request is answered");
      }
      Opened reader = new Opened(this, bytes, allocator);
      open.add(reader);
      return reader;
    }

    private synchronized void forget(ArrowReader reader) {
      open.remove(reader);
    }

    @Override
    protected void closeReadSource() throws IOException {
      List<ArrowReader> left;
      synchronized (this) {
        closed = true;
        left = new ArrayList<>(open);
        open.clear();
      }
      try {
        super.closeReadSource();
      } finally {
        for (ArrowReader reader : left) {
          reader.close();
        }
      }
    }
  }

  /** A reader {@link Rereadable#open} opened, which it forgets once closed. */
  private static final class Opened extends Aligned {
    private final Rereadable from;

    Opened(Rereadable from, byte[] bytes, BufferAllocator allocator) {
      super(new ArrowStreamReader(new ByteArrayInputStream(bytes), allocator), allocator);
      this.from = from;
    }

    @Override
    protected void closeReadSource() throws IOException {
      from.forget(this);
      super.closeReadSource();
    }
  }

  /** A reader handing over another's batches, each buffer copied to an allocation of its own. */
  private static class Aligned extends ArrowReader {
    private final ArrowReader source;

    Aligned(ArrowReader source, BufferAllocator allocator) {
      super(allocator);
      this.source = source;
    }

    @Override
    public boolean loadNextBatch() throws IOException {
      if (!source.loadNextBatch()) {
        return false;
      }
      // Initializing the destination creates dictionary vectors but does not populate them.
      // Copy current dictionary values too, including replacements between source batches.
      getVectorSchemaRoot();
      for (var entry : source.getDictionaryVectors().entrySet()) {
        VectorSchemaRoot dictionaryRoot = new VectorSchemaRoot(List.of(entry.getValue().getVector()));
        try (ArrowRecordBatch read = new VectorUnloader(dictionaryRoot).getRecordBatch();
            ArrowDictionaryBatch dictionary = new ArrowDictionaryBatch(entry.getKey(), aligned(read), false)) {
          loadDictionary(dictionary);
        }
      }
      try (ArrowRecordBatch read =
          new VectorUnloader(source.getVectorSchemaRoot()).getRecordBatch();
          ArrowRecordBatch aligned = aligned(read)) {
        new VectorLoader(getVectorSchemaRoot()).load(aligned);
      }
      return true;
    }

    private ArrowRecordBatch aligned(ArrowRecordBatch read) {
      List<ArrowBuf> copies = new ArrayList<>();
      try {
        for (ArrowBuf buffer : read.getBuffers()) {
          long size = buffer.readableBytes();
          ArrowBuf copy = allocator.buffer(Math.max(size, 1));
          copy.setBytes(0, buffer, 0, size);
          copy.writerIndex(size);
          copies.add(copy);
        }
        return new ArrowRecordBatch(read.getLength(), read.getNodes(), copies);
      } finally { copies.forEach(ArrowBuf::close); }
    }

    @Override
    public long bytesRead() {
      return source.bytesRead();
    }

    @Override
    protected void closeReadSource() throws IOException {
      source.close();
    }

    @Override
    protected Schema readSchema() throws IOException {
      Schema schema = source.getVectorSchemaRoot().getSchema();
      java.util.Set<Long> ids = new java.util.HashSet<>();
      return new Schema(schema.getFields().stream()
          .map(field -> org.apache.arrow.vector.util.DictionaryUtility.toMessageFormat(field, source, ids))
          .toList(), schema.getCustomMetadata());
    }
  }

  /**
   * A reader handing over {@code batches}, each a root of {@code schema}, which it owns and closes:
   * the host's own data (a key set it read, a result it built) as a stream to export.
   */
  public static ArrowReader reader(
      Schema schema, List<VectorSchemaRoot> batches, BufferAllocator allocator) {
    return new Batches(schema, batches, allocator);
  }

  /** An in-memory reader of batches the host built. */
  private static final class Batches extends ArrowReader {
    private final Schema schema;
    private final List<VectorSchemaRoot> batches;
    private int next;

    Batches(Schema schema, List<VectorSchemaRoot> batches, BufferAllocator allocator) {
      super(allocator);
      this.schema = schema;
      this.batches = new ArrayList<>(batches);
    }

    @Override
    public boolean loadNextBatch() throws IOException {
      if (next >= batches.size()) {
        return false;
      }
      VectorSchemaRoot batch = batches.get(next++);
      try (ArrowRecordBatch record = new VectorUnloader(batch).getRecordBatch()) {
        new VectorLoader(getVectorSchemaRoot()).load(record);
      }
      return true;
    }

    @Override
    public long bytesRead() {
      return 0;
    }

    @Override
    protected void closeReadSource() {
      for (VectorSchemaRoot batch : batches) {
        batch.close();
      }
      batches.clear();
    }

    @Override
    protected Schema readSchema() {
      return schema;
    }
  }
}
