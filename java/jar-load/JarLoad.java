// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import com.nvidia.sdm.internal.Profile;
import com.nvidia.sdm.internal.QueryValidation;
import com.nvidia.sdm.internal.NativeCore;
import com.nvidia.sdm.Schema;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.table.Table;

/**
 * The JAR-load test (locked check 14): the JAR and its runtime dependencies alone, on a JDK
 * with no Rust toolchain beside it, load this platform's native from the JAR (never one named by
 * sdm.native.library) and answer a query's validation. Run in source-file mode:
 *
 * <pre>java FLAGS -cp JAR:LIB/* JarLoad.java</pre>
 *
 * It exits 0 printing {@code loaded <platform> contract <n>}, else non-zero.
 */
public final class JarLoad {
  private JarLoad() {}

  public static void main(String[] arguments) {
    if (System.getProperty(NativeCore.LIBRARY_PROPERTY) != null) {
      throw new IllegalStateException("the JAR-load test loads the JAR's own native");
    }
    Map<String, Object> info = NativeCore.load();
    if (!Boolean.FALSE.equals(info.get("test_ops"))) {
      throw new IllegalStateException("the JAR holds a native built with the test-only operations");
    }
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
    if (!accepted) {
      throw new IllegalStateException("the core refused a valid query");
    }
    // Exercise the public Arrow boundary too: loading our JNI alone does not
    // prove that Arrow's own native dependency exists for this platform.
    try (RootAllocator allocator = new RootAllocator();
        BigIntVector ids = new BigIntVector("id", allocator)) {
      ids.allocateNew(3);
      for (int i = 0; i < 3; i++) ids.setSafe(i, i + 1);
      ids.setValueCount(3);
      try (Table table = new Table(List.of(ids))) {
        Schema described = Schema.fromData(Map.of("users", table));
        if (described.tables().size() != 1) {
          throw new IllegalStateException("public Arrow schema description failed");
        }
      }
    }
    System.out.println("loaded " + NativeCore.platform() + " contract " + info.get("contract"));
  }
}
