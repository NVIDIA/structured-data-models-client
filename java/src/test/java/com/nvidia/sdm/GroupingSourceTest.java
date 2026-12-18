// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.BitVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.TimeStampMicroVector;
import org.apache.arrow.vector.TimeStampMilliVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.table.Table;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A caller's own source that builds the core's tables itself where it declares so: a table of groups
 * for {@code FOR EACH customers.city} where it declares grouped relations, and a group's membership
 * rows for {@code FOR EACH (customers.gender, promotions.promotion_id)} where it declares group
 * memberships. Its labels are those of the same rows in memory; a source that declares neither is
 * read through the fallback, and gives the same labels.
 */
class GroupingSourceTest {

  /**
   * Rows held in memory, answered as {@link GeneratedCasesTest.TablesSource} answers them, but for
   * the core's table of groups and membership rows, built here where declared.
   */
  static final class GroupingSource implements Source, AutoCloseable {
    private final GeneratedCasesTest.TablesSource tables;
    private final Map<String, List<Map<String, Object>>> rows = new LinkedHashMap<>();
    private final Map<String, Map<String, ArrowType>> types = new LinkedHashMap<>();
    private final boolean grouped;
    private final boolean parts;
    private final boolean memberships;
    /** The scans of a table of groups or of membership rows this source built. */
    final List<DataRequest.Scan> built = new ArrayList<>();

    /** Takes {@code tables}' rows; declares grouped relations, their parts and group memberships as given. */
    GroupingSource(Map<String, Table> tables, boolean grouped, boolean parts, boolean memberships) {
      tables.forEach((name, table) -> {
        Map<String, ArrowType> typed = new LinkedHashMap<>();
        for (Field field : table.getSchema().getFields()) typed.put(field.getName(), field.getType());
        types.put(name, typed);
        List<Map<String, Object>> held = new ArrayList<>();
        for (int at = 0; at < table.getRowCount(); at++) held.add(new LinkedHashMap<>());
        for (String column : typed.keySet()) {
          try (FieldVector vector = table.getVectorCopy(column)) {
            for (int at = 0; at < table.getRowCount(); at++) {
              Object value = vector.getObject(at);
              held.get(at).put(column, value instanceof org.apache.arrow.vector.util.Text text ? text.toString() : value);
            }
          }
        }
        rows.put(name, held);
      });
      this.tables = new GeneratedCasesTest.TablesSource(tables);
      this.grouped = grouped;
      this.parts = parts;
      this.memberships = memberships;
    }

    @Override public void close() {
      tables.close();
    }

    @Override public Capabilities capabilities() {
      return tables.capabilities().toBuilder().groupedRelations(grouped).groupedParts(parts)
          .groupMemberships(memberships).build();
    }

    @Override public ArrowReader answer(DataRequest request,
        Optional<org.apache.arrow.vector.types.pojo.Schema> expected, BufferAllocator allocator)
        throws Exception {
      if (request instanceof DataRequest.Scan scan && scan.table().group().isPresent()) {
        built.add(scan);
        return groups(scan, allocator);
      }
      if (request instanceof DataRequest.Scan scan && scan.table().membership().isPresent()) {
        built.add(scan);
        return members(scan, allocator);
      }
      return tables.answer(request, expected, allocator);
    }

    /**
     * Each value the sides hold, or each combination of several columns' values, with how many
     * member rows hold it and, where asked, their earliest time; a row with no value of a part is
     * in no group.
     */
    private ArrowReader groups(DataRequest.Scan scan, BufferAllocator allocator) throws Exception {
      DataRequest.Grouped group = scan.table().group().orElseThrow();
      int width = group.parts().isEmpty() ? 1 : group.parts().size();
      Map<List<Object>, Object[]> found = new LinkedHashMap<>();
      List<ArrowType> typed = new ArrayList<>();
      ArrowType time = null;
      for (DataRequest.GroupedSide side : group.sides()) {
        String table = side.table().table();
        List<String> key = side.columns().subList(0, width);
        typed.clear();
        for (String column : key) typed.add(types.get(table).get(column));
        String timed = side.members() && side.columns().size() > width ? side.columns().get(width) : null;
        if (timed != null) time = types.get(table).get(timed);
        for (Map<String, Object> row : rows.get(table)) {
          List<Object> value = key.stream().map(row::get).toList();
          if (value.contains(null)) continue;
          Object[] held = found.computeIfAbsent(value, v -> new Object[] {0L, null});
          if (!side.members()) continue;
          held[0] = (Long) held[0] + 1;
          Object at = timed == null ? null : row.get(timed);
          if (at != null && (held[1] == null || ((LocalDateTime) at).isBefore((LocalDateTime) held[1]))) held[1] = at;
        }
      }
      typed.add(new ArrowType.Int(64, true));
      if (time != null) typed.add(time);
      // The rows in the grouped relation's columns, then the columns the scan asks of them.
      List<Integer> asked = scan.columns().stream().map(group.columns()::indexOf).toList();
      List<List<Object>> out = new ArrayList<>();
      found.forEach((value, held) -> {
        List<Object> row = new ArrayList<>(value);
        row.add(held[0]);
        row.add(held[1]);
        out.add(asked.stream().map(row::get).toList());
      });
      return written(scan.columns(), asked.stream().map(typed::get).toList(), out, allocator);
    }

    /** Each row of the summed table and combination of its parts' values it reaches, each once. */
    private ArrowReader members(DataRequest.Scan scan, BufferAllocator allocator) throws Exception {
      DataRequest.Membership membership = scan.table().membership().orElseThrow();
      String summed = membership.summed().table();
      List<ArrowType> typed = new ArrayList<>(List.of(types.get(summed).get(membership.key())));
      for (DataRequest.MembershipPart part : membership.parts()) {
        String last = part.steps().isEmpty() ? summed : part.steps().get(part.steps().size() - 1).table().table();
        typed.add(types.get(last).get(part.column()));
      }
      membership.time().ifPresent(time -> typed.add(types.get(summed).get(time)));
      LinkedHashSet<List<Object>> out = new LinkedHashSet<>();
      for (Map<String, Object> row : rows.get(summed)) {
        Object key = row.get(membership.key());
        if (key == null) continue;
        List<List<Object>> combinations = List.of(List.of(key));
        for (DataRequest.MembershipPart part : membership.parts()) {
          List<Map<String, Object>> reached = List.of(row);
          for (DataRequest.MembershipStep step : part.steps()) {
            List<Map<String, Object>> next = new ArrayList<>();
            for (Map<String, Object> at : reached) {
              Object from = at.get(step.from());
              if (from == null) continue;
              for (Map<String, Object> to : rows.get(step.table().table()))
                if (from.equals(to.get(step.to()))) next.add(to);
            }
            reached = next;
          }
          List<Object> values = reached.stream().map(r -> r.get(part.column())).filter(Objects::nonNull).distinct()
              .toList();
          List<List<Object>> grown = new ArrayList<>();
          for (List<Object> combination : combinations)
            for (Object value : values) {
              List<Object> longer = new ArrayList<>(combination);
              longer.add(value);
              grown.add(longer);
            }
          combinations = grown;
        }
        for (List<Object> combination : combinations) {
          List<Object> done = new ArrayList<>(combination);
          membership.time().ifPresent(time -> done.add(row.get(time)));
          out.add(done);
        }
      }
      return written(scan.columns(), typed, new ArrayList<>(out), allocator);
    }

    /** {@code values}, row by row, as an Arrow stream of {@code columns} typed {@code typed}. */
    private static ArrowReader written(List<String> columns, List<ArrowType> typed, List<List<Object>> values,
        BufferAllocator allocator) throws Exception {
      List<Field> fields = new ArrayList<>();
      for (int c = 0; c < columns.size(); c++)
        fields.add(new Field(columns.get(c), FieldType.nullable(typed.get(c)), null));
      ByteArrayOutputStream bytes = new ByteArrayOutputStream();
      try (VectorSchemaRoot root = VectorSchemaRoot.create(new org.apache.arrow.vector.types.pojo.Schema(fields),
              allocator);
          ArrowStreamWriter writer = new ArrowStreamWriter(root, null, bytes)) {
        root.allocateNew();
        for (int r = 0; r < values.size(); r++)
          for (int c = 0; c < columns.size(); c++) set(root.getVector(c), r, values.get(r).get(c));
        root.setRowCount(values.size());
        writer.start();
        writer.writeBatch();
        writer.end();
      }
      return new ArrowStreamReader(new ByteArrayInputStream(bytes.toByteArray()), allocator);
    }

    private static void set(FieldVector vector, int row, Object value) {
      if (value == null) vector.setNull(row);
      else if (vector instanceof BigIntVector v) v.setSafe(row, (Long) value);
      else if (vector instanceof VarCharVector v) v.setSafe(row, value.toString().getBytes(StandardCharsets.UTF_8));
      else if (vector instanceof TimeStampMilliVector v)
        v.setSafe(row, ((LocalDateTime) value).toInstant(ZoneOffset.UTC).toEpochMilli());
      else if (vector instanceof TimeStampMicroVector v) {
        var at = ((LocalDateTime) value).toInstant(ZoneOffset.UTC);
        v.setSafe(row, at.getEpochSecond() * 1_000_000L + at.getNano() / 1_000);
      } else if (vector instanceof Float8Vector v) v.setSafe(row, (Double) value);
      else if (vector instanceof BitVector v) v.setSafe(row, (Boolean) value ? 1 : 0);
      else throw new IllegalArgumentException("no writer for " + vector.getField());
    }
  }

  // --- a table of groups -----------------------------------------------------------------------

  /** The per-value shop's customers and transactions in a grouping source. */
  static GroupingSource cities(RootAllocator allocator, boolean grouped) {
    Map<String, Table> tables = new LinkedHashMap<>();
    try {
      for (String name : List.of("customers", "transactions")) tables.put(name, PerValueEntitiesTest.arrow(allocator, name));
      return new GroupingSource(tables, grouped, false, false);
    } finally {
      tables.values().forEach(Table::close);
    }
  }

  /**
   * A source declaring grouped relations is asked for the table of cities: the member side marked,
   * the key, each city's member count and, as customers are dated, their first time, and no cutoff,
   * stored time or mask. It answers with those columns, and the labels are those in memory. A
   * source declaring none is read through the fallback, with the same labels.
   *
   * <p>Assumptions: the per-value shop, customers dated by joined; Paris asked.
   */
  @ParameterizedTest
  @ValueSource(booleans = {true, false})
  void aSourceBuildingTheTableOfGroupsGivesTheLabelsInMemory(boolean declared) throws Exception {
    try (RootAllocator allocator = new RootAllocator(); GroupingSource source = cities(allocator, declared)) {
      Schema schema = Schema.fromSource(source, FromSourceOptions.builder().primaryKey("customers", "cid")
          .primaryKey("transactions", "tid").timeColumn("customers", "joined").timeColumn("transactions", "at")
          .relationships(List.of(PerValueEntitiesTest.LINK)).checkKeys(false).build());
      String query = PerValueEntitiesTest.SUM_PER + PerValueEntitiesTest.CITY;
      var asked = PerValueEntitiesTest.materialize(query, schema, List.of("Paris"));
      var inMemory = PerValueEntitiesTest.materialize(query, PerValueEntitiesTest.shop(), List.of("Paris"));
      assertEquals(PerValueEntitiesTest.sortedLabels(PerValueEntitiesTest.labels(inMemory)),
          PerValueEntitiesTest.sortedLabels(PerValueEntitiesTest.labels(asked)));
      List<DataRequest.Scan> counted = source.built.stream()
          .filter(scan -> scan.columns().equals(List.of("city", "__kumo_rows", "__kumo_first"))).toList();
      assertEquals(declared, !counted.isEmpty(), source.built::toString);
      for (DataRequest.Scan scan : source.built) {
        DataRequest.Grouped group = scan.table().group().orElseThrow();
        assertEquals(List.of(false, false), List.of(group.cutoff().isPresent(), group.stored().isPresent()),
            scan::toString);
        assertTrue(group.sides().stream().noneMatch(side -> side.table().mask().isPresent()), scan::toString);
      }
      for (DataRequest.Scan scan : counted) {
        var members = scan.table().group().orElseThrow().sides().stream().filter(DataRequest.GroupedSide::members)
            .toList();
        assertEquals(List.of(List.of("city", "joined")), members.stream().map(DataRequest.GroupedSide::columns).toList(),
            scan::toString);
      }
    }
  }

  // --- a table of groups of several columns ----------------------------------------------------

  /**
   * A source declaring grouped relations and their parts is asked for the table of each city and
   * segment, the two parts named and their member count, and builds it; one declaring only grouped
   * relations is never sent parts, and the run groups the combinations itself. Both give the labels
   * counted by hand, as in memory.
   *
   * <p>Assumptions: the shop and hand counts of {@link GroupShopTest}: customers undated, so no
   * first time is asked; Lyon retail 0, 8 and 32 at 2023-12-02, 2024-01-01 and 2024-01-31; Nice
   * retail 0 at each; Paris corporate 2, 0 and 16; Paris retail 4, 0 and 64.
   */
  @ParameterizedTest
  @ValueSource(booleans = {true, false})
  void aSourceBuildingTheTableOfCombinationsGivesTheLabelsInMemory(boolean declared) throws Exception {
    try (Connection connection = GroupShopTest.shop(); RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      GroupingSource source;
      try {
        for (String name : List.of("customers", "transactions"))
          tables.put(name, Readers.readTable(connection, name, allocator));
        source = new GroupingSource(tables, true, declared, false);
      } finally {
        tables.values().forEach(Table::close);
      }
      try (source) {
        Schema schema = Schema.fromSource(source, FromSourceOptions.builder().primaryKey("customers", "cid")
            .primaryKey("transactions", "tid").noTimeColumn("customers").timeColumn("transactions", "paid")
            .relationships(List.of(GroupShopTest.LINK)).checkKeys(false).build());
        Map<String, Map<String, Double>> byHand = Map.of(
            "2023-12-02", Map.of("[Lyon, retail]", 0.0, "[Nice, retail]", 0.0, "[Paris, corporate]", 2.0,
                "[Paris, retail]", 4.0),
            "2024-01-01", Map.of("[Lyon, retail]", 8.0, "[Nice, retail]", 0.0, "[Paris, corporate]", 0.0,
                "[Paris, retail]", 0.0),
            "2024-01-31", Map.of("[Lyon, retail]", 32.0, "[Nice, retail]", 0.0, "[Paris, corporate]", 16.0,
                "[Paris, retail]", 64.0));
        assertEquals(byHand, GroupShopTest.labels(schema, GroupShopTest.COMBINATIONS));
        assertEquals(byHand, GroupShopTest.labels(GroupShopTest.described("frames", connection),
            GroupShopTest.COMBINATIONS));
        List<DataRequest.Scan> combined = source.built.stream()
            .filter(scan -> !scan.table().group().orElseThrow().parts().isEmpty()).toList();
        assertEquals(declared, !combined.isEmpty(), source.built::toString);
        for (DataRequest.Scan scan : combined) {
          DataRequest.Grouped group = scan.table().group().orElseThrow();
          assertEquals(2, group.parts().size(), scan::toString);
          assertEquals(List.of("city", "segment", "__kumo_rows"), group.columns(), scan::toString);
          assertEquals(List.of(List.of("city", "segment")), group.sides().stream()
              .filter(DataRequest.GroupedSide::members).map(DataRequest.GroupedSide::columns).toList(), scan::toString);
        }
      }
    }
  }

  // --- a group's membership rows ---------------------------------------------------------------

  /**
   * A source declaring group memberships is asked for the membership rows of the gender and
   * promotion groups, builds them, and gives the labels counted by hand, as in memory. A source
   * declaring none is never asked for them and gives the same labels through the fallback.
   *
   * <p>Assumptions: the shop and hand counts of {@link GroupsAcrossTablesTest}: (F, 1) holds 0, 0,
   * 40 and 160 at 2023-12-02, 2024-01-01, 2024-01-31 and 2024-03-01; (M, 2) is an example at
   * 2024-03-01 only, labelled 0.
   */
  @ParameterizedTest
  @ValueSource(booleans = {true, false})
  void aSourceBuildingTheMembershipRowsGivesTheLabelsInMemory(boolean declared) throws Exception {
    try (Connection connection = GroupsAcrossTablesTest.shop(false); RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      GroupingSource source;
      try {
        for (String name : List.of("customers", "promotions", "sales"))
          tables.put(name, Readers.readTable(connection, name, allocator));
        source = new GroupingSource(tables, false, false, declared);
      } finally {
        tables.values().forEach(Table::close);
      }
      try (source) {
        Schema schema = Schema.fromSource(source, FromSourceOptions.builder().primaryKey("customers", "customer_id")
            .primaryKey("promotions", "promotion_id").primaryKey("sales", "sale_id").noTimeColumn("customers")
            .noTimeColumn("promotions").timeColumn("sales", "sold_at").relationships(GroupsAcrossTablesTest.LINKS)
            .checkKeys(false).build());
        assertEquals(Map.of(
            "2023-12-02", Map.of("[F, 1]", 0.0),
            "2024-01-01", Map.of("[F, 1]", 0.0),
            "2024-01-31", Map.of("[F, 1]", 40.0),
            "2024-03-01", Map.of("[F, 1]", 160.0, "[M, 2]", 0.0)),
            GroupsAcrossTablesTest.labels(schema, GroupsAcrossTablesTest.GENDER_AND_PROMOTION,
                "2023-12-02", "2024-01-01", "2024-01-31", "2024-03-01"));
        assertEquals(declared, !source.built.isEmpty(), source.built::toString);
      }
    }
  }
}
