// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import com.nvidia.sdm.provider.OptionalRequest;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.sql.Connection;
import java.sql.Statement;
import java.time.Instant;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.Predicate;
import java.util.stream.IntStream;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BaseIntVector;
import org.apache.arrow.vector.BitVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.TimeStampVector;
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
 * read through the fallback, and gives the same labels. A source that also declares every read of
 * the membership rows ({@link FullSource}) answers a group across tables in full.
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
    /** The rows this source answered each scan of a table of groups or of membership rows with. */
    final Map<DataRequest.Scan, List<List<Object>>> answered = new LinkedHashMap<>();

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
      answered.put(scan, out);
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
      answered.put(scan, new ArrayList<>(out));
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
      else if (vector instanceof BaseIntVector v) v.setWithPossibleTruncate(row, ((Number) value).longValue());
      else if (vector instanceof VarCharVector v) v.setSafe(row, value.toString().getBytes(StandardCharsets.UTF_8));
      else if (vector instanceof TimeStampVector v && v.getField().getType() instanceof ArrowType.Timestamp type) {
        var at = ((LocalDateTime) value).toInstant(ZoneOffset.UTC);
        v.setSafe(row, switch (type.getUnit()) {
          case SECOND -> at.getEpochSecond();
          case MILLISECOND -> at.toEpochMilli();
          case MICROSECOND -> at.getEpochSecond() * 1_000_000L + at.getNano() / 1_000;
          case NANOSECOND -> at.getEpochSecond() * 1_000_000_000L + at.getNano();
        });
      } else if (vector instanceof Float8Vector v) v.setSafe(row, ((Number) value).doubleValue());
      else if (vector instanceof BitVector v) v.setSafe(row, (Boolean) value ? 1 : 0);
      else throw new IllegalArgumentException("no writer for " + vector.getField());
    }
  }

  /** The value at {@code at} of {@code vector}: text as a string, a time of any unit as its UTC wall time. */
  static Object value(FieldVector vector, int at) {
    if (vector.isNull(at)) return null;
    if (vector instanceof TimeStampVector stamp && vector.getField().getType() instanceof ArrowType.Timestamp type) {
      long raw = stamp.get(at);
      Instant instant = switch (type.getUnit()) {
        case SECOND -> Instant.ofEpochSecond(raw);
        case MILLISECOND -> Instant.ofEpochMilli(raw);
        case MICROSECOND -> Instant.ofEpochSecond(Math.floorDiv(raw, 1_000_000L), Math.floorMod(raw, 1_000_000L) * 1_000L);
        case NANOSECOND -> Instant.ofEpochSecond(Math.floorDiv(raw, 1_000_000_000L), Math.floorMod(raw, 1_000_000_000L));
      };
      return LocalDateTime.ofInstant(instant, ZoneOffset.UTC);
    }
    Object value = vector.getObject(at);
    return value instanceof org.apache.arrow.vector.util.Text text ? text.toString() : value;
  }

  // --- a source answering a group across tables in full ----------------------------------------

  /**
   * Tables in memory, as a source of the caller's own that is not SQL and answers a group across
   * tables in full: it declares group memberships, grouped relations and their parts and, where
   * {@code memberReads}, every read of the membership rows. It builds the membership rows and the
   * table of groups from its own rows, and answers each read of them as of a table: {@code scan},
   * {@code neighbors}, {@code lookup}, {@code count_rows}, {@code sample_entities} and {@code
   * time_bounds}. Where {@code nulls}, it declares the {@code is_null}, {@code any_of} and {@code
   * all_of} filters. Where {@code paths}, it declares membership keys and links of several columns
   * and times read through links. It keeps every request it is sent. The Java twin of the Python
   * tests' {@code FullSource}.
   */
  static final class FullSource implements Source, AutoCloseable {
    private final GeneratedCasesTest.TablesSource described;
    private final Map<String, Held> tables = new LinkedHashMap<>();
    private final boolean memberReads;
    private final boolean nulls;
    private final boolean paths;
    /** The rows the source declares it reads at most in one fallback read. */
    static final long FALLBACK_ROWS = 10_000_000;
    /** Every request this source was sent, in order. */
    final List<DataRequest> requests = Collections.synchronizedList(new ArrayList<>());

    /** Rows as a table holds them: each column's type, in order, and each row by column. */
    record Held(Map<String, ArrowType> types, List<Map<String, Object>> rows) {}

    /** A seed and the rows holding its key. */
    record Seeded(Map<String, Object> seed, List<Map<String, Object>> rows) {}

    /** A part still to read: its position among the parts, its steps still to walk, and its column. */
    record Path(int at, List<DataRequest.MembershipStep> steps, String column) {}

    /** A step's link: its columns on the rows so far, the table it reaches, and its columns there. */
    record Link(List<String> from, String table, List<String> to) {}

    /** Takes {@code given}'s rows; declares every read of the membership rows where {@code memberReads}. */
    FullSource(Map<String, Table> given, boolean memberReads, boolean nulls) {
      this(given, memberReads, nulls, false);
    }

    /** As above; declares keys and links of several columns and times read through links where {@code paths}. */
    FullSource(Map<String, Table> given, boolean memberReads, boolean nulls, boolean paths) {
      given.forEach((name, table) -> tables.put(name, held(table)));
      this.described = new GeneratedCasesTest.TablesSource(given);
      this.memberReads = memberReads;
      this.nulls = nulls;
      this.paths = paths;
    }

    @Override public void close() {
      described.close();
    }

    @Override public Capabilities capabilities() {
      Capabilities.Builder declared = Capabilities.builder().fallback(FALLBACK_ROWS, 1L << 31)
          .textTimes(Capabilities.TextTimes.CLIENT_RULES)
          .answers(OptionalRequest.NEIGHBORS, OptionalRequest.LOOKUP, OptionalRequest.COUNT_ROWS,
              OptionalRequest.SAMPLE_ENTITIES, OptionalRequest.TIME_BOUNDS)
          .groupMemberships(true).groupMemberReads(memberReads).groupedRelations(true).groupedParts(true)
          .groupMemberPaths(paths).derivedTimes(paths);
      if (nulls) declared.filters(DataRequest.FilterKind.IS_NULL, DataRequest.FilterKind.ANY_OF,
          DataRequest.FilterKind.ALL_OF);
      return declared.build();
    }

    @Override public ArrowReader answer(DataRequest request,
        Optional<org.apache.arrow.vector.types.pojo.Schema> expected, BufferAllocator allocator)
        throws Exception {
      requests.add(request);
      if (request instanceof DataRequest.Scan scan) {
        Held rows = rows(scan.table());
        List<Map<String, Object>> kept = kept(rows.rows(), scan.filters());
        long limit = scan.limit().orElse(Long.MAX_VALUE);
        List<List<Object>> out = new ArrayList<>();
        for (Map<String, Object> row : kept) {
          if (out.size() >= limit) break;
          out.add(projected(row, scan.columns()));
        }
        return GroupingSource.written(scan.columns(), typed(rows, scan.columns()), out, allocator);
      }
      if (request instanceof DataRequest.CountRows count) {
        String name = expected.map(schema -> schema.getFields().get(0).getName()).orElse("count");
        List<Object> counted = new ArrayList<>(List.of((long) kept(rows(count.table()).rows(), count.filters()).size()));
        return GroupingSource.written(List.of(name), List.of(new ArrowType.Int(64, true)), List.of(counted), allocator);
      }
      if (request instanceof DataRequest.Neighbors neighbors) return neighbors(neighbors, allocator);
      if (request instanceof DataRequest.Lookup lookup) return lookup(lookup, allocator);
      if (request instanceof DataRequest.SampleEntities sample) return sample(sample, allocator);
      if (request instanceof DataRequest.TimeBounds bounds) return bounds(bounds, allocator);
      return described.answer(request, expected, allocator);
    }

    /**
     * The rows of {@code relation}: a group's membership rows, a table of groups, or a table's own,
     * with the time its relation derives added.
     */
    Held rows(DataRequest.Relation relation) {
      if (relation.mask().isPresent()) {
        throw new UnsupportedOperationException("a relation this source does not read: " + relation);
      }
      if (relation.membership().isPresent()) return members(relation.membership().get());
      if (relation.group().isPresent()) return grouped(relation.group().get());
      Held held = tables.get(relation.table());
      if (held == null) throw new IllegalArgumentException("no table " + relation.table());
      return relation.derivedTime().isPresent() ? derived(held, relation.derivedTime().get()) : held;
    }

    /**
     * {@code held} with {@code time}'s column added: the value its links lead to, the first row each
     * link names; none where a link is empty or names no row.
     */
    private Held derived(Held held, DataRequest.DerivedTimeColumn time) {
      if (time.reading() != DataRequest.TimeReading.TIME) {
        throw new UnsupportedOperationException("a time read as " + time.reading());
      }
      List<Map<String, Object>> reached = new ArrayList<>(held.rows());
      Held at = held;
      for (DataRequest.DerivedTimeStep step : time.steps()) {
        Held next = tables.get(step.table().table());
        List<Map<String, Object>> linked = new ArrayList<>();
        for (Map<String, Object> row : reached) {
          Object link = row == null ? null : row.get(step.link());
          linked.add(link == null ? null : next.rows().stream()
              .filter(target -> link.equals(target.get(step.key()))).findFirst().orElse(null));
        }
        reached = linked;
        at = next;
      }
      Map<String, ArrowType> types = new LinkedHashMap<>(held.types());
      types.put(time.column(), at.types().get(time.read()));
      List<Map<String, Object>> rows = new ArrayList<>();
      for (int row = 0; row < held.rows().size(); row++) {
        Map<String, Object> dated = new LinkedHashMap<>(held.rows().get(row));
        dated.put(time.column(), reached.get(row) == null ? null : reached.get(row).get(time.read()));
        rows.add(dated);
      }
      return new Held(types, rows);
    }

    /**
     * One row per summed row's key, each combination of its parts' values, and its date: parts
     * whose next step is the same are read on the same rows of it. A row missing any key column, any
     * part or its date makes none.
     */
    private Held members(DataRequest.Membership membership) {
      Held summed = rows(membership.summed());
      List<Path> parts = new ArrayList<>();
      List<ArrowType> types = new ArrayList<>(typed(summed, membership.keyColumns()));
      for (int at = 0; at < membership.parts().size(); at++) {
        DataRequest.MembershipPart part = membership.parts().get(at);
        parts.add(new Path(at, part.steps(), part.column()));
        Held last = part.steps().isEmpty() ? summed
            : tables.get(part.steps().get(part.steps().size() - 1).table().table());
        types.add(last.types().get(part.column()));
      }
      membership.time().ifPresent(time -> types.add(summed.types().get(time)));
      LinkedHashSet<List<Object>> found = new LinkedHashSet<>();
      for (Map<String, Object> row : summed.rows()) {
        List<Object> key = projected(row, membership.keyColumns());
        Object date = membership.time().map(row::get).orElse(null);
        if (key.contains(null) || membership.time().isPresent() && date == null) continue;
        for (Map<Integer, Object> values : reached(row, parts)) {
          List<Object> done = new ArrayList<>(key);
          for (Path part : parts) done.add(values.get(part.at()));
          if (done.contains(null)) continue;
          if (membership.time().isPresent()) done.add(date);
          found.add(done);
        }
      }
      return held(membership.columns(), types, found);
    }

    /**
     * Each combination of {@code parts}' values {@code row} reaches, by part: parts whose next step
     * is the same read the same rows of it, by an inner join on every column of its link, in order;
     * parts of different next steps combine every value with every value.
     */
    private List<Map<Integer, Object>> reached(Map<String, Object> row, List<Path> parts) {
      Map<Integer, Object> here = new HashMap<>();
      Map<Link, List<Path>> onward = new LinkedHashMap<>();
      for (Path part : parts) {
        if (part.steps().isEmpty()) {
          here.put(part.at(), row.get(part.column()));
          continue;
        }
        DataRequest.MembershipStep step = part.steps().get(0);
        onward.computeIfAbsent(new Link(step.fromColumns(), step.table().table(), step.toColumns()),
            next -> new ArrayList<>())
            .add(new Path(part.at(), part.steps().subList(1, part.steps().size()), part.column()));
      }
      List<Map<Integer, Object>> combinations = List.of(here);
      for (Map.Entry<Link, List<Path>> step : onward.entrySet()) {
        List<Object> from = projected(row, step.getKey().from());
        if (from.contains(null)) return List.of();
        List<Map<Integer, Object>> branch = new ArrayList<>();
        for (Map<String, Object> target : tables.get(step.getKey().table()).rows()) {
          if (from.equals(projected(target, step.getKey().to()))) branch.addAll(reached(target, step.getValue()));
        }
        List<Map<Integer, Object>> grown = new ArrayList<>();
        for (Map<Integer, Object> done : combinations) {
          for (Map<Integer, Object> more : branch) {
            Map<Integer, Object> both = new HashMap<>(done);
            both.putAll(more);
            grown.add(both);
          }
        }
        combinations = grown;
      }
      return combinations;
    }

    /**
     * Each combination of the parts' values a side's row holds, with the member rows holding it (up
     * to {@code cutoff}) and the earliest of their times; {@code -0.0} is {@code 0.0}, and a row
     * missing a part is in no group.
     */
    private Held grouped(DataRequest.Grouped group) {
      int width = group.columns().indexOf("__kumo_rows");
      Map<List<Object>, List<Object>> found = new LinkedHashMap<>();
      List<ArrowType> types = new ArrayList<>();
      ArrowType timedType = null;
      for (DataRequest.GroupedSide side : group.sides()) {
        Held rows = rows(side.table());
        types = typed(rows, side.columns().subList(0, width));
        String timed = side.columns().size() > width ? side.columns().get(width) : null;
        if (timed != null) timedType = rows.types().get(timed);
        for (Map<String, Object> row : rows.rows()) {
          List<Object> values = new ArrayList<>();
          for (String column : side.columns().subList(0, width)) {
            Object value = row.get(column);
            values.add(value instanceof Double number && number == 0 ? 0.0 : value);
          }
          if (values.contains(null)) continue;
          List<Object> times = found.computeIfAbsent(values, held -> new ArrayList<>());
          Object at = timed == null ? null : row.get(timed);
          boolean late = group.cutoff().isPresent() && at != null && nanos(at) > group.cutoff().getAsLong();
          if (side.members() && !late) times.add(at);
        }
      }
      types.add(new ArrowType.Int(64, true));
      boolean first = group.columns().size() > width + 1;
      if (first) types.add(timedType);
      List<List<Object>> out = new ArrayList<>();
      found.forEach((values, times) -> {
        List<Object> row = new ArrayList<>(values);
        row.add((long) times.size());
        if (first) row.add(times.stream().filter(Objects::nonNull).min(GroupingSourceTest::compare).orElse(null));
        out.add(row);
      });
      return held(group.columns(), types, out);
    }

    /** Each seed's rows within its window, after the seed's batch position; with a limit, the first so many in order. */
    private ArrowReader neighbors(DataRequest.Neighbors request, BufferAllocator allocator) throws Exception {
      Held rows = rows(request.table());
      List<List<Object>> found = new ArrayList<>();
      for (Seeded seeded : seeded(rows, request.key(), request.seeds())) {
        List<Map<String, Object>> mine = seeded.rows().stream()
            .filter(row -> within(row, seeded.seed(), request.window())).toList();
        if (request.perSeed().isPresent()) {
          mine = ordered(mine, request.order());
          mine = mine.subList(0, most(request.perSeed().get(), mine.size()));
        }
        for (Map<String, Object> row : mine) {
          List<Object> out = new ArrayList<>();
          out.add(seeded.seed().get(DataRequest.SEED_BATCH));
          out.addAll(projected(row, request.columns()));
          found.add(out);
        }
      }
      found.sort(Comparator.comparingLong(row -> ((Number) row.get(0)).longValue()));
      List<String> names = new ArrayList<>(List.of(DataRequest.BATCH_COLUMN));
      names.addAll(request.columns());
      List<ArrowType> types = new ArrayList<>(List.of(batchType(request.seeds())));
      types.addAll(typed(rows, request.columns()));
      return GroupingSource.written(names, types, found, allocator);
    }

    /** One row per seed whose key the rows hold: its batch position, how many rows hold it, the first such row's columns. */
    private ArrowReader lookup(DataRequest.Lookup request, BufferAllocator allocator) throws Exception {
      Held rows = rows(request.table());
      List<List<Object>> found = new ArrayList<>();
      for (Seeded seeded : seeded(rows, request.key(), request.seeds())) {
        if (seeded.rows().isEmpty()) continue;
        List<Object> out = new ArrayList<>();
        out.add(seeded.seed().get(DataRequest.SEED_BATCH));
        out.add((long) seeded.rows().size());
        out.addAll(projected(seeded.rows().get(0), request.columns()));
        found.add(out);
      }
      found.sort(Comparator.comparingLong(row -> ((Number) row.get(0)).longValue()));
      List<String> names = new ArrayList<>(List.of(DataRequest.BATCH_COLUMN, DataRequest.MATCHES_COLUMN));
      names.addAll(request.columns());
      List<ArrowType> types = new ArrayList<>(List.of(batchType(request.seeds()), new ArrowType.Int(64, true)));
      types.addAll(typed(rows, request.columns()));
      return GroupingSource.written(names, types, found, allocator);
    }

    /** {@code n} entities of the rows meeting the filters, the same for the same seed: each entity's first row. */
    private ArrowReader sample(DataRequest.SampleEntities request, BufferAllocator allocator) throws Exception {
      Held rows = rows(request.table());
      Map<List<Object>, Map<String, Object>> first = new LinkedHashMap<>();
      for (Map<String, Object> row : kept(rows.rows(), request.filters())) {
        List<Object> values = projected(row, request.key());
        if (!values.contains(null)) first.putIfAbsent(values, row);
      }
      List<List<Object>> drawn = new ArrayList<>(first.keySet());
      drawn.sort(Comparator.comparing(values -> digest(values + "|" + request.seed().value())));
      List<List<Object>> out = new ArrayList<>();
      for (List<Object> values : drawn.subList(0, (int) Math.min(request.n(), drawn.size()))) {
        out.add(projected(first.get(values), request.columns()));
      }
      return GroupingSource.written(request.columns(), typed(rows, request.columns()), out, allocator);
    }

    /** Each column's position, smallest and largest time. */
    private ArrowReader bounds(DataRequest.TimeBounds request, BufferAllocator allocator) throws Exception {
      List<List<Object>> out = new ArrayList<>();
      ArrowType type = null;
      for (int at = 0; at < request.columns().size(); at++) {
        DataRequest.TableColumn column = request.columns().get(at);
        Held rows = rows(column.table());
        if (type == null) type = rows.types().get(column.column());
        Object min = null;
        Object max = null;
        for (Map<String, Object> row : rows.rows()) {
          Object value = row.get(column.column());
          if (value == null) continue;
          if (min == null || compare(value, min) < 0) min = value;
          if (max == null || compare(value, max) > 0) max = value;
        }
        out.add(java.util.Arrays.asList((long) at, min, max));
      }
      return GroupingSource.written(List.of("table_index", "min_date", "max_date"),
          List.of(new ArrowType.Int(64, true), type, type), out, allocator);
    }

    /** Each seed, with the rows holding its key. */
    private static List<Seeded> seeded(Held rows, List<String> key, DataRequest.KeySet seeds) throws Exception {
      Map<List<Object>, List<Map<String, Object>>> held = new HashMap<>();
      for (Map<String, Object> row : rows.rows()) {
        List<Object> values = projected(row, key);
        if (!values.contains(null)) held.computeIfAbsent(values, k -> new ArrayList<>()).add(row);
      }
      List<String> named = key.size() == 1 ? List.of(DataRequest.SEED_KEY)
          : IntStream.rangeClosed(1, key.size()).mapToObj(at -> DataRequest.SEED_KEY + "_" + at).toList();
      List<Seeded> out = new ArrayList<>();
      for (Map<String, Object> seed : keyRows(seeds)) {
        out.add(new Seeded(seed, held.getOrDefault(projected(seed, named), List.of())));
      }
      return out;
    }

    /** The rows meeting every one of {@code filters}. */
    private static List<Map<String, Object>> kept(List<Map<String, Object>> rows, List<DataRequest.Filter> filters)
        throws Exception {
      List<Predicate<Map<String, Object>>> tests = new ArrayList<>();
      for (DataRequest.Filter filter : filters) tests.add(test(filter));
      return rows.stream().filter(row -> tests.stream().allMatch(test -> test.test(row))).toList();
    }

    /** Which rows meet {@code filter}. */
    private static Predicate<Map<String, Object>> test(DataRequest.Filter filter) throws Exception {
      if (filter instanceof DataRequest.NotNull notNull) return row -> row.get(notNull.column()) != null;
      if (filter instanceof DataRequest.IsNull isNull) return row -> row.get(isNull.column()) == null;
      if (filter instanceof DataRequest.AnyOf any) {
        List<Predicate<Map<String, Object>>> each = new ArrayList<>();
        for (DataRequest.Filter one : any.filters()) each.add(test(one));
        return row -> each.stream().anyMatch(test -> test.test(row));
      }
      if (filter instanceof DataRequest.AllOf all) {
        List<Predicate<Map<String, Object>>> each = new ArrayList<>();
        for (DataRequest.Filter one : all.filters()) each.add(test(one));
        return row -> each.stream().allMatch(test -> test.test(row));
      }
      if (filter instanceof DataRequest.KeyIn in) {
        Set<List<Object>> keys = new HashSet<>();
        for (Map<String, Object> key : keyRows(in.keys())) {
          keys.add(new ArrayList<>(key.values()).subList(0, in.columns().size()));
        }
        return row -> keys.contains(projected(row, in.columns()));
      }
      if (filter instanceof DataRequest.TimeRange range) {
        return row -> {
          Object at = row.get(range.column());
          if (at == null) return false;
          if (range.lower().isPresent()) {
            int side = compare(at, range.lower().get().value().value());
            if (side < 0 || side == 0 && !range.lower().get().inclusive()) return false;
          }
          if (range.upper().isPresent()) {
            int side = compare(at, range.upper().get().value().value());
            if (side > 0 || side == 0 && !range.upper().get().inclusive()) return false;
          }
          return true;
        };
      }
      throw new UnsupportedOperationException(filter.getClass().getSimpleName());
    }

    /** Whether {@code row} is in {@code seed}'s window: a row or a seed bound with no time keeps none. */
    private static boolean within(Map<String, Object> row, Map<String, Object> seed, Optional<DataRequest.Window> window) {
      if (window.isEmpty()) return true;
      Object at = row.get(window.get().column());
      if (at == null) return false;
      for (var bound : List.of(Map.entry(window.get().lower(), true), Map.entry(window.get().upper(), false))) {
        if (bound.getKey().isEmpty()) continue;
        Object edge = seed.get(bound.getKey().get().seedColumn());
        if (edge == null) return false;
        int side = compare(at, edge);
        if (side == 0 ? !bound.getKey().get().inclusive() : side > 0 != bound.getValue()) return false;
      }
      return true;
    }

    /** {@code rows} in {@code order}, its first term first, each term's nulls where it says. */
    private static List<Map<String, Object>> ordered(List<Map<String, Object>> rows, List<DataRequest.TieTerm> order) {
      List<Map<String, Object>> sorted = new ArrayList<>(rows);
      for (int t = order.size() - 1; t >= 0; t--) {
        DataRequest.TieTerm term = order.get(t);
        List<Map<String, Object>> present = new ArrayList<>(sorted.stream().filter(r -> r.get(term.column()) != null).toList());
        List<Map<String, Object>> missing = sorted.stream().filter(r -> r.get(term.column()) == null).toList();
        Comparator<Map<String, Object>> by = (a, b) -> compare(a.get(term.column()), b.get(term.column()));
        present.sort(term.descending() ? by.reversed() : by);
        sorted = new ArrayList<>(term.nullsLast() ? present : missing);
        sorted.addAll(term.nullsLast() ? missing : present);
      }
      return sorted;
    }

    /** How many of a seed's {@code rows} {@code limit} keeps. */
    private static int most(DataRequest.NeighborLimit limit, int rows) {
      if (limit instanceof DataRequest.Count count) return (int) Math.min(count.count(), rows);
      if (limit instanceof DataRequest.AllBut allBut) return Math.max(0, rows - Math.abs(Integer.parseInt(allBut.value())));
      throw new UnsupportedOperationException(limit.getClass().getSimpleName());
    }

    /** The type of a key set's batch column. */
    private static ArrowType batchType(DataRequest.KeySet seeds) {
      return seeds.schema().findField(DataRequest.SEED_BATCH).getType();
    }

    /** Each row of a key set, by column. */
    private static List<Map<String, Object>> keyRows(DataRequest.KeySet set) throws Exception {
      List<Map<String, Object>> rows = new ArrayList<>();
      try (ArrowReader reader = set.openReader()) {
        while (reader.loadNextBatch()) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          for (int at = 0; at < root.getRowCount(); at++) {
            Map<String, Object> row = new LinkedHashMap<>();
            for (FieldVector vector : root.getFieldVectors()) row.put(vector.getName(), value(vector, at));
            rows.add(row);
          }
        }
      }
      return rows;
    }

    /** {@code table}'s rows. */
    private static Held held(Table table) {
      Map<String, ArrowType> types = new LinkedHashMap<>();
      for (Field field : table.getSchema().getFields()) types.put(field.getName(), field.getType());
      List<Map<String, Object>> rows = new ArrayList<>();
      for (int at = 0; at < table.getRowCount(); at++) rows.add(new LinkedHashMap<>());
      for (String column : types.keySet()) {
        try (FieldVector vector = table.getVectorCopy(column)) {
          for (int at = 0; at < table.getRowCount(); at++) rows.get(at).put(column, value(vector, at));
        }
      }
      return new Held(types, rows);
    }

    /** {@code values}, each a row of {@code columns} typed {@code types}. */
    private static Held held(List<String> columns, List<ArrowType> types, java.util.Collection<List<Object>> values) {
      Map<String, ArrowType> typed = new LinkedHashMap<>();
      for (int at = 0; at < columns.size(); at++) typed.put(columns.get(at), types.get(at));
      List<Map<String, Object>> rows = new ArrayList<>();
      for (List<Object> value : values) {
        Map<String, Object> row = new LinkedHashMap<>();
        for (int at = 0; at < columns.size(); at++) row.put(columns.get(at), value.get(at));
        rows.add(row);
      }
      return new Held(typed, rows);
    }

    /** {@code columns}' types in {@code rows}. */
    private static List<ArrowType> typed(Held rows, List<String> columns) {
      List<ArrowType> types = new ArrayList<>();
      for (String column : columns) {
        ArrowType type = rows.types().get(column);
        if (type == null) throw new IllegalArgumentException("no column " + column + " in " + rows.types().keySet());
        types.add(type);
      }
      return types;
    }

    /** {@code row}'s values of {@code columns}, in order. */
    private static List<Object> projected(Map<String, Object> row, List<String> columns) {
      List<Object> values = new ArrayList<>();
      for (String column : columns) values.add(row.get(column));
      return values;
    }

    /** {@code at}, a time, as nanoseconds since the epoch at UTC. */
    private static long nanos(Object at) {
      Instant instant = ((LocalDateTime) at).toInstant(ZoneOffset.UTC);
      return instant.getEpochSecond() * 1_000_000_000L + instant.getNano();
    }

    /** The SHA-256 of {@code text}, in hexadecimal. */
    private static String digest(String text) {
      try {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8)));
      } catch (java.security.NoSuchAlgorithmException never) {
        throw new IllegalStateException(never);
      }
    }
  }

  /** {@code a} against {@code b} as an order compares them: text by its UTF-8 bytes, a time as a time. */
  @SuppressWarnings({"unchecked", "rawtypes"})
  static int compare(Object a, Object b) {
    if (a instanceof String x && b instanceof String y) {
      return java.util.Arrays.compareUnsigned(x.getBytes(StandardCharsets.UTF_8), y.getBytes(StandardCharsets.UTF_8));
    }
    if (a instanceof LocalDateTime || b instanceof LocalDateTime) return moment(a).compareTo(moment(b));
    return ((Comparable) a).compareTo(b);
  }

  /** {@code value}, a time of any kind, as a UTC wall time. */
  static LocalDateTime moment(Object value) {
    if (value instanceof LocalDateTime at) return at;
    if (value instanceof Instant at) return LocalDateTime.ofInstant(at, ZoneOffset.UTC);
    if (value instanceof java.time.LocalDate day) return day.atStartOfDay();
    throw new IllegalArgumentException("not a time: " + value);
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
   * <p>Assumptions: the per-value shop, customers dated by joined; Paris asked. By hand, each
   * city's customers and the earliest join, in days from 2024-03-01: Paris 0, 2 and 8, -100; Lyon 1
   * and 5, -90; Nice 4 and 9, -70; '' 6, -60; 'paris' 7, -50; Rome 11, -10; 'Nice ' 12, -20. Every
   * member is counted, whenever it joined.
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
        Map<Object, List<Object>> byCity = new LinkedHashMap<>();
        for (List<Object> row : source.answered.get(scan)) byCity.put(row.get(0), row.subList(1, 3));
        assertEquals(Map.of(
            "Paris", List.of(3L, day(-100)), "Lyon", List.of(2L, day(-90)), "Nice", List.of(2L, day(-70)),
            "", List.of(1L, day(-60)), "paris", List.of(1L, day(-50)), "Rome", List.of(1L, day(-10)),
            "Nice ", List.of(1L, day(-20))), byCity);
      }
    }
  }

  /** The midnight {@code days} from 2024-03-01, the shops' anchor. */
  static LocalDateTime day(int days) {
    return LocalDateTime.of(2024, 3, 1, 0, 0).plusDays(days);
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

  /** The shop of {@link GroupShopTest} in memory, keyed and linked, customers dated by joined. */
  static Schema datedInMemory(Connection connection, RootAllocator allocator) throws Exception {
    Map<String, Table> tables = new LinkedHashMap<>();
    try {
      for (String name : List.of("customers", "transactions"))
        tables.put(name, Readers.readTable(connection, name, allocator));
      return Schema.fromData(tables).withPrimaryKey("customers", "cid").withPrimaryKey("transactions", "tid")
          .withTimeColumn("customers", "joined").withTimeColumn("transactions", "paid")
          .withRelationships(List.of(GroupShopTest.LINK));
    } finally {
      tables.values().forEach(Table::close);
    }
  }

  /** A grouping source over the shop of {@link GroupShopTest} that declares grouped relations and their parts. */
  static GroupingSource combinations(Connection connection, RootAllocator allocator) throws Exception {
    Map<String, Table> tables = new LinkedHashMap<>();
    try {
      for (String name : List.of("customers", "transactions"))
        tables.put(name, Readers.readTable(connection, name, allocator));
      return new GroupingSource(tables, true, true, false);
    } finally {
      tables.values().forEach(Table::close);
    }
  }

  /**
   * On customers dated by when they joined, the source is asked for each combination's members and
   * their earliest join, and answers them; a combination is a past example only once its first
   * member joined. The labels and the examples at each date are those of the in-memory run.
   *
   * <p>Assumptions: the shop of {@link GroupShopTest}, customers dated by joined. By hand: Paris
   * retail holds customers 1 (day -200) and 5 (day -10); Paris corporate 2 (-200); Lyon retail 3
   * (-45); Nice retail 4 (-200). So Lyon retail is an example at 2024-01-31 only, 32; Nice retail 0
   * at each date; Paris corporate 2, 0 and 16; Paris retail 4, 0 and 64.
   */
  @org.junit.jupiter.api.Test
  void aSourceBuildingDatedCombinationsGivesTheExamplesInMemory() throws Exception {
    try (Connection connection = GroupShopTest.shop(); RootAllocator allocator = new RootAllocator();
        GroupingSource source = combinations(connection, allocator)) {
      Schema schema = Schema.fromSource(source, FromSourceOptions.builder().primaryKey("customers", "cid")
          .primaryKey("transactions", "tid").timeColumn("customers", "joined").timeColumn("transactions", "paid")
          .relationships(List.of(GroupShopTest.LINK)).checkKeys(false).build());
      Map<String, Map<String, Double>> byHand = Map.of(
          "2023-12-02", Map.of("[Nice, retail]", 0.0, "[Paris, corporate]", 2.0, "[Paris, retail]", 4.0),
          "2024-01-01", Map.of("[Nice, retail]", 0.0, "[Paris, corporate]", 0.0, "[Paris, retail]", 0.0),
          "2024-01-31", Map.of("[Lyon, retail]", 32.0, "[Nice, retail]", 0.0, "[Paris, corporate]", 16.0,
              "[Paris, retail]", 64.0));
      assertEquals(byHand, GroupShopTest.labels(schema, GroupShopTest.COMBINATIONS));
      assertEquals(byHand, GroupShopTest.labels(datedInMemory(connection, allocator), GroupShopTest.COMBINATIONS));
      List<DataRequest.Scan> timed = source.built.stream()
          .filter(scan -> scan.table().group().orElseThrow().columns()
              .equals(List.of("city", "segment", "__kumo_rows", "__kumo_first"))).toList();
      assertFalse(timed.isEmpty(), source.built::toString);
      for (DataRequest.Scan scan : timed) {
        assertEquals(List.of(List.of("city", "segment", "joined")), scan.table().group().orElseThrow().sides().stream()
            .filter(DataRequest.GroupedSide::members).map(DataRequest.GroupedSide::columns).toList(), scan::toString);
        if (!scan.columns().contains("__kumo_first")) continue;
        Map<List<Object>, List<Object>> held = new LinkedHashMap<>();
        for (List<Object> row : source.answered.get(scan)) held.put(row.subList(0, 2), row.subList(2, 4));
        assertEquals(Map.of(List.of("Paris", "retail"), List.of(2L, day(-200)),
            List.of("Paris", "corporate"), List.of(1L, day(-200)), List.of("Lyon", "retail"), List.of(1L, day(-45)),
            List.of("Nice", "retail"), List.of(1L, day(-200))), held);
      }
      assertTrue(timed.stream().anyMatch(scan -> scan.columns().contains("__kumo_first")), source.built::toString);
    }
  }

  /**
   * A customer with no segment and one with no city belong to no combination: the source leaves
   * them out of every group, the run says how many rows hold null, and the labels are unchanged
   * and those of the in-memory run.
   *
   * <p>Assumptions: the undated shop of {@link GroupShopTest} and its hand counts, plus customer 6
   * (Paris, no segment) and customer 7 (no city, retail), each with a transaction of 512 or 1024 on
   * day -80, which would change a label were either counted.
   */
  @org.junit.jupiter.api.Test
  void aCustomerMissingAPartIsInNoCombination() throws Exception {
    try (Connection connection = GroupShopTest.shop(); RootAllocator allocator = new RootAllocator()) {
      try (var sql = connection.createStatement()) {
        String day = "TIMESTAMP '2024-03-01' + INTERVAL (%d) DAY";
        sql.execute("INSERT INTO customers VALUES (6, 'Paris', " + day.formatted(-200) + ", DATE '2023-08-01', NULL), "
            + "(7, NULL, " + day.formatted(-200) + ", DATE '2023-08-01', 'retail')");
        sql.execute("INSERT INTO transactions VALUES (10, 6, 512.0, " + day.formatted(-80) + "), (11, 7, 1024.0, "
            + day.formatted(-80) + ")");
      }
      try (GroupingSource source = combinations(connection, allocator)) {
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
        List<Map<String, Map<String, Double>>> got = new ArrayList<>();
        var said = AmbiguousLinksTest.warningsOf("VALUE_ENTITY", () -> got.add(GroupShopTest.labels(schema,
            GroupShopTest.COMBINATIONS)));
        assertEquals(byHand, got.get(0));
        assertTrue(said.stream().anyMatch(line -> line.contains("2 row(s) of \"customers\" hold null in")), said::toString);
        assertEquals(byHand, GroupShopTest.labels(GroupShopTest.described("frames", connection),
            GroupShopTest.COMBINATIONS));
        assertFalse(source.answered.isEmpty(), source.built::toString);
        for (List<List<Object>> rows : source.answered.values())
          for (List<Object> row : rows) assertFalse(row.subList(0, 2).contains(null), row::toString);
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

  /**
   * The source declaring group memberships answers the membership scan of a part that goes down
   * into the bridge of the promotions each sale had: one row for each sale and promotion it had,
   * each once. The labels are those counted by hand, as in memory: sale 3 counts once in (F, 1) and
   * once in (F, 2).
   *
   * <p>Assumptions: the bridge shop of {@link GroupsAcrossTablesTest}: sale 1 had promotions 1 and
   * 2, sale 2 promotion 2, sale 3 promotion 1 twice and promotion 2, sale 4 none and sale 5
   * promotion 1. By hand, (F, 1) and (F, 2) are 0, 0 and 40 at 2023-12-02, 2024-01-01 and
   * 2024-01-31; (M, 2) is no example before its first sale, 2024-02-10.
   */
  @org.junit.jupiter.api.Test
  void aSourceBuildingMembershipRowsThroughTheBridgeGivesTheLabelsInMemory() throws Exception {
    try (Connection connection = GroupsAcrossTablesTest.shop(true); RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      GroupingSource source;
      try {
        for (String name : List.of("customers", "promotions", "sales", "sale_promotions"))
          tables.put(name, Readers.readTable(connection, name, allocator));
        source = new GroupingSource(tables, false, false, true);
      } finally {
        tables.values().forEach(Table::close);
      }
      try (source) {
        List<Relationship> links = new ArrayList<>(GroupsAcrossTablesTest.LINKS);
        links.addAll(GroupsAcrossTablesTest.BRIDGE_LINKS);
        Schema schema = Schema.fromSource(source, FromSourceOptions.builder().primaryKey("customers", "customer_id")
            .primaryKey("promotions", "promotion_id").primaryKey("sales", "sale_id")
            .primaryKey("sale_promotions", "link_id").noTimeColumn("customers").noTimeColumn("promotions")
            .noTimeColumn("sale_promotions").timeColumn("sales", "sold_at").relationships(links).checkKeys(false)
            .build());
        Map<String, Map<String, Double>> byHand = Map.of(
            "2023-12-02", Map.of("[F, 1]", 0.0, "[F, 2]", 0.0),
            "2024-01-01", Map.of("[F, 1]", 0.0, "[F, 2]", 0.0),
            "2024-01-31", Map.of("[F, 1]", 40.0, "[F, 2]", 40.0));
        String[] days = {"2023-12-02", "2024-01-01", "2024-01-31"};
        assertEquals(byHand, GroupsAcrossTablesTest.labels(schema, GroupsAcrossTablesTest.THROUGH_THE_BRIDGE, days));
        assertEquals(byHand, GroupsAcrossTablesTest.labels(GroupsAcrossTablesTest.described("frames", connection, true),
            GroupsAcrossTablesTest.THROUGH_THE_BRIDGE, days));
        List<List<Object>> full = List.of(List.of(1L, "F", 1L), List.of(1L, "F", 2L), List.of(2L, "M", 2L),
            List.of(3L, "F", 1L), List.of(3L, "F", 2L), List.of(5L, "F", 1L));
        List<List<List<Object>>> sent = source.answered.entrySet().stream()
            .filter(entry -> entry.getKey().table().membership().isPresent())
            .map(entry -> entry.getValue().stream().map(row -> row.subList(0, 3)).sorted(
                java.util.Comparator.comparing(Object::toString)).toList()).toList();
        assertTrue(sent.contains(full), sent::toString);
      }
    }
  }

  // --- a group across tables answered in full --------------------------------------------------

  /** The labels of {@link GroupsAcrossTablesTest}'s shop at 2024-03-01, counted by hand. */
  static final Map<String, Map<String, Double>> AT_ANCHOR = Map.of("2024-03-01", Map.of("[F, 1]", 160.0, "[M, 2]", 0.0));

  /** The shop of {@link GroupsAcrossTablesTest}, the bridge's where {@code bridge}, in a source answering a group in full. */
  static FullSource full(Connection connection, RootAllocator allocator, boolean bridge, boolean memberReads,
      boolean nulls) throws Exception {
    List<String> names = new ArrayList<>(List.of("customers", "promotions", "sales"));
    if (bridge) names.add("sale_promotions");
    Map<String, Table> tables = new LinkedHashMap<>();
    try {
      for (String name : names) tables.put(name, Readers.readTable(connection, name, allocator));
      return new FullSource(tables, memberReads, nulls);
    } finally {
      tables.values().forEach(Table::close);
    }
  }

  /** The shop's keys, links and dates, the bridge's where {@code bridge}; its keys checked, so counted once. */
  static FromSourceOptions shopOptions(boolean bridge) {
    List<Relationship> links = new ArrayList<>(GroupsAcrossTablesTest.LINKS);
    FromSourceOptions.Builder options = FromSourceOptions.builder().primaryKey("customers", "customer_id")
        .primaryKey("promotions", "promotion_id").primaryKey("sales", "sale_id").noTimeColumn("customers")
        .noTimeColumn("promotions").timeColumn("sales", "sold_at");
    if (bridge) {
      links.addAll(GroupsAcrossTablesTest.BRIDGE_LINKS);
      options.primaryKey("sale_promotions", "link_id").noTimeColumn("sale_promotions");
    }
    return options.relationships(links).build();
  }

  /** The relation {@code request} reads; null for a request of none. */
  static DataRequest.Relation relation(DataRequest request) {
    if (request instanceof DataRequest.Scan scan) return scan.table();
    if (request instanceof DataRequest.Neighbors neighbors) return neighbors.table();
    if (request instanceof DataRequest.Lookup lookup) return lookup.table();
    if (request instanceof DataRequest.CountRows count) return count.table();
    if (request instanceof DataRequest.SampleEntities sample) return sample.table();
    return null;
  }

  /** Whether {@code request} reads a membership relation, or a grouping of one. */
  static boolean readsMembers(DataRequest request) {
    DataRequest.Relation table = relation(request);
    if (table == null) return false;
    if (table.membership().isPresent()) return true;
    return table.group().isPresent()
        && table.group().get().sides().stream().anyMatch(side -> side.table().membership().isPresent());
  }

  /** The columns {@code filter} asks to hold no value, itself or within. */
  static List<String> nullColumns(DataRequest.Filter filter) {
    if (filter instanceof DataRequest.IsNull isNull) return List.of(isNull.column());
    List<DataRequest.Filter> within = filter instanceof DataRequest.AnyOf any ? any.filters()
        : filter instanceof DataRequest.AllOf all ? all.filters() : List.of();
    return within.stream().flatMap(each -> nullColumns(each).stream()).toList();
  }

  /** The columns a {@code count_rows} counts the rows holding no value of; none for any other request. */
  static List<String> nullColumns(DataRequest request) {
    return request instanceof DataRequest.CountRows count
        ? count.filters().stream().flatMap(filter -> nullColumns(filter).stream()).toList() : List.of();
  }

  /**
   * A source declaring the full set for a group across tables answers it itself, and gives the
   * labels counted by hand, which frames give.
   *
   * <p>Assumptions: the shop and hand counts of {@link GroupsAcrossTablesTest}: (F, 1) 160 and (M,
   * 2) 0 at 2024-03-01; through the bridge, (F, 1) and (F, 2) 40 at 2024-01-31. Keys are checked, so
   * counted once.
   */
  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void aSourceAnsweringAGroupInFullGivesTheShopsLabels(boolean bridge) throws Exception {
    try (Connection connection = GroupsAcrossTablesTest.shop(bridge); RootAllocator allocator = new RootAllocator();
        FullSource source = full(connection, allocator, bridge, true, true)) {
      Schema schema = Schema.fromSource(source, shopOptions(bridge));
      if (bridge) {
        assertEquals(Map.of("2024-01-31", Map.of("[F, 1]", 40.0, "[F, 2]", 40.0)),
            GroupsAcrossTablesTest.labels(schema, GroupsAcrossTablesTest.THROUGH_THE_BRIDGE, "2024-01-31"));
      } else {
        assertEquals(AT_ANCHOR, GroupsAcrossTablesTest.labels(schema, GroupsAcrossTablesTest.GENDER_AND_PROMOTION,
            "2024-03-01"));
      }
    }
  }

  /**
   * A source answering a group in full is sent one grouped scan of the membership rows, for the
   * table of groups, and otherwise reads them only by seeds, in {@code neighbors} and {@code
   * lookup}: never a scan of them all. A part's rows holding no value are counted with {@code
   * is_null}.
   *
   * <p>Assumptions: the shop's labels at 2024-03-01; the source declares the {@code is_null} filter.
   * A count of the sales with no {@code sold_at} is no part's count.
   */
  @org.junit.jupiter.api.Test
  void theMembershipRowsAreReadOnlyBySeedsOnTheFullRoute() throws Exception {
    try (Connection connection = GroupsAcrossTablesTest.shop(false); RootAllocator allocator = new RootAllocator();
        FullSource source = full(connection, allocator, false, true, true)) {
      GroupsAcrossTablesTest.labels(Schema.fromSource(source, shopOptions(false)),
          GroupsAcrossTablesTest.GENDER_AND_PROMOTION, "2024-03-01");
      List<DataRequest> sent = List.copyOf(source.requests);
      List<DataRequest> reads = sent.stream().filter(GroupingSourceTest::readsMembers).toList();
      List<DataRequest> seeded = reads.stream()
          .filter(read -> read instanceof DataRequest.Neighbors || read instanceof DataRequest.Lookup).toList();
      assertEquals(List.of(true), reads.stream().filter(DataRequest.Scan.class::isInstance)
          .map(scan -> relation(scan).group().isPresent()).toList(), reads::toString);
      assertFalse(seeded.isEmpty(), reads::toString);
      assertTrue(seeded.stream().allMatch(read -> relation(read).membership().isPresent()), reads::toString);
      assertTrue(sent.stream().flatMap(request -> nullColumns(request).stream())
          .anyMatch(column -> !column.equals("sold_at")), sent::toString);
    }
  }

  /**
   * A source declaring group memberships but not every read of them keeps the earlier route: it is
   * sent a scan of the membership rows, neither grouped nor seeded, and never a seeded read of them;
   * the labels are those counted by hand.
   *
   * <p>Assumptions: the shop's labels at 2024-03-01; the source answers seeded reads of its tables.
   */
  @org.junit.jupiter.api.Test
  void aSourceDeclaringOnlyGroupMembershipsKeepsTheEarlierRoute() throws Exception {
    try (Connection connection = GroupsAcrossTablesTest.shop(false); RootAllocator allocator = new RootAllocator();
        FullSource source = full(connection, allocator, false, false, true)) {
      assertEquals(AT_ANCHOR, GroupsAcrossTablesTest.labels(Schema.fromSource(source, shopOptions(false)),
          GroupsAcrossTablesTest.GENDER_AND_PROMOTION, "2024-03-01"));
      List<DataRequest> reads = List.copyOf(source.requests).stream().filter(GroupingSourceTest::readsMembers).toList();
      assertTrue(reads.stream().anyMatch(read -> read instanceof DataRequest.Scan scan
          && scan.table().membership().isPresent()), reads::toString);
      assertTrue(reads.stream().noneMatch(read -> read instanceof DataRequest.Neighbors
          || read instanceof DataRequest.Lookup), reads::toString);
      assertTrue(reads.stream().noneMatch(read -> relation(read).group().isPresent()), reads::toString);
    }
  }

  /** Two parts written along the bridge: each promotion a sale had, and the channel of the same bridge row. */
  static final String PAIRED = GroupsAcrossTablesTest.SPEND + "(sales.sale_id -> sale_promotions.sale_id -> "
      + "sale_promotions.promotion_id, sales.sale_id -> sale_promotions.sale_id -> sale_promotions.channel)";

  /** The bridge shop of {@link GroupsAcrossTablesTest}, each bridge row with its channel: rows 2, 4 and 7 the app, the rest the web. */
  static Connection pairedShop() throws Exception {
    Connection connection = GroupsAcrossTablesTest.shop(true);
    try (Statement sql = connection.createStatement()) {
      sql.execute("ALTER TABLE sale_promotions ADD COLUMN channel VARCHAR");
      sql.execute("UPDATE sale_promotions SET channel = CASE WHEN link_id IN (2, 4, 7) THEN 'app' ELSE 'web' END");
    }
    return connection;
  }

  /**
   * Two parts read along one bridge are paired by its rows: a sale with bridge rows (1, web) and (2,
   * app) is in those two groups, never in (1, app) or (2, web). In memory and from a source
   * answering in full, the context holds the hand counts.
   *
   * <p>Assumptions: asked at 2024-03-01 for (1, web). By hand, (1, web) and (2, app) are sale 1's
   * pairs, examples from 2023-11-22 on; (1, web) holds sale 3's web row, 40 in the 30 days after
   * 2024-01-31. (2, web) and (1, app) first appear on 2024-02-10 and 2024-02-20, after every date.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "full"})
  void eachPromotionIsPairedWithTheChannelOfItsOwnBridgeRow(String route) throws Exception {
    try (Connection connection = pairedShop(); RootAllocator allocator = new RootAllocator()) {
      FullSource source = route.equals("full") ? full(connection, allocator, true, true, true) : null;
      try {
        Schema schema = source == null ? GroupsAcrossTablesTest.described("frames", connection, true)
            : Schema.fromSource(source, shopOptions(true));
        Request request = PredictiveQuery.parse(PAIRED)
            .materialize(schema, GroupsAcrossTablesTest.relational(List.of(List.of(1L, "web"))).build());
        assertEquals(List.of("1 web 2023-12-02 0.0", "1 web 2024-01-01 0.0", "1 web 2024-01-31 40.0",
            "2 app 2023-12-02 0.0", "2 app 2024-01-01 0.0", "2 app 2024-01-31 0.0"),
            GroupsAcrossTablesMoreTest.labels(GroupsAcrossTablesMoreTest.payload(request)));
      } finally {
        if (source != null) source.close();
      }
    }
  }

  /**
   * A source that does not declare the {@code is_null} filter is never sent a {@code count_rows}
   * with it, and still gives the labels counted by hand.
   *
   * <p>Assumptions: the source of the full route, declaring no value filter; the shop's labels at
   * 2024-03-01.
   */
  @org.junit.jupiter.api.Test
  void aSourceNotDeclaringIsNullIsSentNoCountOfNulls() throws Exception {
    try (Connection connection = GroupsAcrossTablesTest.shop(false); RootAllocator allocator = new RootAllocator();
        FullSource source = full(connection, allocator, false, true, false)) {
      assertEquals(AT_ANCHOR, GroupsAcrossTablesTest.labels(Schema.fromSource(source, shopOptions(false)),
          GroupsAcrossTablesTest.GENDER_AND_PROMOTION, "2024-03-01"));
      List<DataRequest> sent = List.copyOf(source.requests);
      assertTrue(sent.stream().allMatch(request -> nullColumns(request).isEmpty()), sent::toString);
    }
  }
}
