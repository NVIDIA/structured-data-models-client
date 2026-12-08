// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import static com.nvidia.sdm.InMemoryProviderExampleTest.*;

import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import java.time.LocalDateTime;
import java.util.*;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.junit.jupiter.api.Test;

/** Public queries against an actual in-memory Source; no SQL engine answers these operations. */
class OptimizedSourceTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);

  static final class Memory implements Source {
    final Map<String, InMemoryProviderExampleTest.Table> tables = new LinkedHashMap<>();
    final boolean paths, declaredBoolean;
    final List<DataRequest> requests = new ArrayList<>();
    long returned;

    Memory(boolean paths, boolean declaredBoolean) {
      this.paths = paths;
      this.declaredBoolean = declaredBoolean;
      tables.put("users", new InMemoryProviderExampleTest.Table(Map.of("uid", INT),
          Map.of("uid", List.of(0L, 1L, 2L, 3L, 4L))));
      List<Object> eid = new ArrayList<>(), uid = new ArrayList<>(), day = new ArrayList<>(), amount = new ArrayList<>(), weekend = new ArrayList<>();
      List<Long> flags = Arrays.asList(0L, 1L, null, 2L, -1L);
      int index = 0;
      for (int d : new int[] {-30, 0, 1, 1, 30, 31, 60}) for (int user = 0; user < 5; user++) {
        eid.add((long) index++); uid.add((long) user); day.add(ANCHOR.plusDays(d));
        amount.add(d == 30 ? 5L : d == 1 ? 2L : 100L); weekend.add(flags.get(user));
      }
      tables.put("events", new InMemoryProviderExampleTest.Table(
          Map.of("eid", INT, "uid", INT, "day", TIME, "amount", INT, "weekend", INT),
          ordered(Map.of("eid", eid, "uid", uid, "day", day, "amount", amount, "weekend", weekend),
              "eid", "uid", "day", "amount", "weekend")));
    }

    public Capabilities capabilities() {
      return Capabilities.builder().fallback(10000, 1L << 24).joinPaths(paths)
          .filters(DataRequest.FilterKind.IN, DataRequest.FilterKind.COMPARE).build().toBuilder().build();
    }

    public ArrowReader answer(DataRequest request, Optional<org.apache.arrow.vector.types.pojo.Schema> expected,
        BufferAllocator allocator) throws Exception {
      requests.add(request);
      if (request instanceof DataRequest.Describe r) {
        List<List<Object>> rows = new ArrayList<>();
        if (r.part() == DataRequest.DescribePart.TABLES)
          tables.keySet().forEach(t -> rows.add(List.of(t)));
        if (r.part() == DataRequest.DescribePart.COLUMNS) {
          var table = tables.get(r.tables().get(0).table());
          table.columns().keySet().forEach(c -> rows.add(Arrays.asList(c,
              table.types().get(c).toString(), false, false,
              c.equals("weekend") && declaredBoolean ? "bool" : null)));
          var fields = new ArrayList<>(expected.orElseThrow().getFields());
          fields.add(new Field("dtype", FieldType.nullable(new org.apache.arrow.vector.types.pojo.ArrowType.Utf8()), null));
          return arrow(new org.apache.arrow.vector.types.pojo.Schema(fields), rows, allocator);
        }
        return arrow(expected.orElseThrow(), rows, allocator);
      }
      if (request instanceof DataRequest.Scan r) {
        var table = tables.get(r.table().table());
        var fields = r.columns().stream().map(c -> new Field(c, FieldType.nullable(table.types().get(c)), null)).toList();
        List<List<Object>> rows = new ArrayList<>();
        // Deliberately over-return value filters and reverse the rows. The core rechecks them.
        for (int i = table.rows() - 1; i >= 0; i--) {
          final int at = i;
          if (r.filters().stream().anyMatch(f -> f instanceof DataRequest.NotNull n && table.columns().get(n.column()).get(at) == null)) continue;
          rows.add(r.columns().stream().map(c -> table.columns().get(c).get(at)).toList());
          if (r.limit().isPresent() && rows.size() == r.limit().getAsLong()) break;
        }
        returned += rows.size();
        return arrow(new org.apache.arrow.vector.types.pojo.Schema(fields), rows, allocator);
      }
      if (request instanceof DataRequest.PathTotals r) {
        List<List<Object>> rows = new ArrayList<>();
        var table = tables.get(r.path().table().table());
        Map<Object, Long> groups = new HashMap<>();
        try (var reader = r.path().seeds().reader()) {
          while (reader.loadNextBatch()) {
            var seeds = reader.getVectorSchemaRoot();
            for (int at = seeds.getRowCount() - 1; at >= 0; at--) {
              Object key = seeds.getVector(DataRequest.SEED_KEY).getObject(at);
              long batch = ((Number) seeds.getVector(DataRequest.SEED_BATCH).getObject(at)).longValue();
              Set<Object> held = new HashSet<>(List.of(key));
              boolean reached = true;
              Object identity = List.of("entity", key);
              int hopIndex = 0;
              for (var hop : r.path().hops()) {
                Set<Object> next = new HashSet<>();
                var joined = tables.get(hop.table().table());
                for (int i = 0; i < joined.rows(); i++) {
                  Object nextKey = joined.columns().get(hop.column()).get(i);
                  if (nextKey != null && held.contains(joined.columns().get(hop.key()).get(i))) next.add(nextKey);
                }
                held = next;
                if (++hopIndex == r.path().climb()) {
                  reached = !held.isEmpty();
                  if (held.size() == 1) identity = List.of("climb", held.iterator().next());
                }
              }
              Long group = reached ? groups.computeIfAbsent(identity, k -> (long) groups.size()) : null;
              List<Long> values = new ArrayList<>();
              for (int row = 0; row < table.rows(); row++) {
                if (!held.contains(table.columns().get(r.path().key()).get(row))) continue;
                LocalDateTime time = (LocalDateTime) table.columns().get(r.path().window().column()).get(row);
                if (r.path().window().lower().isPresent()) {
                  var b = r.path().window().lower().get();
                  LocalDateTime lower = wall(seeds.getVector(b.seedColumn()).getObject(at));
                  if (b.inclusive() ? time.isBefore(lower) : !time.isAfter(lower)) continue;
                }
                if (r.path().window().upper().isPresent()) {
                  var b = r.path().window().upper().get();
                  LocalDateTime upper = wall(seeds.getVector(b.seedColumn()).getObject(at));
                  if (b.inclusive() ? time.isAfter(upper) : !time.isBefore(upper)) continue;
                }
                Object value = r.total().column().isEmpty() ? 1L : table.columns().get(r.total().column().get()).get(row);
                if (value != null) values.add(((Number) value).longValue());
              }
              long sum = values.stream().mapToLong(Long::longValue).sum();
              Long extreme = values.isEmpty() ? null : r.total().aggregation() == DataRequest.PathAggregation.MIN ? Collections.min(values) : Collections.max(values);
              rows.add(Arrays.asList(batch, group, (long) values.size(), Math.floorDiv(sum, 1L << 32), Math.floorMod(sum, 1L << 32), extreme));
            }
          }
        }
        returned += rows.size();
        var names = List.of(DataRequest.BATCH_COLUMN, DataRequest.PATH_GROUP, DataRequest.PATH_COUNT, DataRequest.PATH_HIGH, DataRequest.PATH_LOW, DataRequest.PATH_VALUE);
        return arrow(new org.apache.arrow.vector.types.pojo.Schema(names.stream().map(n -> new Field(n, FieldType.nullable(INT), null)).toList()), rows, allocator);
      }
      throw new UnsupportedOperationException(request.name());
    }

    Schema schema() {
      return Schema.fromSource(this, FromSourceOptions.builder().primaryKey("users", "uid")
          .primaryKey("events", "eid").timeColumn("events", "day").build())
          .withRelationships(List.of(new Relationship("events", "uid", "users", "uid")));
    }
  }

  @Test void pathTotalsAndPartialFallbackKeepExactWindows() throws Exception {
    long fallbackRows = 0;
    for (boolean paths : List.of(false, true)) {
      Memory source = new Memory(paths, false);
      Schema schema = source.schema();
      source.returned = 0; source.requests.clear();
      for (String aggregation : List.of("COUNT", "SUM", "MIN", "MAX")) {
        var labels = PartialSourceJourneyTest.labels(schema, "PREDICT " + aggregation + "(events.amount, 0, 30, days) FOR EACH users.uid");
        long wanted = switch (aggregation) { case "COUNT" -> 3; case "SUM" -> 9; case "MIN" -> 2; default -> 5; };
        assertEquals(5, labels.size());
        labels.values().forEach(v -> assertEquals(wanted, ((Number) v).longValue()));
      }
      assertEquals(paths, source.requests.stream().anyMatch(r -> r instanceof DataRequest.PathTotals));
      if (paths) assertTrue(source.returned < fallbackRows);
      else fallbackRows = source.returned;
      source.requests.clear();
      var labels = PartialSourceJourneyTest.labels(schema, "PREDICT COUNT(events.* WHERE events.amount > 2, 0, 30, days) FOR EACH users.uid");
      labels.values().forEach(v -> assertEquals(1L, ((Number) v).longValue()));
      assertFalse(source.requests.stream().anyMatch(r -> r instanceof DataRequest.PathTotals));
    }
  }

  @Test void aForecastOnlyBatchesWhenTheRetainedEntitiesExceedOneCall() throws Exception {
    Memory source = new Memory(false, false);
    Schema schema = source.schema();
    PredictiveQuery query = PredictiveQuery.parse(
        "PREDICT COUNT(events.*, 0, 1, days) FORECAST 2 TIMEFRAMES FOR users.uid IN (1, 2)");
    MaterializeOptions.Builder options = RelationalTest.options(2L, 3L)
        .anchorTime(ANCHOR).numContextSamples(4).rowsPerCall(1);
    List<Request> retained = new ArrayList<>();
    var warnings = AmbiguousLinksTest.warningsOf("FORECAST_CALLS",
        () -> retained.add(query.materialize(schema, options.build())));
    assertEquals(1, warnings.size());
    assertTrue(warnings.get(0).contains("2 model calls"));

    var parts = retained.get(0).parts().orElseThrow();
    assertTrue(parts.get(0).query().contains(" 0, 1, days"));
    assertTrue(parts.get(1).query().contains(" 1, 2, days"));
    try (var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      var items = client.predict(retained.get(0), SdmClient.KUMO_RELATIONAL).items();
      assertEquals(List.of(1L, 2L), items.stream().map(PredictionItem::forecastStep).toList());
      assertEquals(List.of(2L, 2L),
          items.stream().map(item -> ((Number) item.id()).longValue()).toList());
    }

    StructuredDataException refused = assertThrows(StructuredDataException.class,
        () -> query.materialize(schema, options.indices(1L, 2L, 3L).build()));
    assertEquals("UNSUPPORTED_REQUEST", refused.code());
    assertEquals(2, ((Number) refused.details().get("entities")).intValue());
  }

  @Test void declaredBooleansKeepNonzeroAndNullWhileIntegerFlagsStayInteger() throws Exception {
    for (boolean declared : List.of(false, true)) {
      Memory source = new Memory(false, declared);
      Schema schema = source.schema();
      if (!declared) assertThrows(StructuredDataException.class, () -> PartialSourceJourneyTest.labels(schema,
          "PREDICT COUNT(events.* WHERE events.weekend = true, 0, 30, days) FOR EACH users.uid"));
      var labels = PartialSourceJourneyTest.labels(schema, "PREDICT COUNT(events.* WHERE events.weekend = "
          + (declared ? "true" : "1") + ", 0, 30, days) FOR EACH users.uid");
      for (long i = 0; i < 5; i++) assertEquals(declared && (i == 3 || i == 4) || i == 1 ? 3L : 0L, ((Number) labels.get(i)).longValue());
      if (declared) {
        var zero = PartialSourceJourneyTest.labels(schema, "PREDICT COUNT(events.* WHERE events.weekend = false, 0, 30, days) FOR EACH users.uid");
        for (long i = 0; i < 5; i++) assertEquals(i == 0 ? 3L : 0L, ((Number) zero.get(i)).longValue());
      }
    }
  }
  @Test void linkedBooleanColumnUsesTheSameIntegerNormalization() throws Exception {
    Memory source = new Memory(false, true);
    source.tables.put("dates", new InMemoryProviderExampleTest.Table(Map.of("date_id", INT, "weekend", INT),
        ordered(Map.of("date_id", List.of(0L, 1L, 2L, 3L, 4L),
            "weekend", Arrays.asList(0L, 1L, null, 2L, -1L)), "date_id", "weekend")));
    var events = source.tables.get("events");
    var types = new LinkedHashMap<>(events.types());
    var columns = new LinkedHashMap<>(events.columns());
    types.put("date_key", INT);
    columns.put("date_key", events.columns().get("uid"));
    source.tables.put("events", new InMemoryProviderExampleTest.Table(types, columns));
    Schema schema = source.schema().withPrimaryKey("dates", "date_id").withRelationship(
        new Relationship("events", "date_key", "dates", "date_id"));
    var labels = PartialSourceJourneyTest.labels(schema,
        "PREDICT COUNT(events.* WHERE dates.weekend = true, 0, 30, days) FOR EACH users.uid");
    for (long i = 0; i < 5; i++) assertEquals(i == 1 || i == 3 || i == 4 ? 3L : 0L,
        ((Number) labels.get(i)).longValue());
  }

}
