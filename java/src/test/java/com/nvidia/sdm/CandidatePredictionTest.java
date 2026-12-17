// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class CandidatePredictionTest {
  @Test void partialAndScanOnlySourcesUseFilteredLabelsAndRefuseBudgetsBeforeReads() throws Exception {
    for (boolean partial : List.of(false, true)) {
      try (var fixture = new PartialSourceJourneyTest.Fixture(partial, "");
          var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
        var query = PredictiveQuery.parse("PREDICT LIST_DISTINCT(Sales.CustomerKey -> Sales.ProductKey -> "
            + "Products.ProductKey -> Products.CategoryKey WHERE Sales.Amount > 15, 0, 30, days ON "
            + PartialSourceJourneyTest.ORDER_DATE + ") FOR EACH Customers.CustomerKey");
        var options = MaterializeOptions.builder().indices(List.of(2L, 1L))
            .candidates(List.of(1L, 2L, 3L, 999L)).numContextSamples(12)
            .anchorTime(PartialSourceJourneyTest.ANCHOR.plusDays(60))
            .contextAnchorTime(PartialSourceJourneyTest.ANCHOR).build();
        fixture.source.requests.clear();
        assertThrows(StructuredDataException.class, () -> client.predictCandidates(
            query, fixture.schema, options, 2, Duration.ofSeconds(30), 0.5));
        assertTrue(fixture.source.requests.isEmpty());
        PredictionResult result = client.predictCandidates(query, fixture.schema, options,
            200, Duration.ofSeconds(30), 0.5);
        assertEquals(List.of(1L, 2L, 3L), result.items().get(0).prediction());
        assertEquals(List.of(999L), result.unscoredCandidates());
        assertEquals(java.util.Map.of(0L, 2L, 1L, 1L), result.items().stream().collect(
            java.util.stream.Collectors.toMap(PredictionItem::rowIndex, PredictionItem::id)));
        var ordinary = client.predict(PredictiveQuery.parse(query.text().replace(
            "FOR EACH", "RANK TOP 3 FOR EACH")).materialize(fixture.schema, options),
            SdmClient.KUMO_RELATIONAL);
        assertEquals(ordinary.items().stream().map(PredictionItem::id).toList(),
            result.items().stream().map(PredictionItem::id).toList());
        assertFalse(fixture.source.requests.isEmpty());
      }
    }
  }

  @Test void rankingsAndExplicitLabelsUseTheSameBinaryModel() throws Exception {
    Schema schema = RelationalTest.fixture(true, true);
    var options = RelationalTest.options(1L, 2L)
        .candidates(List.of(1L, 2L, 3L, 999L, 1L)).build();
    try (var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      PredictionResult ranked = client.predictCandidates(
          PredictiveQuery.parse(RelationalTest.RANK), schema, options);
      PredictionResult selected = client.predictCandidates(
          PredictiveQuery.parse(RelationalTest.LINK), schema, options,
          200, Duration.ofSeconds(30), 0.9);
      assertEquals(List.of(1L, 2L), ranked.items().get(0).prediction());
      assertEquals(List.of(1L, 2L, 3L), selected.items().get(0).prediction());
      assertEquals(List.of(999L), selected.unscoredCandidates());
      assertEquals(3, selected.items().get(0).rankings().size());
      PredictionResult empty = client.predictCandidates(
          PredictiveQuery.parse(RelationalTest.LINK), schema, options,
          200, Duration.ofSeconds(30), 1.0);
      assertEquals(List.of(), empty.items().get(0).prediction());
      PredictionResult merged = PredictionResult.merge(List.of(selected, empty));
      assertEquals(selected.items().get(0).prediction(), merged.items().get(0).prediction());
      assertEquals(List.of(), merged.items().get(2).prediction());
      assertEquals(6, ((Number) merged.metadata().get("model_calls")).intValue());
      assertEquals(8, ((Number) merged.metadata().get("candidate_count")).intValue());
      assertEquals(false, merged.metadata().get("complete"));
      PredictionResult complete = client.predictCandidates(
          PredictiveQuery.parse(RelationalTest.RANK), schema,
          RelationalTest.options(1L, 2L).candidates(List.of(1L, 2L)).build());
      assertEquals(true, complete.metadata().get("complete"));
      PredictionResult incomplete = PredictionResult.merge(List.of(complete, selected));
      assertEquals(false, incomplete.metadata().get("complete"));
      assertEquals(5, ((Number) incomplete.metadata().get("model_calls")).intValue());
      var unscorable = assertThrows(StructuredDataException.class, () -> client.predictCandidates(
          PredictiveQuery.parse(RelationalTest.RANK), schema,
          RelationalTest.options(1L).candidates(List.of(999L)).build()));
      assertEquals("UNSUPPORTED_REQUEST", unscorable.code());
      assertEquals(List.of(999L), unscorable.details().get("candidates"));
      assertThrows(StructuredDataException.class, () -> client.predictCandidates(
          PredictiveQuery.parse(RelationalTest.RANK), schema, options,
          2, Duration.ofSeconds(30), null));
    }
  }

  /** The ranking's candidates: 999 is bought by nobody, so its context holds one answer only. */
  static MaterializeOptions withAColdCandidate() {
    return RelationalTest.options(1L, 2L).candidates(List.of(1L, 2L, 3L, 999L)).build();
  }

  /** The words the run warns an unscored candidate with. */
  static final String LEFT_OUT = "candidate 999 is left out of this ranking, unscored";

  /**
   * A candidate scored one at a time whose context holds one answer only is sent no call: the result
   * lists it as unscored, names it in no row, says it is incomplete, and the run warns of it.
   *
   * <p>Assumptions: candidates 1, 2 and 3 are bought in the context, 999 by nobody.
   */
  @Test void anUnscoredCandidateIsListedLeftOutAndMarksTheResultIncomplete() throws Exception {
    Schema schema = RelationalTest.fixture(true, true);
    try (var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      List<PredictionResult> got = new ArrayList<>();
      var said = CompositeKeysTest.warnings(() -> got.add(client.predictCandidates(
          PredictiveQuery.parse(RelationalTest.RANK), schema, withAColdCandidate())));
      PredictionResult result = got.get(0);
      assertEquals(List.of(999L), result.unscoredCandidates());
      for (PredictionItem item : result.items()) {
        assertFalse(((List<?>) item.prediction()).contains(999L), item::toString);
        assertTrue(item.rankings().stream().noneMatch(r -> r.containsValue(999L)), item::toString);
      }
      assertEquals(false, result.metadata().get("complete"));
      assertEquals(4, ((Number) result.metadata().get("candidate_count")).intValue());
      assertEquals(3, ((Number) result.metadata().get("model_calls")).intValue());
      assertEquals(3, endpoint.modelCalls.get());
      assertEquals(1, said.stream().filter(line -> line.contains(LEFT_OUT)).count(), said::toString);
    }
  }

  /**
   * An ordinary ranking leaves the same candidate out: it shows only in the unscored candidates and
   * the warning, and the metadata says nothing of completeness.
   *
   * <p>Assumptions: as above; the ranking is asked as one request.
   */
  @Test void anOrdinaryRankingShowsAnUnscoredCandidateOnlyInItsListAndWarning() throws Exception {
    Schema schema = RelationalTest.fixture(true, true);
    try (var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      List<PredictionResult> got = new ArrayList<>();
      var said = CompositeKeysTest.warnings(() -> got.add(client.predict(
          PredictiveQuery.parse(RelationalTest.RANK).materialize(schema, withAColdCandidate()),
          SdmClient.KUMO_RELATIONAL)));
      PredictionResult result = got.get(0);
      assertEquals(List.of(999L), result.unscoredCandidates());
      assertFalse(result.metadata().containsKey("complete"), result.metadata()::toString);
      assertEquals(1, said.stream().filter(line -> line.contains(LEFT_OUT)).count(), said::toString);
    }
  }

  /**
   * A time budget spent in local work fails the call before any model call, and nothing is
   * returned.
   *
   * <p>Assumptions: 200 candidates take longer than a millisecond to gather.
   */
  @Test void aTimeBudgetSpentBeforeAnyCallFailsWithNoResult() throws Exception {
    Schema schema = RelationalTest.fixture(true, true);
    List<Object> candidates = new ArrayList<>();
    for (long value = 10_000; value < 10_200; value++) candidates.add(value);
    try (var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      var refused = assertThrows(StructuredDataException.class, () -> client.predictCandidates(
          PredictiveQuery.parse(RelationalTest.RANK), schema,
          RelationalTest.options(1L, 2L).candidates(candidates).build(), 200, Duration.ofMillis(1), null));
      assertEquals("INVALID_REQUEST", refused.code(), refused.getMessage());
      assertTrue(refused.getMessage().contains("exceeded its time budget after 0 model calls"), refused.getMessage());
      assertEquals(0, endpoint.modelCalls.get());
    }
  }

  /**
   * A model call that answers after the time budget fails the call: no partial result is returned.
   *
   * <p>Assumptions: each model call waits 100 ms; the budget is 50 ms.
   */
  @Test void aTimeBudgetPassedDuringACallFailsWithNoPartialResult() throws Exception {
    Schema schema = RelationalTest.fixture(true, true);
    try (var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      endpoint.delayMillis = 100;
      var refused = assertThrows(StructuredDataException.class, () -> client.predictCandidates(
          PredictiveQuery.parse(RelationalTest.RANK), schema,
          RelationalTest.options(1L, 2L).candidates(List.of(1L, 2L, 3L)).build(), 200, Duration.ofMillis(50), null));
      assertEquals("INVALID_REQUEST", refused.code(), refused.getMessage());
      assertTrue(refused.getMessage().contains("exceeded its time budget"), refused.getMessage());
      assertTrue(endpoint.modelCalls.get() <= 1, () -> endpoint.modelCalls.get() + " model calls");
    }
  }
}
