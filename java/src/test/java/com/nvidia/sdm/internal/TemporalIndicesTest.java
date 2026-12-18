// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm.internal;

import static org.junit.jupiter.api.Assertions.*;

import java.time.*;
import java.util.Arrays;
import java.util.stream.Stream;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.DateDayVector;
import org.apache.arrow.vector.TimeStampVector;
import org.apache.arrow.vector.types.DateUnit;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

class TemporalIndicesTest {
  static Stream<Arguments> values() {
    return Stream.of(
        Arguments.of(LocalDate.of(1969, 12, 31), new ArrowType.Date(DateUnit.DAY), -1L),
        Arguments.of(LocalDateTime.parse("1969-12-31T23:59:59.999999"),
            new ArrowType.Timestamp(TimeUnit.MICROSECOND, null), -1L),
        Arguments.of(LocalDateTime.parse("1969-12-31T23:59:59.999999999"),
            new ArrowType.Timestamp(TimeUnit.NANOSECOND, null), -1L),
        Arguments.of(OffsetDateTime.parse("1970-01-01T01:00:00.000000123+01:00"),
            new ArrowType.Timestamp(TimeUnit.NANOSECOND, "+01:00"), 123L),
        Arguments.of(ZonedDateTime.parse("1970-01-01T01:00:00.000000123+01:00[Europe/Paris]"),
            new ArrowType.Timestamp(TimeUnit.NANOSECOND, "Europe/Paris"), 123L),
        Arguments.of(Instant.ofEpochSecond(0, 123),
            new ArrowType.Timestamp(TimeUnit.NANOSECOND, "UTC"), 123L));
  }

  @ParameterizedTest @MethodSource("values")
  void temporalIndicesKeepTheirPhysicalValueTypeAndNull(Object value, ArrowType type, long count)
      throws Exception {
    try (var allocator = new RootAllocator();
        var reader = Indices.column(Arrays.asList(value, null), allocator)) {
      assertTrue(reader.loadNextBatch());
      var vector = reader.getVectorSchemaRoot().getVector(0);
      assertEquals(type, vector.getField().getType());
      assertTrue(vector.isNull(1));
      long actual = vector instanceof DateDayVector dates ? dates.get(0)
          : ((TimeStampVector) vector).get(0);
      assertEquals(count, actual);
    }
  }

  @Test void differentZonesShareUtcWithoutChangingEitherInstant() throws Exception {
    try (var allocator = new RootAllocator(); var reader = Indices.column(Arrays.asList(
        OffsetDateTime.parse("1970-01-01T01:00:00.000000123+01:00"),
        ZonedDateTime.parse("1969-12-31T19:00:00.000000456-05:00[America/New_York]")), allocator)) {
      assertTrue(reader.loadNextBatch());
      var vector = (TimeStampVector) reader.getVectorSchemaRoot().getVector(0);
      assertEquals(new ArrowType.Timestamp(TimeUnit.NANOSECOND, "UTC"), vector.getField().getType());
      assertEquals(123L, vector.get(0));
      assertEquals(456L, vector.get(1));
    }
  }
}
