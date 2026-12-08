# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wide provider result types must not turn a present sum into an empty one."""

from decimal import Decimal

import duckdb
import pyarrow as pa
import pytest
from customer_journeys import frame
from test_chain_aggregation_integrity import KEYS, LINKS, materialized, tables

from sdm_client import DuckDBSource, Schema
from sdm_client.errors import StructuredDataError
from sdm_client.provider import PATH_LOW, PathTotals, Source


class WideTotalsSource(Source):
    def __init__(self, delegate, dtype, invalid):
        self.delegate = delegate
        self.dtype = dtype
        self.invalid = invalid
        self.totals = 0

    def capabilities(self):
        return self.delegate.capabilities()

    def answer(self, request, expected):
        answer = self.delegate.answer(request, expected)
        if not isinstance(request, PathTotals):
            return answer
        self.totals += 1
        with pa.RecordBatchReader._import_from_c_capsule(
            answer.__arrow_c_stream__()
        ) as reader:
            result = reader.read_all()
        values = result[PATH_LOW].to_pylist()
        if self.invalid:
            fractional = pa.types.is_floating(self.dtype) or (
                pa.types.is_decimal(self.dtype) and self.dtype.scale > 0
            )
            invalid = 1.5 if fractional else 2**63
            values = [invalid if value else value for value in values]
        if pa.types.is_decimal(self.dtype):
            values = [
                None if value is None else Decimal(value) for value in values
            ]
        return result.set_column(
            result.schema.get_field_index(PATH_LOW),
            PATH_LOW,
            pa.array(values, type=self.dtype),
        )


@pytest.mark.parametrize(
    'dtype',
    [pa.decimal128(38, 0), pa.uint64(), pa.decimal128(38, 1), pa.float64()],
)
@pytest.mark.parametrize('invalid', [False, True])
def test_wide_sum_parts_preserve_exact_values_or_refuse_lossy_conversion(
    dtype, invalid
):
    with duckdb.connect() as connection:
        for name, data in tables(amount_type='int64').items():
            connection.register('input_rows', data)
            connection.execute(
                f'CREATE TABLE "{name}" AS SELECT * FROM input_rows'
            )
            connection.unregister('input_rows')
        source = WideTotalsSource(DuckDBSource(connection), dtype, invalid)
        schema = Schema.from_source(
            source,
            primary_keys=KEYS,
            time_columns={'Sales': 'PurchasedAt'},
            relationships=LINKS,
        )
        if invalid:
            with pytest.raises(StructuredDataError) as error:
                materialized(schema, [1, 1])
            assert error.value.code == 'PROVIDER_SCHEMA_MISMATCH'
            assert '64-bit' in str(error.value)
        else:
            request = materialized(schema, [1, 1])
            labels = frame(request.payloads[0]['context']['instance_table'])
            assert labels.set_index('__kumo_entity_ref_0').TARGET.to_dict() == {
                10: 39.0,
                20: 39.0,
                30: 52.0,
                40: 0.0,
            }
        assert source.totals > 0
