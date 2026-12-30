# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare stable event rows once, before loading a schema."""

from fractions import Fraction

import numpy as np
import pandas as pd


def _key(value):
    # Python compares integer and float values without rounding the integer.
    if pd.isna(value):
        return None
    if isinstance(value, np.floating):
        return (
            Fraction(*value.as_integer_ratio())
            if np.isfinite(value)
            else float(value)
        )
    return int(value) if isinstance(value, np.integer) else value


def fixed_snapshot_ids(data: pd.DataFrame, *, key: str) -> pd.DataFrame:
    """Assign IDs once, then save this snapshot and reuse its IDs on every read."""
    if key in data:
        raise ValueError(f'{key}: already exists. Reuse the saved IDs.')
    result = data.copy()
    result.insert(0, key, range(len(result)))
    return result


def region_at_sale(sales: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Use recorded store history in [ValidFrom, ValidTo), leaving gaps unknown."""
    if 'RegionAtSale' in sales:
        raise ValueError(
            'Sales.RegionAtSale: keep the already recorded region.'
        )
    for table, name, columns in [
        (sales, 'Sales', ['PurchasedAt']),
        (history, 'History', ['ValidFrom', 'ValidTo']),
    ]:
        for column in columns:
            if not pd.api.types.is_datetime64_any_dtype(table[column]):
                raise ValueError(f'{name}.{column}: provide parsed dates.')
            if name == 'History' and table[column].isna().any():
                raise ValueError(
                    f'{name}.{column}: every interval needs a date.'
                )
    if history.StoreKey.isna().any():
        raise ValueError('History.StoreKey: provide non-missing store IDs.')
    if (history.ValidTo <= history.ValidFrom).any():
        raise ValueError('History.ValidTo: must be later than ValidFrom.')
    regions = pd.Series(pd.NA, index=sales.index, dtype='object')
    store_keys = pd.Series(
        [_key(k) for k in sales.StoreKey], index=sales.index, dtype=object
    )
    last_end = {}
    for row in history.sort_values('ValidFrom').itertuples():
        store = _key(row.StoreKey)
        if store in last_end and row.ValidFrom < last_end[store]:
            raise ValueError('History: intervals for one StoreKey overlap.')
        last_end[store] = row.ValidTo
        matching = (
            (store_keys == store)
            & (sales.PurchasedAt >= row.ValidFrom)
            & (sales.PurchasedAt < row.ValidTo)
        ).fillna(False)
        regions.loc[matching] = row.Region
    return sales.assign(RegionAtSale=regions)


def expand_item_lists(
    orders: pd.DataFrame, *, availability_column: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return dated list snapshots and items keyed by (OrderKey, Position)."""
    if orders.OrderKey.isna().any() or orders.OrderKey.duplicated().any():
        raise ValueError('Orders.OrderKey: provide unique, non-missing IDs.')
    if not pd.api.types.is_datetime64_any_dtype(orders[availability_column]):
        raise ValueError(f'Orders.{availability_column}: provide parsed dates.')
    known, counts, rows, positions, products = [], [], [], [], []
    for row, values in enumerate(orders.ProductKeys):
        if not isinstance(values, list):
            if pd.api.types.is_scalar(values) and pd.isna(values):
                known.append(False)
                counts.append(pd.NA)
                continue
            raise ValueError(
                'Orders.ProductKeys: expected a list or a missing list.'
            )
        known.append(True)
        counts.append(len(values))
        for position, product in enumerate(values):
            if not pd.api.types.is_scalar(product):
                raise ValueError(
                    'Orders.ProductKeys: each item must be one scalar ID.'
                )
            rows.append(row)
            positions.append(position)
            products.append(product)
    snapshots = orders[['OrderKey']].assign(
        AvailableAt=orders[availability_column],
        ItemsKnown=known,
        ItemCount=pd.array(counts, dtype='Int64'),
    )
    product_kind = pd.api.types.infer_dtype(products, skipna=True)
    if product_kind == 'integer':
        integers = [int(value) for value in products if not pd.isna(value)]
        low, high = min(integers), max(integers)
        dtype = (
            'Int64'
            if -(2**63) <= low and high < 2**63
            else 'UInt64'
            if 0 <= low and high < 2**64
            else object
        )
        # pandas 2 infers signed integers even above their range. An object
        # buffer also prevents NaN from first rounding integer IDs to floats.
        product_ids = pd.array(np.array(products, dtype=object), dtype=dtype)
    else:
        product_ids = pd.array(products)
    untyped_numbers = pd.api.types.is_object_dtype(
        product_ids.dtype
    ) and product_kind in {
        'integer',
        'mixed-integer-float',
    }
    if untyped_numbers or any(
        _key(original) != _key(stored)
        for original, stored in zip(products, product_ids, strict=True)
    ):
        raise ValueError(
            'Orders.ProductKeys: use one exact ID type for all lists and the Products table.'
        )
    items = pd.DataFrame(
        {
            'OrderKey': orders.OrderKey.array.take(rows),
            'Position': pd.array(positions, dtype='int64'),
            'ProductKey': product_ids,
            'AvailableAt': orders[availability_column].array.take(rows),
        }
    )
    return snapshots, items


def _event_keys(values: pd.Series) -> pd.Index:
    if values.hasnans:
        raise ValueError(f'Supply a non-missing {values.name} for every row.')
    if pd.api.types.is_integer_dtype(values):
        if len(values) and int(values.max()) > np.iinfo(np.int64).max:
            raise ValueError(
                f'Use text for {values.name} beyond signed 64 bits.'
            )
        return pd.Index(values.to_numpy(dtype='int64'))
    if not values.empty and pd.api.types.infer_dtype(values) != 'string':
        raise ValueError(f'Use integer or text values for {values.name}.')
    if values.eq('').any():
        raise ValueError(f'Supply a non-empty {values.name} for every row.')
    return pd.Index(values)


def _event_day(values: pd.Series) -> pd.Series:
    if not pd.api.types.is_datetime64_any_dtype(values) or values.hasnans:
        raise ValueError(f'Supply a parsed {values.name} for every event.')
    if values.dt.tz is not None:
        return values.dt.tz_convert(None)
    return values


def _event_amounts(values: pd.Series) -> np.ndarray:
    if values.hasnans:
        raise ValueError('Supply a known amount for every event.')
    if pd.api.types.is_integer_dtype(values):
        if len(values) and int(values.max()) > np.iinfo(np.int64).max:
            raise ValueError('Use amounts within the signed 64-bit range.')
        amounts = values.to_numpy(dtype='int64')
    elif pd.api.types.is_float_dtype(values):
        amounts = values.to_numpy(dtype='float64')
    else:
        raise ValueError('Supply numeric amounts in one unit.')
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError(
            'Supply finite, nonnegative amounts before signing refunds.'
        )
    return amounts


def net_sales_events(
    customers: pd.DataFrame,
    sales: pd.DataFrame,
    refunds: pd.DataFrame,
    *,
    refund_date: str,
    currency: str,
    unit: str,
) -> pd.DataFrame:
    """Combine each sale and refund once, using the confirmed reporting dates."""
    for frame, fields in [
        (customers, ['CustomerKey']),
        (sales, ['SaleID', 'CustomerKey', 'Day', 'Amount', 'Currency', 'Unit']),
        (
            refunds,
            ['RefundID', 'SaleID', refund_date, 'Amount', 'Currency', 'Unit'],
        ),
    ]:
        if not frame.columns.is_unique:
            raise ValueError(
                'Resolve duplicate column names before preparing events.'
            )
        for field in fields:
            if field not in frame:
                raise ValueError(f'Missing required column {field}.')
    for field, expected in [('Currency', currency), ('Unit', unit)]:
        for table in (sales, refunds):
            if (
                not isinstance(expected, str)
                or not expected.strip()
                or not table[field].eq(expected).fillna(False).all()
            ):
                raise ValueError(
                    f'Confirm a single {field.lower()} for sales and refunds.'
                )

    customer_ids = _event_keys(customers.CustomerKey)
    buyers = _event_keys(sales.CustomerKey)
    if not customer_ids.is_unique or not buyers.isin(customer_ids).all():
        raise ValueError('Match each CustomerKey to one customer.')
    sale_ids = _event_keys(sales.SaleID)
    if not sale_ids.is_unique:
        raise ValueError('Each SaleID must identify one sale.')
    links = sale_ids.get_indexer(_event_keys(refunds.SaleID))
    if (links < 0).any():
        raise ValueError('Every refund needs a known SaleID.')
    owners = buyers.take(links)
    if 'CustomerKey' in refunds and not np.array_equal(
        owners, _event_keys(refunds.CustomerKey)
    ):
        raise ValueError('Refund CustomerKey must match the original sale.')

    ids = sale_ids.append(_event_keys(refunds.RefundID))
    if not ids.is_unique or (
        len(ids) and ids.inferred_type not in ('integer', 'string')
    ):
        raise ValueError(
            'Use unique event IDs of one type across sales and refunds.'
        )
    sold = _event_day(sales.Day)
    issued = _event_day(refunds[refund_date])
    if (issued.array < sold.array.take(links)).any():
        raise ValueError('A refund cannot come before its sale.')

    gross = _event_amounts(sales.Amount)
    returned = _event_amounts(refunds.Amount)
    if gross.dtype != returned.dtype:
        integers = gross if gross.dtype.kind == 'i' else returned
        if (integers > 2**53).any():
            raise ValueError(
                'Use one integer unit to preserve amount precision.'
            )
    return pd.DataFrame(
        {
            'EventID': ids,
            'CustomerKey': buyers.append(owners),
            'Day': pd.concat([sold, issued], ignore_index=True),
            'Amount': np.concatenate([gross, -returned]),
        }
    )
