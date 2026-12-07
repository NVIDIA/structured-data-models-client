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


def attach_purchase_prices(
    items: pd.DataFrame, products: pd.DataFrame
) -> pd.DataFrame:
    """Use these product prices only when they are known to be valid at purchase."""
    by_key = {_key(key): row for row, key in enumerate(products.ProductKey)}
    if products.ProductKey.isna().any() or len(by_key) != len(products):
        raise ValueError(
            'Products.ProductKey: provide unique, non-missing IDs.'
        )
    if 'Price' in items:
        raise ValueError(
            'Items.Price: keep the already recorded purchase price.'
        )
    rows = [by_key.get(_key(key), -1) for key in items.ProductKey]
    price = products.Price
    if (
        -1 in rows
        and isinstance(price.dtype, np.dtype)
        and price.dtype.kind in 'iu'
    ):
        price = price.convert_dtypes()
    return items.assign(Price=price.array.take(rows, allow_fill=True))
