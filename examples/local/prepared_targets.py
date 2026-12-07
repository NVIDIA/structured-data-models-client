# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small data-preparation examples. Run equivalent joins in the source for large tables."""

import pandas as pd


def duration_seconds(values: pd.Series) -> pd.Series:
    """Convert an already parsed duration into seconds without guessing units."""
    if not pd.api.types.is_timedelta64_dtype(values):
        raise ValueError(
            f'{values.name}: expected timedeltas. Parse values with an explicit '
            'format or unit first. Calendar intervals need a reference date and rule.'
        )
    return values.dt.total_seconds()


def promotion_totals(
    promotions: pd.DataFrame,
    sales: pd.DataFrame,
    *,
    observed_through: pd.Timestamp,
) -> pd.DataFrame:
    """Credit each sale to every matching product promotion in [StartDate, EndDate].

    observed_through confirms complete sales coverage through that instant.
    Incomplete periods and totals containing missing amounts stay unknown.
    """
    for table, name, columns in [
        (promotions, 'Promotions', ['StartDate', 'EndDate']),
        (sales, 'Sales', ['PurchasedAt']),
    ]:
        for column in columns:
            if (
                not pd.api.types.is_datetime64_any_dtype(table[column])
                or table[column].isna().any()
            ):
                raise ValueError(
                    f'{name}.{column}: provide valid, parsed dates for every row.'
                )
    if (promotions.EndDate < promotions.StartDate).any():
        raise ValueError('Promotions.EndDate: must be on or after StartDate.')
    if (
        promotions.PromotionID.isna().any()
        or promotions.PromotionID.duplicated().any()
    ):
        raise ValueError(
            'Promotions.PromotionID: provide one unique ID per promotion.'
        )
    if not pd.api.types.is_numeric_dtype(sales.Amount):
        raise ValueError(
            'Sales.Amount: provide numeric amounts with missing values left missing.'
        )
    if pd.isna(observed_through):
        raise ValueError(
            'observed_through: provide the confirmed end of sales coverage.'
        )
    totals = []
    for promotion in promotions.itertuples():
        if (
            pd.isna(promotion.ProductKey)
            or promotion.EndDate > observed_through
        ):
            totals.append(float('nan'))
            continue
        matching = sales.loc[
            (sales.ProductKey == promotion.ProductKey)
            & sales.PurchasedAt.between(
                promotion.StartDate, promotion.EndDate, inclusive='both'
            ),
            'Amount',
        ]
        totals.append(float('nan') if matching.isna().any() else matching.sum())
    return promotions.assign(TotalSales=totals)
