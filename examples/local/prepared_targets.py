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
    """Credit sales on every calendar date from StartDate through EndDate.

    observed_through confirms complete sales coverage through that instant.
    Incomplete periods and totals containing missing amounts stay unknown.
    Promotion boundaries must be midnight dates in the sales' timezone.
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
            if name == 'Promotions':
                dates = table[column].dt.tz_localize(None)
                if (dates != dates.dt.normalize()).any():
                    raise ValueError(
                        f'{name}.{column}: provide calendar dates at midnight.'
                    )
    timezone = sales.PurchasedAt.dt.tz
    if any(
        str(promotions[column].dt.tz) != str(timezone)
        for column in ('StartDate', 'EndDate')
    ):
        raise ValueError(
            'Promotion dates and PurchasedAt must use the same timezone.'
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
    observed = pd.Timestamp(observed_through)
    if (observed.tz is None) != (timezone is None):
        raise ValueError(
            'observed_through must match the sales timezone awareness.'
        )
    if timezone is not None:
        observed = observed.tz_convert(timezone)
    observed = observed.tz_localize(None)
    purchased = sales.PurchasedAt.dt.tz_localize(None)
    totals = []
    for promotion in promotions.itertuples():
        # Compare local dates so clock changes do not shift the final day.
        end_exclusive = promotion.EndDate.tz_localize(None) + pd.Timedelta(
            days=1
        )
        if pd.isna(promotion.ProductKey) or end_exclusive > observed:
            totals.append(float('nan'))
            continue
        matching = sales.loc[
            (sales.ProductKey == promotion.ProductKey)
            & purchased.between(
                promotion.StartDate.tz_localize(None),
                end_exclusive,
                inclusive='left',
            ),
            'Amount',
        ]
        totals.append(float('nan') if matching.isna().any() else matching.sum())
    return promotions.assign(TotalSales=totals)
