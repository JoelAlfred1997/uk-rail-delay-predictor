"""
Data loading utilities.

Handles both the synthetic CSV and the real ORR punctuality schema.
Returns a consistently typed DataFrame regardless of source.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

EXPECTED_COLUMNS = [
    "service_id",
    "scheduled_departure",
    "toc",
    "origin_station",
    "destination_station",
    "route_corridor",
    "route_distance_km",
    "num_scheduled_stops",
    "hour",
    "day_of_week",
    "month",
    "year",
    "is_weekend",
    "is_bank_holiday",
    "is_school_holiday",
    "delay_minutes",
    "is_delayed",
    "is_cancelled",
]


def load_raw(path: str | Path) -> pd.DataFrame:
    """
    Load raw rail performance CSV and apply consistent dtypes.

    Args:
        path: Path to raw CSV file.

    Returns:
        Typed DataFrame ready for feature engineering.

    Raises:
        FileNotFoundError: If path does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. "
            "Run: python -m src.data.generate"
        )

    logger.info(f"Loading raw data from {path}…")
    df = pd.read_csv(path, parse_dates=["scheduled_departure"], low_memory=False)

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    # Enforce dtypes
    int_cols = [
        "hour", "day_of_week", "month", "year",
        "is_weekend", "is_bank_holiday", "is_school_holiday",
        "delay_minutes", "is_delayed", "is_cancelled",
        "route_distance_km", "num_scheduled_stops",
    ]
    for col in int_cols:
        df[col] = df[col].astype(int)

    df["toc"] = df["toc"].astype("category")
    df["origin_station"] = df["origin_station"].astype("category")
    df["destination_station"] = df["destination_station"].astype("category")
    df["route_corridor"] = df["route_corridor"].astype("category")

    df = df.sort_values("scheduled_departure").reset_index(drop=True)

    logger.info(
        f"Loaded {len(df):,} records | "
        f"date range: {df['scheduled_departure'].min().date()} → "
        f"{df['scheduled_departure'].max().date()}"
    )
    return df


def train_test_split_temporal(
    df: pd.DataFrame,
    test_months: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets using a temporal boundary.

    The last `test_months` of data form the test set.
    This prevents any data leakage from future periods.

    Args:
        df: Input DataFrame sorted by scheduled_departure.
        test_months: Number of months to reserve as the test set.

    Returns:
        Tuple of (train_df, test_df).
    """
    cutoff = df["scheduled_departure"].max() - pd.DateOffset(months=test_months)
    train = df[df["scheduled_departure"] <= cutoff].copy()
    test = df[df["scheduled_departure"] > cutoff].copy()

    logger.info(
        f"Temporal split | train: {len(train):,} rows "
        f"(up to {cutoff.date()}) | test: {len(test):,} rows"
    )
    return train, test
