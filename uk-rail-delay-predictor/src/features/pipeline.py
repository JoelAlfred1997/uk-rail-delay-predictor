"""
Feature engineering pipeline for UK rail delay prediction.

Constructs four feature groups:
  1. Temporal — cyclical encodings, calendar flags
  2. Route    — TOC, stations, distance, stop count
  3. Historical lags — rolling delay stats (time-safe)
  4. Weather proxy — season-based signals

All lag features are computed with strict temporal ordering to prevent
data leakage. The pipeline is implemented as a sklearn-compatible
transformer for use in cross-validation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ── Cyclical encoding ──────────────────────────────────────────────────────────

def cyclical_encode(series: pd.Series, max_val: int) -> tuple[pd.Series, pd.Series]:
    """
    Encode a periodic feature using sin/cos projection.

    This preserves the cyclical relationship: hour 23 is close to hour 0.

    Args:
        series: Numeric series of the raw feature.
        max_val: Maximum value in the cycle (e.g. 24 for hours, 12 for months).

    Returns:
        Tuple of (sin_series, cos_series).
    """
    angle = 2 * np.pi * series / max_val
    return np.sin(angle), np.cos(angle)


# ── Lag feature helpers ────────────────────────────────────────────────────────

def compute_lag_features(df: pd.DataFrame, lag_windows_days: list[int]) -> pd.DataFrame:
    """
    Compute rolling historical delay statistics per route/TOC slot.

    All lookups use data strictly before the current record's date
    to prevent leakage.

    Features computed:
      - avg_delay_{n}d: mean delay minutes on same TOC, past n days
      - delay_rate_{n}d: proportion of delayed services, past n days
      - rolling_cancel_rate_{n}d: cancellation rate for TOC, past n days

    Args:
        df: DataFrame sorted by scheduled_departure.
        lag_windows_days: List of lookback windows in days.

    Returns:
        DataFrame with lag feature columns appended.
    """
    df = df.copy()
    df["_date"] = df["scheduled_departure"].dt.normalize()  # midnight timestamps

    for window in lag_windows_days:
        col_delay  = f"avg_delay_{window}d"
        col_rate   = f"delay_rate_{window}d"
        col_cancel = f"rolling_cancel_rate_{window}d"

        # Daily stats per TOC
        daily = (
            df.groupby(["toc", "_date"], observed=True)
            .agg(
                mean_delay=("delay_minutes", "mean"),
                delay_flag=("is_delayed",    "mean"),
                cancel_flag=("is_cancelled", "mean"),
            )
            .reset_index()
            .sort_values("_date")
        )

        # Shift-1 + rolling mean → strictly historical (no same-day leakage)
        daily[col_delay]  = daily.groupby("toc", observed=True)["mean_delay"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        daily[col_rate]   = daily.groupby("toc", observed=True)["delay_flag"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        daily[col_cancel] = daily.groupby("toc", observed=True)["cancel_flag"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )

        # Merge back on (toc, _date) — both are same type now
        df = df.merge(
            daily[["toc", "_date", col_delay, col_rate, col_cancel]],
            on=["toc", "_date"],
            how="left",
        )

    df = df.drop(columns=["_date"], errors="ignore")
    return df


# ── Main pipeline class ────────────────────────────────────────────────────────

class RailDelayFeaturePipeline(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that builds the full feature matrix.

    Designed to be used inside a Pipeline with time-series CV splits.
    Stores encoders fitted on training data to be applied to validation/test.

    Usage:
        pipeline = RailDelayFeaturePipeline(lag_windows=[7, 14, 30])
        X_train = pipeline.fit_transform(train_df)
        X_test  = pipeline.transform(test_df)
    """

    TARGET = "is_delayed"
    DROP_COLS = [
        "service_id", "scheduled_departure", "delay_minutes",
        "is_delayed", "is_cancelled", "date",
    ]
    CATEGORICAL_COLS = ["toc", "origin_station", "destination_station", "route_corridor"]

    def __init__(self, lag_windows: list[int] | None = None):
        self.lag_windows = lag_windows or [7, 14, 30]
        self._encoders: dict[str, LabelEncoder] = {}
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> "RailDelayFeaturePipeline":
        logger.info("Fitting feature pipeline on training data…")
        X_transformed = self._build_features(X, fit=True)
        self.feature_names_ = [
            c for c in X_transformed.columns if c not in self.DROP_COLS
        ]
        return self

    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self._build_features(X, fit=False)

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def _build_features(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()

        # 1. Cyclical temporal encodings
        df["hour_sin"], df["hour_cos"] = cyclical_encode(df["hour"], 24)
        df["month_sin"], df["month_cos"] = cyclical_encode(df["month"], 12)
        df["dow_sin"], df["dow_cos"] = cyclical_encode(df["day_of_week"], 7)

        # 2. Season feature
        df["season"] = df["month"].map(
            {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
        )

        # 3. Rush hour flag
        df["is_rush_hour"] = (
            ((df["hour"] >= 7) & (df["hour"] <= 9)) |
            ((df["hour"] >= 16) & (df["hour"] <= 19))
        ).astype(int)

        # 4. Route complexity proxy
        df["stops_per_100km"] = (df["num_scheduled_stops"] / df["route_distance_km"].clip(1)) * 100

        # 5. Lag features (time-safe rolling stats)
        df = compute_lag_features(df, self.lag_windows)

        # Fill lag NAs with global median (cold-start problem)
        lag_cols = [c for c in df.columns if any(c.endswith(f"_{w}d") for w in self.lag_windows)]
        for col in lag_cols:
            df[col] = df[col].fillna(df[col].median())

        # 6. Categorical label encoding
        for col in self.CATEGORICAL_COLS:
            if col not in df.columns:
                continue
            df[col] = df[col].astype(str)
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self._encoders[col] = le
            else:
                le = self._encoders.get(col)
                if le:
                    # Handle unseen labels gracefully
                    known = set(le.classes_)
                    df[col] = df[col].apply(lambda x: x if x in known else le.classes_[0])
                    df[col] = le.transform(df[col])

        return df

    def get_feature_names(self) -> list[str]:
        return self.feature_names_

    def get_X_y(self, df: pd.DataFrame, fit: bool = False) -> tuple[pd.DataFrame, pd.Series]:
        """
        Convenience method: returns (X, y) tuple from raw dataframe.

        Args:
            df: Raw input DataFrame.
            fit: If True, fits encoders on this data first.

        Returns:
            Tuple of (feature_matrix, target_series).
        """
        if fit:
            transformed = self.fit_transform(df)
        else:
            transformed = self.transform(df)

        drop = [c for c in self.DROP_COLS if c in transformed.columns]
        y = df[self.TARGET].values
        X = transformed.drop(columns=drop, errors="ignore")
        return X, y
