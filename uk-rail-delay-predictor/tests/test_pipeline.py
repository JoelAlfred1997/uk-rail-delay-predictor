"""
Unit tests for the feature engineering pipeline.

Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest

from src.features.pipeline import RailDelayFeaturePipeline, cyclical_encode


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Minimal valid DataFrame matching the raw data schema."""
    n = 200
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=n, freq="3h")
    return pd.DataFrame({
        "service_id":          [f"SVC{i:04d}" for i in range(n)],
        "scheduled_departure": dates,
        "toc":                 rng.choice(["GWR", "LNER", "TPE"], n),
        "origin_station":      rng.choice(["PAD", "KGX", "MAN"], n),
        "destination_station": rng.choice(["BRI", "LDS", "LIV"], n),
        "route_corridor":      rng.choice(["GWM", "ECML", "TransPennine"], n),
        "route_distance_km":   rng.integers(50, 400, n),
        "num_scheduled_stops": rng.integers(2, 10, n),
        "hour":                dates.hour,
        "day_of_week":         dates.dayofweek,
        "month":               dates.month,
        "year":                dates.year,
        "is_weekend":          (dates.dayofweek >= 5).astype(int),
        "is_bank_holiday":     rng.integers(0, 2, n),
        "is_school_holiday":   rng.integers(0, 2, n),
        "delay_minutes":       rng.integers(0, 30, n),
        "is_delayed":          rng.integers(0, 2, n),
        "is_cancelled":        rng.integers(0, 2, n),
    })


# ── Cyclical encoding tests ────────────────────────────────────────────────────

class TestCyclicalEncoding:
    def test_sin_cos_range(self):
        series = pd.Series(range(24))
        sin_vals, cos_vals = cyclical_encode(series, 24)
        assert sin_vals.between(-1, 1).all()
        assert cos_vals.between(-1, 1).all()

    def test_hour_wraps(self):
        """Hour 0 and hour 24 should give same encoding."""
        s0, c0 = cyclical_encode(pd.Series([0]), 24)
        s24, c24 = cyclical_encode(pd.Series([24]), 24)
        assert abs(float(s0.iloc[0]) - float(s24.iloc[0])) < 1e-10
        assert abs(float(c0.iloc[0]) - float(c24.iloc[0])) < 1e-10

    def test_midnight_noon_differ(self):
        s0, c0 = cyclical_encode(pd.Series([0]), 24)
        s12, c12 = cyclical_encode(pd.Series([12]), 24)
        assert abs(float(c0.iloc[0]) - float(c12.iloc[0])) > 1.0  # cos 0 ≈ 1, cos π ≈ -1


# ── Pipeline tests ─────────────────────────────────────────────────────────────

class TestRailDelayFeaturePipeline:
    def test_fit_transform_runs(self, sample_df):
        pipe = RailDelayFeaturePipeline(lag_windows=[7])
        X, y = pipe.get_X_y(sample_df, fit=True)
        assert len(X) == len(sample_df)
        assert len(y) == len(sample_df)

    def test_no_target_in_X(self, sample_df):
        pipe = RailDelayFeaturePipeline(lag_windows=[7])
        X, _ = pipe.get_X_y(sample_df, fit=True)
        assert "is_delayed" not in X.columns
        assert "delay_minutes" not in X.columns

    def test_cyclical_features_present(self, sample_df):
        pipe = RailDelayFeaturePipeline(lag_windows=[7])
        X, _ = pipe.get_X_y(sample_df, fit=True)
        for col in ["hour_sin", "hour_cos", "month_sin", "month_cos"]:
            assert col in X.columns, f"Missing cyclical feature: {col}"

    def test_no_nans_after_fit(self, sample_df):
        pipe = RailDelayFeaturePipeline(lag_windows=[7])
        X, _ = pipe.get_X_y(sample_df, fit=True)
        nan_cols = X.columns[X.isna().any()].tolist()
        assert not nan_cols, f"NaN columns after fit: {nan_cols}"

    def test_transform_consistency(self, sample_df):
        """Transform on same data twice should give identical results."""
        pipe = RailDelayFeaturePipeline(lag_windows=[7])
        X1, _ = pipe.get_X_y(sample_df, fit=True)
        X2, _ = pipe.get_X_y(sample_df, fit=False)
        pd.testing.assert_frame_equal(X1, X2, check_dtype=False)

    def test_unseen_categories_handled(self, sample_df):
        """Pipeline should not crash on unseen categorical values at inference."""
        pipe = RailDelayFeaturePipeline(lag_windows=[7])
        pipe.get_X_y(sample_df, fit=True)

        new_row = sample_df.iloc[[0]].copy()
        new_row["toc"] = "UNSEEN_TOC"
        # Should not raise
        X, _ = pipe.get_X_y(new_row, fit=False)
        assert len(X) == 1

    def test_feature_count_stable(self, sample_df):
        """Feature count should be deterministic across fit/transform calls."""
        pipe = RailDelayFeaturePipeline(lag_windows=[7, 14])
        X_train, _ = pipe.get_X_y(sample_df.iloc[:150], fit=True)
        X_val, _ = pipe.get_X_y(sample_df.iloc[150:], fit=False)
        assert X_train.shape[1] == X_val.shape[1]

    def test_rush_hour_flag(self, sample_df):
        pipe = RailDelayFeaturePipeline(lag_windows=[7])
        X, _ = pipe.get_X_y(sample_df, fit=True)
        assert "is_rush_hour" in X.columns
        assert X["is_rush_hour"].isin([0, 1]).all()

    def test_season_feature(self, sample_df):
        pipe = RailDelayFeaturePipeline(lag_windows=[7])
        X, _ = pipe.get_X_y(sample_df, fit=True)
        assert "season" in X.columns
        assert X["season"].between(0, 3).all()
