"""
Inference wrapper for the trained rail delay predictor.

Provides a clean interface for single-service and batch predictions
with SHAP explainability built-in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class DelayPredictor:
    """
    Wraps a trained model + feature pipeline for inference.

    Handles feature construction, prediction, probability estimation,
    and SHAP value computation for a given service query.

    Args:
        model_name: Which model to load ('xgboost', 'lightgbm',
                    'random_forest', 'logistic_regression').
        models_dir: Directory containing .joblib artefacts.
    """

    def __init__(
        self,
        model_name: str = "xgboost",
        models_dir: str | Path = "models/",
    ):
        self.model_name = model_name
        self.models_dir = Path(models_dir)
        self._model = None
        self._pipeline = None
        self._explainer = None

    def load(self) -> "DelayPredictor":
        """Load model and pipeline from disk."""
        model_path = self.models_dir / f"{self.model_name}.joblib"
        pipeline_path = self.models_dir / "feature_pipeline.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Run: python -m src.models.train"
            )
        if not pipeline_path.exists():
            raise FileNotFoundError(
                f"Pipeline not found: {pipeline_path}. Run: python -m src.models.train"
            )

        self._model = joblib.load(model_path)
        self._pipeline = joblib.load(pipeline_path)
        logger.info(f"Loaded model: {model_path.name}")
        return self

    def predict_single(self, service: dict[str, Any]) -> dict[str, Any]:
        """
        Predict delay probability for a single service.

        Args:
            service: Dict of raw feature values. Required keys:
                toc, origin_station, destination_station, route_corridor,
                route_distance_km, num_scheduled_stops, hour,
                day_of_week, month, year, is_weekend, is_bank_holiday,
                is_school_holiday.

        Returns:
            Dict with 'probability', 'prediction', 'confidence_label'.
        """
        df = pd.DataFrame([service])
        df["scheduled_departure"] = pd.Timestamp.now()
        df["delay_minutes"] = 0
        df["is_delayed"] = 0
        df["is_cancelled"] = 0
        df["service_id"] = "QUERY"

        X, _ = self._pipeline.get_X_y(df, fit=False)
        prob = float(self._model.predict_proba(X)[0, 1])
        pred = int(prob >= 0.5)

        if prob < 0.3:
            label = "Low risk"
        elif prob < 0.55:
            label = "Moderate risk"
        elif prob < 0.75:
            label = "High risk"
        else:
            label = "Very high risk"

        return {
            "probability": round(prob, 4),
            "prediction": pred,
            "confidence_label": label,
            "feature_df": X,
        }

    def get_shap_values(self, X: pd.DataFrame):
        """
        Compute SHAP values for a feature matrix.

        Lazily initialises the SHAP explainer on first call.

        Args:
            X: Feature DataFrame (output of pipeline.transform).

        Returns:
            SHAP Explanation object.
        """
        import shap

        if self._explainer is None:
            logger.info("Initialising SHAP TreeExplainer…")
            self._explainer = shap.TreeExplainer(self._model)

        shap_values = self._explainer(X)
        return shap_values

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Batch prediction. Returns input df with probability column appended.

        Args:
            df: Raw DataFrame of services.

        Returns:
            df with 'delay_probability' and 'predicted_delayed' columns.
        """
        X, _ = self._pipeline.get_X_y(df, fit=False)
        probs = self._model.predict_proba(X)[:, 1]
        df = df.copy()
        df["delay_probability"] = probs
        df["predicted_delayed"] = (probs >= 0.5).astype(int)
        return df
