"""
Model training pipeline.

Trains four classifiers with time-series cross-validation:
  1. Logistic Regression (baseline)
  2. Random Forest
  3. XGBoost (primary model)
  4. LightGBM

Saves all trained models to models/ as .joblib files.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline as SKPipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from src.data.loader import load_raw, train_test_split_temporal
from src.features.pipeline import RailDelayFeaturePipeline
from src.evaluation.metrics import evaluate_model, compare_models, plot_roc_curves, save_metrics
from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train_and_evaluate(config_path: str = "config.yaml") -> dict:
    """
    Full end-to-end training run.

    1. Load raw data
    2. Temporal train/test split
    3. Feature engineering
    4. Train four models with time-series CV
    5. Evaluate on held-out test set
    6. Save artefacts

    Returns:
        Dict of model name → evaluation metrics.
    """
    cfg = load_config(config_path)
    seed = cfg["project"]["random_seed"]
    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Data ────────────────────────────────────────────────────────────────
    df = load_raw(cfg["paths"]["raw_data"])
    train_df, test_df = train_test_split_temporal(df, cfg["data"]["test_months"])

    # ── 2. Feature engineering ─────────────────────────────────────────────────
    logger.info("Building feature matrix…")
    feat_pipeline = RailDelayFeaturePipeline(lag_windows=cfg["features"]["lag_windows_days"])

    X_train, y_train = feat_pipeline.get_X_y(train_df, fit=True)
    X_test, y_test = feat_pipeline.get_X_y(test_df, fit=False)

    logger.info(f"Feature matrix: {X_train.shape[1]} features | "
                f"train={len(X_train):,} | test={len(X_test):,}")

    # Save pipeline
    joblib.dump(feat_pipeline, models_dir / "feature_pipeline.joblib")

    # Save processed features
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    X_train.assign(target=y_train).to_parquet(processed_dir / "train.parquet", index=False)
    X_test.assign(target=y_test).to_parquet(processed_dir / "test.parquet", index=False)

    # ── 3. Time-series CV splitter ─────────────────────────────────────────────
    tscv = TimeSeriesSplit(n_splits=cfg["data"]["n_cv_splits"], gap=5000)

    # ── 4. Model definitions ───────────────────────────────────────────────────
    mc = cfg["models"]
    models = {
        "Logistic Regression": SKPipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=mc["logistic_regression"]["C"],
                max_iter=2000,
                class_weight=mc["logistic_regression"]["class_weight"],
                random_state=seed,
                solver="saga",
            )),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=mc["random_forest"]["n_estimators"],
            max_depth=mc["random_forest"]["max_depth"],
            min_samples_leaf=mc["random_forest"]["min_samples_leaf"],
            class_weight=mc["random_forest"]["class_weight"],
            random_state=seed,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=mc["xgboost"]["n_estimators"],
            learning_rate=mc["xgboost"]["learning_rate"],
            max_depth=mc["xgboost"]["max_depth"],
            subsample=mc["xgboost"]["subsample"],
            colsample_bytree=mc["xgboost"]["colsample_bytree"],
            eval_metric=mc["xgboost"]["eval_metric"],
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=mc["lightgbm"]["n_estimators"],
            learning_rate=mc["lightgbm"]["learning_rate"],
            max_depth=mc["lightgbm"]["max_depth"],
            num_leaves=mc["lightgbm"]["num_leaves"],
            subsample=mc["lightgbm"]["subsample"],
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ),
    }

    # ── 5. Train + evaluate ────────────────────────────────────────────────────
    results = []
    roc_data = []
    threshold = cfg["evaluation"]["threshold"]

    for name, model in models.items():
        logger.info(f"Training {name}…")
        t0 = time.time()

        # Time-series CV on training data
        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=tscv, scoring="roc_auc", n_jobs=-1,
        )
        logger.info(
            f"  CV AUC-ROC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}"
        )

        # Final fit on full training set
        model.fit(X_train, y_train)
        elapsed = time.time() - t0
        logger.info(f"  Trained in {elapsed:.1f}s")

        # Predict on test set
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        # Evaluate
        metrics = evaluate_model(name, y_test, y_pred, y_prob, threshold)
        metrics["cv_auc_mean"] = round(float(cv_scores.mean()), 4)
        metrics["cv_auc_std"] = round(float(cv_scores.std()), 4)
        metrics["train_time_s"] = round(elapsed, 1)
        results.append(metrics)

        roc_data.append({"name": name, "y_true": y_test, "y_prob": y_prob})

        # Save model
        model_path = models_dir / f"{name.lower().replace(' ', '_')}.joblib"
        joblib.dump(model, model_path)
        logger.info(f"  Saved → {model_path}")

    # ── 6. Comparison table & artefacts ───────────────────────────────────────
    comparison = compare_models(results)
    logger.info("\n" + comparison.to_string())

    save_metrics(
        {"results": results, "best_model": comparison.iloc[0]["model"]},
        "models/evaluation_results.json"
    )

    # ROC curve plot
    plot_roc_curves(roc_data, save_path="models/roc_curves.png")

    # Feature importance (XGBoost)
    xgb_model = next(m for n, m in models.items() if "XGB" in n)
    _save_feature_importance(xgb_model, list(X_train.columns))

    logger.info(f"\nBest model: {comparison.iloc[0]['model']} "
                f"(AUC-ROC = {comparison.iloc[0]['roc_auc']:.4f})")

    return {r["model"]: r for r in results}


def _save_feature_importance(model, feature_names: list[str], top_n: int = 20) -> None:
    """Save XGBoost feature importances as a bar chart."""
    import matplotlib.pyplot as plt

    fi = pd.Series(model.feature_importances_, index=feature_names)
    fi = fi.sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    fi.plot(kind="barh", ax=ax, color="#185FA5", alpha=0.8)
    ax.set_xlabel("Feature Importance (gain)", fontsize=11)
    ax.set_title(f"Top {top_n} Features — XGBoost", fontsize=12, pad=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig("models/feature_importance.png", dpi=150, bbox_inches="tight")
    logger.info("Feature importance chart saved → models/feature_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    train_and_evaluate()
