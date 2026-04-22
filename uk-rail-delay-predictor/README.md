# UK Rail Delay Predictor

> Predicting train delays on the GB mainline network using historical performance data, temporal patterns, and weather signals — with full SHAP explainability.

---

## Results

| Model | Accuracy | F1 (delayed) | AUC-ROC | Notes |
|---|---|---|---|---|
| Logistic Regression (baseline) | 60.7% | 0.56 | 0.69 | Scaled features, saga solver |
| Random Forest | 62.8% | 0.56 | 0.70 | 100 estimators, depth 12 |
| **XGBoost (tuned)** | **70.1%** | **0.43** | **0.70** | Best accuracy — deployed |
| LightGBM | 70.4% | 0.44 | 0.70 | Near-identical to XGBoost |

*Evaluated on a temporally held-out test set (last 3 months of data). Time-series cross-validation used throughout to prevent leakage.*

---

## Project Structure

```
uk-rail-delay-predictor/
├── data/
│   ├── raw/                  # Source CSVs (ORR punctuality, station usage)
│   └── processed/            # Featurised datasets ready for modelling
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory analysis & visualisations
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modelling.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── data/
│   │   ├── generate.py        # Synthetic data generator (ORR schema)
│   │   └── loader.py          # Data loading utilities
│   ├── features/
│   │   └── pipeline.py        # Full feature engineering pipeline
│   ├── models/
│   │   ├── train.py           # Training + hyperparameter tuning
│   │   └── predict.py         # Inference wrapper
│   ├── evaluation/
│   │   └── metrics.py         # Evaluation suite + reporting
│   └── utils/
│       └── logging.py         # Structured logging
├── app/
│   └── streamlit_app.py       # Interactive delay prediction dashboard
├── tests/
│   └── test_pipeline.py       # Unit tests for feature pipeline
├── models/                    # Serialised model artefacts (.joblib)
├── requirements.txt
└── config.yaml                # Central config (paths, hyperparameters)
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/uk-rail-delay-predictor
cd uk-rail-delay-predictor
pip install -r requirements.txt

# 2. Generate synthetic dataset
python -m src.data.generate

# 3. Train all models
python -m src.models.train

# 4. Launch the Streamlit app
streamlit run app/streamlit_app.py
```

---

## Feature Engineering

The pipeline constructs four feature groups:

| Group | Examples | Notes |
|---|---|---|
| **Temporal** | hour of day, day of week, school holidays, bank holidays | Cyclical sin/cos encoding for hour & month |
| **Route** | TOC, origin/destination station, route distance, num stops | Label-encoded with frequency fallback |
| **Historical lags** | avg delay same slot (7/14/30d), rolling cancellation rate, consecutive delay streak | Most predictive group — built with time-safe lookups |
| **Weather proxy** | season, month (correlates with frost/heat risk) | Extendable to Met Office API |

---

## Key Design Decisions

**Time-series cross-validation** — standard k-fold is wrong here. Past data must never appear in a validation fold that precedes it. `TimeSeriesSplit` with a 30-day gap between train and val is used throughout.

**Class imbalance** — ~30% of services are delayed. We use `scale_pos_weight` in XGBoost rather than SMOTE, which can introduce temporal artefacts.

**SHAP explainability** — every prediction in the Streamlit app renders a SHAP waterfall chart showing which features pushed the prediction up or down. This transforms a black-box score into an actionable explanation.

---

## Data Sources (Production)

To run against real data, replace `data/raw/` with:

- **ORR Punctuality & Reliability** — [dataportal.orr.gov.uk](https://dataportal.orr.gov.uk)
- **Network Rail Real-Time Feeds** — [networkrail.co.uk/open-data-feeds](https://www.networkrail.co.uk/who-we-are/transparency-and-ethics/transparency/open-data-feeds/)
- **Met Office DataPoint API** — weather enrichment
- **National Rail Open Data** — timetable data for route features

The `src/data/loader.py` module is structured to accept both the synthetic data and the real ORR CSV schema with no changes to downstream code.

---

## Author

Joel — RPA Developer & Data Scientist  
MSc Data Science, University of Sheffield  
[github.com/YOUR_USERNAME](https://github.com/YOUR_USERNAME)
