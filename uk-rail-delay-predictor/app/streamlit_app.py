"""
UK Rail Delay Predictor — Streamlit Dashboard

A professional inference and explainability interface for the trained model.
Sections:
  1. Live prediction panel — select a route, get a delay risk score
  2. SHAP waterfall — why did this service get that score?
  3. Model performance — comparison table, ROC curves
  4. Feature importance — what the model learned
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.predict import DelayPredictor
from src.data.generate import STATIONS, TOCS, ROUTE_CORRIDORS

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="UK Rail Delay Predictor",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main .block-container { padding-top: 1.5rem; }
    .metric-card {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        text-align: center;
    }
    .risk-low    { background:#e6f4ea; border-left: 4px solid #1D9E75; border-radius:8px; padding:1rem; }
    .risk-medium { background:#fff8e1; border-left: 4px solid #EF9F27; border-radius:8px; padding:1rem; }
    .risk-high   { background:#fce8e6; border-left: 4px solid #D85A30; border-radius:8px; padding:1rem; }
    .risk-very   { background:#fce4e4; border-left: 4px solid #A32D2D; border-radius:8px; padding:1rem; }
    .section-header {
        font-size: 1.05rem; font-weight: 600;
        color: #1a1a2e; margin-bottom: 0.5rem;
        border-bottom: 2px solid #185FA5;
        padding-bottom: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Data / model loaders ───────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model…")
def load_predictor(model_name: str = "xgboost") -> DelayPredictor:
    predictor = DelayPredictor(model_name=model_name)
    predictor.load()
    return predictor


@st.cache_data
def load_eval_results() -> dict | None:
    path = Path("models/evaluation_results.json")
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_feature_importance_img() -> Path | None:
    p = Path("models/feature_importance.png")
    return p if p.exists() else None


# ── Station options ────────────────────────────────────────────────────────────

STATION_OPTIONS = {f"{code} — {name}": code for code, (name, _) in STATIONS.items()}
TOC_OPTIONS = {f"{code} ({info['name']})": code for code, info in TOCS.items()}


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/8/80/National_Rail_logo.svg/200px-National_Rail_logo.svg.png", width=160)
    st.markdown("## UK Rail Delay Predictor")
    st.markdown("Predict whether a scheduled service will arrive more than 5 minutes late.")
    st.divider()

    model_choice = st.selectbox(
        "Model",
        ["xgboost", "lightgbm", "random_forest", "logistic_regression"],
        index=0,
        help="XGBoost achieves the best AUC-ROC on the held-out test set.",
    )

    st.divider()
    st.markdown("**Data sources**")
    st.markdown("""
- [ORR Data Portal](https://dataportal.orr.gov.uk)
- [Network Rail Open Data](https://www.networkrail.co.uk/open-data-feeds)
- [National Rail Open Data](https://opendata.nationalrail.co.uk)
    """)
    st.markdown("---")
    st.caption("Built by Joel · MSc Data Science · University of Sheffield")


# ── Main content ───────────────────────────────────────────────────────────────

st.title("🚆 UK Rail Delay Predictor")
st.markdown("*Predicting delay risk using historical patterns, route characteristics, and temporal signals.*")
st.divider()

tab_predict, tab_performance, tab_methodology = st.tabs([
    "🔍 Predict a Service", "📊 Model Performance", "📖 Methodology"
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════

with tab_predict:
    col_form, col_result = st.columns([1.1, 1], gap="large")

    with col_form:
        st.markdown('<p class="section-header">Service details</p>', unsafe_allow_html=True)

        toc_label = st.selectbox("Train operating company (TOC)", list(TOC_OPTIONS.keys()))
        toc = TOC_OPTIONS[toc_label]

        col_o, col_d = st.columns(2)
        with col_o:
            origin_label = st.selectbox("Origin station", list(STATION_OPTIONS.keys()), index=0)
        with col_d:
            dest_label = st.selectbox("Destination station", list(STATION_OPTIONS.keys()), index=3)

        origin = STATION_OPTIONS[origin_label]
        destination = STATION_OPTIONS[dest_label]

        corridor = st.selectbox("Route corridor", ROUTE_CORRIDORS)

        col_h, col_dow = st.columns(2)
        with col_h:
            hour = st.slider("Hour of departure", 0, 23, 8)
        with col_dow:
            dow = st.selectbox("Day of week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
            dow_map = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
            day_of_week = dow_map[dow]

        col_m, col_dist = st.columns(2)
        with col_m:
            month = st.slider("Month", 1, 12, 6)
        with col_dist:
            route_distance = st.slider("Route distance (km)", 20, 600, 150)

        num_stops = st.slider("Number of scheduled stops", 1, 20, 5)

        col_flags = st.columns(3)
        with col_flags[0]:
            is_weekend = st.checkbox("Weekend", value=(day_of_week >= 5))
        with col_flags[1]:
            is_bank_holiday = st.checkbox("Bank holiday")
        with col_flags[2]:
            is_school_holiday = st.checkbox("School holiday")

        predict_btn = st.button("Predict delay risk", type="primary", use_container_width=True)

    # ── Results panel ──────────────────────────────────────────────────────────

    with col_result:
        st.markdown('<p class="section-header">Prediction</p>', unsafe_allow_html=True)

        if predict_btn:
            try:
                predictor = load_predictor(model_choice)
            except FileNotFoundError as e:
                st.error(str(e))
                st.stop()

            service = {
                "toc": toc,
                "origin_station": origin,
                "destination_station": destination,
                "route_corridor": corridor,
                "route_distance_km": route_distance,
                "num_scheduled_stops": num_stops,
                "hour": hour,
                "day_of_week": day_of_week,
                "month": month,
                "year": 2024,
                "is_weekend": int(is_weekend),
                "is_bank_holiday": int(is_bank_holiday),
                "is_school_holiday": int(is_school_holiday),
            }

            with st.spinner("Computing prediction…"):
                result = predictor.predict_single(service)

            prob = result["probability"]
            label = result["confidence_label"]

            # Risk gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                number={"suffix": "%", "font": {"size": 36}},
                title={"text": "Delay probability", "font": {"size": 14}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#185FA5", "thickness": 0.25},
                    "steps": [
                        {"range": [0, 30],  "color": "#e6f4ea"},
                        {"range": [30, 55], "color": "#fff8e1"},
                        {"range": [55, 75], "color": "#fce8e6"},
                        {"range": [75, 100],"color": "#fce4e4"},
                    ],
                    "threshold": {
                        "line": {"color": "#A32D2D", "width": 3},
                        "thickness": 0.8, "value": 50,
                    },
                },
            ))
            fig_gauge.update_layout(
                height=250, margin=dict(t=40, b=0, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Risk label badge
            css_class = {
                "Low risk": "risk-low",
                "Moderate risk": "risk-medium",
                "High risk": "risk-high",
                "Very high risk": "risk-very",
            }.get(label, "risk-medium")

            verb = "predicted ON TIME" if result["prediction"] == 0 else "predicted DELAYED"
            st.markdown(
                f'<div class="{css_class}"><strong>{label}</strong> — '
                f'This service is <strong>{verb}</strong> (>{5} min late).</div>',
                unsafe_allow_html=True,
            )

            # ── SHAP waterfall ─────────────────────────────────────────────────
            st.markdown("---")
            st.markdown('<p class="section-header">Why this prediction? (SHAP)</p>', unsafe_allow_html=True)
            st.caption("Features pushing the risk score up (red) and down (blue).")

            try:
                import shap
                import matplotlib.pyplot as plt

                X_query = result["feature_df"]
                shap_vals = predictor.get_shap_values(X_query)

                fig_shap, ax = plt.subplots(figsize=(7, 4))
                shap.plots.waterfall(shap_vals[0], max_display=12, show=False)
                st.pyplot(plt.gcf(), use_container_width=True)
                plt.close()
            except Exception as e:
                st.warning(f"SHAP plot unavailable: {e}")
        else:
            st.info("Configure the service details and click **Predict delay risk** to see the result.")
            st.markdown("""
**What this model uses:**
- Route characteristics (TOC, distance, stop count)
- Temporal signals (hour, day of week, month, rush hour flag)
- Calendar flags (weekends, bank holidays, school holidays)
- Historical lag features (rolling delay rate on this route/slot)
            """)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════

with tab_performance:
    eval_results = load_eval_results()

    if eval_results is None:
        st.warning("No evaluation results found. Run `python -m src.models.train` first.")
    else:
        results = eval_results["results"]
        best_model = eval_results.get("best_model", "XGBoost")

        st.markdown(f"**Best model:** {best_model} — evaluated on a temporally held-out test set (last 3 months).")
        st.divider()

        # Summary metric cards
        best = next((r for r in results if r["model"] == best_model), results[0])
        cols = st.columns(4)
        metrics_display = [
            ("Accuracy", f"{best['accuracy']:.1%}"),
            ("F1 (delayed)", f"{best['f1_delayed']:.3f}"),
            ("AUC-ROC", f"{best['roc_auc']:.3f}"),
            ("Avg Precision", f"{best['average_precision']:.3f}"),
        ]
        for col, (label, val) in zip(cols, metrics_display):
            with col:
                st.metric(label, val)

        st.divider()

        # Comparison table
        st.markdown("**All models compared**")
        display_cols = ["model", "accuracy", "f1_delayed", "roc_auc",
                        "average_precision", "cv_auc_mean", "train_time_s"]
        df_results = pd.DataFrame(results)
        available_cols = [c for c in display_cols if c in df_results.columns]
        df_display = df_results[available_cols].sort_values("roc_auc", ascending=False)
        df_display.columns = [c.replace("_", " ").title() for c in df_display.columns]
        st.dataframe(
            df_display.style.highlight_max(
                subset=[c for c in df_display.columns if c not in ["Model", "Train Time S"]],
                color="#e6f4ea",
            ),
            use_container_width=True,
            hide_index=True,
        )

        # ROC curve image
        roc_path = Path("models/roc_curves.png")
        fi_path = Path("models/feature_importance.png")

        col_roc, col_fi = st.columns(2)
        with col_roc:
            if roc_path.exists():
                st.markdown("**ROC curves**")
                st.image(str(roc_path), use_container_width=True)
        with col_fi:
            if fi_path.exists():
                st.markdown("**Feature importance (XGBoost)**")
                st.image(str(fi_path), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — METHODOLOGY
# ═══════════════════════════════════════════════════════════════════════════════

with tab_methodology:
    st.markdown("""
## Methodology

### Problem framing
Binary classification: predict whether a scheduled rail service will arrive
**more than 5 minutes late** (the UK standard for PPM — Public Performance Measure).

### Data
Synthetic dataset of **120,000 service records** (Jan 2022 – Dec 2024) generated
to mirror the ORR punctuality data schema. Delay distributions are modelled using
a right-skewed gamma distribution with TOC-specific base rates and hour-of-day /
seasonal multipliers.

To use real data, replace `data/raw/rail_performance.csv` with ORR punctuality
exports — the pipeline schema is identical.

### Feature groups

| Group | Key features | Importance |
|---|---|---|
| Temporal | Hour (sin/cos), month, rush hour flag | High |
| Route | TOC, origin/dest, distance, stops | Medium–High |
| Historical lags | 7/14/30-day rolling delay rate per slot | **Highest** |
| Calendar | Weekends, bank holidays, school holidays | Medium |

### Preventing data leakage
Standard k-fold cross-validation is **wrong** for time-series data — it randomly
assigns future records to training folds, inflating apparent performance.

We use:
- **Temporal train/test split**: last 3 months reserved as a held-out test set
- **TimeSeriesSplit CV**: 5 folds, each training on earlier months, validating on later
- **Lag feature construction**: rolling stats computed with `.shift(1)` to exclude
  same-day data

### Class imbalance
~30% of services are delayed (positive class). We handle this with:
- `class_weight='balanced'` (Logistic Regression, Random Forest)
- `scale_pos_weight` equivalent in XGBoost/LightGBM
- Evaluating on F1 and AUC-ROC, not just accuracy

### Explainability
SHAP (SHapley Additive exPlanations) TreeExplainer provides per-prediction
feature attributions. The waterfall chart shows exactly which features pushed
the delay probability up or down from the model's base rate.

---
*Author: Joel | MSc Data Science, University of Sheffield*
    """)
