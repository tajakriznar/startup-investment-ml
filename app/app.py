"""
Startup Investment Predictor — Crunchbase dataset
End-to-end ML capstone. Loads pre-trained XGBoost pipelines (trained in
notebooks/03_models.ipynb) and serves two predictors + a findings dashboard.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Startup Investment Predictor", page_icon="🚀", layout="wide")

# Resolve paths relative to this script's own location, so it works
# regardless of the working directory the app is launched from
# (Streamlit Cloud runs from the repo root, not from app/).
APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- Load models & metadata (cached) ----------
@st.cache_resource
def load_artifacts():
    clf_pipe = joblib.load(os.path.join(APP_DIR, "models", "xgb_clf.pkl"))
    reg_pipe = joblib.load(os.path.join(APP_DIR, "models", "xgb_reg.pkl"))
    le = joblib.load(os.path.join(APP_DIR, "models", "label_encoder.pkl"))
    meta = joblib.load(os.path.join(APP_DIR, "models", "feature_meta.pkl"))
    return clf_pipe, reg_pipe, le, meta

clf_pipe, reg_pipe, le, meta = load_artifacts()

@st.cache_data
def load_leaderboards():
    clf_lb = pd.read_csv(os.path.join(APP_DIR, "clf_leaderboard.csv"))
    reg_lb = pd.read_csv(os.path.join(APP_DIR, "reg_leaderboard.csv"))
    bin_lb = pd.read_csv(os.path.join(APP_DIR, "binary_leaderboard.csv"))
    return clf_lb, reg_lb, bin_lb

clf_lb, reg_lb, bin_lb = load_leaderboards()

st.title("🚀 Startup Investment Predictor")
st.caption("Crunchbase startup investments dataset · XGBoost classifier + regressor · trained offline, served here")

tab1, tab2, tab3 = st.tabs(["🔮 Predict outcome", "💰 Predict funding", "📊 Findings dashboard"])

# ============================================================
# TAB 1 — Classification predictor
# ============================================================
with tab1:
    st.subheader("Will this startup be operating, acquired, or closed?")
    st.caption("⚠️ Honest disclaimer: this multiclass model only marginally beats a naive baseline "
               "(f1_macro 0.345 vs 0.310) because ~91% of companies are labeled 'operating'. "
               "Treat this as one weak signal among many, not a standalone decision tool.")

    col1, col2 = st.columns(2)
    with col1:
        funding_total_usd = st.number_input("Total funding raised so far (USD)", min_value=0, value=1_000_000, step=10000)
        funding_rounds = st.number_input("Number of funding rounds", min_value=0, value=2, step=1)
        company_age_years = st.slider("Company age (years)", 0.0, 35.0, 3.0)
        seed = st.number_input("Seed funding (USD)", min_value=0, value=0, step=10000)
        venture = st.number_input("Venture funding (USD)", min_value=0, value=500000, step=10000)
        angel = st.number_input("Angel funding (USD)", min_value=0, value=0, step=10000)
    with col2:
        round_A = st.number_input("Series A funding (USD)", min_value=0, value=0, step=10000)
        market_grouped = st.selectbox("Market category", meta["market_options"])
        country_grouped = st.selectbox("Country", meta["country_options"])
        days_founding_to_first_funding = st.number_input("Days from founding to first funding", min_value=0, value=365, step=1)

    if st.button("Predict status", type="primary"):
        row = {c: 0 for c in meta["clf_numeric"]}
        row.update({
            "funding_total_usd": funding_total_usd,
            "funding_rounds": funding_rounds,
            "company_age_years": company_age_years,
            "days_founding_to_first_funding": days_founding_to_first_funding,
            "num_round_types": sum([seed > 0, venture > 0, angel > 0, round_A > 0]),
            "avg_funding_per_round": funding_total_usd / max(funding_rounds, 1),
            "seed": seed, "venture": venture, "angel": angel, "round_A": round_A,
        })
        row["market_grouped"] = market_grouped
        row["country_grouped"] = country_grouped
        X = pd.DataFrame([row])[meta["clf_numeric"] + meta["clf_categorical"]]

        proba = clf_pipe.predict_proba(X)[0]
        pred_idx = np.argmax(proba)
        pred_label = le.inverse_transform([pred_idx])[0]

        st.success(f"Predicted status: **{pred_label}**")
        proba_df = pd.DataFrame({"status": le.classes_, "probability": proba}).sort_values("probability", ascending=False)
        st.bar_chart(proba_df.set_index("status"))

# ============================================================
# TAB 2 — Regression predictor
# ============================================================
with tab2:
    st.subheader("How much total funding will this startup raise?")
    st.caption("Leakage-safe: uses only EARLY signals (seed, angel, Series A, sector, geography, age at first funding) — "
               "not later rounds, since those are part of what we're predicting. R² = 0.645 on test set.")

    col1, col2 = st.columns(2)
    with col1:
        r_seed = st.number_input("Seed funding (USD)", min_value=0, value=100000, step=10000, key="r_seed")
        r_angel = st.number_input("Angel funding (USD)", min_value=0, value=0, step=10000, key="r_angel")
        r_round_A = st.number_input("Series A funding (USD)", min_value=0, value=0, step=10000, key="r_roundA")
    with col2:
        r_convertible = st.number_input("Convertible note (USD)", min_value=0, value=0, step=10000)
        r_equity_cf = st.number_input("Equity crowdfunding (USD)", min_value=0, value=0, step=10000)
        r_age = st.slider("Company age at first funding (years)", 0.0, 35.0, 1.0, key="r_age")
        r_market = st.selectbox("Market category", meta["market_options"], key="r_market")
        r_country = st.selectbox("Country", meta["country_options"], key="r_country")

    if st.button("Predict total funding", type="primary"):
        row = {
            "seed": r_seed, "angel": r_angel, "round_A": r_round_A,
            "convertible_note": r_convertible, "equity_crowdfunding": r_equity_cf,
            "company_age_years": r_age,
            "market_grouped": r_market, "country_grouped": r_country,
        }
        X = pd.DataFrame([row])[meta["reg_numeric"] + meta["reg_categorical"]]
        log_pred = reg_pipe.predict(X)[0]
        pred_usd = np.expm1(log_pred)
        st.success(f"Predicted total lifetime funding: **${pred_usd:,.0f}**")
        st.caption(f"(model predicts in log-space: log1p(funding) = {log_pred:.2f}; MAE ≈ 0.91 in log-space, "
                   "so treat this as an order-of-magnitude estimate, not a precise figure)")

# ============================================================
# TAB 3 — Findings dashboard
# ============================================================
with tab3:
    st.subheader("Model leaderboards (test set)")

    st.markdown("**Classification — multiclass status (operating / acquired / closed)**")
    st.dataframe(clf_lb, use_container_width=True)
    st.caption("XGBoost barely beats Dummy on f1_macro (0.345 vs 0.310) — multiclass signal is weak, "
               "dominated by the 91% 'operating' majority class.")

    st.markdown("**Classification — binary robustness check (acquired vs closed only)**")
    st.dataframe(bin_lb, use_container_width=True)
    st.caption("When the majority class is removed, XGBoost shows real discriminative signal: "
               "ROC-AUC 0.71 vs 0.50 for Dummy.")

    st.markdown("**Regression — log(total funding), leakage-safe early signals**")
    st.dataframe(reg_lb, use_container_width=True)
    st.caption("XGBoost clearly beats Dummy baseline: R² 0.645 vs ~0.")

    st.divider()
    st.markdown("""
    **What we would tell a non-technical stakeholder:**
    - Predicting *"will operate vs acquired vs closed"* directly is hard and not reliable enough to act on alone.
    - Predicting *"acquired vs closed"* (i.e. was this a relative success or not) works reasonably well — useful as one input signal.
    - Predicting *how much total funding* a startup will eventually raise, from early-stage signals alone, works well enough
      to give a useful ballpark (R² 0.645), driven mostly by company age at first funding and Series A round size.
    """)

st.divider()
st.caption("Built for the End-to-End ML capstone · Dataset: Kaggle CC0, arindam235/startup-investments-crunchbase")
