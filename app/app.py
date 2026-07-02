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

st.set_page_config(page_title="Startup Signal", page_icon=None, layout="wide")

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# THEME — minimal / serious, single accent, data-forward
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg: #FAFAF8;
    --surface: #FFFFFF;
    --border: #E3E3DE;
    --text: #14151A;
    --text-muted: #6B6F76;
    --accent: #1F3A5F;
    --accent-soft: #EAF0F6;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: var(--text); }
.stApp { background-color: var(--bg); }

/* Kill default streamlit top padding / big gaps */
.block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1100px; }

/* Eyebrow + header */
.eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.3rem;
}
.app-title {
    font-size: 1.65rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    margin-bottom: 0.15rem;
}
.app-sub {
    font-size: 0.92rem;
    color: var(--text-muted);
    margin-bottom: 1.6rem;
}
hr.hairline { border: none; border-top: 1px solid var(--border); margin: 1.4rem 0; }

/* Tabs -> quiet, uppercase, underline style instead of pill buttons */
.stTabs [data-baseweb="tab-list"] { gap: 1.8rem; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] {
    height: 2.4rem; background: transparent; padding: 0 0.1rem;
    font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
    letter-spacing: 0.06em; text-transform: uppercase; color: var(--text-muted);
}
.stTabs [aria-selected="true"] { color: var(--text) !important; border-bottom: 2px solid var(--accent) !important; }

/* Section labels inside forms */
.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--text-muted); margin: 1.2rem 0 0.4rem 0;
}

/* Inputs: sharpen corners, quiet borders */
.stNumberInput input, .stSelectbox div[data-baseweb="select"], .stSlider {
    font-family: 'JetBrains Mono', monospace;
}
div[data-baseweb="select"] > div { border-radius: 3px; border-color: var(--border); }
.stNumberInput input { border-radius: 3px; border-color: var(--border); }

/* Buttons: solid navy, square-ish, no shadow theatrics */
.stButton > button {
    background-color: var(--accent); color: white; border: none; border-radius: 3px;
    font-weight: 500; padding: 0.5rem 1.4rem; letter-spacing: 0.01em;
}
.stButton > button:hover { background-color: #16283F; color: white; }

/* Result card: replaces st.success balloon style */
.result-card {
    background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--accent);
    border-radius: 4px; padding: 1.1rem 1.4rem; margin-top: 1rem;
}
.result-label { font-size: 0.78rem; color: var(--text-muted); margin-bottom: 0.25rem; }
.result-value { font-family: 'JetBrains Mono', monospace; font-size: 1.7rem; font-weight: 600; color: var(--text); }
.result-note { font-size: 0.8rem; color: var(--text-muted); margin-top: 0.5rem; }

/* Caption / disclaimer boxes */
.notice {
    font-size: 0.83rem; color: var(--text-muted); border-left: 2px solid var(--border);
    padding: 0.5rem 0.9rem; margin: 0.6rem 0 1.2rem 0; background: var(--accent-soft);
}

/* Dataframes: tighten */
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 4px; }

footer, #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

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

# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="eyebrow">Crunchbase · XGBoost · trained offline</div>', unsafe_allow_html=True)
st.markdown('<div class="app-title">Startup Signal</div>', unsafe_allow_html=True)
st.markdown('<div class="app-sub">Outcome and funding estimates from early-stage startup data — with honest limits stated up front.</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Outcome", "Funding", "Model notes"])

# ============================================================
# TAB 1 — Classification predictor
# ============================================================
with tab1:
    st.markdown('<div class="notice">This model only marginally beats a naive baseline (f1&#8202;=&#8202;0.345 vs 0.310) '
                'because 91% of companies in the data are labeled "operating." Treat the output as one weak signal, '
                'not a standalone answer.</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Funding history</div>', unsafe_allow_html=True)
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

    if st.button("Predict outcome", type="primary"):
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

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Predicted status</div>
            <div class="result-value">{pred_label}</div>
        </div>
        """, unsafe_allow_html=True)

        proba_df = pd.DataFrame({"status": le.classes_, "probability": proba}).sort_values("probability", ascending=False)
        st.markdown('<div class="section-label">Class probabilities</div>', unsafe_allow_html=True)
        for _, r in proba_df.iterrows():
            c1, c2 = st.columns([1, 5])
            c1.markdown(f"<span style='font-family:JetBrains Mono; font-size:0.85rem'>{r['probability']:.0%}</span>", unsafe_allow_html=True)
            c2.progress(float(r["probability"]))
            c2.caption(r["status"])

# ============================================================
# TAB 2 — Regression predictor
# ============================================================
with tab2:
    st.markdown('<div class="notice">Uses only early signals — seed, angel, Series A, sector, geography, age at '
                'first funding. Later rounds are excluded on purpose: they are part of what we\'re predicting. '
                'R&sup2;&#8202;=&#8202;0.645 on held-out test data.</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Early signals</div>', unsafe_allow_html=True)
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

    if st.button("Predict funding", type="primary"):
        row = {
            "seed": r_seed, "angel": r_angel, "round_A": r_round_A,
            "convertible_note": r_convertible, "equity_crowdfunding": r_equity_cf,
            "company_age_years": r_age,
            "market_grouped": r_market, "country_grouped": r_country,
        }
        X = pd.DataFrame([row])[meta["reg_numeric"] + meta["reg_categorical"]]
        log_pred = reg_pipe.predict(X)[0]
        pred_usd = np.expm1(log_pred)

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Predicted total lifetime funding</div>
            <div class="result-value">${pred_usd:,.0f}</div>
            <div class="result-note">Order-of-magnitude estimate (MAE &asymp; 0.91 in log-space) — not a precise figure.</div>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# TAB 3 — Findings dashboard
# ============================================================
with tab3:
    st.markdown('<div class="section-label">Classification — multiclass status</div>', unsafe_allow_html=True)
    st.dataframe(clf_lb, width='stretch')
    st.caption("XGBoost barely beats Dummy on f1_macro (0.345 vs 0.310) — multiclass signal is weak, "
               "dominated by the 91% \"operating\" majority class.")

    st.markdown('<div class="section-label">Classification — binary check (acquired vs closed)</div>', unsafe_allow_html=True)
    st.dataframe(bin_lb, width='stretch')
    st.caption("With the majority class removed, XGBoost shows real discriminative signal: ROC-AUC 0.71 vs 0.50 for Dummy.")

    st.markdown('<div class="section-label">Regression — log(total funding)</div>', unsafe_allow_html=True)
    st.dataframe(reg_lb, width='stretch')
    st.caption("XGBoost clearly beats the Dummy baseline: R\u00b2 0.645 vs \u2248 0.")

    st.markdown('<hr class="hairline">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Summary for a non-technical reader</div>', unsafe_allow_html=True)
    st.markdown("""
- Predicting *operating vs. acquired vs. closed* directly is not reliable enough to act on alone.
- Predicting *acquired vs. closed* works reasonably well — useful as one input signal, not a verdict.
- Predicting *total funding raised*, from early-stage signals alone, gives a useful ballpark (R² 0.645) —
  driven mostly by company age at first funding and Series A round size.
""")

st.markdown('<hr class="hairline">', unsafe_allow_html=True)
st.markdown('<div class="notice" style="background:transparent; border-left:none; padding-left:0;">'
            'End-to-end ML capstone · Dataset: Kaggle CC0, arindam235/startup-investments-crunchbase</div>',
            unsafe_allow_html=True)
