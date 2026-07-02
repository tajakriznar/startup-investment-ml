"""
Startup Signal — Crunchbase startup outcome & funding estimator
End-to-end ML capstone. Loads pre-trained XGBoost pipelines (trained in
notebooks/03_models.ipynb) and serves two predictors + a model-notes panel.

Design system lives in one CSS block (THEME) so every component pulls from
the same tokens — no per-widget styling scattered through the file.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Startup Signal", page_icon=None, layout="wide", initial_sidebar_state="expanded")

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# DESIGN SYSTEM — tokens + component styles, applied once
# ============================================================
THEME = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg: #FAFAFA;
    --surface: #FFFFFF;
    --border: #EBEBEA;
    --border-strong: #DCDCDA;
    --text: #101113;
    --text-muted: #6B7076;
    --text-faint: #9A9EA4;
    --accent: #4F46E5;
    --accent-hover: #4338CA;
    --accent-soft: #EEF0FD;
    --amber: #B45309;
    --amber-soft: #FEF6E7;
    --green: #15803D;
    --green-soft: #EEF8F1;
    --radius: 14px;
    --radius-sm: 8px;
    --shadow-sm: 0 1px 2px rgba(16,17,19,0.04), 0 1px 3px rgba(16,17,19,0.05);
}

html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; color: var(--text); }
.stApp { background-color: var(--bg); }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 980px; }
#MainMenu, footer { visibility: hidden; }

/* ---------- Header ---------- */
.eyebrow {
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--accent); font-weight: 600; margin-bottom: 0.5rem;
}
.app-title { font-size: 1.9rem; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.3rem; }
.app-sub { font-size: 0.98rem; color: var(--text-muted); max-width: 640px; line-height: 1.5; margin-bottom: 1.8rem; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background-color: var(--surface); border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.8rem; }
.sidebar-heading {
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--text-faint); margin: 1.3rem 0 0.5rem 0;
}
.sidebar-item { font-size: 0.86rem; color: var(--text-muted); line-height: 1.6; }
.sidebar-metric { font-family: 'JetBrains Mono', monospace; font-size: 1.05rem; font-weight: 600; color: var(--text); }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 2rem; border-bottom: 1px solid var(--border); margin-bottom: 0.5rem; }
.stTabs [data-baseweb="tab"] {
    height: 2.6rem; background: transparent; padding: 0;
    font-size: 0.88rem; font-weight: 500; color: var(--text-muted);
}
.stTabs [aria-selected="true"] { color: var(--text) !important; border-bottom: 2px solid var(--accent) !important; }

/* ---------- Cards (native st.container(border=True) restyled) ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: var(--radius) !important; border-color: var(--border) !important;
    box-shadow: var(--shadow-sm); background: var(--surface);
}

/* ---------- Section labels inside cards ---------- */
.card-label {
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; letter-spacing: 0.07em;
    text-transform: uppercase; color: var(--text-faint); margin-bottom: 0.6rem;
}

/* ---------- Notices (info / caveat banners) ---------- */
.notice {
    border-radius: var(--radius-sm); padding: 0.7rem 1rem; font-size: 0.85rem; line-height: 1.5;
    margin-bottom: 1.1rem; display: flex; gap: 0.6rem; align-items: flex-start;
}
.notice-amber { background: var(--amber-soft); color: #7C4A0A; }
.notice-tag { font-weight: 600; text-transform: uppercase; font-size: 0.68rem; letter-spacing: 0.06em; margin-top: 0.1rem; }

/* ---------- Inputs ---------- */
.stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
    border-radius: var(--radius-sm) !important; border-color: var(--border-strong) !important;
    font-family: 'JetBrains Mono', monospace; font-size: 0.88rem;
}
label { font-size: 0.84rem !important; color: var(--text-muted) !important; font-weight: 500 !important; }

/* ---------- Buttons ---------- */
.stButton > button {
    background-color: var(--accent); color: white; border: none; border-radius: var(--radius-sm);
    font-weight: 600; font-size: 0.9rem; padding: 0.55rem 1.5rem; box-shadow: var(--shadow-sm);
    transition: background-color 0.15s ease;
}
.stButton > button:hover { background-color: var(--accent-hover); color: white; }

/* ---------- Result card ---------- */
.result-card {
    background: var(--green-soft); border: 1px solid #CDE8D6; border-radius: var(--radius);
    padding: 1.3rem 1.5rem; margin-top: 0.8rem;
}
.result-label { font-size: 0.8rem; color: var(--green); font-weight: 600; margin-bottom: 0.3rem; }
.result-value { font-family: 'JetBrains Mono', monospace; font-size: 2rem; font-weight: 700; color: var(--text); }
.result-note { font-size: 0.82rem; color: var(--text-muted); margin-top: 0.5rem; line-height: 1.5; }

/* ---------- Empty state ---------- */
.empty-state {
    border: 1.5px dashed var(--border-strong); border-radius: var(--radius); padding: 1.6rem;
    text-align: center; color: var(--text-faint); font-size: 0.88rem; margin-top: 0.8rem;
}

/* ---------- Probability bars ---------- */
.prob-row { display: flex; align-items: center; gap: 0.8rem; margin-bottom: 0.5rem; }
.prob-label { width: 90px; font-size: 0.85rem; color: var(--text-muted); }
.prob-track { flex: 1; height: 8px; background: var(--border); border-radius: 999px; overflow: hidden; }
.prob-fill { height: 100%; background: var(--accent); border-radius: 999px; }
.prob-value { width: 46px; text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; color: var(--text); }

/* ---------- Dataframes ---------- */
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: var(--radius-sm); overflow: hidden; }

hr.hairline { border: none; border-top: 1px solid var(--border); margin: 1.6rem 0; }

/* ---------- Dark-mode safety net ----------
   Some browsers/OSes force a dark client theme that Streamlit partially
   inherits for expanders, steppers, and dropdown chrome. Force these back
   to our light palette explicitly so nothing renders as white-on-white
   or unexpectedly black. */
[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
}
[data-testid="stExpander"] summary {
    background: var(--surface) !important;
    color: var(--text) !important;
}
[data-testid="stExpander"] summary:hover {
    color: var(--accent) !important;
}
[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
    background: var(--surface) !important;
    color: var(--text) !important;
}
[data-testid="stExpander"] p, [data-testid="stExpander"] li {
    color: var(--text) !important;
}
[data-testid="stNumberInput"] button {
    background: var(--surface) !important;
    color: var(--text) !important;
    border-color: var(--border-strong) !important;
}
[data-testid="stNumberInput"] input {
    background: var(--surface) !important;
    color: var(--text) !important;
}
div[data-baseweb="select"] * {
    background: var(--surface) !important;
    color: var(--text) !important;
}
div[data-baseweb="popover"] {
    background: var(--surface) !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: var(--surface) !important;
}
</style>
"""
st.markdown(THEME, unsafe_allow_html=True)


def notice(text: str, tag: str = "Note"):
    html = f'<div class="notice notice-amber"><div><div class="notice-tag">{tag}</div>{text}</div></div>'
    st.markdown(html, unsafe_allow_html=True)


def result_card(label: str, value: str, note: str = ""):
    note_html = f'<div class="result-note">{note}</div>' if note else ""
    html = (f'<div class="result-card"><div class="result-label">{label}</div>'
            f'<div class="result-value">{value}</div>{note_html}</div>')
    st.markdown(html, unsafe_allow_html=True)


def empty_state(text: str):
    st.markdown(f'<div class="empty-state">{text}</div>', unsafe_allow_html=True)


def prob_bar(label: str, value: float):
    html = (f'<div class="prob-row"><div class="prob-label">{label}</div>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{value*100:.1f}%"></div></div>'
            f'<div class="prob-value">{value:.0%}</div></div>')
    st.markdown(html, unsafe_allow_html=True)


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
# SIDEBAR — context & trust signals
# ============================================================
with st.sidebar:
    st.markdown('<div class="eyebrow">Startup Signal</div>', unsafe_allow_html=True)
    st.markdown("Outcome and funding estimates from early-stage startup data.")

    with st.expander("What is this?"):
        st.markdown(
            "A machine learning tool built for an end-to-end ML course project. "
            "It estimates two things about a startup from its funding history: "
            "**whether it's likely operating, acquired, or closed**, and "
            "**how much it will likely raise in total**, using only early-stage signals.\n\n"
            "It is not investment advice. It's a demonstration of what the underlying "
            "data can and can't reliably predict — including where it falls short."
        )

    st.markdown('<div class="sidebar-heading">How to use it</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-item">1. Pick a tab above the form<br>'
        '2. Enter what you know about the startup<br>'
        '3. Press predict — check the caveat banner and Model notes for how much to trust it</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-heading">Data</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-item">Crunchbase startup investments<br>49,436 companies · Kaggle CC0</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-heading">Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-item">XGBoost, tuned via 3-fold CV<br>Trained offline, served here</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-heading">Reliability</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.markdown('<div class="sidebar-metric">0.645</div><div class="sidebar-item">Funding R²</div>', unsafe_allow_html=True)
    c2.markdown('<div class="sidebar-metric">0.71</div><div class="sidebar-item">Outcome AUC*</div>', unsafe_allow_html=True)
    st.caption("*acquired vs. closed only — see Model notes")

    st.markdown('<hr class="hairline">', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-item">Built for an end-to-end ML capstone. Every number on this page comes from a held-out test set, not training data.</div>', unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================
HEADER_ILLUSTRATION = """
<svg width="100%" height="140" viewBox="0 0 220 140" xmlns="http://www.w3.org/2000/svg">
  <line x1="0" y1="30" x2="220" y2="30" stroke="#EBEBEA" stroke-width="1"/>
  <line x1="0" y1="70" x2="220" y2="70" stroke="#EBEBEA" stroke-width="1"/>
  <line x1="0" y1="110" x2="220" y2="110" stroke="#EBEBEA" stroke-width="1"/>
  <rect x="14" y="95" width="14" height="30" rx="2" fill="#EEF0FD"/>
  <rect x="42" y="80" width="14" height="45" rx="2" fill="#EEF0FD"/>
  <rect x="70" y="60" width="14" height="65" rx="2" fill="#EEF0FD"/>
  <rect x="98" y="88" width="14" height="37" rx="2" fill="#EEF0FD"/>
  <rect x="126" y="50" width="14" height="75" rx="2" fill="#EEF0FD"/>
  <rect x="154" y="35" width="14" height="90" rx="2" fill="#EEF0FD"/>
  <rect x="182" y="20" width="14" height="105" rx="2" fill="#EEF0FD"/>
  <polyline points="21,112 49,98 77,80 105,102 133,68 161,48 189,28"
            fill="none" stroke="#4F46E5" stroke-width="2.5"
            stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="21" cy="112" r="3" fill="#4F46E5"/>
  <circle cx="49" cy="98" r="3" fill="#4F46E5"/>
  <circle cx="77" cy="80" r="3" fill="#4F46E5"/>
  <circle cx="105" cy="102" r="3" fill="#4F46E5"/>
  <circle cx="133" cy="68" r="3" fill="#4F46E5"/>
  <circle cx="161" cy="48" r="3" fill="#4F46E5"/>
  <circle cx="189" cy="28" r="5" fill="#4F46E5"/>
  <circle cx="189" cy="28" r="8" fill="none" stroke="#4F46E5" stroke-width="1.5" opacity="0.35"/>
</svg>
"""

header_col1, header_col2 = st.columns([2.3, 1])
with header_col1:
    st.markdown('<div class="app-title">Will it raise, and how far?</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-sub">Enter what you know about a startup\'s funding so far. The model estimates '
                'its likely outcome and how much it could ultimately raise — with the model\'s real-world accuracy '
                'shown alongside every result.</div>', unsafe_allow_html=True)
with header_col2:
    st.markdown(f'<div style="padding-top:0.4rem">{HEADER_ILLUSTRATION}</div>', unsafe_allow_html=True)

st.markdown(
    '<div style="font-size:0.82rem; color:var(--text-faint); margin-bottom:1rem;">'
    'Pick a tab &rarr; enter what you know &rarr; press predict. Full method and limits in <b>Model notes</b>.'
    '</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["Outcome", "Funding", "Model notes"])


# ============================================================
# TAB 1 — Classification predictor
# ============================================================
with tab1:
    notice("This model only marginally beats a naive baseline (F1 0.345 vs 0.310) because 91% of companies "
           "in the data are labeled \u201coperating.\u201d Treat the result as one weak signal, not an answer "
           "\u2014 see <b>Model notes</b> for the full picture.", tag="Limited accuracy")

    with st.container(border=True):
        st.markdown('<div class="card-label">Funding history</div>', unsafe_allow_html=True)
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

        predict_clf = st.button("Predict outcome", type="primary", key="clf_btn")

    if predict_clf:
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

        result_card("Predicted status", pred_label.capitalize())
        with st.container(border=True):
            st.markdown('<div class="card-label">Class probabilities</div>', unsafe_allow_html=True)
            proba_df = pd.DataFrame({"status": le.classes_, "probability": proba}).sort_values("probability", ascending=False)
            for _, r in proba_df.iterrows():
                prob_bar(r["status"], r["probability"])
    else:
        empty_state("Fill in the funding details above and press Predict outcome to see a result here.")

# ============================================================
# TAB 2 — Regression predictor
# ============================================================
with tab2:
    notice("Uses only early signals \u2014 seed, angel, Series A, sector, geography, age at first funding. "
           "Later rounds are excluded on purpose: they are part of what we\u2019re predicting. "
           "R\u00b2 = 0.645 on held-out test data.", tag="Leakage-safe by design")

    with st.container(border=True):
        st.markdown('<div class="card-label">Early signals</div>', unsafe_allow_html=True)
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

        predict_reg = st.button("Predict funding", type="primary", key="reg_btn")

    if predict_reg:
        row = {
            "seed": r_seed, "angel": r_angel, "round_A": r_round_A,
            "convertible_note": r_convertible, "equity_crowdfunding": r_equity_cf,
            "company_age_years": r_age,
            "market_grouped": r_market, "country_grouped": r_country,
        }
        X = pd.DataFrame([row])[meta["reg_numeric"] + meta["reg_categorical"]]
        log_pred = reg_pipe.predict(X)[0]
        pred_usd = np.expm1(log_pred)
        result_card("Predicted total lifetime funding", f"${pred_usd:,.0f}",
                    "Order-of-magnitude estimate (MAE \u2248 0.91 in log-space) \u2014 not a precise figure.")
    else:
        empty_state("Fill in the early signals above and press Predict funding to see a result here.")

# ============================================================
# TAB 3 — Model notes (formerly "Findings dashboard")
# ============================================================
with tab3:
    with st.container(border=True):
        st.markdown('<div class="card-label">Classification — multiclass status</div>', unsafe_allow_html=True)
        st.dataframe(clf_lb, width='stretch')
        st.caption("XGBoost barely beats Dummy on f1_macro (0.345 vs 0.310) \u2014 multiclass signal is weak, "
                   "dominated by the 91% \u201coperating\u201d majority class.")

    st.write("")
    with st.container(border=True):
        st.markdown('<div class="card-label">Classification — binary check (acquired vs. closed)</div>', unsafe_allow_html=True)
        st.dataframe(bin_lb, width='stretch')
        st.caption("With the majority class removed, XGBoost shows real discriminative signal: ROC-AUC 0.71 vs. 0.50 for Dummy.")

    st.write("")
    with st.container(border=True):
        st.markdown('<div class="card-label">Regression — log(total funding)</div>', unsafe_allow_html=True)
        st.dataframe(reg_lb, width='stretch')
        st.caption("XGBoost clearly beats the Dummy baseline: R\u00b2 0.645 vs. \u2248 0.")

    st.write("")
    with st.expander("Plain-language summary for a non-technical reader"):
        st.markdown("""
- Predicting *operating vs. acquired vs. closed* directly is not reliable enough to act on alone.
- Predicting *acquired vs. closed* works reasonably well — useful as one input signal, not a verdict.
- Predicting *total funding raised*, from early-stage signals alone, gives a useful ballpark (R² 0.645) —
  driven mostly by company age at first funding and Series A round size.
- The model is less reliable for rare markets/countries outside the top categories, and for extreme values
  far outside the training range.
""")

st.markdown('<hr class="hairline">', unsafe_allow_html=True)
st.caption("End-to-end ML capstone · Dataset: Kaggle CC0, arindam235/startup-investments-crunchbase")
