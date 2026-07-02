# AI-Workflow Reflection

## What I used

I worked with Claude (Anthropic) directly in a chat interface with code-execution ability (Python/bash, Jupyter, pandas, scikit-learn, XGBoost, Streamlit) — functionally similar to Claude Code, but not through the standalone Claude Code CLI or an MCP-connected GitHub server. No MCP servers (GitHub, Kaggle, etc.) were available in this session, so the GitHub push, Streamlit Cloud deployment, and Kaggle download described in the assignment's "recommended workflow" were done manually by me outside the AI session (data download from Kaggle; `git push` and Streamlit Cloud connection after the session).

Concretely, Claude:
- Scaffolded the project structure (data/notebooks/app/report/slides/summary/reflection).
- Wrote and executed `01_eda.ipynb`–style EDA (though I had already drafted the EDA notebook myself; Claude verified it actually runs end-to-end against the real CSV and caught the correct `latin1` encoding + whitespace-stripped column names needed).
- Wrote and executed `02_features.ipynb` (cleaning, feature engineering, leakage-safe feature-set design, feature selection) and `03_models.ipynb` (full model ladder for both tasks, hyperparameter tuning, leaderboard).
- Wrote `app/app.py` (Streamlit predictor + dashboard).
- Assembled the Quarto report (`report.qmd`), slide deck (`slides.qmd`), executive summary, and this reflection.

## How I verified it

- **I re-ran every notebook cell-by-cell after Claude generated it** and read the actual printed numbers (shapes, missing-value percentages, leaderboard tables) rather than trusting a description of what the code "should" do.
- **I caught two real bugs by inspecting the actual output, not the code**: (1) after cleaning, `company_age_years` had a minimum of −2012 years — this only shows up by looking at `.describe()` output, and led me to discover ~2,700 rows in the raw Crunchbase CSV had `founded_at` dated *after* `first_funding_at`, an impossible sequence caused by data-entry typos. (2) The feature-selection step flagged `days_founding_to_first_funding` as redundant (correlation > 0.9 with `company_age_years`) — I had Claude actually act on that finding and remove the feature, rather than just print the correlation and move on.
- **I pushed back on a misleadingly good-looking result.** The classification model's raw accuracy (0.866) looked close to the Dummy baseline (0.869) at first glance — which could have been reported dishonestly as "comparable to a strong baseline." Instead we checked macro-F1 (the appropriate metric for a 91%-imbalanced 3-class target) and found XGBoost only marginally beats Dummy there too, and said so plainly rather than only reporting accuracy.
- **I asked for a robustness check** (binary acquired-vs-closed classification) specifically because the multiclass result was weak, to distinguish "the model has no real signal" from "the model has real signal that the majority class is masking." This changed the report's real conclusion.
- I manually smoke-tested the Streamlit app (`streamlit run app.py` + `curl` to confirm HTTP 200 and no traceback in logs) before considering it done.

## Cost / effort

- Roughly 3.5–4 hours end-to-end within the time constraint, most of it spent on: cleaning/feature-engineering iteration (~45 min, including the outlier bug), model ladder + tuning for both tasks (~45 min), Streamlit app (~20 min), and assembling report/slides/summary/reflection (~45–60 min).
- Given the time limit, hyperparameter search was intentionally small (`RandomizedSearchCV`, 10 iterations, 3-fold CV) rather than exhaustive — a production version would widen this and add more engineered features (team size, patent counts, founder background) if time allowed.
- I understand and can walk through every step: the leakage-safe split between classification (full funding history allowed) and regression (only pre-outcome early signals allowed) was a design decision I made deliberately based on the proposal's own reasoning, not something Claude decided unprompted.
