# Startup Investment Prediction — Crunchbase

End-to-end ML capstone: predicting startup outcome (classification) and total funding raised (regression) from the [Crunchbase startup investments dataset](https://www.kaggle.com/datasets/arindam235/startup-investments-crunchbase) (Kaggle, CC0).

- **Live app**: `<https://startup-investment-ml-cc3msvabag6biem3f4qhoh.streamlit.app/>`
- **Report (HTML)**: [`report/report.html`](report/report.html)
- **Slides**: [`slides/slides.html`](slides/slides.html)
- **Executive summary**: [`summary/executive_summary.md`](summary/executive_summary.md) / `.docx`
- **AI-workflow reflection**: [`reflection/ai_workflow_reflection.md`](reflection/ai_workflow_reflection.md)

## Repo structure

```
data/                  raw + processed CSVs (investments_VC.csv from Kaggle, not committed if large — see below)
notebooks/
  01_eda.ipynb          exploratory data analysis, data quirks
  02_features.ipynb     cleaning, feature engineering, leakage-safe feature selection, splits
  03_models.ipynb       model ladder (Dummy → Linear/Logistic → Decision Tree → XGBoost) for both tasks, leaderboard
app/
  app.py                Streamlit predictor + findings dashboard
  models/                saved xgb_clf.pkl, xgb_reg.pkl, label_encoder.pkl, feature_meta.pkl
  requirements.txt
report/
  report.qmd            Quarto source (reproducible, runs end-to-end)
  report.html           rendered report
slides/
  slides.qmd            Quarto reveal.js source
  slides.html           rendered slides
summary/                1-page executive summary (plain language)
reflection/             AI-workflow reflection
```

## How to reproduce

```bash
pip install -r app/requirements.txt
# Download investments_VC.csv from Kaggle into data/ (not committed — see .gitignore)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_features.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_models.ipynb
# regenerates data/processed/*.csv and app/models/*.pkl

# report (requires Quarto: https://quarto.org/docs/get-started/)
quarto render report/report.qmd

# slides
quarto render slides/slides.qmd

# run the app locally
cd app && streamlit run app.py
```

## Key results (test set)

**Classification (status: operating / acquired / closed)** — honestly, weak. XGBoost (f1_macro 0.345) barely beats the Dummy baseline (0.310) because 91% of the data is "operating". A binary reformulation (acquired vs. closed only) shows real signal: ROC-AUC 0.71 vs. 0.50 baseline.

**Regression (total funding raised, using only early/pre-outcome signals)** — solid. XGBoost R² = 0.645 vs. ~0 for the Dummy baseline.

See `summary/executive_summary.md` for the plain-language version and `report/report.html` for full detail, including why the classification result is reported as weak rather than oversold.

## Dataset

`investments_VC.csv`, 54,294 rows × 39 columns, Kaggle CC0. Not committed to this repo (large file / license hygiene) — download it yourself from the link above into `data/`.
