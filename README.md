<div align="center">

# 💶 Football Player Value ML

**Explainable prediction of football players' market values: a leak-free scikit-learn pipeline, honest prediction ranges, SHAP explanations and a Streamlit app.**

🔗 **Live app:** https://football-player-value-ml.streamlit.app

[![Smoke test](https://github.com/aaaah969/football-player-value-ml/actions/workflows/smoke-test.yml/badge.svg)](https://github.com/aaaah969/football-player-value-ml/actions/workflows/smoke-test.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/XAI-SHAP-blueviolet)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/Data-CC0-lightgrey)
![License](https://img.shields.io/badge/License-MIT-green)

*Machine Learning course project · end-to-end, explainable, deployable*

</div>

---

## 📌 Overview

Clubs spend billions on transfers, and scouts need a quick, **explainable** estimate of what a player is worth. This project predicts a player's Transfermarkt market value from his profile (age, position, league, contract, international caps) and his last 12 months on the pitch (minutes, goals, assists, cards).

| | |
|---|---|
| **Task** | Supervised regression |
| **Target** | `log1p(market_value_in_eur)`, reported back in euros |
| **Users** | Scouts and club analysts looking for over- and under-priced players |
| **Success criteria** | R² (log) ≥ 0.70 · median absolute % error ≤ 40% · 80% interval coverage within 77–83% *(to be confirmed by the team)* |

> ✅ **Status (6 Dec 2026): complete and live.** The graded model (iteration 1) and an honest upgrade (iteration 3, tested once on 2026) are both in the app.
> **Team handbook (PDF, everything in one file):** [`docs/TEAM_HANDBOOK.pdf`](docs/TEAM_HANDBOOK.pdf) · briefing: [`docs/TEAM_BRIEFING.md`](docs/TEAM_BRIEFING.md)

## ✨ Features

| | Feature | Status |
|---|---|---|
| 🧹 | Data audit: duplicates, missing values, invalid values, outliers (IQR / Z-score) | ✅ Task 1 notebook |
| 📊 | EDA: univariate, bivariate, VIF, written insights | ✅ Task 1 notebook |
| 🔧 | Reproducible `src/` pipeline; all preprocessing fitted on training folds only | ✅ `src/` + `scripts/run_all.py` |
| 🤖 | Ridge vs Random Forest vs HistGradientBoosting: default → CV → tuned; test set used once | ✅ Task 3 notebook |
| 📏 | 80% prediction ranges with a measured coverage check (conformal, 80.0% out-of-fold) | ✅ Task 4 notebook |
| 🔍 | SHAP: global importance, local waterfalls, bias by league and nationality | ✅ Task 4 notebook |
| 🖥️ | Streamlit app, page **Estimate a value**: input validation, ranges and SHAP explanations | ✅ [live](https://football-player-value-ml.streamlit.app/estimate) |
| ⚖️ | Page **Fair value check** (opening page): every 2026 Transfermarkt value vs the iteration-3 fair value, 80% range, verdict, reasons, value history | ✅ [live](https://football-player-value-ml.streamlit.app) |
| 🎛️ | Page **Value predictor**: what-if changes to a 2026 player, or a form for a new player, answered by the saved iteration-3 model with its 80% range and reasons (hypothetical estimates, not market values) | ✅ [live](https://football-player-value-ml.streamlit.app/value_predictor) |
| 🔭 | Page **Data explorer**: skewness and transformations, pairplot, PCA and player groups (2022–2025 data only) + offline report `report/eda_report.html` | ✅ [live](https://football-player-value-ml.streamlit.app/data_explorer) |
| 🚀 | Upgrade: value history, club strength, multi-year form; yearly snapshots 2022–2026; LightGBM; tested once on 2026 | ✅ `ml_pipeline/iteration3/` |
| 🧪 | Environment smoke test + CI on every push | ✅ done |

## 🏗️ Pipeline

```mermaid
flowchart LR
    A[Transfermarkt tables<br/>players · appearances ·<br/>valuations · clubs · games] --> B[Audit &<br/>cleaning]
    B --> C[Feature engineering<br/>12-month performance,<br/>contract, minutes share]
    C --> D{Split once}
    D -->|train| E[CV model selection<br/>Ridge · RF · HistGB]
    E --> F[Tuned HistGB +<br/>conformal 80% range]
    F --> G[SHAP<br/>explanations]
    D -->|test, used once| H[Final evaluation]
    F --> H
    F --> I[Streamlit app]
    G --> I
```

## 📁 Repository structure

New here? Read **[START_HERE.md](START_HERE.md)** first: every file, why it matters, and in which order to read it.

```
football-player-value-ml/
├── START_HERE.md           # guide to every file, ranked by importance
├── README.md               # this page
├── report/REPORT.md        # final course report (+ screenshots/)
├── notebooks/              # task1–task4 course notebooks (our work)
├── src/                    # config, data, features, train, evaluate (the notebooks as modules);
│                           #   predictor, feature_inputs (iteration-3 model for the Value predictor page)
├── app/                    # Streamlit app: streamlit_app.py (navigation), app_pages/ (Fair value check, Value predictor,
│                           #   Data explorer, Estimate a value), tested logic, ui_theme.py, assets/players/ (photos + credits)
├── models/                 # trained pipeline, model card, interval card, SHAP/bias tables, app schema
├── ml_pipeline/            # PIPELINE.md (iteration 1: gates, figures, final test log), guard.py, figures/,
│                           #   iteration2/ and iteration3/ (upgrade: scripts, figures, PIPELINE.md each)
├── data/                   # players.csv + processed/ (Task 1–2 outputs) · large tables are git-ignored
├── scripts/                # run_all.py (rebuild everything), smoke_test.py, build_app_schema.py, feature_ablation.py,
│                           #   upgrade_experiments.py, build_fair_value_data.py (app data for Fair value check)
├── tests/                  # pytest (133): src/ reproduces the notebooks, app logic, predictor, EDA numbers, photos, test-set lock
├── docs/                   # TEAM_HANDBOOK.pdf, TEAM_BRIEFING.md, MODEL_CARD.md, CODE_EXPLAINED.html (+ builders),
│                           #   history/ (PROJECT_PLAN, BASELINE_RUN, UPGRADE_PLAN) · index: docs/README.md
├── original_project/       # the project we built on, kept for credit and comparison (not used by our pipeline)
├── WHAT_WE_CHANGED.md      # every change we made vs the original
└── requirements*.txt       # short list · exact lock file (CI) · app/requirements.txt + packages.txt for Streamlit Cloud
```

> **Note on `original_project/models/best_model.joblib`:** this model was trained by the original author. We do not load it. Pickle files can execute code, and version mismatches break loading, so we retrain with our own pinned environment.

## 🚀 Quick start

```powershell
git clone https://github.com/aaaah969/football-player-value-ml.git
cd football-player-value-ml
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt   # exact tested versions
.\.venv\Scripts\python.exe scripts\smoke_test.py
```
On macOS/Linux use `python3.11 -m venv .venv && source .venv/bin/activate`.

Rebuild everything, run the tests, start the app:
```powershell
.\.venv\Scripts\python.exe scripts\run_all.py        # raw CSVs -> features -> split check -> CV -> frozen test result (~2 min)
.\.venv\Scripts\python.exe -m pytest tests -q         # 133 tests
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```
`run_all.py` needs `data/appearances.csv` (see below). The test set is never scored a second time:
`src/evaluate.py` goes through `guard.final_test`, which prints the single recorded result instead.

| Step | Notebook (explained) | Module (reproducible) |
|---|---|---|
| Clean + EDA | `notebooks/task1_data_cleaning_eda.ipynb` | `src/data.py` |
| Features + split + preprocessing | `notebooks/task2_features_preprocessing.ipynb` | `src/features.py`, `src/data.py::split` |
| Model comparison + tuning | `notebooks/task3_model_comparison.ipynb` | `src/train.py` |
| Final test (once) | `notebooks/task3_model_comparison.ipynb` §10 | `src/evaluate.py` |
| Intervals + SHAP + bias | `notebooks/task4_reliability_explainability.ipynb` | `app/predictor.py` (used by the app) |
If pip fails with `CERTIFICATE_VERIFY_FAILED`, add `--use-feature=truststore`.

### Get the large tables (not committed)
`appearances.csv`, `player_valuations.csv`, `clubs.csv` and `games.csv` come from the dataset author's public mirror. Put them in `data/`:
```bash
for f in appearances player_valuations clubs games; do
  curl -sSL -o data/$f.csv.gz "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/$f.csv.gz" && gunzip -f data/$f.csv.gz
done
```
Alternatively, download them from [Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores) (free account required).

## 📊 Data

| | |
|---|---|
| Source | [Football Data from Transfermarkt](https://www.kaggle.com/datasets/davidcariboo/player-scores) by David Cariboo · pipeline: [dcaribou/transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) |
| License | CC0 1.0 (public domain); underlying values © Transfermarkt, used for education |
| Size | ≈18,400 active players after cleaning · 1,894,350 appearance rows |
| Reference date | 2026-06-12: age, contract length and the 12-month window are computed at this date |
| Caveats | Values are crowd-sourced *estimates*, not transfer fees; appearance coverage is limited to some leagues |

## 📈 Results

| | Value |
|---|---|
| Final model | HistGradientBoosting (tuned), chosen by 5-fold CV on the training set |
| CV R² (log value) | 0.726 ± 0.005 (Ridge 0.686, Random Forest 0.686, median dummy −0.012) |
| **Test R² (log value), used once** | **0.733** · MAE €1.37M · median abs % error 46.4% |
| 80% range coverage | 80.0% out-of-fold (73–84% in every value band) |
| Top SHAP drivers | league 14%, age 12%, minutes 11.5%, contract months left 11%, games 10% |
| Bias check | no league or nationality beyond ±20% median error |

Success criteria: R² ≥ 0.70 ✅ met; median % error ≤ 40% ❌ not met (46%).

**Upgrade – iteration 3 (honest temporal test).** Yearly snapshots on 12 June; LightGBM trained on 2022–2025 (96,932 rows), chosen on forward-in-time folds, and scored **once** on the whole 2026 snapshot (19,364 players):

| 2026 test | Iteration 3 (LightGBM) | Copy last year's value |
|---|---|---|
| Median abs % error | **25.2%** | 33.3% |
| R² (log value) | **0.876** | 0.737 |
| 80% range coverage | **78.7%** (77.9–78.8% per player type) | – |

All iteration-3 goals met (error ≤ 30%, R² ≥ 0.85, beats copy, range 75–85% overall and per player type). Record: `ml_pipeline/iteration3/PIPELINE.md`, report §13. Details: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), `notebooks/task3_model_comparison.ipynb`, `notebooks/task4_reliability_explainability.ipynb`, `ml_pipeline/PIPELINE.md`. The original project's results are in [`original_project/README_ORIGINAL.md`](original_project/README_ORIGINAL.md#results).

## 👥 Team

| Member | Role |
|---|---|
| _Name_ | Data & cleaning |
| _Name_ | EDA |
| _Name_ | Modelling |
| _Name_ | XAI & app |
| _Name_ | Report, QA & presentation |

See [CONTRIBUTING.md](CONTRIBUTING.md) for how we work.

## 🙏 Credits

This project builds on **[football-player-market-value-prediction](https://github.com/Anubhav1989/football-player-market-value-prediction)** by Anubhav (© 2026, MIT License). We kept its cleaning logic, feature ideas and model comparison. Every change we made is listed in [**WHAT_WE_CHANGED.md**](WHAT_WE_CHANGED.md), and the original README is preserved in [`original_project/README_ORIGINAL.md`](original_project/README_ORIGINAL.md).

## 📄 License

Released under the [MIT License](LICENSE). The original copyright notice is retained as the license requires. Data is CC0 and is credited above. **Not covered by the MIT License:** the player photos (Wikimedia Commons, each under its own free licence, listed in [`app/assets/players/attribution.csv`](app/assets/players/attribution.csv)) and the fonts in `app/static/fonts/` (licence files next to them).
