<div align="center">

# 💶 Football Player Value ML

**Explainable prediction of football players' market values: a leak-free scikit-learn pipeline, honest prediction ranges, SHAP explanations and a Streamlit app.**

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

> 🚧 **Status: in development (10-day sprint, started 2 Dec 2026).** Results are added as they are produced. The test set is evaluated **once**, at the end.

## ✨ Features

| | Feature | Status |
|---|---|---|
| 🧹 | Data audit: duplicates, missing values, invalid values, outliers (IQR / Z-score) | ⬜ planned |
| 📊 | EDA: univariate, bivariate, VIF, written insights | ⬜ planned |
| 🔧 | Reproducible `src/` pipeline; all preprocessing fitted on training folds only | ⬜ planned |
| 🤖 | Ridge vs Random Forest vs HistGradientBoosting: default → CV → tuned | ⬜ planned |
| 📏 | P10–P90 prediction ranges with a measured coverage check | ⬜ planned |
| 🔍 | SHAP: global importance, local waterfalls, bias by league | ⬜ planned |
| 🖥️ | Streamlit app with input validation, deployed free | ⬜ planned |
| 🧪 | Environment smoke test + CI on every push | ✅ done |

## 🏗️ Pipeline

```mermaid
flowchart LR
    A[Transfermarkt tables<br/>players · appearances ·<br/>valuations · clubs · games] --> B[Audit &<br/>cleaning]
    B --> C[Feature engineering<br/>12-month performance,<br/>contract, minutes share]
    C --> D{Split once}
    D -->|train| E[CV model selection<br/>Ridge · RF · HistGB]
    E --> F[Tuned model +<br/>P10/P90 models]
    F --> G[SHAP<br/>explanations]
    D -->|test, used once| H[Final evaluation]
    F --> H
    F --> I[Streamlit app]
    G --> I
```

## 📁 Repository structure

```
football-player-value-ml/
├── notebooks/              # original analysis notebooks 01–08
├── data/                   # players*.csv (small) · large tables are git-ignored
├── models/                 # feature_schema.json (+ legacy model, see note)
├── scripts/smoke_test.py   # environment + data check (no training)
├── docs/
│   ├── PROJECT_PLAN.md     # team plan, 10-day schedule, viva prep
│   └── ORIGINAL_README.md  # README of the project we built on
├── report/REPORT.md        # course report (in progress)
├── images/                 # figures
├── templates/, static/     # legacy Flask assets (being replaced by Streamlit)
├── WHAT_WE_CHANGED.md      # every change we made vs the original
└── requirements.txt
```

> **Note on `models/best_model.joblib`:** this model was trained by the original author with scikit-learn 1.9.1. We do not load it. Pickle files can execute code, and version mismatches break loading, so we retrain with our own pinned environment.

## 🚀 Quick start

```powershell
git clone https://github.com/aaaah969/football-player-value-ml.git
cd football-player-value-ml
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt   # exact tested versions
.\.venv\Scripts\python.exe scripts\smoke_test.py
```
On macOS/Linux use `python3.11 -m venv .venv && source .venv/bin/activate`.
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

_To be added during the sprint:_ model comparison (default vs tuned), final test metrics, interval coverage, SHAP plots and app screenshots. The original project's results are in [`docs/ORIGINAL_README.md`](docs/ORIGINAL_README.md#results).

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

This project builds on **[football-player-market-value-prediction](https://github.com/Anubhav1989/football-player-market-value-prediction)** by Anubhav (© 2026, MIT License). We kept its cleaning logic, feature ideas and model comparison. Every change we made is listed in [**WHAT_WE_CHANGED.md**](WHAT_WE_CHANGED.md), and the original README is preserved in [`docs/ORIGINAL_README.md`](docs/ORIGINAL_README.md).

## 📄 License

Released under the [MIT License](LICENSE). The original copyright notice is retained as the license requires. Data is CC0 and is credited above.
