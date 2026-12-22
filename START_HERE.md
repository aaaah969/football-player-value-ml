# START HERE – guide to every file in this project

**Project:** predict a football player's Transfermarkt market value from his profile and his last 12 months of matches. Every estimate comes with an honest 80% range and a plain-language explanation.

- **Live app:** https://football-player-value-ml.streamlit.app (four pages: **Fair value check** opens first, then **Value predictor**, **Data explorer** and **Estimate a value** at `/estimate`)
- **Graded model (iteration 1):** test R² **0.733**, scored once; typical error about 46%.
- **Upgrade (iteration 3):** trained on 2022–2025, tested once on 2026: typical error **25.2%**, R² **0.876** (copying last year's value: 33.3%).

The files are grouped from **most important (1)** to **least important (9)**. Someone new should read group 1 and open the app first, then follow the groups in order.

**New to the team? Open [`docs/TEAM_HANDBOOK.pdf`](docs/TEAM_HANDBOOK.pdf)**: the whole project in one PDF (story, definitions, every figure, app screenshots and all the code). Then keep [`docs/TEAM_BRIEFING.md`](docs/TEAM_BRIEFING.md) up to date.
All docs are listed in [`docs/README.md`](docs/README.md).

**The briefing ([`docs/TEAM_BRIEFING.md`](docs/TEAM_BRIEFING.md))** It is the whole story in one file: steps, errors and fixes, what made the model better, current status, a decision log and 30 key viva questions. Update it after every new step or decision.

**Visual walkthrough of every piece of code:** open [`docs/CODE_EXPLAINED.html`](docs/CODE_EXPLAINED.html) in a browser. It shows each piece of code with its explanation next to it. Its last section, **Viva prep**, has the numbers to know, 11 comparison tables (why each algorithm and method was chosen) and 94 practice questions with model answers.

---

## 1 · Read first: the whole story in 6 places

| File | What it is | Why it matters |
|---|---|---|
| [`README.md`](README.md) | project overview, results, how to run | the front page of the repo |
| [`docs/TEAM_HANDBOOK.pdf`](docs/TEAM_HANDBOOK.pdf) | **everything in one PDF** for the team | made by `docs/team_handbook/build_handbook.py` from the Markdown files, figures and code |
| [`report/REPORT.md`](report/REPORT.md) | **the final course report** (13 sections; §13 = upgrade; screenshots in `report/screenshots/`) | what gets graded; every number points to its source |
| [`report/project_report.pdf`](report/project_report.pdf) | **the whole-project report** in the layout of the reference notebook (29 pages): §01 data preparation (Task 1) → §02 features and split (Task 2) → §03 model selection and the single test (Task 3) → §04 ranges, calibration, SHAP and bias (Task 4) → §05 iteration 3, the app and the true vs predicted table (5.6) → §06 final checks → conclusion. Source: [`report/project_report.ipynb`](report/project_report.ipynb) (also `project_report.html`); its tables and 8 figures in `report/report_output/`; the PDF is rebuilt by `python report/build_pdf.py` | the whole project in one readable document; it only reads saved files, re-scores no test set, and its §6.1 proves that no data, model or guard file changed |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | one page on the model: use, data, scores, limits, fairness | the quickest summary of the model |
| the live app (link above) | the finished product | shows the model working |

## 2 · Our core work: the 4 course notebooks, in this order

| File | Course task | What happens inside |
|---|---|---|
| [`notebooks/task1_data_cleaning_eda.ipynb`](notebooks/task1_data_cleaning_eda.ipynb) | Task 1 | §00 setup → §01 data understanding (1.1–1.8) → §02 cleaning: keep 18,404 active players with a value, missing values with evidence, leak column proved and dropped, 8 impossible heights, duplicates, outliers (log target), **saved file verified, not overwritten** (2.5) → §03 EDA (3.1–3.5) → §04 conclusion and checklist. Figures and tables in `notebooks/outputs/task1/` |
| [`notebooks/task2_features_preprocessing.ipynb`](notebooks/task2_features_preprocessing.ipynb) | Task 2 | §00 setup → §01 26 features (age, contract, last-12-month form) → §02 the locked 80/20 split, **repeated and proved by its test fingerprint** (`guard.split` is not called again) → §03 preprocessing learned on train only (26 features → 133 columns) → §04 checks and **saved files verified, not overwritten** → §05 conclusion and checklist. Figures and tables in `notebooks/outputs/task2/` |
| [`notebooks/task3_model_comparison.ipynb`](notebooks/task3_model_comparison.ipynb) | Task 3 | 13 sections: setup → data checks → research table → shared pipeline and 5-fold CV → defaults (dummy, Ridge, Random Forest, HistGB) → tuning → diagnostics → selection (HistGB, criteria table) → error analysis → **the single test run** (R² 0.733, read from the frozen predictions) → feature importance → saved pipeline verified, inference → checklist. Figures and tables in `notebooks/outputs/task3/` |
| [`notebooks/task4_reliability_explainability.ipynb`](notebooks/task4_reliability_explainability.ipynb) | Task 4 | §00 setup → §01 80% ranges (3 methods; conformal chosen), calibration, **interval card verified** → §02 SHAP (global, dependence, waterfalls, worst misses), bias check by league and nationality, **app files verified** (2.8) → §03 conclusion and checklist. Figures and tables in `notebooks/outputs/task4/` |

## 3 · The product: the trained model and the app

| File | What it is | Why it matters |
|---|---|---|
| `models/task3_best_pipeline.joblib` | **the trained model**: preprocessing and HistGB in one file (0.6 MB) | everything that predicts loads this file |
| `models/task3_model_card.json` | settings, feature list, CV and test scores (machine-readable) | the app and the tests read it |
| `models/task4_interval_card.json` | the 80% range rule: q = 1.016 log → prediction ÷/× 2.76 | the range shown in the app |
| `models/app_schema.json` | input limits and category lists, taken from the training split | the app validates inputs with it (made by `scripts/build_app_schema.py`) |
| [`app/streamlit_app.py`](app/streamlit_app.py) | the app's entry point: a top bar with four pages; opens on Fair value check | the file Streamlit Cloud runs |
| [`app/app_pages/estimate.py`](app/app_pages/estimate.py) | page **Estimate a value** (iteration-1 model): tab 1 makes an estimate, tab 2 explains how the model works | the original user interface |
| [`app/app_pages/fair_value_check.py`](app/app_pages/fair_value_check.py) | page **Fair value check** (iteration-3 model): market board, player view, "Can you trust it?" | compares every 2026 Transfermarkt value with the model's value and 80% range |
| [`app/app_pages/value_predictor.py`](app/app_pages/value_predictor.py) | page **Value predictor** (iteration-3 model): what-if for a 2026 player, or a new player; logic in `src/predictor.py`, `src/feature_inputs.py`, `app/predictor_view.py` | shows how the model reacts to a change; hypothetical estimates only |
| [`app/app_pages/data_explorer.py`](app/app_pages/data_explorer.py) | page **Data explorer** (2022–2025 data): skewness, pairplot, PCA and groups; logic in `app/eda_view.py` | the interactive side of [`report/eda_report.html`](report/eda_report.html), built by `scripts/build_eda_report.py` |
| `app/ui_theme.py` · `league_flags.py` · `player_images.py` · `app/assets/players/` | shared dark design, league flags, 812 freely licensed player photos with credits | the look of every page |
| [`app/predictor.py`](app/predictor.py) | all logic of the estimate page: loading, validation, features, prediction, SHAP, plain-language reasons | kept outside Streamlit so it can be tested |
| [`app/fair_value.py`](app/fair_value.py) · [`app/fv_charts.py`](app/fv_charts.py) | logic and chart settings of the fair-value page | kept outside Streamlit so they can be tested |
| `models/fv_*.csv.gz` · `models/fv_base.json` | the fair-value page's data, written once by [`scripts/build_fair_value_data.py`](scripts/build_fair_value_data.py) from the saved 2026 predictions | this page needs no model and never re-scores the test |
| `.streamlit/config.toml` | the app's dark theme (local Barlow and flag fonts) | look and feel of every page |
| `app/requirements.txt` · `packages.txt` | pinned libraries, and the system library LightGBM needs, for Streamlit Cloud | the live app installs exactly these |

## 4 · The upgrade: iterations 2 and 3 (after the graded work)

| File | What it is | Why it matters |
|---|---|---|
| [`docs/history/UPGRADE_PLAN.md`](docs/history/UPGRADE_PLAN.md) | weaknesses of the graded model and the experiments that found what helps (value history) | why an upgrade was started |
| [`ml_pipeline/iteration2/PIPELINE.md`](ml_pipeline/iteration2/PIPELINE.md) + `it2_*.py` + `figures/` | iteration 2: new inputs on 2026 data, 5-fold CV | **information only** (its CV included the old test players) |
| [`ml_pipeline/iteration3/PIPELINE.md`](ml_pipeline/iteration3/PIPELINE.md) + `it3_01…06_*.py` + `figures/` | iteration 3: yearly snapshots 2022–2026, forward-in-time folds, LightGBM, 2026 tested once | **the honest upgrade result** (25.2%, R² 0.876) |
| `ml_pipeline/iteration3/.guard_state.json` | the iteration-3 test lock (`test_touches = 1`) | ⚠️ never edit; never re-score 2026 |
| [`src/features_v2.py`](src/features_v2.py) · [`src/features_v3.py`](src/features_v3.py) · [`src/ranges_v3.py`](src/ranges_v3.py) | value history (≥ 365 days old), club strength, multi-year form; the iteration-3 80% range | the new inputs; tests check the 365-day rule |
| `models/it3_lightgbm.txt` · `it3_spread.txt` · `it3_test_predictions.csv` · `it3_test_results.json` | the iteration-3 model, its range model, the saved one-time 2026 predictions and scores | the app's Fair value check page is built from these |
| `models/it2_*.csv` · `models/it3_*.csv` · `models/upgrade_*.csv` | comparison, search, error and range tables | sources for report §13 |

## 5 · Proof: why the results can be trusted

| File | What it is | Why it matters |
|---|---|---|
| [`ml_pipeline/PIPELINE.md`](ml_pipeline/PIPELINE.md) | the 16-step record: results of each step, the problem contract, model rationale, dated gate approvals A–D, figure notes, the final-test log line, the monitoring plan | shows that every step was done in order and approved |
| `ml_pipeline/guard.py` | helper that splits the data, **locks the test set** (fingerprint) and refuses a second test run | the technical guarantee that the test set was used once |
| `ml_pipeline/.guard_state.json` | the lock itself: test fingerprint and `test_touches = 1` | ⚠️ **never edit or delete it; never run `guard.split` again** (that would reset the lock) |
| `ml_pipeline/data_profile.json` | an automatic profile of the raw data (types, missing values, leakage suspects) | the evidence for step 1 |
| `ml_pipeline/figures/*.png` | 11 key figures (missing values, target, correlations, split, model fit, error by league, intervals, calibration, SHAP, bias) | each one is explained in `PIPELINE.md` → Figures |
| [`src/`](src/) `config.py` · `data.py` · `features.py` · `train.py` · `evaluate.py` | the notebooks rewritten as clean Python modules | reproducible code; `evaluate.py` is the only code that reads the test set |
| [`scripts/run_all.py`](scripts/run_all.py) | rebuilds everything from the raw CSVs in about 100 s and proves the split is the frozen one | one command to reproduce the project |
| `tests/test_src.py` (7) · `test_predictor.py` (17) · `test_fair_value.py` (17) · `test_features_v2.py` (4) · `test_features_v3.py` (3) · `test_value_predictor.py`, `test_feature_inputs.py`, `test_predictor_view.py`, `test_eda.py`, `test_player_images.py`, `test_league_flags.py`, `test_ui_theme.py`, `test_model_files.py`, `test_test_lock.py` (85) | automatic checks (133): the modules reproduce the notebooks; the app logic and validation are right; the fair-value tables match the one-time 2026 test; the test set is never touched again | `pytest` → 48 pass |
| `.github/workflows/smoke-test.yml` | GitHub CI: installs the lock file, runs the smoke test and all tests (`pytest tests`) on every push | proves it works on a clean machine |
| [`scripts/smoke_test.py`](scripts/smoke_test.py) | quick check: libraries import and the data files load | first thing to run after installing |

## 6 · Data

| File | What it is |
|---|---|
| `data/players.csv` | **raw input**: 50,149 players × 26 columns (Transfermarkt, CC0) |
| `data/processed/players_task1_clean.csv` | Task 1 output: 18,404 players × 15 clean columns |
| `data/processed/task2_train.csv` · `task2_test.csv` | Task 2 output: the frozen 80/20 split (14,723 / 3,681), 26 features + target |
| `data/processed/task2_train_processed.csv` · `task2_test_processed.csv` | the same rows after preprocessing (133 columns), for inspection only |
| `data/appearances.csv` (+ `player_valuations`, `clubs`, `games`) | large tables, **not in git** (git-ignored). Download them as described in the README. Only `appearances.csv` is used (last-12-month form) |

## 7 · Supporting result tables (`models/`)

| File | Content |
|---|---|
| `task2_preprocessor.joblib` · `task2_feature_info.json` | the fitted Task 2 preprocessor and the feature list by type |
| `task3_cv_comparison.csv` | the model comparison table (CV R², gap, MAE, error %, time) |
| `../notebooks/outputs/task3/` | written by the Task 3 notebook: its 8 figures, `cv_comparison.csv` (same numbers as above), `research_summary.csv`, `selection_criteria.csv`, `permutation_importance.csv`, `run_summary.json` |
| `../notebooks/outputs/task1/`, `task2/`, `task4/` | written by the other three notebooks: their figures, small result tables (outliers, quality before/after, correlations, interval methods, calibration, worst misses…), `saved_file_checks.csv` (Tasks 2 and 4) and `run_summary.json`. They never write to `data/` or `models/` |
| `task3_test_predictions.csv` | predictions from the single test run (saved so it is never scored again) |
| `task4_shap_global.csv` · `task4_bias_by_league.csv` · `task4_bias_by_country.csv` | SHAP importance and the bias tables |
| `report_feature_ablation.csv` | report §5: profile only vs + match counts vs all 26 features (made by `scripts/feature_ablation.py`) |
| `src_cv_results.csv` | the same CV table produced by `src/train.py` (matches the notebook) |

## 8 · Project management and setup

| File | What it is |
|---|---|
| [`WHAT_WE_CHANGED.md`](WHAT_WE_CHANGED.md) | every change we made, with date, reason and owner; answers "what did *you* do?" in the viva |
| `docs/CODE_EXPLAINED.html` · `docs/code_explainer/` | the code-explainer page and its builder (`python docs/code_explainer/build.py` rebuilds it after code changes) |
| `docs/README.md` | index of every document, by reader |
| `docs/history/BASELINE_RUN.md` | day 1: the original project re-run unchanged (its numbers reproduce) |
| `docs/history/PROJECT_PLAN.md` | the team plan, schedule and viva questions (written before the work, so some paths are old) |
| `CONTRIBUTING.md`, `.github/` templates | team rules: branches, commit style, PR checklist |
| `requirements.txt` · `requirements-lock.txt` | short library list · exact tested versions (CI installs this one) |
| `LICENSE` | MIT; the original notice is kept and our modifications line added |
| `.gitignore` · `.gitattributes` | what git skips (large data, `.venv`) · line-ending rules |

## 9 · `original_project/`: the project we built on (reference only)

The original 8 notebooks, its cleaned data, its downloaded model, its Flask front end, README and pip freeze.
**Not used by anything we run.** Kept for credit and for the before/after comparison.
See [`original_project/README.md`](original_project/README.md).

---

## How the files connect

```
data/players.csv + data/appearances.csv
   │  task1 notebook / src/data.py           (scope, clean)
   ▼
data/processed/players_task1_clean.csv
   │  task2 notebook / src/features.py       (26 features, locked 80/20 split)
   ▼
data/processed/task2_train.csv | task2_test.csv (locked by ml_pipeline/guard.py)
   │  task3 notebook / src/train.py          (CV on train only, pick HistGB)
   ▼
models/task3_best_pipeline.joblib ──► task3 / src/evaluate.py: test once → R² 0.733
   │  task4 notebook                         (OOF ranges + SHAP + bias)
   ▼
models/task4_interval_card.json + models/app_schema.json
   │
   ▼
app/predictor.py + app/app_pages/estimate.py ──┐
models/it3_lightgbm.txt + value_predictor.py ──┤
models/eda_* + data_explorer.py ───────────────┤
models/fv_* (iteration 3) + fair_value_check.py ─┴► app/streamlit_app.py ──► https://football-player-value-ml.streamlit.app
```

## Sending this project to someone

- **Best:** send the GitHub link https://github.com/aaaah969/football-player-value-ml. They get everything except the large tables and `.venv`.
- **As a zip:** zip the `project-B-ml` folder **without** `.venv/` (about 1 GB, rebuilt by the install step) and without `data/raw_download/`.
- **To run it:**
  ```powershell
  py -3.11 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
  .\.venv\Scripts\python.exe scripts\smoke_test.py
  .\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
  ```
  `scripts/run_all.py` also needs `data/appearances.csv` (see README → "Get the large tables").
