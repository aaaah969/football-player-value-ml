# What we changed – Project B (Machine Learning)

Base project: [Anubhav1989/football-player-market-value-prediction](https://github.com/Anubhav1989/football-player-market-value-prediction) (MIT), cloned at commit `2d600bb` (2026-11-13).

**Rule:** every edit to this repo gets one row, added in the same commit as the edit. Newest at the bottom.
- **Who:** the team member responsible.
- **Why:** the reason, i.e. the requirement it serves (B1–B9) or the problem it fixes.
- This log feeds section 11 of `report/REPORT.md` and answers the viva question "What did YOU change?"

| Date | File | Change | Why | Who |
|---|---|---|---|---|
| 2026-12-02 | `requirements.txt` → `requirements-original-freeze.txt` | Kept the original 100-package pip freeze as a backup | Preserve the original for reference | _setup (AI-assisted), reviewed by …_ |
| 2026-12-02 | `requirements.txt` (new) | Short, readable dependency list incl. shap, streamlit, statsmodels (to be pinned after first install) | Original freeze lacked shap/flask and included Jupyter internals (B9 environment file) | _setup (AI-assisted), reviewed by …_ |
| 2026-12-02 | `scripts/smoke_test.py` (new) | Checks library imports, data files and expected columns; does not load the downloaded pickle | Verify environment safely; `best_model.joblib` came from the internet and was saved with sklearn 1.9.1 | _setup (AI-assisted), reviewed by …_ |
| 2026-12-02 | `data/raw_download/` (new, not committed) | appearances, player_valuations, clubs, games (`.csv.gz`) from the dataset author's public mirror (transfermarkt-datasets, snapshot 2026-09-05) | `appearances.csv` is needed by notebook 05 and is not in the repo; the other tables are for new features (B4) | _…_ |
| 2026-12-02 | `report/REPORT.md` (new) | Report skeleton with all required sections | B9 written workflow / report | _…_ |
| 2026-12-02 | `WHAT_WE_CHANGED.md` (new) | This log | Track our own contributions | _…_ |
| 2026-12-02 | `.gitignore` | Added `data/raw_download/`, `data/player_valuations.csv`, `data/clubs.csv`, `data/games.csv` | Keep large downloaded data (≈255 MB unpacked) out of git; re-download steps go in the README | _…_ |
| 2026-12-02 | git remotes | Team repo `aaaah969/football-player-value-ml` (public) is `origin`; original repo kept as `upstream` | Our own versioned copy, with original history and credit preserved | _…_ |
| 2026-12-02 | `docs/PROJECT_PLAN.md` (new) | Team plan for both projects: repo choice, gap analysis, 10-day schedule, viva questions | Shared roadmap; one source of truth for the team | _…_ |
| 2026-12-02 | `README.md` (rewritten); original moved to `docs/ORIGINAL_README.md` | New README: overview, success criteria, feature status, pipeline diagram, structure, quick start, data download, credits | B9: organised submission with provenance; original kept for credit (its "run app.py" instructions referred to a missing file) | _…_ |
| 2026-12-02 | `CONTRIBUTING.md`, `.github/` templates (PR, task, bug) | Team workflow: branches, Conventional Commits, PR review, change-log and test-set rules | Organised teamwork; every change traceable for the viva | _…_ |
| 2026-12-02 | `.github/workflows/smoke-test.yml` (new) | CI: installs requirements and runs `scripts/smoke_test.py` on every push/PR | Proof the environment installs on a clean machine (B9) | _…_ |
| 2026-12-02 | `.gitattributes` | Normalise line endings | Avoid CRLF/LF noise in diffs | _…_ |
| 2026-12-02 | `LICENSE` | Added a modifications copyright line; original notice kept | MIT requires keeping the original notice | _…_ |
| 2026-12-02 | `requirements-lock.txt` (new) | Exact versions from a working local install (`pip freeze`): scikit-learn 1.9.1, shap 0.51.0, streamlit 1.68.0, pandas 3.1.2 … | B9 environment file; smoke test passes locally including `appearances.csv` | _setup (AI-assisted), reviewed by …_ |
| 2026-12-02 | `WHAT_WE_CHANGED.md`, `docs/PROJECT_PLAN.md` | Repo visibility corrected from "private" to "public" | Team decided to keep the repos public; docs must match GitHub | _…_ |
| 2026-12-02 | `notebooks/*.ipynb` (8), `scripts/smoke_test.py`, `templates/index.html` | Added explanation comments (`# >>` lines) to the first cell header and key cells of each notebook; outputs kept. No code changed | Every team member can explain any notebook in the viva; marks leakage and test-set reuse we will fix (B-M1 to B-M6) | _setup (AI-assisted), reviewed by …_ |
| 2026-12-03 | `docs/BASELINE_RUN.md` (new) | Day 1 run of original notebooks 01–08: every published number reproduces (tuned R² 0.736, MAE €1,417,827); test-set reuse and unused `red` column noted; team checklist | "Before" numbers for the report; proves we can retrain instead of loading the downloaded pickle | _…_ |
| 2026-12-04 | `notebooks/task1_data_cleaning_eda.ipynb` (new), `data/processed/players_task1_clean.csv` | Course Task 1: data understanding, documented cleaning (8 impossible heights → NaN, caps/league flags, leak column dropped, 0 duplicates), outlier comparison (keep + log1p), full EDA with VIF and written findings | B1–B3; height imputation moved out of cleaning so it can be fitted on train only (the original imputed on all rows) | _…_ |
| 2026-12-04 | `ml_pipeline/` (new): `PIPELINE.md`, `data_profile.json`, `figures/`, `guard.py` | Pipeline record with problem contract and dated gate approvals (Gate A approved 2026-12-04); guard library splits data and locks the test set to one use | Proves to the examiner that the test set was used once and every step was approved in order | _…_ |
| 2026-12-04 | `notebooks/task2_features_preprocessing.ipynb` (new), `data/processed/task2_*.csv`, `models/task2_preprocessor.joblib`, `models/task2_feature_info.json` | Course Task 2: 26 leak-free features (age², contract flags, last-12-month form, minutes share), 80/20 split via `guard.split` with the test set locked, preprocessing learned on train only (median impute, scaling, one-hot with rare countries grouped → 133 columns) | B4; the original imputed height on all rows and reused the test set; Gate B approved 2026-12-04 | _…_ |
| 2026-12-04 | `notebooks/task3_model_comparison.ipynb` (new), `models/task3_*` | Course Task 3: research table, Ridge / RandomForest / HistGB pipelines with defaults → 5-fold CV → Grid/RandomizedSearchCV, comparison table, error analysis, test set used once via `guard.final_test` (R² 0.733, median APE 46.4%), saved pipeline + model card + reload check | B5, B6, B9; the original reused the test set across notebooks and had no saved pipeline that includes preprocessing; Gate C approved 2026-12-04 | _…_ |
| 2026-12-04 | `notebooks/task4_reliability_explainability.ipynb` (new), `models/task4_interval_card.json`, `models/task4_shap_global.csv`, `models/task4_bias_by_*.csv`, 4 figures `13_*` | Plan items B-M4 + B-M5: 80% prediction intervals (quantile, conformal and CQR compared out-of-fold; conformal chosen: 80.0% coverage, 73-84% per value band), calibration plot, SHAP global/dependence/local (waterfalls, 10 worst misses) with one-hot columns grouped back to 26 features, domain comparison table, bias check by league and nationality | The original had no uncertainty, no XAI and no bias check (gaps B6/B7). The test set was not used again: everything is out-of-fold on train | _…_ |
| 2026-12-04 | `app/streamlit_app.py`, `app/predictor.py`, `scripts/build_app_schema.py`, `models/app_schema.json`, `tests/test_predictor.py` (all new) | Plan item B-M6: Streamlit app. Pick an existing player (search, real value, train/test label) or a what-if player; validation (ranges, sub-position vs position, minutes vs games, cards, caps); estimate + 80% conformal range + SHAP pushes in plain words; model tab with metrics, SHAP, CV table, bias by league and limits. Input limits/options come from the training split only. 17 pytest tests, including a check that the app rebuilds the stored Task 2 features exactly | The original promised an `app.py` that did not exist (gap B8). Logic is kept outside Streamlit so it can be tested | _…_ |
| | | | | |

## Notes to resolve
- The repo's `players.csv` comes from the Kaggle snapshot (current to July 2026); the downloaded tables are a 2026-09-05 snapshot. Our features use only dates ≤ 2026-06-12, so the later rows are filtered out, but this must be stated in the report (section 2).

## Environment changes outside the repo (not committed)
| Date | What | Why |
|---|---|---|
| 2026-12-02 | `.venv` with Python 3.11 | Isolated, reproducible environment |
| 2026-12-02 | Installed `requirements.txt` into `.venv` (`pip check`: no broken requirements) | Local runs, notebooks and app |
