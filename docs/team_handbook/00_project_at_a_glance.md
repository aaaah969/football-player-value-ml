# Project at a glance

**Football Player Market Value (ML).** We predict a football player's Transfermarkt market value in euros from public data,
give an honest **80% range** around every estimate, explain each estimate in plain words (SHAP), and show it all in a live
Streamlit app.

| | |
|---|---|
| Live app | https://football-player-value-ml.streamlit.app (four pages: **Fair value check** opens first, **Value predictor**, **Data explorer**, **Estimate a value** at `/estimate`) |
| Repository | https://github.com/aaaah969/football-player-value-ml (public, MIT licence) |
| Data | Transfermarkt via Kaggle `davidcariboo/player-scores` (CC0), snapshot up to 2026-06-12 |
| Base project | `Anubhav1989/football-player-market-value-prediction` (MIT), credited; its files are in `original_project/` |
| State on 2026-12-22 | complete and live; both models in the app; all pipeline gates approved; each test set scored once |

## The two models in one table

| | **Iteration 1 – the graded model** | **Iteration 3 – the honest upgrade** |
|---|---|---|
| Question | What is this player worth on 12 June 2026? | What is this player worth on 12 June of a year, using only what was known then? |
| Rows | 18,404 active players (one row each) | yearly snapshots 2022–2026: 116,296 player-rows |
| Split | random 80/20: 14,723 train / 3,681 test (locked) | by time: develop on 2022–2025 (96,932 rows), test = all of 2026 (19,364 players, locked) |
| Validation | 5-fold cross-validation on train | 2 forward folds: 2022–23 → 2024, 2022–24 → 2025 |
| Inputs | 26 features: profile, contract, caps, last-12-month form | 41 features: value history (≥ 1 year old), match form (12 months and multi-year), minutes by competition, club strength, profile. **No caps or contract** (stored only as of 2026) |
| Model | HistGradientBoosting (scikit-learn), tuned | LightGBM (absolute-error loss, 1,000 trees, 127 leaves) |
| Test result (once) | **R² 0.733**, median error **46.4%**, MAE €1.37M | **R² 0.876**, median error **25.2%** (copy last year's value: 33.3%, R² 0.737) |
| 80% range | conformal: prediction ÷/× 2.76; 80.0% out-of-fold | per player type × league; **78.7%** on the 2026 test |
| In the app | page **Estimate a value** (any existing or invented player) | pages **Fair value check** (all 2026 players, saved predictions) and **Value predictor** (what-if and new players) |

## Definitions and dimensions

| Dimension | Definition in this project |
|---|---|
| **Task type** | supervised **regression**: the answer is a number (euros) |
| **Target** | `market_value_in_eur`, modelled as `log1p(value)` (skew 8.1 → 0.41) and turned back with `expm1` |
| **Prediction unit** | one player at one reference date |
| **Reference date** | iteration 1: 2026-06-12. Iteration 3: 12 June of 2022, 2023, 2024, 2025 and 2026 (a *snapshot*). Inputs may only use information known on that date |
| **Population** | iteration 1: active players (last season 2025) with a market value. Iteration 3: every player with a valuation in the 365 days before the snapshot date |
| **Value history rule** | a past value may be used only if it is dated **at least 365 days** before the reference date (a value dated on the date *is* the answer: R² 0.999). A test enforces it |
| **Main metric** | **median absolute % error** in euros (what a scout understands; not dragged by a few huge misses) |
| **Other metrics** | R² on the log scale (share of variation explained), MAE, 80% range coverage (overall, per player type, per league) |
| **Baselines** | median dummy; Ridge regression; in iteration 3 also **copy last year's value** (the bar any value-history model must beat) |
| **Leakage** | the model sees information it would not have in real use. Removed: `highest_market_value_in_eur`, test rows in any fitting, recent values, caps and contract in past snapshots |
| **Test-set lock** | `ml_pipeline/guard.py` freezes a fingerprint of the test rows and counts every scoring in `.guard_state.json`; a second scoring is refused |
| **80% range** | an interval that should contain the real value for 8 in 10 players; sized from real past errors (conformal method) |
| **Verdict** (app) | where Transfermarkt's value sits against the model's 80% range: **below**, **within** or **above** |
| **Fair value** (app) | the model's estimate of what a player's data says he is worth |
| **SHAP** | a fair split of one prediction into each input's push; shown as multipliers (×1.50 = +50%) |
| **Pipeline and gates** | 16 steps in a fixed order with 4 approval gates (A: problem defined, B: data and features ready, C: model chosen, D: wrap-up). No training before Gate B; the test set only at step 14 |

## Key numbers to remember

| Number | Meaning |
|---|---|
| 50,149 → 18,404 | players in `players.csv` → active players with a value (iteration 1) |
| 26 → 133 | iteration-1 features → columns after preprocessing |
| 0.726 / 0.733 | iteration-1 CV R² / test R² (no overfitting) |
| 46.4% | iteration-1 median error on its test (goal ≤ 40% not met) |
| 2.76 | iteration-1 range factor: prediction ÷/× 2.76 |
| 41 | iteration-3 features |
| 25.2% / 0.876 | iteration-3 median error / R² on the 2026 test |
| 33.3% | copy-last-year baseline on 2026 |
| 78.7% | iteration-3 80% range coverage on 2026 |
| 48 | automatic tests (run by CI on every push) |

## How to read this handbook

1. **This chapter** and the **diagrams** give the whole picture in a few pages.
2. **Team briefing:** the story, how each step was done, errors and fixes, the decision log and the viva questions.
3. **Figures:** every figure of the three pipeline iterations, of the four course notebooks and of the project report, each with its one-line explanation.
4. **The app:** screenshots of all four pages.
5. **Documents:** the README, the file guide, the final report, the text of the project report (`report/project_report.pdf`), the model card, the pipeline records, the change log and the upgrade plan, in full.
6. **Code:** every Python file of the project and the code cells of the four course notebooks and of the project report, with line numbers.

The handbook is rebuilt from the repository by `python docs/team_handbook/build_handbook.py`, so it always matches the files.
