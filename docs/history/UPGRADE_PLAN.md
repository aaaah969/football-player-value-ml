# Upgrade plan – weaknesses and how to make the model better

Written 2026-12-05. Nothing here changes the model, the app or the locked test set.
All new numbers come from **5-fold CV on the training split only** (14,723 players, same folds as `src/train.py`).
The test set (`data/processed/task2_test.csv`) was **not read**. `test_touches` is still 1.

- Script: [`scripts/upgrade_experiments.py`](../../scripts/upgrade_experiments.py) (about 4 min)
- Results: [`models/upgrade_experiments.csv`](../../models/upgrade_experiments.csv), [`models/upgrade_by_group.csv`](../../models/upgrade_by_group.csv)

## Short answer

- The model is not the problem. The **inputs** are.
- Tuning gave +0.004 R². Turning off early stopping gave +0.001. A second model type will not fix this.
- **Last year's market value** is the missing input. Adding it lifts CV R² from **0.726 → 0.876** and cuts the median error from **47.8% → 27.2%**.
- All new features together: CV R² **0.885–0.887**, median error **26%**. The 40% goal would be met (on CV).
- To prove it, we need a **new locked test**. The old test set was used once and stays closed. See the end of this file.

---

## Part 1 – Weaknesses

Each line: what, evidence (number + file), impact.

### 1. Data

| # | Weakness | Evidence | Impact |
|---|---|---|---|
| D1 | **Match data is missing for whole leagues.** `appearances.csv` covers mainly European leagues. | 55% of train players have no games (`task2_train.csv`, `has_recent_games`). Share with games: COL1 0.7%, JAP1 1.2%, AUS1 2%, ARG1 4%, MEX1 6%, MLS1 6%, BRA1 16% vs ES1 92%, UKR1 95%. | High. For these players the 12-month form features are all 0. Baseline OOF R² is **0.50 without match data vs 0.78 with** (`upgrade_by_group.csv`). "No match data" is really "South America / Asia / MLS". |
| D2 | **Three big tables are downloaded but unused.** | `player_valuations.csv` (656k rows), `games.csv`, `clubs.csv` sit in `data/`. Only `appearances.csv` is used (`START_HERE.md` §5). | High. They hold value history and club strength (see Part 2). |
| D3 | **One snapshot only.** One row per player, one date. | `PIPELINE.md` step 1: "no time or group structure". | Medium. We cannot test how the model does on a future date. |
| D4 | **Some labels look wrong.** | Kurt Zouma €25M in the Romanian league, predicted €0.39M (`REPORT.md` §7). Minimum-value players (€10–25k) in ARG/BRA predicted €0.4–1M. | Medium. Big log errors drag R² down. No data-quality filter exists. |
| D5 | **Appearances snapshot is newer than players.csv** (2026-09-05 vs ref 2026-06-12). | `PIPELINE.md` Gate D, open items. | Low. Code filters dates ≤ ref date. Must stay that way in any new feature. |

### 2. Features

| # | Weakness | Evidence | Impact |
|---|---|---|---|
| F1 | **No value history.** No previous market value, no trend. | Adding it: CV R² +0.151 (row B, `upgrade_experiments.csv`). | Very high. This is the main reason the 40% goal failed. |
| F2 | **Only 12 months of form.** A player injured last season looks like a nobody. | Year-2 form + career totals: +0.022 R² (row C). | Medium. |
| F3 | **No club strength.** League is a feature, but a top club and a bottom club in the same league look the same. | Club results + teammates' value 1 year ago: +0.043 R² (row E). | Medium–high. |
| F4 | **No competition mix.** Minutes in Champions League or national team count the same as league minutes. | Minutes by competition type: +0.008 R² (row D). | Low. |
| F5 | **No potential, fame, injury, youth-team data.** Not in this dataset. | Young players: OOF R² 0.64, error 61% (`upgrade_by_group.csv`). Ronaldo €2.3M vs €10M (`MODEL_CARD.md`). | Medium. Value history fixes part of it. The rest needs new data. |
| F6 | **Dead features.** | SHAP share 0.00%: `age_sq`, `red`, `has_recent_games`; 0.03% `contract_expiring_12m` (`task4_shap_global.csv`). | Low. Harmless for trees, but noise in the app and the report. |

### 3. Target and metric

| # | Weakness | Evidence | Impact |
|---|---|---|---|
| T1 | **The model is trained on squared error in log space, but judged on median % error.** | R² goal met, 40% goal missed (`task3_model_card.json`). Absolute-error loss gives the lowest median error (25.3%, row J) but lower R². | Medium. Pick one headline metric and train for it. |
| T2 | **Predictions are pulled to the middle.** | Stars under-valued (Mbappé €141M vs €180M), cheap players over-valued (`REPORT.md` §7). | Medium. Typical for log-target boosting with weak inputs. Better inputs shrink it (R² 0.89). |
| T3 | **`expm1(prediction)` is a median, not a mean, in euros.** | Log-target re-transform. MAE € (1.37M) is dominated by stars. | Low. Say it in the report; or add a smearing correction if euros sums matter. |
| T4 | **The target is a crowd estimate, not a price.** | `MODEL_CARD.md` intended use. | Low. Already stated. Keep stating it. |

### 4. Validation and split

| # | Weakness | Evidence | Impact |
|---|---|---|---|
| V1 | **No temporal holdout.** Train and test are the same date. Real use is predicting a later snapshot. | Random split, seed 42 (`.guard_state.json`, `"split": "random"`). Plan B-S2 never done (`PIPELINE.md`). | Medium. CV and test may be optimistic for real future use. |
| V2 | **The test set is used up.** Any upgrade needs a new test. | `test_touches` = 1. | Blocks proof of any upgrade. |
| V3 | **Tuning and model choice used the same 5 folds.** | `src/train.py`: `RandomizedSearchCV(cv=CV)` and `cv_score` share `CV`. | Low (std 0.005; test 0.733 ≥ CV 0.726). Use nested CV or a fixed dev fold next time. |
| V4 | **Coverage of the 80% range was never checked on test.** | `MODEL_CARD.md`: "not measured (the test set stays locked)". | Low–medium. |

### 5. Model

| # | Weakness | Evidence | Impact |
|---|---|---|---|
| M1 | **Tuning hardly helped.** | +0.002 HistGB, +0.004 RF, +0.000 Ridge (`task3_cv_comparison.csv`). | Shows the limit is the data, not the settings. |
| M2 | **Early stopping silently cut training.** `max_iter=800` was tuned, but the saved model stopped at **157 trees**, and held back 10% of training rows as its own validation set. | `models/task3_best_pipeline.joblib`: `n_iter_=157`, `early_stopping='auto'`, `validation_fraction=0.1`. | Low. Turning it off (lr 0.03, 1500 trees): +0.001 on old features (row I), +0.002 on new ones (row H). Mostly a reporting issue: "800 trees" is not true. |
| M3 | **Only scikit-learn models tried.** LightGBM / CatBoost not installed. | `.venv` check. | Low. Expected gain ≤ 0.005 R², based on M1. |
| M4 | **One global model for all leagues.** | ARG1 OOF R² 0.29 (`upgrade_by_group.csv`). | Medium. But a separate model for "no match data" did worse (see Part 2, row S). |

### 6. Intervals and fairness

| # | Weakness | Evidence | Impact |
|---|---|---|---|
| I1 | **One fixed width for everyone** (÷/× 2.76). | `task4_interval_card.json`, q = 1.016. | Medium. Too wide for Premier League, too narrow for Argentina. |
| I2 | **Range coverage is unfair by group.** | ARG1 63.2%, Argentine players 67.7%, USA 68.8%, Ghana 67.8%, Senegal 69.6% vs 80% promised (`task4_bias_by_*.csv`). €2–10M band 72.9%. | Medium. The promise "80% of the time" is false for these groups. |
| I3 | **Signed bias by league up to +15% / −11%.** | PO1 +15.1%, RU1 +12.2%, MEX1 −11.3% (`task4_bias_by_league.csv`). | Low (inside ±20% line). |

### 7. App and engineering

| # | Weakness | Evidence | Impact |
|---|---|---|---|
| A1 | **The app only knows the 26 inputs.** Adding value history means a new input (or a player lookup). | `app/predictor.py`, `models/app_schema.json`. | Needed for any upgrade. |
| A2 | **Python version mismatch in docs.** | `app/requirements.txt` says Python 3.11; `PIPELINE.md` step 15 says Streamlit Cloud runs 3.12. Model pickled on 3.11.9 / sklearn 1.9.1. | Low–medium. Pickle load can break on a library bump. |
| A3 | **Every push to `main` redeploys the live app.** | Background brief. | Risk: an experiment on `main` changes the live app. Work on a branch. |
| A4 | **Monitoring is a plan, not code.** | `PIPELINE.md` step 16. | Low for a course; medium for real use. |
| A5 | **Rebuild needs large git-ignored CSVs.** | `.gitignore`, README. | Low. CI runs only the smoke test and unit tests. |

### 8. Reporting

| # | Weakness | Evidence | Impact |
|---|---|---|---|
| R1 | "No time or group structure" is too strong. The data has value history over time and players grouped in clubs. | `PIPELINE.md` step 1, `REPORT.md`. | Low. Rephrase: "one row per player at one date". |
| R2 | "max_iter 800" in the model card hides the 157-tree early stop. | M2. | Low. One line fix. |
| R3 | The "no match data" weakness is described as a player issue; it is a **data coverage** issue by league. | D1. | Low. Better explanation in the viva. |
| R4 | SHAP on a 3,000-player sample only. | `MODEL_CARD.md`. | Very low. |

---

## Part 2 – Experiments (train split, 5-fold CV, HistGB with the tuned settings)

| Row | Change | CV R² | Median error | Gain vs A |
|---|---|---|---|---|
| A | Baseline (26 features, current model) | 0.726 ± 0.005 | 47.8% | – |
| B | + previous value (last valuation ≤ 2025-06-12), its age, peak so far, value 1 year earlier, trend | **0.876** ± 0.005 | **27.2%** | +0.151 |
| C | + year-2 form (2024-06-12 → 2025-06-12) + career games/minutes/years | 0.747 ± 0.004 | 45.5% | +0.022 |
| D | + minutes by competition type in last 12 months (league, cup, intl cup, national team) | 0.733 ± 0.005 | 46.7% | +0.008 |
| E | + club strength: points/game, goal diff/game, last league position (12 months), teammates' mean value 1 year ago (self excluded) | 0.769 ± 0.003 | 41.8% | +0.043 |
| F | **All of B+C+D+E** | **0.885** ± 0.005 | **26.4%** | +0.160 |
| G | F + target encoding for league and country (in-fold) | 0.884 ± 0.005 | 26.6% | +0.158 (no help) |
| H | F + no early stopping, learning rate 0.03, 1500 trees | **0.887** ± 0.004 | 25.9% | +0.161 |
| I | A + no early stopping, learning rate 0.03, 1500 trees | 0.727 ± 0.006 | 47.6% | +0.001 |
| J | F + absolute-error loss | 0.878 ± 0.007 | **25.3%** | +0.152 |
| X | **Leak check, forbidden:** last valuation ≤ 2026-06-12 | 0.999 | 0.1% | – |

Sanity checks:
- **Row X proves the leak risk is real.** The last valuation on or before the reference date *is* the target. Any value-history feature must use a cut-off well before the snapshot. We used ≤ ref − 365 days.
- **Row B is believable.** Simply copying last year's value (no model) gives R² 0.79 and 33% median error on the 92.5% of players who have one. The model adds +0.09 R² on top. That is a normal "value is sticky" effect, not a leak.
- Club strength does **not** use `clubs.total_market_value` (it contains the player's own value).

By group (OOF, `upgrade_by_group.csv`):

| Group | Players | Baseline R² / error | All new features (F) R² / error |
|---|---|---|---|
| All | 14,723 | 0.726 / 47.8% | 0.885 / 26.4% |
| No match data | 8,099 | 0.496 / 49.8% | 0.775 / 29.0% |
| With match data | 6,624 | 0.777 / 45.6% | 0.917 / 23.5% |
| No previous value | 1,106 | 0.405 / 62.6% | 0.497 / 55.3% |
| Age < 21 | 1,752 | 0.640 / 60.9% | 0.758 / 49.0% |
| ARG1 | 718 | 0.290 / 64.5% | 0.698 / 38.5% |

- A **separate model for players without match data** did worse: R² 0.760 vs 0.775 on that group (row S in `upgrade_by_group.csv`). Rejected.
- The new weak spot is players with **no value history** (7.5%): mostly brand-new young players. Error 55%.

---

## Part 3 – Ranked upgrade plan

| Rank | What to add or change | Expected gain | Effort | Risk |
|---|---|---|---|---|
| 1 | **Previous market value + trend** from `player_valuations.csv`, only dates ≤ ref − 365 days. Add `has_prev_value` and "days old". | +0.15 R², error 48% → 27% (measured) | Low (1 function) | **Leakage** if the cut-off moves closer to the snapshot (row X). Lock the cut-off in `config.py` and add a test that fails if any valuation date > cut-off. Changes the problem: the model now "updates last year's value". The app needs a new input. |
| 2 | **Club strength**: last-12-month points/game, goal diff, league position from `games.csv`; teammates' mean value 1 year ago (self excluded). | +0.04 alone (measured). Ranks 2–4 together add +0.009 on top of rank 1 (row F − row B) | Low–medium | Do **not** use club total value. Club changes in the summer window: use the club on the ref date. |
| 3 | **Multi-year form**: year-2 games/minutes/goals, career games/minutes, years since first game. | +0.02 alone (measured) | Low | Use dates ≤ ref date only. |
| 4 | **Minutes by competition type** (league / cup / intl cup / national team). | +0.008 (measured) | Low | Few national-team games in the data (742 games). |
| 5 | **Turn off early stopping**, lower learning rate (0.03), more trees; report the real tree count. | +0.002 (measured) | Very low | Slower fit (~3×). Re-tune with a fixed dev fold. |
| 6 | **Choose the loss for the headline metric.** If median % error is the goal, try `loss="absolute_error"` or a quantile-0.5 loss. | Error 26.4% → 25.3% (measured), R² −0.007 | Very low | Trade-off between R² and % error. Decide at Gate A. |
| 7 | **Adaptive intervals**: recompute q for the new model; use Mondrian conformal (q per league group or per value band) or normalised conformal (scale by a predicted spread). | Fixes ARG1 63% → ~80% coverage | Medium | Small groups give noisy q. Group leagues by region. |
| 8 | **Label clean-up**: flag big jumps vs previous value (e.g. Zouma) and €10–25k minimum values; check them by hand or down-weight. | Unknown, small R² gain | Medium | Removing hard cases can look like cheating. Keep them in test; only clean train. |
| 9 | **Better match coverage** for South America / Asia / MLS (another data source). | Large for those leagues | High | New data licence and merging work. Out of scope for this course. |
| 10 | Monotonic constraints (e.g. value ↑ with previous value, contract months). | ~0 accuracy; more trust | Low | Can cost a little R². |
| – | **Not worth it (measured or expected tiny):** target / CatBoost-style encoding (−0.002, row G), separate no-match model (−0.015 on that group), LightGBM / CatBoost / stacking (expected ≤ +0.005; tuning already showed the ceiling), age × league interaction columns (trees already learn interactions). | | | |

**Recommended package:** ranks 1–5 together (row H): CV R² ≈ 0.887, median error ≈ 26%. Then rank 7 for fair intervals.

---

## Part 4 – Pipeline: which gates this reopens

This is a **new pipeline iteration**, not a patch.

- **Gate A (problem contract) reopens.** New inputs (value history, club results), maybe a new headline metric (median % error). The contract's "not available" list must add: "any valuation after ref − 365 days" and "club total value".
- **Gate B reopens.** Steps 5–8 change: new data engineering, new features, new preprocessing. New model rationale.
- **Gate C reopens.** Steps 9–12: new baselines. The new trivial baseline to beat is **"copy last year's value"** (R² 0.79, error 33%), not the median dummy.
- **Gate D reopens.** New error analysis, new final test, new interval q, new app schema, new model card and report sections.

## Part 5 – New locked test (needs your OK before anything is done)

The old test set stays closed. Options:

1. **Fresh future snapshot (best).** Freeze the new model now. When a newer Transfermarkt release is out (values after 2026-06-12), score the model once on those new values. Truly unseen; tests real use. Needs a new data download and waiting.
2. **Temporal holdout inside current data.** Build the same features at an earlier date (ref 2025-06-12, value history ≤ 2024-06-12, target = value on 2025-06-12 from `player_valuations.csv`). Train on that 2025 snapshot; test once on the 2026 snapshot. Tests "train on the past, predict the next year". Problem: the 2026 targets of the 14,723 train players were already used in CV here, so the test must use only the 3,681 old test players, which means a **second look at their labels** under a new guard record. Needs your explicit approval.
3. **New random split.** Not recommended: all 2026 labels have now been seen in one way or another.

Until one option is approved, the upgraded model can only be reported with CV numbers, clearly marked "CV only".

### Decision (2026-12-05): option 2, temporal holdout

The user first chose option 1. It was dropped the same day because **no newer data exists**: the source project ([dcaribou/transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets)) says updates are paused, with no restart date. Its valuations stop at 2026-06-12, and the mirror's newest files are still dated 2026-09-05. The user then approved option 2 (temporal holdout) and the second look at the old test labels. This is recorded as an override in `ml_pipeline/PIPELINE.md`.

Steps, in this order:

1. **Training snapshot (2025).** Build the features at ref date T1 = 2025-06-12:
   - match form from the 365 days before T1
   - previous value dated ≤ 2024-06-12
   - club strength from results before T1
   - target: the last valuation dated ≤ T1

   **Leave out the 3,681 old test players** (their IDs come from the frozen split), so the model never sees them in training. All model choices and tuning use 5-fold CV on this 2025 snapshot only.
2. **Freeze before looking.** Save the final pipeline, its feature code and its settings. Write a SHA-256 hash of the model file and the exact test rules into `ml_pipeline/PIPELINE.md` ("Test B protocol"). Nothing changes after that.
3. **Test B rules (written before scoring):**
   - Population: the 3,681 old test players, at ref date T2 = 2026-06-12.
   - Inputs are built with the same code at T2: form in the 365 days before T2, previous value dated ≤ 2025-06-12, club results before T2.
   - Target: the player's value at T2 (the same label we scored once on 2026-12-04).
   - Metrics, all reported: R² on log values, median % error, 80% range coverage, and the "copy last year's value" baseline on the same rows.
4. **Score once** with a new guard record (Test B), kept separate from the old `.guard_state.json`, which stays as it is.

**Honest limits (for the report and viva):**
- These labels were scored once before, as one overall R² from a different model. Nothing was tuned on them, and this test adds one more look.
- Feature screening in `scripts/upgrade_experiments.py` used only the 2026 train players, who are not in Test B. But the iteration-2 runs (step 1–2 EDA, iteration-2 CV folds and the 2026 algorithm comparison) used **all 18,404 players, the 3,681 Test B players included**. At the time, contract v2 still planned a future-snapshot test. So those results count as **information only**. The model and algorithm choice and the tuning must be redone with 5-fold CV on the 2025 snapshot without the 3,681 players. Contract v2 (population, test strategy) must also be updated, which reopens Gate A.
- What Test B shows: train on last year, predict the next year, on players the model has never seen.

## Not done here (on purpose)

- No change to `src/`, the notebooks, the saved model, the app or `.guard_state.json`.
- No commit, no push (the live app redeploys on push to `main`).
