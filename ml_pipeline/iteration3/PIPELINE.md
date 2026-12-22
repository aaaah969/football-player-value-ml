# ML pipeline record – Project B, iteration 3 (honest temporal test)

Why: iteration 2 scored every choice with 5-fold CV on all 2026 players, including the 3,681 retired iteration-1
test players, so its numbers are information only. Iteration 3 rebuilds the data as yearly snapshots and tests
ONCE on the newest one (2026-06-12), a date no training row reaches.
Iteration 1 (`ml_pipeline/PIPELINE.md`, `.guard_state.json`) and iteration 2 (`ml_pipeline/iteration2/`) stay unchanged.
Workbench: `ml_pipeline/iteration3/it3_01_eda.py` (cell script, `# %%`). Figures in `ml_pipeline/iteration3/figures/`.

| # | Step | Status | Result |
|---|---|---|---|
| 1 | Data inspection | done | Snapshots on 06-12 of 2022–2026. A snapshot = every player valued in the 365 days before R. Training rows: 2022 25,604 · 2023 26,899 · 2024 26,186 · 2025 18,243 (96,932 player-rows; 92.9% of 2025 players appear in an earlier snapshot). Test 2026: 19,364 players (only size and coverage looked at, no target). `data_profile.json`: no leakage suspect; strongest input = value a year earlier (corr 0.90) |
| 2 | EDA | done | 9 figures below. Copy-last-year baseline 30–33% every year. Age pattern of value change repeats every year (yearly drift ≤ 0.29 log per age group). Match data grows from 23% (2022) to 42% (2026). Caps and contract end exist only as of 2026 (79% of 2025 contracts end after 2026-06-12) → dropped |
| 3 | Define the prediction problem | done | contract v3 below |
| 4 | Data cleaning | done | Rules in `src/features_v3.py` (no rows deleted): valuations of 0 dropped (2 in all); height < 150 cm → missing (458–753 per year); position "Missing" → Unknown, missing sub-position/foot/citizenship → Unknown; no league on the valuation record → `UNKNOWN` + flag `no_league` (19–25% per year: clubs outside the covered leagues, no dated source to fill them); no value history → flag (6.8–9.7%); teammates' value missing (2.7–4.5%); club results missing → flag `has_club_results` (54–59% in 2022–2024, 36% in 2025, 25% in 2026: games coverage grows). 1–10 players per year are not in players.csv (no profile → missing) |
| 5 | Data engineering | done | `features_v3.build_panel`: 116,296 rows = one per player per snapshot (2022 25,604 · 2023 26,899 · 2024 26,186 · 2025 18,243 · 2026 19,364), unique player+date. Audits per snapshot (`it3_build_audit.json`): latest valuation used as input ≤ R − 365 d, latest label date ≤ R, latest match and club game ≤ R – asserted |
| 6 | Split | done | `guard.split(time_col="ref_date", state_dir="ml_pipeline/iteration3")`: test = the whole 2026 snapshot (19,364 rows) frozen, `test_touches` 0, fingerprint re-checked after saving `data/processed/it3_test.pkl`. Development = 2022–2025 (96,932 rows, `it3_dev.pkl`/`.csv`). Temporal folds (`it3_folds.json`): fold 1 train 2022–23 (52,503) → validate 2024 (26,186); fold 2 train 2022–24 (78,689) → validate 2025 (18,243); 91–93% of validation players appear in training at earlier dates (the real use) |
| 7 | Feature engineering | done | 41 features: 10 match (12 months), 7 value history, 7 multi-year form, 5 competition minutes, 6 club strength, 1 league flag, 5 categories (position, sub-position, foot, league, citizenship). Caps and contract dropped (contract v3). No target statistics. Leak tests `tests/test_features_v3.py` (3 tests; all 31 tests pass) |
| 8 | Preprocessing | done | Boosting libraries: native categories (`features_v3.native_frame`, 191 countries, 33 leagues). Ridge baseline: `make_preprocessor_v3()` (median impute + scale, one-hot, countries < 50 grouped) fitted on fold-2 training rows only: 225 columns, 0 NaN (`it3_prep_info.json`) |
| 9 | Baseline | done | Two forward folds (validate 2024 / 2025), median % error: dummy 75.0 / 75.0; copy last year's value 33.3 / 33.3 (R² 0.714 / 0.744); Ridge 31.7 / 31.0 (R² 0.825 / 0.829). `it3_03_model.py`, `models/it3_comparison.csv` |
| 10 | Model training | done | 4 boosting libraries with native categories, same folds. Every run logged in `models/it3_search.csv` and `it3_03_model.log` |
| 11 | Hyperparameter tuning | done | Random search on the two folds only (LightGBM 20, HistGB 12, XGBoost 12, CatBoost 6 draws). Best per library (mean of folds): LightGBM 25.66%, HistGB 25.91%, XGBoost 26.03%, CatBoost 26.12%; blend of top 3 25.69% (not better on both folds → not used). Settings in `it3_best_params.json` |
| 12 | Model evaluation | done | **Chosen: LightGBM** (absolute-error loss, 1,000 trees, 127 leaves, lr 0.015; `it3_choice.json`): 26.1% (2024) / 25.2% (2025), R² 0.863 / 0.870, residuals centred at −0.006 log (no drift shift). Goals ≤ 30% and R² ≥ 0.85 met, copy baseline beaten by ~8 points in both years. 80% range forward check (set from 2024 errors, checked on 2025): 81.0% overall, per player type 79–81%, but only **18 of 33 leagues** in 75–85% (C1 63.5% … JAP1 92.5%): per-league widths do not carry over well from one year to the next. **Range follow-up** (`it3_04_range.py`, `src/ranges_v3.py`, every method set from earlier years' errors, checked on a later year): type only 11/33 leagues, league x type plain 18, shrinkage 13–16, 2 years of errors 13–16, spread model 16, **spread model + league x type (shrink k=300) 19/33** (overall 78.6%, player types within 1.5 points of 80%, narrowest: high/low 2.7) → chosen. Cause: Transfermarkt revalues each league at its own time (median days since the label's update per league jumps between ~0 and ~190 from one year to the next), so a league's error level moves as a block (league bias 2024 vs 2025 correlation 0.22). That timing is not knowable without looking up today's value, so no fair input can fix it; the per-league 75–85% goal is not reachable on development data |
| 13 | Error analysis | done | `it3_05_errors.py` on the 2025 validation year (trained on 2022–24). Hard cases: no value history 55% (n=1,235), age ≤ 20 50%, 21–23 35%; leagues C1 44%, ARG1 43%; best GR1 13%, GB1 18%. Players ≥ €10M 18–19%. Calibrated (bias ≤ 4% per decile). 15.2% off by > 2x; the 500 worst are mostly under-valued (78%), without matches (84%), young (31% ≤ 20) or without history (38%). Copy baseline is better in NO1 and KR1 only |
| 14 | Final test (2026 snapshot, once) | done | `it3_06_final_test.py` (rehearsed first on 2025 rows, outputs to scratch). LightGBM retrained on 2022–2025 (96,932 rows), scored once through `guard.final_test` (`test_touches` 0 → 1). **2026, 19,364 players: median error 25.2%, R² 0.876, MAE 0.381 log; copy last year 33.3% / R² 0.737; bias −0.013 log; 15.5% off by > 2x. 80% range 78.7% overall, player types 77.9–78.8%, 16 of 33 leagues in 75–85% (reported only).** All success goals met. Matches the validation years (26.1% / 25.2%). `models/it3_test_results.json`, `it3_test_predictions.csv`, `it3_test_coverage_by_league.csv` |
| 15 | Deployment | done | Requested by the user 2026-12-06 as an app view, not a live predictor. Model saved as `models/it3_lightgbm.txt` (+ `it3_spread.txt`, `iteration3/it3_range_final.json` for the range). **Reload verified:** `scripts/build_fair_value_data.py` reloads `it3_lightgbm.txt` and asserts it reproduces the saved 2026 predictions (atol 1e-6), then writes `models/fv_*` (profile, values, 80% range, verdict, top-6 SHAP pushes via `pred_contrib`, value history) from `it3_test_predictions.csv`; nothing is re-scored (`test_touches` stays 1). **Inference contract:** the page takes no model inputs; it reads only `models/fv_*`, so the app needs no LightGBM. New page **Fair value check** (`app/app_pages/fair_value_check.py`; logic `app/fair_value.py`, `app/fv_charts.py`; 17 tests), app split into two pages (`app/streamlit_app.py` navigation; estimate page unchanged, still iteration 1). **Clean install checked:** a fresh Python 3.11 venv with only `app/requirements.txt` (no LightGBM) passes the 34 app tests and serves both pages and all three views with no errors. **Live 2026-12-06:** with the user's OK, `iteration-3-temporal-test` was fast-forwarded into `main` (`665ba12`); the CI smoke test passed and football-player-value-ml.streamlit.app serves both pages (checked in the browser). |
| 16 | Monitoring plan | done | When a new Transfermarkt download exists: build the next snapshot with `features_v3`, score the frozen model once on it, then retrain on all snapshots. Watch: median error vs the copy baseline (retrain or investigate if > 30% or the gap to copy < 5 points), range coverage overall and per player type (outside 75–85% → recalibrate from the latest year's errors), input drift (share with match data, league unknown, no value history) |

## Problem contract v3 (step 3)
- **Target:** the player's latest Transfermarkt value dated in the 365 days up to the snapshot date R, as `log1p`, returned with `expm1`.
- **Prediction unit and population:** one row per player per snapshot. Snapshots R = 2022-06-12, 2023-06-12, 2024-06-12, 2025-06-12 (development) and **2026-06-12 (test)**. Population = every player with at least one valuation in the 365 days before R.
- **Inputs (only what was known at R):**
  - value history: valuations dated ≤ R − 365 days (last value, its age, peak, count, value a year before that, trend, has-history flag);
  - matches dated ≤ R: last 12 months (games, minutes, goals, assists, cards, per-90 rates), the year before, career totals, minutes by competition type;
  - club and league at R: taken from the player's latest valuation record dated ≤ R (club and league fields only, never the value);
  - club strength: the club's domestic-league results in the 12 months before R; teammates' mean value dated ≤ R − 365 days, the player excluded;
  - static profile: age at R, height, position, sub-position, foot, citizenship.
- **Not allowed:** any value dated after R − 365 days as an input; `highest_market_value_in_eur`; `clubs.total_market_value`; any match after R; **international caps/goals and contract end** (stored only as of 2026, so they leak the future into past snapshots; no dated source to rebuild them); IDs and names.
- **Objective:** a fair-value estimate for scouts with an honest 80% range, proven on a date the model never saw.
- **Metric:** primary median absolute % error in euros; also R² (log), MAE (log), 80% range coverage overall and per league with ≥ 200 players.
- **Validation (development only):** temporal, never random – the same player appears in several snapshots. Fold 1: train 2022–2023 → validate 2024. Fold 2: train 2022–2024 → validate 2025. All choices (features, settings, range method) are made on these two folds.
- **Final test:** refit on 2022–2025 with the chosen settings, then score the 2026 snapshot **once**. The test frame is frozen by `guard.split(..., time_col="ref_date", state_dir="ml_pipeline/iteration3")` (chronological: the latest snapshot becomes the test) and scored by `guard.final_test(..., state_dir="ml_pipeline/iteration3", pipeline_md="ml_pipeline/iteration3/PIPELINE.md")`. Only the new iteration-3 state file is written; the iteration-1 `.guard_state.json` is never touched.
- **Success on the 2026 test:** median abs % error ≤ 30%, R² (log) ≥ 0.85, clearly better than copying last year's value, 80% range coverage 75–85% **overall and for each player type** (no value history / age ≤ 21 / rest). Coverage per league with ≥ 200 players is reported in full but is not a pass/fail goal.
  - *Changed 2026-12-06, before any look at 2026, with the user's OK:* the first version required 75–85% in every league. On development data no fair method reached it (best 19 of 33 leagues, `it3_04_range.py`) because Transfermarkt revalues each league at its own time, which cannot be known without today's value.
- **Honest limits:** iteration 2 already looked at 2026 values when it picked LightGBM and the per-league range, so a small selection bias remains; settings are re-tuned on the 2024/2025 folds only. Test players also appear in training at earlier dates – that is the real use (predict this year from past years). Dropping caps and contract may cost a little accuracy.
- **Constraints:** laptop; LightGBM, XGBoost, CatBoost, scikit-learn in `.venv` only; explainable with SHAP; the live app is not changed.

## Model rationale (Gate B, iteration 3)
Model rationale:
- traits: regression, 96,932 development rows (large), log target, 41 features, has_datetime (yearly snapshots), groups (the same player in several snapshots); two high-cardinality categoricals (citizenship 191, league 33)
- baseline: median dummy + copy last year's value (30-33% every year; the bar to beat) + Ridge as the simple model
- candidates: LightGBM (iteration-2 best single), HistGradientBoosting, XGBoost, CatBoost, all re-tuned on the two temporal folds only (random search, squared and absolute-error loss; budget LightGBM 20, HistGB 12, XGBoost 12, CatBoost 6 draws, CatBoost being ~10x slower); an equal-weight blend of the top 3 only if it beats the best single model on both folds
- ruled out: neural nets (tabular data, no gain expected); k-NN/SVM (225 one-hot columns, mixed scales); any random or shuffled split (temporal data, repeated players); caps and contract (2026-only fields)
- metric: median absolute % error in euros primary (mean of the two folds, fold 2 must not be worse); R2 (log), MAE (log); 80% range per league x player type (iteration-2 method C) calibrated on fold-2 validation residuals, coverage checked per league with >= 200 players

## Test strategy approval and an incident (2026-12-06)
- The user approved a new test strategy on 2026-12-05 (temporal holdout) and Gate A of this iteration on 2026-12-06.
  The 2026 snapshot gets its own guard record in this folder; no override of the iteration-1 lock is needed.
- Incident: the approval line in `ml_pipeline/PIPELINE.md` was first worded so that the guard took it as an unlock of the iteration-1 test set. The guard read
  it as permission to score the iteration-1 test set again, so two runs of the test suite (`tests/test_src.py`, which
  calls `src/evaluate.py`) re-scored it: `.guard_state.json` test_touches 1 → 3. Same frozen iteration-1 model, same
  R² 0.7335; no model, feature or setting was chosen from it. With the user's OK the line was reworded on 2026-12-06,
  so the old lock is closed again. The counter and log lines are left as they are (they are the audit trail).

## Gates
- Gate A: approved 2026-12-06
- Gate B: approved 2026-12-06
- Gate C: approved 2026-12-06
- Gate D: wrap-up reported 2026-12-06 (see below)

## Figures
- Figure 01_missingness.png: 5 of 12 columns have missing values; worst is prev_days_old at 8.4%.
- Figure 02_target_balance.png: log_value ranges 9.21 to 19.1 with median 12.9; a mean-predictor baseline is the number to beat.
- Figure 02_distributions.png: Histograms of 7 numeric features; 4 are strongly skewed (prev_days_old, games_12m, minutes_12m, height_in_cm), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with log_value: prev_log_value (0.90); anything above 0.95 is a leakage suspect.
- Figure 02_temporal_coverage.png: ref_date spans 2022-06-12 to 2025-06-12 over 4 months; a chronological split must hold out the latest period.
- Figure 02_it3_snapshots.png: Training snapshots 2022-2025 have 96,932 player-rows (18,243 in 2025); the 2026 test has 19,364. Value history is stable (90-93%), but match data grows from 23% (2022) to 42% (2026): the test has more match data than training, so features must work with and without it.
- Figure 02_it3_value_change_by_year.png: The age pattern (young players gain, older players lose) repeats every year; per age group the yearly median moves by at most 0.29 log (33%). A model trained on earlier years should transfer to the next one, with some market drift.
- Figure 02_it3_copy_baseline_by_year.png: Copying the value from a year earlier gives median error 2022 33%, 2023 30%, 2024 33%, 2025 33%. It is the baseline to beat in every year, and on the 2026 test.
- Figure 02_it3_profile_fields_2026_only.png: players.csv stores caps and contract end only as of 2026. For the 2025 snapshot, 79% of contracts end after 2026-06-12 (many signed after the snapshot date), and 66% have caps while the match data has a dated national-team game for only 0.0% (World Cup and AFCON only). Using either field for past snapshots would leak the future, so contract v3 drops both.
- Figure 04_it3_temporal_folds.png: Two development folds, both forward in time: train 2022-23 -> validate 2024 (26,186 rows), train 2022-24 -> validate 2025 (18,243 rows); the final model trains on 2022-25 and is scored once on 2026 (frozen, 19,364 rows). Median log value per year 12.77-13.22; match coverage rises from 23% to 37%, so later folds see more match data.
- Figure 12_it3_model_comparison.png: Forward-in-time validation. Chosen: LightGBM tuned with median error 26.1% (2024) and 25.2% (2025), R2 0.863 / 0.870; copying last year's value gives 33.3% / 33.3%. Top libraries are within 0.4 points.
- Figure 12_it3_fold2_fit.png: Trained on 2022-24, predicting 2025: residuals centred at -0.006 log (no systematic shift from market drift if near 0), spread (IQR) 0.50 log.
- Figure 12_it3_range_forward_check.png: Range per league x player type set from 2024 errors, checked on 2025: overall 81.0% inside, 18 of 33 leagues in 75-85% (lowest C1 63.5%, highest JAP1 92.5%). For 2026 it is re-set from 2025 errors.
- Figure 12_it3_range_fix.png: All ranges set from earlier years' errors and checked on 2025. The Gate C version (league x type, plain) fits 18 of 33 leagues; 10 spread model + league x type, shrink k=300 fits 19 (lowest 63%, highest 91%), overall 78.6%, player types within 1.5 points of 80, high/low ratio 2.67. With 200-700 players per league, 1-3 leagues outside 75-85% are expected by chance alone.
- Figure 13_it3_error_by_slice.png: 2025 validation: no value history 55% (n=1235), age <= 20 50%, worst league C1 44%, best GR1 13%. Bias per predicted decile stays within 0.041 log (4%). The model beats copying last year's value in every slice except two leagues (KR1 35% vs 33%, NO1 23% vs 14%).
- Figure 13_it3_worst_cases.png: 15.2% of 2025 players are off by more than 2x. Among the 500 worst: no value history 38% (vs 7% overall), no matches 84% (vs 63% overall), age <= 20 31% (vs 7% overall), under-valued 78% (vs 49% overall), league unknown 27% (vs 25% overall). As in iteration 2, the big misses are young breakouts the inputs cannot see.
- Step 14 final test: median_ape=25.2333 (touch 1, 2026-12-06)
- Figure 14_it3_final_test.png: One-time 2026 test (19,364 players): median error 25.2%, R2 0.876, against 33.3% for copying last year's value. 80% range: 78.7% overall, player types 78-79%, 16 of 33 leagues in 75-85%.

## Gate D wrap-up (2026-12-06)
- **Honest result:** trained only on 2022–2025 snapshots, scored once on the 2026-06-12 snapshot: median error **25.2%**, R² **0.876**, against 33.3% for copying last year's value and 46.4% for iteration 1 (different test population and date). All contract-v3 goals met.
- **What it says:** iteration 2's 24.4% (CV that included the test players) was close; the honest number is about 25%. Without caps and contract the model still holds.
- **Limits:** young players and players without value history stay hard (~50% error); C1 and ARG1 ~43%. The 80% range holds overall and per player type, not per league (Transfermarkt's league-by-league revaluation timing). Small selection bias: LightGBM and the range idea were first picked in iteration 2, which had seen 2026 values.
- **Not done:** deployment (live app unchanged), nothing committed.
- **Update (later on 2026-12-06):** step 15 done with the user's OK: page *Fair value check* built from the saved 2026 predictions, merged into `main` (`665ba12`) and made the app's opening page (`0156fa5`). The test was not scored again (`test_touches` stays 1).
- Note: unseen categories in 2026 (e.g. a new country) become missing for LightGBM; pandas warns this will need an explicit mapping in a future pandas version.

## Update 2026-12-17: Value predictor page (inference contract extended)
- The app now also scores rows with the saved model (`src/predictor.py`): what-if changes to a 2026 snapshot player
  and a form for a new player (`src/feature_inputs.py`, same formulas and missing-value conventions as `features_v3`).
  No model was retrained and no setting changed. No metric is computed on 2026 rows, `test_touches` stays 1;
  `tests/test_value_predictor.py` checks that reloading reproduces every saved 2026 prediction and 80% range exactly.
- Value history entered for a new player must be dated on or before 2025-06-12 (the contract-v3 rule), enforced in
  `feature_inputs.build_row`.

