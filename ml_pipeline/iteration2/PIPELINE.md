# ML pipeline record – Project B, iteration 2 (upgrade)

Iteration 1 (the graded course model) is recorded in `ml_pipeline/PIPELINE.md` and stays frozen.
Iteration 2 adds value history, club strength and multi-year form (`docs/history/UPGRADE_PLAN.md`).
Old test set (`data/processed/task2_test.csv`, `test_touches` = 1) is retired and never read again.
New final test = **Test B**, a future Transfermarkt snapshot downloaded only after the model is frozen.

Workbench: `ml_pipeline/iteration2/it2_01_eda.py` (cell script, `# %%`; marimo is not installed and the course
uses Jupyter, so this runs as a script or cell by cell in VS Code/Jupyter). Figures in `ml_pipeline/iteration2/figures/`.

| # | Step | Status | Result |
|---|---|---|---|
| 1 | Data inspection | done | 18,404 players; new sources: player_valuations 656,301 rows (2000-01-20 → 2026-06-12, 0 duplicate player+date), games 88,958, clubs 796. 92.3% of players have a value dated ≤ 2025-06-12, 86.8% ≤ 2024-06-12. `data_profile.json`: only leakage suspect = `LEAK_last_value_le_ref` (corr 1.00), added on purpose and forbidden |
| 2 | EDA | done | 10 figures below. Copy-last-year baseline R² 0.79 / 33%; value change depends on age (+0.59 log under 19, −0.41 at 35+); 16 of 33 league groups have match data for < 30% of players; teammates' value corr 0.40 |
| 3 | Define the prediction problem | done | contract v2 below |
| 4 | Data cleaning | done | Task 1 rules unchanged (`src/data.clean`). New rules (`src/features_v2.py`): valuations of 0 dropped (0 in scope); teammates' value placeholder 0 → missing (431 players); club results missing when the club has no league game in the window (3,000, flag `has_club_results`); no value history → flag `has_prev_value` = 0 (1,409); trend missing without a value 2 years back (2,439). No rows deleted |
| 5 | Data engineering | done | `src/features_v2.build_table_v2(ref)`: one row per player, 18,404 rows, unique `player_id`, saved `data/processed/it2_table.csv`. Audit (`it2_build_audit.json`): latest valuation used 2025-06-12 (= cut), latest match 2026-06-12, latest club game 2026-06-01. Iteration-1 columns equal `task2_train.csv` for all 14,723 training players (assert) |
| 6 | Split | done | No new test split: 5-fold KFold (shuffled, seed 42) on all 18,404 players, saved `it2_folds.csv`; folds alike (median log value 13.22–13.31, value history 92.0–92.9%, retired test players 19.5–21.5%). Final test = Test B (future snapshot, not downloaded). `guard.split` not run; iteration-1 `.guard_state.json` unchanged |
| 7 | Feature engineering | done | 48 features: 23 iteration-1 (dropped `age_sq`, `red` – SHAP 0 – and `has_recent_games` = games > 0), 7 value history, 7 multi-year form, 5 competition minutes, 6 club strength. No target statistics used. Leak tests: `tests/test_features_v2.py` (4 tests; all 28 tests pass) |
| 8 | Preprocessing | done | `features_v2.make_preprocessor_v2()`: median impute + scale, one-hot (countries < 50 grouped), fitted inside each fold only. Check on fold 0: 48 features → 157 columns, 0 NaN (`it2_prep_info.json`) |
| 9 | Baseline | done (information only*) | Dummy 82.1% / R² −0.01; copy last year's value 35.3% / 0.727; Ridge 32.3% / 0.852 (`it2_03_model.py`, `models/it2_cv_comparison.csv`) |
| 10 | Model training | done (information only*) | Same 5 folds, median % error: HistGB 24.6–26.3%, LightGBM 24.4%, CatBoost 24.8%, XGBoost 24.9%, ExtraTrees 26.6%, RandomForest 27.3% (`it2_04_boosters.py`, `models/it2_all_algorithms.csv`) |
| 11 | Hyperparameter tuning | done (information only*) | Random search, absolute-error loss wins for every library; settings in `it2_tuned_params.json`, `it2_booster_params.json`. Re-check on seed-7 folds: LightGBM 24.4%, HistGB 24.5% |
| 12 | Model evaluation | done (information only*) | Best single: LightGBM 24.4% / R² 0.889; mean of top 3 (LightGBM, HistGB, CatBoost) 24.0% / 0.890; gap smaller than fold spread (~0.8). Goals ≤ 30% and R² ≥ 0.85 met on CV |
| 13 | Error analysis | done (information only*) | `it2_05_errors.py` on LightGBM OOF predictions. Hard cases: no value history 54% (n=1,409), age ≤ 20 51%, leagues C1/ARG1/COL1/SER1 36–39%. Calibrated (bias ≤ 3% per decile). One global 80% range covers 80.0% overall but only 11 of 33 leagues in 75–85% (C1 63% … GR1 95%; no history 50%) → contract coverage goal NOT met with one global range. 14.3% of players off by > 2x; worst misses are under-valued young breakouts. **Fix** (`it2_06_intervals.py`, cross-fold: each fold's range set from the other 4 only): a range per league × player type (no value history / age ≤ 21 / rest; cells < 60 players fall back to the type) → 33 of 33 leagues in 75–85% (NO1 75.7% … AUS1 84.0%), no history 80.3%, age ≤ 21 79.7%, overall 79.6%, and narrower (median high/low 2.6 vs 3.1). Spread-model variants gave 32–33 of 33 and were not needed. Ranges saved in `models/it2_intervals.csv` |

\* Steps 9–13 used 5-fold CV on all 18,404 players, including the 3,681 retired iteration-1 test players. After the test strategy changed to a temporal holdout, these numbers are information only, not a test result. Gate C is not recorded.
| 14 | Final test (Test B) | todo | |
| 15 | Deployment | todo | |
| 16 | Monitoring plan | todo | |

## Problem contract v2 (step 3)
- **Target:** `market_value_in_eur` on the reference date (players.csv snapshot = last valuation dated 2026-06-12), modelled as `log1p`, returned with `expm1`. Unchanged from iteration 1.
- **Population:** active players (last season 2025) with a market value: 18,404. **All of them are used for development**, including the 3,681 retired iteration-1 test players (their labels were scored once; Test B is a different, later date).
- **Prediction time:** reference date R = 2026-06-12. Inputs:
  - profile on R (the 26 iteration-1 features);
  - match data in the 365 days before R, plus the year before that (R − 730 → R − 365) and career totals up to R;
  - minutes by competition type in the 365 days before R;
  - **value history: only valuations dated ≤ R − 365 days** (last value, its age, peak so far, value a year before that, trend, count, a "has history" flag);
  - club strength: the current club's domestic-league results in the 365 days before R; teammates' mean value dated ≤ R − 365 days, player excluded.
- **Not allowed:** any valuation dated after R − 365 days (the last one equals the target: corr 1.00), `highest_market_value_in_eur` (contains the target), `clubs.total_market_value` (contains the player's value), any match after R, IDs and names as features.
- **Objective:** a fair-value estimate for scouts, better at exact prices than iteration 1, with an honest 80% range.
- **Metric:** primary median absolute % error in euros (the measure that failed in iteration 1); also R² (log), MAE (log), 80% range coverage overall and per league group.
- **Success:** on 5-fold CV and then on Test B: median abs % error ≤ 30%, R² (log) ≥ 0.85, and clearly better than the **copy-last-year baseline** (R² 0.79, 33%). 80% range coverage between 75% and 85% in every league group with ≥ 200 players.
- **Validation and test:** 5-fold KFold CV (shuffled, seed 42) on all 18,404 players for every choice. No new random test split. **Final test = Test B** (see `docs/history/UPGRADE_PLAN.md` Part 5): new reference date T2 ≥ 2026-12-12, same feature code, players with a value dated after 2026-06-12, scored once through a new guard record in `ml_pipeline/iteration2/`. The iteration-1 `ml_pipeline/.guard_state.json` is never changed and `guard.split` is never run in `ml_pipeline/`.
- **Constraints:** laptop, scikit-learn (HistGB family; LightGBM/CatBoost not installed), explainable with SHAP, app must accept the new inputs (last year's value) without breaking the live iteration-1 app until the user decides to switch.

## Model rationale (Gate B, iteration 2)
Model rationale:
- traits: regression, 18,404 rows (medium), log target skew 0.41, 48 features (157 columns), no datetime column in the table, no groups (one row per player); one high-cardinality categorical (country)
- baseline: median dummy + copy-last-year's-value (R² 0.79, 33%; the bar to clear) + Ridge as the simple model
- candidates: HistGradientBoosting (iteration-1 winner) with squared and absolute-error loss; Random Forest as a second family; HistGB with early stopping off and a lower learning rate
- ruled out: neural nets (tabular, medium data); k-NN/SVM (157 one-hot columns); target encoding (no gain in the upgrade test, −0.002 R²); a separate model for players without match data (worse in the upgrade test); a random test split (the final test is the future snapshot Test B)
- metric: median absolute % error in euros primary; R² (log), MAE (log) and 80% range coverage per league group secondary; 5-fold CV on all players

## Gates
- Gate A: approved 2026-12-05
- Gate B: approved 2026-12-05

## Figures
- Figure 01_missingness.png: 9 of 32 columns have missing values; worst is contract_months_left at 18.7%.
- Figure 02_target_balance.png: log_value ranges 9.21 to 19.1 with median 13.3; a mean-predictor baseline is the number to beat.
- Figure 02_distributions.png: Histograms of 12 numeric features; 6 are strongly skewed (international_caps, games, minutes, prev_days_old, prev_trend_1y), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with log_value: LEAK_last_value_le_ref (1.00); anything above 0.95 is a leakage suspect.
- Figure 02_it2_prev_vs_current.png: 92.3% of players have a value from >= 1 year earlier; correlation with today's value is 0.89. Simply copying it gives R2 0.79 and median error 33%, already better than the iteration-1 model (47.8%), so it becomes the baseline to beat.
- Figure 02_it2_match_coverage_by_league.png: 16 of 33 league groups have match data for < 30% of players (e.g. COL1, JAP1, AUS1, RSK1, ARG1), against > 90% in leagues like ES1. Missing match data is a coverage gap of the source, so value history and club results must carry these leagues.
- Figure 02_it2_valuation_recency.png: The previous value is fresh for most players (median 14 days before the cut-off; 3.4% older than a year). 7.7% have no history at all (mostly new young players): they need a flag and remain the weak case.
- Figure 02_it2_value_change_by_age.png: Young players gain value (median log change +0.59 under 19) and players over 31 lose it (-0.41 at 35+). The model must learn age x previous value, which boosting trees do; this is also why copying last year's value is not enough.
- Figure 02_it2_club_strength_vs_value.png: Teammates' value a year earlier (player excluded, so no target inside) correlates 0.40 with the player's value (a moderate, extra signal next to league) and is computed for every player, but 431 players (2.3%) have no teammate with a past value: their 0 is a placeholder that step 4 must turn into missing. Club total_market_value is not used: it contains the player's own value.
- Figure 02_it2_valuation_temporal_coverage.png: Valuations run from 2000 to 2026-06-12 (the last date equals the target snapshot). Inputs may only use dates <= 2025-06-12; Test B needs a newer download made after the model is frozen.
- Figure 04_it2_cv_folds.png: 5 shuffled folds of 3680-3681 players have the same target shape (median log value spread 0.09) and the same share with value history (92.0%-92.9%), so every CV score compares like with like. The retired iteration-1 test players (20%) are spread evenly; Test B stays outside.
- Figure 12_it2_model_comparison.png: Best: HistGB tuned with median error 24.6% and R2 0.885, against 35.3% / 0.727 for copying last year's value and 47.8% / 0.726 for iteration 1. Error bars are fold-to-fold spread.
- Figure 12_it2_best_model_oof.png: Out-of-fold predictions follow the diagonal (R2 0.885); residuals are centred at -0.001 log with spread (IQR) 0.50, about half of iteration 1. The widest misses are still cheap players.
- Figure 12_it2_error_by_band.png: Median error per value band: 0.5-2M 23%, 10-50M 20%, 2-10M 24%, <0.5M 26%, >50M 21%; copy baseline: 0.5-2M 33%, 10-50M 33%, 2-10M 40%, <0.5M 33%, >50M 27%. The band where the model helps least shows where value history alone already explains most.
- Figure 12_it2_all_algorithms.png: All 12 models on the same 5 folds: best is Blend (mean of top 3) (24.0% median error, R2 0.890), next LightGBM tuned (24.4%). The gap is 0.4 points against a fold spread of about 0.8; copying last year's value gives 35.3%.
- Figure 13_it2_error_by_slice.png: Information only (CV included the retired test players). Hardest group: position = Unknown (75% error, n=29). Players without value history: 54% vs 23% with it. Worst league with >= 200 players: C1 (39%). Gray bars = copy-last-year baseline.
- Figure 13_it2_calibration.png: Median log bias per predicted decile ranges -0.026 to +0.030 (about 3% at most), so predictions are close to calibrated at every price level. Information only.
- Figure 13_it2_interval_coverage.png: One global 80% range: overall coverage 80.0%, but only 11 of 33 leagues land in the 75-85% target (lowest C1 63%, highest GR1 95%); without value history coverage is 50%. A range that widens per league or per history group is needed. Information only.
- Figure 13_it2_worst_cases.png: 14.3% of players are off by more than 2x. Among the 500 worst: no value history 38% (vs 8% overall), no matches (12 m) 78% (vs 55% overall), value < 0.5M 41% (vs 48% overall), age <= 20 29% (vs 6% overall), over-valued 32% (vs 50% overall). Big misses are mostly UNDER-valued young players with no value history and no match data: breakouts the inputs cannot see. Information only.
- Figure 13_it2_interval_fix.png: Information only. A single global 80% range fits 11 of 33 leagues; C per league x player type fits 33 (lowest 76%, highest 84%), with 80% coverage for players without value history (was 50%). Overall coverage 79.6%; typical range high/low ratio 2.59. Every range is set from the other 4 folds only.
