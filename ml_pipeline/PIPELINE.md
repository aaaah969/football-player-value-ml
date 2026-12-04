# ML pipeline record – Project B (football player market value)

Workbench: course-required Jupyter notebooks in `notebooks/` (task1 = steps 1–4, task2 = steps 5–8, task3 = steps 9–14),
not marimo, because the course sheets ask for Jupyter notebooks. Figures live in `ml_pipeline/figures/` and inline in the notebooks.

| # | Step | Status | Result |
|---|---|---|---|
| 1 | Data inspection | done | 18,404 active players x 26 cols (scope: last_season 2025 + has value); regression; no exact duplicates; no time or group structure; `data_profile.json` |
| 2 | EDA | done | `notebooks/task1_data_cleaning_eda.ipynb` §03 + figures below. Target skew 8.1 → log1p (skew 0.41); league, contract length, caps, position, age (inverted U) drive value |
| 3 | Define the prediction problem | done | contract below |
| 4 | Data cleaning | done (Task 1 §02) | 8 impossible heights → NaN; caps NaN → 0 + flag; league NaN → UNKNOWN + flag; leak column dropped; 0 duplicates |
| 5 | Data engineering | done | `notebooks/task2_features_preprocessing.ipynb` §01: appearances aggregated over 2025-06-12..2026-06-12 (155,663 rows, 8,915 players), one row per player (unique checked) |
| 6 | Split | done | `guard.split` seed 42: 14,723 train / 3,681 test, 0 overlap, test fingerprint frozen; 5-fold CV on train replaces a val set |
| 7 | Feature engineering | done | 26 features (16 numeric incl. age_sq, contract, per-90, minutes share; 5 flags; 5 categorical); none uses the target |
| 8 | Preprocessing | done | ColumnTransformer learned on train only: median impute + StandardScaler; one-hot (countries with < 50 train rows grouped: 173 → 56 cols) → 133 columns, 0 NaN; saved `models/task2_preprocessor.joblib` |
| 9 | Baseline | done | `notebooks/task3_model_comparison.ipynb` §02: median dummy CV R2 -0.012; Ridge (simple model) 0.686 +/- 0.009 |
| 10 | Model training | done | defaults, same 5 KFold folds: Ridge 0.686, RandomForest 0.683 (train 0.956, overfits), HistGB 0.723 |
| 11 | Hyperparameter tuning | done | Grid/RandomizedSearchCV on train folds only: Ridge +0.000, RF +0.004, HistGB +0.002 (0.726) |
| 12 | Model evaluation | done | OOF actual-vs-predicted, residuals, error by value band; winner HistGB tuned, CV R2 0.726 +/- 0.005, median APE 47.8% (contract: R2 met, % error <= 40% not met) |
| 13 | Error analysis | done | OOF of winner: worst = minimum-value players in ARG/BRA and potential/fame cases; median APE by league 36% (AUS1) to 65% (ARG1); no match data 50% vs 46%; Task 4 (`notebooks/task4_reliability_explainability.ipynb`, OOF only): 80% conformal interval covers 80.0% (73-84% per value band), calibration within 0.05 log per decile, SHAP top drivers league/age/minutes/contract, no league or nationality beyond +/-20% median error |
| 14 | Final test | done | `guard.final_test`, touch 1: test R2 0.7335 (CV 0.726), MAE 1.37M EUR, median APE 46.4%; R2 target met, 40% APE target not met |
| 15 | Deployment | done | `models/task3_best_pipeline.joblib` + `task3_model_card.json`, reload verified; interval card `task4_interval_card.json` (q=1.016 log); Streamlit app `app/streamlit_app.py` deployed at https://football-player-value-ml.streamlit.app (B-M6, 17 tests pass; Streamlit Cloud, Python 3.12, pinned app/requirements.txt) |
| 16 | Monitoring plan | done | see section below |

## Problem contract (step 3)
- **Target:** `market_value_in_eur`, the Transfermarkt market value in euros, as of the July 2026 snapshot. Modelled as `log1p(value)`; predictions turned back to euros with `expm1`.
- **Prediction unit / population:** one active professional player (last season 2025) with a published market value. 18,404 players.
- **Prediction time:** reference date 2026-06-12. Inputs use only information known on that date: profile (age, position, foot, height, citizenship, league, contract end, international caps/goals) and appearances in the 365 days before it.
- **Not available / excluded:** career-peak value (contains the target), club total value (contains the player's value), any appearance after the reference date, IDs and names.
- **Objective:** estimate a fair value so scouts can spot over- and under-priced players.
- **Metric:** primary R² on log value (5-fold CV on train); supporting MAE and RMSE on log value, MAE in €, median absolute % error. Success: R²(log) ≥ 0.70, median abs % error ≤ 40%, and must beat a median dummy baseline.
- **Constraints:** laptop, free tools (scikit-learn), explainable (SHAP later), test set used once.

## Model rationale (Gate B)
Model rationale:
- traits: regression, 14,723 train rows (medium), log target skew 0.41, no datetime index, no groups, one high-cardinality categorical (country, 173 levels)
- baseline: median dummy regressor + Ridge (L2 linear regression) as the simple model
- candidates: Ridge; RandomForestRegressor (bagging); HistGradientBoostingRegressor (boosting) – three different families, as the course asks
- ruled out: neural nets (tabular, too few rows to beat boosting); k-NN and SVM (133 one-hot columns, slow, weak on tabular); target encoding for country (one-hot with rare-level grouping is enough at 56 columns and cannot leak the target)
- metric: R² on log value (5-fold KFold CV on train, mean ± std) primary; MAE and RMSE on log value, MAE in €, median absolute % error secondary

## Gates
- Gate A: approved 2026-12-04
- Gate B: approved 2026-12-04
- Gate C: approved 2026-12-04

## Figures
- Figure 01_missingness.png: 13 of 26 columns have missing values; worst is current_national_team_id at 86.7%.
- Figure 02_target_balance.png: market_value_in_eur ranges 1e+04 to 2e+08 with median 6e+05; a mean-predictor baseline is the number to beat.
- Figure 02_distributions.png: Histograms of 8 numeric features; 6 are strongly skewed (current_club_id, height_in_cm, international_caps, international_goals, current_national_team_id), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with market_value_in_eur: highest_market_value_in_eur (0.80); anything above 0.95 is a leakage suspect.
- Figure 04_train_test_target.png: Train (14,723) and test (3,681) have the same log-value distribution (medians 13.30 vs 13.22), so the test set is a fair final check.
- Figure 12_best_model_oof.png: HistGB out-of-fold predictions on the training set: CV R2 0.726 +/- 0.005, median abs % error 48%. Points follow the diagonal; residuals are centred on 0 with wider spread for cheap players.
- Figure 13_error_by_league.png: Median abs % error ranges from 36% (AUS1) to 65% (ARG1); players without match data have 50% vs 46% with it, so missing performance data is the main weakness.
- Figure 13_interval_coverage.png: 80% intervals cover 73.8% (quantile models), 80.0% (conformal) and 80.0% (CQR) of training players out-of-fold; chosen conformal coverage per value band ranges 73-84%.
- Figure 13_calibration.png: Mean actual vs mean predicted log value per predicted decile stays within 0.05 log units of the diagonal; conformal intervals promised 50-95% deliver 50-95%.
- Figure 13_shap_global.png: Mean absolute SHAP per feature: top three are league_id (0.33), age (0.28) and minutes (0.27) log units; one-hot columns are summed back into their 26 source features.
- Figure 13_bias_league_nationality.png: Median signed % error by league ranges -11% to 15% and by nationality (>=100 players) -13% to 19%; 0 leagues and 0 nationalities pass the +/-20% flag line.
- Step 14 final test: r2_score=0.7335 (touch 1, 2026-12-04)

## Monitoring + retraining plan (step 16)
- **Input drift:** each new Transfermarkt snapshot, compare age, minutes, league mix and the share of players without match data against the training set; alert if a league's share or a feature's median moves by more than 20%.
- **Prediction drift:** compare the distribution of predicted values with the new snapshot's actual values; recompute R2 and median APE on players whose value changed.
- **Retrain trigger:** R2 (log) below 0.70 or median APE above 50% on a new snapshot, or once per transfer window.
- **How:** rerun the same notebooks task1 → task2 → task3 with a new reference date; this creates a new locked test set and needs the gates again.
