# ML pipeline record – Project B (football player market value)

Workbench: course-required Jupyter notebooks in `notebooks/` (task1 = steps 1–4, task2 = steps 5–8, task3 = steps 9–14),
not marimo, because the course sheets ask for Jupyter notebooks. Figures live in `ml_pipeline/figures/` and inline in the notebooks.

| # | Step | Status | Result |
|---|---|---|---|
| 1 | Data inspection | done | 18,404 active players x 26 cols (scope: last_season 2025 + has value); regression; no exact duplicates; no time or group structure; `data_profile.json` |
| 2 | EDA | done | `notebooks/task1_data_cleaning_eda.ipynb` §03 + figures below. Target skew 8.1 → log1p (skew 0.41); league, contract length, caps, position, age (inverted U) drive value |
| 3 | Define the prediction problem | done | contract below |
| 4 | Data cleaning | done (Task 1 §02) | 8 impossible heights → NaN; caps NaN → 0 + flag; league NaN → UNKNOWN + flag; leak column dropped; 0 duplicates |
| 5 | Data engineering | todo | last-12-month appearance aggregates, one row per player |
| 6 | Split | todo | `guard.split`, 80/20 train/test, CV on train (no separate val) |
| 7 | Feature engineering | todo | |
| 8 | Preprocessing | todo | |
| 9–12 | Baseline, training, tuning, evaluation | todo | |
| 13–14 | Error analysis, final test | todo | |
| 15 | Deployment | todo (Streamlit app, later) | |
| 16 | Monitoring plan | todo | |

## Problem contract (step 3)
- **Target:** `market_value_in_eur`, the Transfermarkt market value in euros, as of the July 2026 snapshot. Modelled as `log1p(value)`; predictions turned back to euros with `expm1`.
- **Prediction unit / population:** one active professional player (last season 2025) with a published market value. 18,404 players.
- **Prediction time:** reference date 2026-06-12. Inputs use only information known on that date: profile (age, position, foot, height, citizenship, league, contract end, international caps/goals) and appearances in the 365 days before it.
- **Not available / excluded:** career-peak value (contains the target), club total value (contains the player's value), any appearance after the reference date, IDs and names.
- **Objective:** estimate a fair value so scouts can spot over- and under-priced players.
- **Metric:** primary R² on log value (5-fold CV on train); supporting MAE and RMSE on log value, MAE in €, median absolute % error. Success: R²(log) ≥ 0.70, median abs % error ≤ 40%, and must beat a median dummy baseline.
- **Constraints:** laptop, free tools (scikit-learn), explainable (SHAP later), test set used once.

## Gates
- Gate A: approved 2026-12-04

## Figures
- Figure 01_missingness.png: 13 of 26 columns have missing values; worst is current_national_team_id at 86.7%.
- Figure 02_target_balance.png: market_value_in_eur ranges 1e+04 to 2e+08 with median 6e+05; a mean-predictor baseline is the number to beat.
- Figure 02_distributions.png: Histograms of 8 numeric features; 6 are strongly skewed (current_club_id, height_in_cm, international_caps, international_goals, current_national_team_id), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with market_value_in_eur: highest_market_value_in_eur (0.80); anything above 0.95 is a leakage suspect.
