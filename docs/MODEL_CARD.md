# Model card – Football player market value

Machine-readable versions: [`models/task3_model_card.json`](../models/task3_model_card.json) (model, scores) and
[`models/task4_interval_card.json`](../models/task4_interval_card.json) (prediction range).

## Model
| | |
|---|---|
| Task | Regression: estimate a player's Transfermarkt market value in euros |
| Algorithm | `HistGradientBoostingRegressor` (scikit-learn 1.9.1) inside one `Pipeline` with its preprocessing |
| Settings | learning_rate 0.0688, max_iter 800, max_leaf_nodes 31, min_samples_leaf 40, l2_regularization 1.0 (RandomizedSearchCV, 20 draws, 5-fold CV on train) |
| Target | `log1p(market_value_in_eur)`; predictions are turned back with `expm1` |
| File | `models/task3_best_pipeline.joblib` (0.6 MB). Rebuild with `python scripts/run_all.py` |
| Range | 80% interval = prediction ÷ 2.76 to × 2.76 (split-conformal, q = 1.016 on the log scale) |
| Created | 2026-12-04 · reference date 2026-06-12 |

## Intended use
- **For:** scouts, analysts and students who want a quick, explained first estimate of a player's market value, and to
  rank or compare players.
- **Not for:** setting transfer fees or contract offers, or judging a single player without a human check.
  The value is a model estimate of a crowd-sourced Transfermarkt figure, not a price.

## Data
- Transfermarkt open dataset (CC0), players.csv + appearances.csv.
- Population: 18,404 players whose last season is 2025 and who have a market value (of 50,149).
- Inputs: 26 features: profile (age, height, position, foot, nationality, league, caps, contract) and the last 12 months
  of matches (games, minutes, goals, assists, cards, per-90 rates). Nothing after 2026-06-12 is used.
- Removed on purpose: `highest_market_value_in_eur` (career peak contains today's value → leakage), IDs, names, free text.
- Split: random 80/20 (14,723 train / 3,681 test), seed 42. The test set is fingerprinted and locked
  (`ml_pipeline/.guard_state.json`).

## Performance
| | 5-fold CV on train | Test (used **once**) |
|---|---|---|
| R² (log value) | 0.726 ± 0.005 | **0.733** |
| MAE (log) | 0.641 | 0.626 |
| MAE (€) | 1.41 M | 1.37 M |
| Median absolute % error | 47.8% | 46.4% |
| 80% range coverage | 80.0% (73–84% per value band) | not measured (the test set stays locked) |

Baselines on the same CV folds: median dummy R² −0.012 · Ridge 0.686 · Random Forest 0.686.
Success criteria agreed before modelling: R² ≥ 0.70 **met**; median % error ≤ 40% **not met**.

## What drives predictions (SHAP, 3,000 training players)
League 14% · age 12% · minutes (12 m) 11.5% · contract months left 11% · games (12 m) 10% · caps 7% · nationality 7%.
Directions match football knowledge: value peaks at age 26–29, rises with contract length and playing time,
Premier League premium, goalkeepers lower.

## Limits and known failure cases
- Typical error is ~46%: good for ranking, too wide for exact prices.
- **No match data** (55% of players, the table covers main competitions only) is the weakest case:
  in the 3,000-player SHAP sample, 9 of the 10 worst out-of-fold misses are young players without match data, whose potential the model cannot see.
- **Fame and potential are not features**: famous veterans and top prospects are under-valued
  (e.g. Cristiano Ronaldo €2.3 M predicted vs €10 M).
- Top stars are pulled toward the middle (Mbappé €141 M predicted vs €180 M).
- League effects reflect which players the dataset tracks (e.g. large positive pushes for Liga MX and Brazil).

## Fairness check
Median signed error by league stays within −11% … +15% and by nationality (≥ 100 players) within −13% … +19%;
no group passes the ±20% flag line. Range honesty differs more: coverage is 63% for Argentina's league and 68% for
Argentine players, against 80% overall. Nationality acts as a proxy for the selling market; it is not a judgement on any country.

## Reproduce
```powershell
.\.venv\Scripts\python.exe scripts\run_all.py      # raw CSVs -> features -> frozen split check -> CV -> frozen test result
.\.venv\Scripts\python.exe -m pytest tests -q      # 24 tests
```
`src/evaluate.py` is the only code that reads the test split. It goes through `guard.final_test`, which refuses
a second scoring, so re-running prints the single recorded result (R² 0.7335) instead of looking at the test set again.

## Monitoring
See `ml_pipeline/PIPELINE.md` (step 16): watch input drift (age, minutes, league mix, share without match data)
and retrain when R² < 0.70 or median % error > 50% on a new snapshot, or every transfer window.
