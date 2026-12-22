# Model card – Football player market value

Machine-readable versions: [`models/task3_model_card.json`](../models/task3_model_card.json) (model, scores) and
[`models/task4_interval_card.json`](../models/task4_interval_card.json) (prediction range).

> **Two models, both in the live app.** The page **Estimate a value** runs **iteration 1** (this card, sections "Model" to
> "Monitoring"). The opening page **Fair value check** shows the stronger **iteration-3 model**, tested once on 2026: see the last
> section. That page reads saved predictions (`models/fv_*`). The page **Value predictor** runs the same saved iteration-3 model
> on changed or typed-in inputs: hypothetical estimates, never a new test score.

## Model
| | |
|---|---|
| Task | Regression: estimate a player's Transfermarkt market value in euros |
| Algorithm | `HistGradientBoostingRegressor` (scikit-learn 1.9.1) inside one `Pipeline` with its preprocessing |
| Settings | learning_rate 0.0688, max_iter 800, max_leaf_nodes 31, min_samples_leaf 40, l2_regularization 1.0 (RandomizedSearchCV, 20 draws, 5-fold CV on train). Early stopping is on, so the saved model stopped at **157 trees**, not 800 |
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
*Incident 2026-12-06:* an approval line worded as an override let two test runs re-score it (`test_touches` 1 → 3, same model,
same R²). The line was reworded, so the lock holds again (`report/REPORT.md` §13.5).

## Monitoring
See `ml_pipeline/PIPELINE.md` (step 16): watch input drift (age, minutes, league mix, share without match data)
and retrain when R² < 0.70 or median % error > 50% on a new snapshot, or every transfer window.

## Iteration 3 model – tested once, live as the pages "Fair value check" and "Value predictor"
| | |
|---|---|
| Algorithm | LightGBM 4.7 (`LGBMRegressor`), absolute-error loss, 1,000 trees, 127 leaves, learning rate 0.015, native categories (`ml_pipeline/iteration3/it3_choice.json`) |
| File | `models/it3_lightgbm.txt`; 80% range: `models/it3_spread.txt` + `ml_pipeline/iteration3/it3_range_final.json` (`src/ranges_v3.py`) |
| Data | Yearly snapshots on 12 June: a snapshot = every player valued in the 365 days before that date; target = the latest value. Trained on 2022–2025 (96,932 rows) |
| Inputs (41) | value history dated ≥ 1 year before the snapshot, 12-month and multi-year match form, minutes by competition, club results and teammates' past value, age, height, position, foot, league, nationality. **No caps or contract end** (stored only as of 2026) |
| Test | The whole 2026 snapshot (19,364 players), locked by `guard.split` and scored **once** |

| 2026 test | Iteration 3 | Copy last year's value |
|---|---|---|
| Median absolute % error | **25.2%** | 33.3% |
| R² (log) | **0.876** | 0.737 |
| Off by more than 2× | 15.5% | – |
| 80% range coverage | **78.7%** overall, 77.9–78.8% per player type, 16 of 33 leagues inside 75–85% | – |

All agreed goals met (error ≤ 30%, R² ≥ 0.85, beats copy, range 75–85% overall and per player type).
**In the app:** `scripts/build_fair_value_data.py` reloads `models/it3_lightgbm.txt`, checks it reproduces the saved 2026
predictions (tolerance 1e-6) and writes `models/fv_*` (value, range, verdict, top-6 SHAP pushes, value history).
**Value predictor:** `src/predictor.py` reloads the model and `src/feature_inputs.py` builds the 41 inputs with the training
formulas; `tests/test_value_predictor.py` checks it reproduces every saved 2026 prediction. Inputs outside the training range
are flagged, because trees cannot extrapolate.
**Limits:** players without value history (~55% error) and young players (~50%) stay hard; C1 and Argentina ~43%;
per-league range coverage moves with Transfermarkt's league-by-league revaluation timing. Full record:
`ml_pipeline/iteration3/PIPELINE.md`; report §13.
