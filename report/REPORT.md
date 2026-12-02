# Explainable Football Player Market-Value Prediction
### Machine Learning course project – Final report

| | |
|---|---|
| Team | _Name 1, Name 2, Name 3, Name 4, Name 5, Name 6_ |
| Course / instructor | _…_ |
| Date | _…_ |
| Repository | _link to our team repo_ |
| App | _Streamlit Community Cloud link_ |

> How to use this skeleton: replace every _italic placeholder_. Delete the `> Write:` guide notes before submitting.
> Every number must come from our own run, with the notebook or script named in a caption.
> **The test set is used once, in section 7. Write it that way and do it that way.**

---

## 1. Problem definition
> Write: owner R6.
- **Real-world problem:** clubs and scouts need a quick, explainable estimate of what a player is worth, to spot over- and under-priced players.
- **Users:** _scouts / club analysts / …_
- **Why ML helps:** value depends non-linearly on age, league, playing time and contract, which is hard to weigh by hand.
- **Objectives:** _3–4 bullets_
- **Task type:** supervised regression.
- **Target:** `log1p(market_value_in_eur)`, converted back to euros for reporting.
- **Features:** profile (age, height, position, foot, nationality, league, caps, contract) plus last-12-month performance.

**Success criteria (agree before modelling):**

| Criterion | Target | Achieved |
|---|---|---|
| R² (log scale, test) | ≥ _0.70_ | _…_ |
| Median absolute % error (test) | ≤ _40%_ | _…_ |
| 80% interval coverage (test) | _77–83%_ | _…_ |

## 2. Data
> Write: owner R1.

| Item | Value |
|---|---|
| Source | Football Data from Transfermarkt (David Cariboo) – Kaggle `davidcariboo/player-scores`; files from the author's public mirror (transfermarkt-datasets) |
| Collection method | Scraped from transfermarkt.com by the dataset author, updated in batches |
| License | CC0 1.0 (public domain); underlying values © Transfermarkt, used for education |
| Tables used | players, appearances, player_valuations, clubs, games |
| Snapshot / reference date | _2026-06-12 (age, contract and performance window computed at this date)_ |
| Limitations | values are crowd-sourced estimates, not transfer fees; appearance coverage limited to some leagues; one snapshot |

**Data profile (before cleaning):** shape, dtypes, describe(), unique counts and the target distribution. Put the full table in Appendix B.

**Sensitive columns and leakage:**

| Column | Issue | Decision |
|---|---|---|
| `player_id`, `name` | identifiers / personal names | not features; display only |
| `highest_market_value_in_eur` | target leakage (all-time peak ≥ current value) | dropped |
| `image_url`, `url`, `agent_name` | identifiers / irrelevant | dropped |
| _…_ | | |

## 3. Data cleaning
> Write: owner R1. Every decision gets a reason and before/after evidence.

| Step | Before | After | Justification |
|---|---|---|---|
| Keep active players (last season 2025) with a value | _…_ | _…_ | _…_ |
| Duplicates on `player_id` | _…_ | _…_ | _…_ |
| Missing caps → 0 + `caps_missing` flag | _…_ | _…_ | _…_ |
| Missing height → position median (fitted on train) | _…_ | _…_ | _…_ |
| Missing league → "UNKNOWN" + `no_league` flag | _…_ | _…_ | _…_ |
| Invalid values (height, negative contract) | _…_ | _…_ | _…_ |

**Outliers:** detection method (IQR on log value and minutes, Z-score), counts, and the decision (kept / capped / removed) with the reason. Add a before/after boxplot.

## 4. Exploratory data analysis
> Write: owner R3.
- **4.1 Univariate:** target histogram (raw and log), numeric histograms and boxplots, count plots of categories.
- **4.2 Bivariate:** correlation heatmap, value vs age, value by league/position, value vs minutes, groupBy summaries.
- **4.3 Multivariate:** VIF table, rare categories, invalid combinations, PCA (optional).
- **4.4 Key insights** (at least 3, each with a number and a figure reference):
  1. _…_
  2. _…_
  3. _…_

## 5. Preprocessing and feature engineering
> Write: owners R1 + R4.
- X / y definition. Train/test split: method, sizes, seed, and why a random split is valid (one row per player). Add the temporal holdout if done.
- Pipeline: imputers, scaler, encoder (`min_frequency`, `handle_unknown`), all fitted on train folds only.
- Engineered features and the reason for each.
- With vs without new features (CV on train):

| Feature set | Model | CV R² | CV MAE (log) |
|---|---|---|---|
| Profile only | _…_ | | |
| + 12-month performance | _…_ | | |
| + our new features | _…_ | | |

## 6. Modelling
> Write: owner R4.
- Algorithms and why each one: Ridge (linear baseline), Random Forest (bagging), HistGradientBoosting (boosting). Plus the dummy median baseline.
- Process: default → 5-fold CV → hyperparameter search (ranges listed) → tuned CV.

| Model | Default CV R² | Tuned CV R² | Best params | Fit time (s) | Complexity |
|---|---|---|---|---|---|
| Dummy (median) | | — | — | | — |
| Ridge | | | | | |
| Random Forest | | | | | |
| HistGradientBoosting | | | | | |

- Final model choice and the reason.

## 7. Evaluation (test set, used once)
> Write: owner R4.

| Metric | Value |
|---|---|
| R² (log) | _…_ |
| MAE (log) / RMSE (log) | _…_ |
| MAE (EUR) | _…_ |
| Median absolute % error | _…_ |

- Residual plot and actual-vs-predicted plot, with interpretation.
- Error by value band (table) and by league/position.
- **Reliability check:** P10–P90 quantile interval coverage and mean width, plus a binned predicted-vs-actual plot.
- **Error analysis:** the 10 largest over- and under-predictions and the likely reasons.

## 8. Explainability (SHAP)
> Write: owner R5.
- Global: bar and beeswarm plots, top features in plain language. SHAP is in log units, so +0.69 ≈ ×2.
- Local: waterfall plots for 2–3 players, explained in one paragraph each.
- Dependence plots (age, contract months).
- Comparison with football domain knowledge: where SHAP agrees and where it surprises.
- Bias and limitations: errors by league and nationality group, proxies, data gaps.

## 9. Deployment – Streamlit app
> Write: owner R5. Screenshots with captions.
- What the app does; it loads the full fitted pipeline and the feature schema.
- Input validation rules: types, ranges, required fields, unknown categories, impossible combinations. Include an example error message.
- Output: estimate, 80% range, SHAP explanation, honest label ("model estimate, not a transfer fee").
- Deployment link, or exact launch steps.

## 10. Conclusion
- Success criteria: met or not, with the table from section 1.
- Limitations.
- Future work.

## 11. Original work and what we changed
> Required.

This project builds on **[football-player-market-value-prediction](https://github.com/Anubhav1989/football-player-market-value-prediction)** by Anubhav1989 (MIT License).

| Area | Original | Our version |
|---|---|---|
| Code structure | 8 notebooks | _…_ |
| Test-set usage | inspected in several notebooks | _used once_ |
| Cleaning evidence | partial | _…_ |
| Models | 6 models, GB tuned | _…_ |
| Uncertainty | none (README mentions a range) | _…_ |
| Explainability | none | _…_ |
| App | Flask app referenced but missing from repo | _…_ |
| Requirements | full pip freeze | _…_ |

## 12. Team contributions
| Member | Role | Main contributions |
|---|---|---|
| _…_ | Data & cleaning | _…_ |
| _…_ | EDA | _…_ |
| _…_ | Modelling | _…_ |
| _…_ | XAI & app | _…_ |
| _…_ | Report & QA | _…_ |

## References
1. D. Cariboo, *Football Data from Transfermarkt*, Kaggle (CC0). https://www.kaggle.com/datasets/davidcariboo/player-scores
2. dcaribou/transfermarkt-datasets. https://github.com/dcaribou/transfermarkt-datasets
3. Anubhav1989, *football-player-market-value-prediction* (MIT). https://github.com/Anubhav1989/football-player-market-value-prediction
4. Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions* (SHAP).
5. scikit-learn documentation. https://scikit-learn.org

## Appendix
- A. How to run (copy from README).
- B. Full data profile table.
- C. Hyperparameter search spaces.
- D. Extra SHAP and EDA plots.
