# Explainable Football Player Market-Value Prediction
### Machine Learning course project – Final report

| | |
|---|---|
| Team | _Name 1, Name 2, Name 3, Name 4, Name 5, Name 6_ |
| Course / instructor | _…_ |
| Date | 4 December 2026 |
| Repository | https://github.com/aaaah969/football-player-value-ml |
| App | https://football-player-value-ml.streamlit.app |

Every number in this report comes from our own run. The source notebook, script or file is named next to it.
The test set was scored **once**, in section 7, through `ml_pipeline/guard.py`, which locks it after one use
(`test_touches = 1` in `ml_pipeline/.guard_state.json`; `tests/test_src.py` checks it).
Every other result in sections 5–8 comes from 5-fold cross-validation on the training set (out-of-fold, "OOF").

> **Update 2026-12-06.** Sections 1–12 describe the graded model (iteration 1). After the deadline we built an upgrade and tested it
> honestly on a later year (§13: median error 46.4% → 25.2%). The iteration-1 counter now reads `test_touches = 3`, not 1,
> after an incident in which the same frozen model re-scored the old test set twice (§13.5). No result or choice changed.
> The iteration-3 results are live in the app as the opening page **Fair value check** (§9, merged into `main` on 2026-12-06).

---

## 1. Problem definition
- **Real-world problem:** clubs and scouts need a quick, explainable first estimate of what a player is worth, to spot
  over- and under-priced players and to rank transfer targets.
- **Users:** scouts, club analysts, and students of the transfer market. It is not a tool for setting fees.
- **Why ML helps:** value depends non-linearly on age (it peaks at 26–29), league, playing time and contract length,
  and these interact. That is hard to weigh by hand for 18,000 players.
- **Objectives:**
  1. Predict a player's Transfermarkt market value from information available on the reference date.
  2. Give an honest range for every estimate, not only one number.
  3. Explain every estimate in plain words (SHAP).
  4. Deliver it as a validated web app, with the test set used once.
- **Task type:** supervised regression.
- **Target:** `log1p(market_value_in_eur)`, converted back with `expm1` for reporting in euros.
- **Unit and population:** one active player (last season 2025) with a published value. 18,404 players.
- **Prediction time:** reference date **2026-06-12**. Only information known on that date is used.
- **Features:** profile (age, height, position, foot, nationality, league, caps, contract) and the last 12 months of
  matches (games, minutes, goals, assists, cards, per-90 rates). There are 26 in total (section 5).

**Success criteria (agreed at Gate A, before any model was trained; `ml_pipeline/PIPELINE.md`):**

| Criterion | Target | Achieved | |
|---|---|---|---|
| R² (log scale, test, once) | ≥ 0.70 | **0.733** | ✅ met |
| Median absolute % error (test, once) | ≤ 40% | **46.4%** | ❌ not met |
| Beats a median dummy baseline | clearly | dummy CV R² −0.012 vs 0.726 | ✅ met |
| 80% interval coverage | 77–83% | **80.0%** OOF on train (73–84% per value band) | ✅ met (measured OOF; the test set stays locked) |

## 2. Data

| Item | Value |
|---|---|
| Source | *Football Data from Transfermarkt* (David Cariboo), Kaggle `davidcariboo/player-scores`; the large tables come from the author's public mirror (transfermarkt-datasets) |
| Collection method | Scraped from transfermarkt.com by the dataset author and updated in batches |
| License | CC0 1.0 (public domain); the underlying values are © Transfermarkt and used here for education |
| Tables used | `players.csv` (profile and target; 50,149 × 26) and `appearances.csv` (1.89 M match rows, used for 12-month form). `player_valuations`, `clubs` and `games` were downloaded but are **not** used (see the leakage table) |
| Snapshot / reference date | `players.csv`: Kaggle snapshot, current to July 2026. Downloaded tables: snapshot 2026-09-05. Every feature uses dates **≤ 2026-06-12** only, so the later rows are filtered out |
| Limitations | values are crowd-sourced estimates, not transfer fees; `appearances.csv` covers the main competitions only (55% of active players have no match in the window); one snapshot, so there is no history of value changes |

**Data profile before cleaning** (`notebooks/task1_data_cleaning_eda.ipynb` §01):
- **Size:** 50,149 players × 26 columns, 24 MB. Dates are stored as text.
- **Target availability:** only 41,528 players have a market value.
- **Target spread:**
  - It runs from €10k to €200M. The median is €275k and the mean is €1.5M.
  - It is very right-skewed (skewness 11.8). 70% of players are under €0.5M and 96 are over €50M.
- **Missing values:** 13 columns have some (`ml_pipeline/figures/01_missingness.png`). The worst is `current_national_team_id`, at 86.7% missing.
- Full profile: `ml_pipeline/data_profile.json`.

**Sensitive columns and leakage** (Task 1 §1.5 and §2.1; Task 2 §1.1):

| Column | Issue | Decision |
|---|---|---|
| `player_id`, `name` | identifiers / personal names | not features; display only (app search) |
| `highest_market_value_in_eur` | **target leakage**: the career peak is ≥ today's value in 100% of rows and equal to it in 38.9% | dropped |
| `image_url`, `url`, `player_code`, `agent_name` | identifiers, links, personal data (`agent_name` has 3,954 values) | dropped |
| `city_of_birth`, `country_of_birth`, `first_name`, `last_name` | personal, high cardinality, or overlaps citizenship | dropped |
| `current_club_id`, `current_club_name`, `current_national_team_id` | IDs; 86.7% missing for national team | dropped |
| club total market value (`clubs.csv`) | the sum includes the player's own value, so it contains the target | not used |
| target encoding of league or club | uses *y* | not used; one-hot encoding instead |
| appearances after 2026-06-12 | future information | filtered out |
| `country_of_citizenship` | nationality is a protected-looking attribute | kept as the "selling market" proxy and checked for bias in §8 |

## 3. Data cleaning
Source: `notebooks/task1_data_cleaning_eda.ipynb` §02 and `src/data.py`. Each rule has a reason and a before/after count.

| Step | Before | After | Justification |
|---|---|---|---|
| Keep active players (last season 2025) with a value | 50,149 rows | 18,404 rows | older seasons are retired players with stale values; a missing target cannot be imputed |
| Duplicates on `player_id` / full rows | 0 / 0 | 0 / 0 | none found. 433 rows share a name, but have different birth dates and countries (e.g. two Aaron Ramseys), so they are different people and all kept |
| Missing caps → 0 + `caps_missing` flag | 4,496 missing | 0 missing, flag = 1 for 4,496 | median value: missing €400k, zero caps €500k, has caps €700k. So "missing" behaves like "few caps", and the flag keeps the difference |
| Missing league → `UNKNOWN` + `no_league` flag; renamed to `league_id` | 2,194 missing | 0 missing | a club outside the tracked leagues is real information |
| Missing foot → `unknown`; position "Missing" / no sub-position → `Unknown` | 1,404; 29 (the same 29 rows) | 0 | no safe guess; keep the rows |
| Impossible heights (17–19 cm) → NaN | 705 missing + 8 impossible | 713 missing | typing errors. The **median** fill is learned later, inside the training pipeline (the original project imputed on all rows, test included) |
| Missing contract date | 3,434 | kept as NaN | Task 2 adds `has_contract_info` and imputes inside the pipeline: missing contract info is itself a signal |
| Columns | 26 | 15 | IDs, personal data and the leak column dropped (section 2) |

**Outliers** (Task 1 §2.3–2.4):

| Column | IQR outliers | \|z\| > 3 | Decision |
|---|---|---|---|
| market value (raw) | 2,387 (13%) | 350 | **keep all rows, model `log1p(value)`** |
| log1p(market value) | 176 | 31 | (after the log) |
| height | 41 | 28 | keep: 155–210 cm is human |
| international caps | 2,119 | 488 | keep: long careers are real |
| age | 55 | 31 | keep: 16–46 is plausible |

The top values are Haaland and Yamal (€200M) and Mbappé (€180M). They are real stars, not errors. We compared four treatments of the target:

| Treatment | Rows kept | Skewness | Max |
|---|---|---|---|
| keep raw | 18,404 | 8.07 | €200M |
| cap at IQR high | 18,404 | 1.22 | €4.6M |
| remove IQR outliers | 16,017 | 1.77 | €4.5M |
| **log1p transform** | **18,404** | **0.41** | 19.11 (log) |

Removing outliers deletes the players scouts care most about, and capping changes their true value.
The log keeps every row, makes the target almost symmetric, and turns errors into relative errors.

## 4. Exploratory data analysis
Source: `notebooks/task1_data_cleaning_eda.ipynb` §03. Figures: `ml_pipeline/figures/02_*.png`.

- **4.1 Univariate** (in scope):
  - Age is centred on 26 (16–46, skew 0.43). Height is almost normal (182 ± 7 cm).
  - Caps (skew 3.5) and international goals (skew 11.9) are heavily skewed.
  - Contract months left peak at 12–24.
  - 66% of players are right-footed.
  - The log target has skew 0.41.
- **4.2 Bivariate:**
  - League separates value most clearly: the Premier League (GB1) median is **€12M**, against €3–4M in the other top-5 leagues.
  - Value has an inverted-U shape over age.
  - Goalkeepers are cheapest (median €300k vs €600–700k for outfield players).
- **4.3 Multivariate:**
  - Spearman correlation with log value: contract months +0.45, caps +0.25, `no_league` −0.23, age −0.05.
  - All VIF values are < 2 (age 1.31, caps 1.80), so there is no harmful multicollinearity.
- **4.4 Key insights:**
  1. **League is the strongest single split.** The Premier League median is €12M, 3–4× the next leagues (Task 1 §3.5 groupBy).
  2. **Age matters but correlation hides it.** Spearman is only −0.05, yet the median value by age band rises to a peak at **27–29** in every position and drops sharply after 33 (Task 1 §3.5). This is why Task 2 adds `age_sq`, and why trees are a better fit.
  3. **Contract length is the strongest monotonic signal** (+0.45). A long contract means a club must be paid to release the player.
  4. **The target is extremely skewed** (8.07 in scope). A model on raw euros would be dominated by ~100 stars, so we model the log.

## 5. Preprocessing and feature engineering
Source: `notebooks/task2_features_preprocessing.ipynb`, `src/features.py`.

**X and y.**
- X = 26 features. y = `log1p(market_value_in_eur)`.
- One row per player (uniqueness checked).

**Split.**
- `guard.split`, random 80/20, seed 42: **14,723 train / 3,681 test**, 0 overlap.
- The test fingerprint is saved, so the test set can be scored once only.
- A random split is valid here:
  - each player appears once;
  - there is one snapshot date, so no player or time period can sit on both sides;
  - birth and contract dates were turned into numbers (age, months left), so they are not event times.
- Both sets have the same target distribution (medians 13.30 vs 13.22; `ml_pipeline/figures/04_train_test_target.png`).
- No separate validation set: model choice uses 5-fold CV inside the training set.
- A temporal holdout was **not** done (future work, §10).

**Pipeline** (`ColumnTransformer`, learned on training rows only and re-learned inside every CV fold):

| Columns | Method | Why |
|---|---|---|
| 16 numeric | median impute + `StandardScaler` | robust to skew; Ridge needs scaled inputs. Learned medians: height 182 cm, contract 18.6 months |
| 5 binary flags | passthrough | already 0/1 |
| `position`, `sub_position`, `foot` | most-frequent impute + one-hot, `handle_unknown="ignore"` | no natural order |
| `league_id`, `country_of_citizenship` | one-hot, `min_frequency=50`, `handle_unknown="infrequent_if_exist"` | 118 of 173 countries have < 50 training players and are merged into one `infrequent` column (country: 56 columns instead of 173); all 33 leagues keep a column |

The result is **26 features → 133 model columns**, with 0 missing values. The scaled test means are close to, but not exactly, 0, which proves the scaler learned from train only.

**Engineered features** (none uses the target):

| Feature(s) | Why |
|---|---|
| `age`, `age_sq` | dates are not usable by models; age has a peak shape, and `age_sq` lets a linear model bend |
| `contract_months_left` (expired → 0), `has_contract_info`, `contract_expiring_12m` | contract length is the strongest signal; an expiring contract lowers the fee |
| `intl_goals_per_cap` | national-team scoring rate, not just volume |
| `games`, `minutes`, `goals`, `assists`, `yellow`, `red` | form and playing time in the 365 days before the reference date (155,663 match rows, 8,915 players) |
| `goals_per90`, `assists_per90` (0 under 270 min), `minutes_share` | rates instead of totals; the 270-minute floor avoids fake rates from one short game |
| `has_recent_games` | 0 minutes can mean "plays in an untracked league", not "bad player" |

**With vs without the new features** (5-fold CV on train, same folds; `scripts/feature_ablation.py` → `models/report_feature_ablation.csv`):

| Feature set | Model | CV R² | CV MAE (log) | median APE |
|---|---|---|---|---|
| 1. Profile only (12 features) | Ridge | 0.504 ± 0.013 | 0.877 | 61.4% |
| | HistGB (tuned) | 0.628 ± 0.008 | 0.747 | 54.1% |
| 2. + 12-month counts (18) | Ridge | 0.621 ± 0.010 | 0.762 | 55.2% |
| | HistGB (tuned) | 0.724 ± 0.007 | 0.643 | 47.9% |
| 3. + our new features (all 26) | Ridge | **0.686 ± 0.009** | 0.693 | 51.5% |
| | HistGB (tuned) | **0.726 ± 0.005** | 0.641 | 47.8% |

What the table shows:
- **12-month performance is the biggest gain:** +0.10 R² for HistGB and +0.12 for Ridge.
- **Our engineered features help Ridge a lot** (+0.065: `age_sq`, rates and flags give a linear model shapes it cannot build itself). They help HistGB only a little (+0.002), because trees already find curves and interactions on their own.

## 6. Modelling
Source: `notebooks/task3_model_comparison.ipynb`, `src/train.py`. Every model sits in the same pipeline (preprocessing + estimator), gets the same features and is scored on the same 5 `KFold` folds (shuffled, seed 42) on the training set only.

**Algorithms:**
- **Median dummy:** the floor every model must beat.
- **Ridge:** a linear baseline with readable weights. The L2 penalty keeps it stable with overlapping one-hot columns.
- **Random Forest:** bagging of deep trees. It captures non-linear effects without scaling.
- **HistGradientBoosting:** boosting. Trees are built one after another, each fixing the last one's errors. It is usually the strongest family on tabular data of this size.

**Process.**
1. Defaults → 5-fold CV.
2. `GridSearchCV` (Ridge) or `RandomizedSearchCV` (RF: 10 draws, HistGB: 20 draws) on the same folds. The search spaces are in Appendix C.
3. The tuned settings are re-checked with the same CV loop.

| Model | Default CV R² | Tuned CV R² | Best params | Fit time / fold (s) | Train R² (gap) |
|---|---|---|---|---|---|
| Dummy (median) | −0.012 ± 0.003 | — | `strategy="median"` | 0.09 | −0.012 (0.000) |
| Ridge | 0.686 ± 0.009 | 0.686 ± 0.009 | `alpha=1.0` | 0.1 | 0.692 (0.006) |
| Random Forest | 0.683 ± 0.006 | 0.686 ± 0.007 | 200 trees, `min_samples_leaf=2`, `max_features=0.5`, no depth limit | 11.6 | 0.921 (**0.234**) |
| **HistGradientBoosting** | 0.723 ± 0.007 | **0.726 ± 0.005** | `learning_rate=0.0688`, `max_iter=800`, `max_leaf_nodes=31`, `min_samples_leaf=40`, `l2_regularization=1.0` | 1.3 | 0.787 (0.061) |

Source: `models/task3_cv_comparison.csv`. Supporting CV metrics for tuned HistGB: MAE (log) 0.641, RMSE (log) 0.833, MAE €1.41M, median APE 47.8%.

- **Generalisation:**
  - Ridge barely overfits (gap 0.006), but it misses non-linear effects.
  - Random Forest memorises the training players (train 0.956 → CV 0.683 with defaults).
  - HistGB has a moderate gap.
- **Tuning gained ≤ 0.004 R².** The features limit performance more than the settings do.
- **Final choice: tuned HistGradientBoosting.**
  - It has the best mean CV R² and the lowest spread.
  - Its lead over the runner-up is 0.039, about **5× the fold noise** (std 0.007).
  - It is the best or equal model in every value band (median APE > €10M: ~42% vs 49–58% for the others).
  - It is 8× faster than Random Forest.
  - It was refit on all 14,723 training players and saved as one file with its preprocessing: `models/task3_best_pipeline.joblib`, 0.6 MB, reload check passed.

## 7. Evaluation (test set, used once)
Scored by `guard.final_test` on 2026-12-04 (touch 1). The result was logged in `ml_pipeline/PIPELINE.md` and the predictions saved to `models/task3_test_predictions.csv`.
Re-running the notebook or `src/evaluate.py` prints this frozen result; it never scores again.
*(Exception, 2026-12-06: an approval line worded as an override briefly re-opened the lock, see §13.5.)*

| Metric | CV on train (5 folds) | **Test (once)** |
|---|---|---|
| R² (log) | 0.726 ± 0.005 | **0.733** |
| MAE (log) / RMSE (log) | 0.641 / 0.833 | **0.626 / 0.830** |
| MAE (EUR) | €1.41M | **€1.37M** |
| Median absolute % error | 47.8% | **46.4%** |

- **The CV estimate was honest.** The test R² is inside the expected range and every error metric is slightly better on test, so there is no sign that we tuned to our own folds.
- **Plots** (`ml_pipeline/figures/12_best_model_oof.png`; Task 3 §10 for the test version):
  - Points follow the diagonal and residuals are centred on 0.
  - Predictions are **pulled towards the middle**: very cheap players are over-valued and stars under-valued.
  - The spread is widest for cheap players.
- **Error by value band** (OOF, tuned HistGB; Task 3 §07.2):

  | Band | < €0.5M | €0.5–2M | €2–10M | €10–50M | > €50M |
  |---|---|---|---|---|---|
  | players | 7,066 | 3,823 | 2,912 | 824 | 98 |
  | median APE | 50.2% | 44.4% | 51.2% | 41.6% | 41.8% |

- **Error by league** (OOF; `ml_pipeline/figures/13_error_by_league.png`):
  - The error is lowest in Australia (36%), Ukraine (37%) and the Premier League (39%).
  - It is highest in Argentina (64%) and Brazil (56%), where many players have no match data.
  - No match data: 50% error; with match data: 46%.
- **Reliability check** (Task 4 §01, OOF on train; the test set was not opened again for this). Three 80% interval methods were compared, each built without the fold it is scored on:

  | Method | Coverage | Coverage > €50M | Median width (high ÷ low) |
  |---|---|---|---|
  | A: quantile models (P10–P90 `HistGB`, `loss="quantile"`) | 73.8% (too narrow) | 29.6% | ×6.1 |
  | **B: split-conformal ± q** | **80.0%** | **83.7%** | ×7.6 |
  | C: conformalised quantile regression | 80.0% | 42.9% | ×7.9 |

  **We chose B.** It is the only method that keeps its promise in every value band (73–84%; weakest: €2–10M at 73%). Its parameter is q = 1.016 on the log scale, so the **range is prediction ÷ 2.76 to × 2.76** (`models/task4_interval_card.json`).
  Calibration (`ml_pipeline/figures/13_calibration.png`): the mean prediction is within **0.05 log units (~5%)** of the mean actual value in all 10 predicted-value deciles. Intervals promised at 50–95% deliver 50–95%.
- **Error analysis** (Task 3 §7.1 and Task 4 §2.6, OOF):
  - **Minimum-value players** (€10–25k), mostly in Argentina and Brazil, are predicted at €0.4–1M. Their profile looks like an ordinary professional's; the price reflects things not in the data (reserve role, injury, contract trouble).
  - **Young prospects without match data** are under-valued. For example, Santiago Beltrán (22, goalkeeper, ARG1) is worth €9M but was predicted €0.27M. **9 of the 10 largest misses have no match data**, and most are 18–23 years old.
  - **Data errors or fame:** Kurt Zouma at €25M in the Romanian league is predicted €0.39M, which is probably a data issue. Cristiano Ronaldo (41, Saudi league) is predicted €2.3M against €10M, because fame and commercial value are not features.
  - **Stars are pulled down:** Mbappé is predicted €141M against €180M.

## 8. Explainability (SHAP)
Source: `notebooks/task4_reliability_explainability.ipynb` §02.
- **Method:**
  - `shap.TreeExplainer` on the tuned HistGB, run on 3,000 training players.
  - SHAP values add up exactly to every prediction (max gap 2e-13).
  - The 133 one-hot columns are summed back into the 26 real features.
- **Units:** SHAP is in log units, so +0.69 ≈ ×2 and −0.69 ≈ ÷2. The start value (mean prediction) is 13.47 log, about €0.71M.

**Global importance** (`ml_pipeline/figures/13_shap_global.png`; `models/task4_shap_global.csv`), share of total |SHAP|:

| league | age | minutes (12 m) | contract months left | games (12 m) | caps | nationality | minutes share | caps missing |
|---|---|---|---|---|---|---|---|---|
| 14.1% | 11.9% | 11.5% | 10.8% | 10.2% | 7.3% | 7.1% | 5.3% | 5.3% |

**What the global picture says:**
- Recent playing time (minutes + games + minutes share, about **27%**) is the biggest *group*: the model rewards regular starters most.
- Height, foot and cards matter very little.
- In the beeswarm, high minutes, caps and contract length push value up; `caps_missing = 1` pushes it down.

**Dependence plots:**
- **Age:** an upside-down U. The push peaks at 26–29 (+0.27) and falls to as low as −2 log units (÷7) at 35+.
- **Contract months:** an almost straight staircase, from −0.35 at 0 months to +0.9 at 60 months.
- **Caps, minutes and goals per 90:** they rise steeply at first, then flatten.
- **Height:** within ±0.1, so practically no effect.

**Local explanations** (waterfalls, OOF predictions):
- **Kylian Mbappé**, star: predicted €141M against an actual €180M.
  - Every feature pushes his value up. The biggest pushes are 47 games (+1.18), 3,756 minutes (+0.76), 104 caps (+0.64) and 64 international goals (+0.54).
  - The model is still about 20% low. This is the ceiling effect for top stars.
- **Matthias Köbbing**, typical (goalkeeper, Ligue 1): predicted €0.6M against an actual €0.1M.
  - On paper (age, league, contract) he looks like an average player.
  - His real squad role is not in the data.
- **Santiago Beltrán**, worst miss (22, goalkeeper, Argentina): predicted €0.27M against an actual €9M.
  - Being a goalkeeper (−0.39) and having 0 games (−0.25) push him down.
  - The market values his potential, which no feature measures.

**Comparison with football domain knowledge:**

| Football knowledge | What SHAP shows | Agree? |
|---|---|---|
| The Premier League pays the most | `GB1` has the highest league push (+0.85 ≈ ×2.3); Scotland, Ukraine and Denmark are the lowest (−0.7 to −0.85) | ✅ |
| Players peak at 25–29 and lose value after 30 | the push peaks at 26–29 (+0.27) and is −0.67 after 32 | ✅ |
| A long contract raises the fee | a steady rise, up to +0.9 | ✅ |
| Regular starters are worth more | minutes + games are the biggest group | ✅ |
| Goalkeepers are cheaper | goalkeeper push −0.28; other positions near 0 | ✅ |
| Mexico and Brazil are mid-level leagues | `MEX1` (+0.76) and `BRA1` (+0.65) get large *positive* pushes | ⚠️ surprise: the dataset tracks a selective, more expensive set of players there. The model learned the dataset, not the real market |

**Bias and limitations** (`ml_pipeline/figures/13_bias_league_nationality.png`; `models/task4_bias_by_*.csv`; all 14,723 OOF predictions):
- **Flag rule:** a group is flagged when its median signed error is beyond ±20% and it has at least 100 players. **No league and no nationality is flagged.**
- **By league:** the median error ranges from −11% (Mexico) to +15%.
- **By nationality:** it ranges from −13% (England) to +19% (Switzerland, the closest to the line).
- **Honesty differs more than bias:** the 80% range covers only **63% of Argentina's league** and 68% of Argentine players, against 88–91% in Ukraine, Russia and Australia.
- **Nationality as a proxy:** nationality acts as a proxy for the selling market, not a judgement on any country. These are data effects (league coverage, missing match data).

## 9. Deployment – Streamlit app
**Live:** https://football-player-value-ml.streamlit.app (Streamlit Community Cloud, Python 3.12, pinned
`app/requirements.txt`). Every push to `main` redeploys it. The app has four pages behind `app/streamlit_app.py`:
**Estimate a value** (`app/app_pages/estimate.py`, logic in `app/predictor.py`; this section), **Fair value check**
(`app/app_pages/fair_value_check.py`, iteration-3 model; see below), **Value predictor** (`value_predictor.py`, the saved
iteration-3 model on changed or typed-in inputs) and **Data explorer** (`data_explorer.py`, the 2022–2025 data). The app opens on **Fair value check**, the
newer model; **Estimate a value** is at `/estimate`. The logic of every page stays outside Streamlit so it
can be tested.
Screenshots (local run of the app, 2026-12-22; files in `report/screenshots/`):

| Fair value check – market board (opening page) | Fair value check – player view |
|---|---|
| ![Market board](screenshots/app_1_market_board.png) | ![Player view](screenshots/app_2_player_view.png) |
| **Fair value check – "Can you trust it?"** | **Value predictor – what-if** |
| ![Can you trust it](screenshots/app_3_trust.png) | ![Value predictor](screenshots/app_5_value_predictor.png) |
| **Data explorer – skewness** | **Estimate a value – what-if player** |
| ![Data explorer](screenshots/app_6_data_explorer.png) | ![Estimate a value](screenshots/app_4_estimate.png) |

Player photos via Wikimedia Commons: Erling Haaland by Jahrenvisuals (CC BY 4.0), all others by Bryan Berlin (CC BY-SA 4.0).

**What it does:**
- **Loading:** it loads the full fitted pipeline (`models/task3_best_pipeline.joblib`), the interval card and `models/app_schema.json`. Input limits and category lists come from the **training split only**.
- **Page "Estimate a value", tab "💶 Estimate a value":**
  - Search an existing player: you see their real value and a train/test label.
  - Or change any input as a what-if player.
  - The app rebuilds the 26 features with exactly the Task 2 rules. A test checks this on 300 players.
- **Tab "📊 How the model works":** metrics, SHAP importance, the CV comparison table, bias by league, and limits.

**Input validation** (`predictor.validate`, 17 tests in `tests/test_predictor.py`):
- **Types and ranges:** numbers must be inside training-derived limits.
- **Required fields** must be filled.
- **Unknown categories** are refused.
- **Impossible combinations are errors:**
  - a sub-position that does not belong to the position;
  - minutes > 0 with 0 games;
  - more than 120 minutes per game;
  - goals or assists with 0 minutes;
  - more than 2 yellow + 1 red cards per game;
  - international goals without caps.
- **Warnings** (shown, but still estimated):
  - a value outside the training range;
  - a rare country (grouped as `infrequent`);
  - the "Other" league;
  - no matches in 12 months (the model's weakest case).
- **Example errors** (from a real run): a Goalkeeper with sub-position "Attacking Midfield" and 500 minutes in 3 games gives
  > *Sub-position 'Attacking Midfield' does not belong to position 'Goalkeeper'.*
  > *500 minutes in 3 games is impossible (max 120 per game, with extra time).*

**Output:**
- An estimate, an 80% range and the top 5 SHAP pushes in plain words.
- An honest label: *"model estimate of a Transfermarkt value, not a transfer fee"*.

**Example: Jonas Hofmann** (training player, Bundesliga):
- Estimate €1.18M, 80% range €0.43M–€3.26M. His actual value is €1.5M, inside the range.
- Reasons the app gives:
  - *age 33.9 lowers the value (×0.42)*
  - *league L1 raises it (×1.52)*
  - *12.6 contract months lowers it (×0.72)*
  - *1,288 minutes raises it (×1.34)*
  - *23 caps raises it (×1.32)*

**Page "Value predictor"** (iteration 3). Change a 2026 player's recent numbers, or describe a new player, and the saved
model gives a hypothetical value, its 80% range and the six biggest reasons. It computes no score, so the 2026 test stays
used once.

**Page "Data explorer"** (2022–2025 data only). Skewness and kurtosis before and after a transformation, a pairplot, and PCA
with player groups; the same analysis is in `report/eda_report.html`.

**Page "Fair value check"** (iteration 3, §13). For each of the 19,364 players in the 2026 snapshot it sets
Transfermarkt's value next to the model's value and 80% range and gives a verdict: below, within or above the range.
- **Market board:** filters (league, position, verdict, age, value), headline numbers, a clickable scatter of
  Transfermarkt against model value, league bars, and lists of the biggest discounts and premiums (players worth
  €1M+, ranked by how far outside their range they sit).
- **Player view:** search, the range rail (range, model value, Transfermarkt value, last year's value), the six biggest
  reasons as multipliers, and the value history with the date the model's data ends.
- **Can you trust it?:** the one-time 2026 test (typical error 25%, R² 0.876, 78.7% inside the range) and range
  coverage per league.
- **No re-scoring:** the page reads tables written once by `scripts/build_fair_value_data.py` from the saved 2026
  predictions (`models/fv_*`), so the app needs no LightGBM and the test count stays at 1. Logic and chart settings:
  `app/fair_value.py`, `app/fv_charts.py` (17 tests in `tests/test_fair_value.py`).
- **Honest wording:** a gap is a question, not proof of a mispricing; about 2 in 10 players fall outside the range by
  design.

**Run it locally:** `.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py`.

## 10. Conclusion
**Success criteria** (table in §1):
- R² ≥ 0.70: **met** (test 0.733).
- Beats the dummy: **met**.
- 80% interval coverage: **met** (OOF).
- Median % error ≤ 40%: **not met** (46.4%).

The model is good for **ranking and screening players**, with an honest ±×2.76 range. It is not good enough for exact prices.

**Limitations:**
- 55% of players have no match data in the window. This is the weakest case, and 9 of the 10 worst misses.
- Potential, fame and injuries are not in the features, so young prospects and famous veterans are under-valued.
- Stars are pulled towards the middle.
- League effects reflect which players the dataset tracks (Mexico, Brazil).
- The interval is less honest for South American players (63–68%).
- The data is one snapshot of crowd-sourced values, not transfer fees.

**Future work:**
*Items 1, 2 and 4 were done after submission: see §13.*

1. **Add the previous market value** (`player_valuations.csv`, dated ≤ reference date − 365 days) or youth-international data. This is the most promising route to the 40% goal. It needs a **new locked test split**; this test set cannot be used again.
2. **Temporal holdout:** train on the 2025-06-12 snapshot and test on 2026 values, to check stability over time.
3. **Wider match coverage** (more competitions).
4. **Group-wise intervals** (e.g. wider for South America).
5. **Monitoring** as in `ml_pipeline/PIPELINE.md` step 16. Retrain when R² < 0.70 or median APE > 50% on a new snapshot, or every transfer window.

## 11. Original work and what we changed
This project builds on **[football-player-market-value-prediction](https://github.com/Anubhav1989/football-player-market-value-prediction)**
by Anubhav1989 (MIT License; cloned at commit `2d600bb`). We first re-ran the original unchanged
(`docs/history/BASELINE_RUN.md`): every published number reproduces (tuned Gradient Boosting test R² 0.736, MAE €1.42M).
The full change log, one row per edit, is in `WHAT_WE_CHANGED.md`.

| Area | Original | Our version |
|---|---|---|
| Code structure | 8 notebooks (kept in `original_project/`) | 4 course-task notebooks, plus `src/` modules (`data`, `features`, `train`, `evaluate`), plus `scripts/run_all.py` (rebuilds everything from raw CSVs in ~100 s), 24 pytest tests and CI on every push |
| Test-set usage | scored in notebooks 04, 06 and 07; the tuned model was chosen partly by looking at it | **used once**, after model choice by CV. Locked with a fingerprint by `guard.split` / `guard.final_test` (`test_touches = 1`, checked by a test) |
| Leakage | height imputed on all rows (test included) | every learned step (medians, scaling, rare categories) is fitted on training folds only; the career-peak leak column is proven and dropped |
| Cleaning evidence | partial | a before/after count and a reason for every rule (§3); outlier treatments compared |
| Features | profile + performance; `red` created but silently dropped by the `ColumnTransformer` | 26 documented features including `red`, per-90 rates, contract and match-data flags; the value of each group is measured (§5) |
| Models | 6 models, GB tuned; test R² 0.736 | 3 families + a dummy, identical pipelines and folds, default → CV → tuned; CV R² 0.726, **test R² 0.733 once**. Not directly comparable: different features, and the original's test score helped pick its model |
| Uncertainty | none (README mentions a range) | 80% conformal range (÷/× 2.76), 3 methods compared, coverage 80.0% and per-band checks, calibration plot |
| Explainability | none | SHAP global, beeswarm, dependence and local waterfalls; domain comparison; bias by league and nationality |
| App | Flask `app.py` referenced but missing from the repo | live Streamlit app with input validation, range and plain-language SHAP; logic tested |
| Documentation | README | README, model card (`docs/MODEL_CARD.md`), pipeline record with dated gate approvals (`ml_pipeline/PIPELINE.md`), change log |
| Requirements | full 100-package `pip freeze` | short `requirements.txt` + exact `requirements-lock.txt` (installed by CI) + pinned `app/requirements.txt`; the original freeze kept as `original_project/requirements-original-freeze.txt` |

## 12. Team contributions
| Member | Role | Main contributions |
|---|---|---|
| _…_ | Data & cleaning | _…_ |
| _…_ | EDA | _…_ |
| _…_ | Modelling | _…_ |
| _…_ | XAI & app | _…_ |
| _…_ | Report & QA | _…_ |

AI assistance (Claude Code) was used for code and drafting. The rows marked "AI-assisted" in `WHAT_WE_CHANGED.md` were reviewed by the team.

## 13. After the graded work: upgrade and honest temporal test (iterations 2–3)
This section was added on 2026-12-06. Sections 1–12 stay as graded. Full records with dated gate approvals and every
figure: `ml_pipeline/iteration2/PIPELINE.md` and `ml_pipeline/iteration3/PIPELINE.md`; plan and weaknesses: `docs/history/UPGRADE_PLAN.md`.

### 13.1 Iteration 2 – new inputs (information only)
New features, all known on the reference date R = 2026-06-12 (`src/features_v2.py`, 48 features):
- **value history**, only valuations dated **≤ R − 365 days**: last value, its age, peak so far, number of valuations, value a year before that, trend, a "has history" flag;
- **multi-year form**: the year before the last 12 months, career totals, minutes by competition type;
- **club strength**: the club's league results in the last 12 months, and teammates' mean value dated ≤ R − 365 days (the player excluded).

Why the 365-day gap: a valuation dated on R *is* the target (a deliberate check gives R² 0.999). Leak tests in `tests/test_features_v2.py` enforce the cut-off.

5-fold CV on all 18,404 players (`models/it2_all_algorithms.csv`):

| Model | Median % error | R² (log) |
|---|---|---|
| Copy last year's value | 35.3% | 0.727 |
| Ridge | 32.3% | 0.852 |
| Random Forest | 27.3% | 0.875 |
| HistGB, tuned | 24.6% | 0.885 |
| XGBoost / CatBoost, tuned | 24.9% / 24.8% | 0.887 / 0.887 |
| LightGBM, tuned | 24.4% | 0.889 |
| Blend of the top 3 | 24.0% | 0.890 |

**These numbers are information only:** the CV included the 3,681 retired iteration-1 test players, so they are not a clean test.
They show where the gain comes from: the inputs (+0.15 R² from value history alone), not the algorithm (the top libraries are within 0.5 points).

### 13.2 Iteration 3 – yearly snapshots and a temporal test
No newer data release exists (the source paused updates; valuations end 2026-06-12), so we tested on time instead (`src/features_v3.py`):
- **Snapshot on date R** (12 June of 2022–2026) = every player valued in the 365 days before R. Target = their latest value up to R.
  Inputs = only what was known at R (value history ≤ R − 365 days, matches ≤ R, club and league from the valuation record, age at R).
- **Development:** 2022–2025, 96,932 player-rows. **Test:** the whole 2026 snapshot, 19,364 players, frozen by `guard.split` in
  `ml_pipeline/iteration3/` and scored once by `guard.final_test`.
- **Dropped caps and contract end:** the data stores them only as of 2026 (79% of the 2025 snapshot's contracts end after 2026-06-12), so using them for past years would leak the future. 41 features remain.
- **Validation forward in time, never shuffled** (the same player appears in several years): train 2022–23 → validate 2024; train 2022–24 → validate 2025. Every choice was made on these two folds.

| Model (re-tuned on the two folds) | Error 2024 | Error 2025 | R² 2024 / 2025 |
|---|---|---|---|
| Median dummy | 75.0% | 75.0% | −0.02 / −0.20 |
| Copy last year's value | 33.3% | 33.3% | 0.714 / 0.744 |
| Ridge | 31.7% | 31.0% | 0.825 / 0.829 |
| CatBoost (6 draws) | 26.8% | 25.5% | 0.870 / 0.870 |
| XGBoost (12 draws) | 26.6% | 25.5% | 0.862 / 0.868 |
| HistGB (12 draws) | 26.3% | 25.5% | 0.860 / 0.866 |
| **LightGBM (20 draws) – chosen** | **26.1%** | **25.2%** | **0.863 / 0.870** |
| Blend of the top 3 (not used: not better on both folds) | 26.2% | 25.1% | 0.863 / 0.869 |

**80% range.** A range per league × player type (no value history / age ≤ 21 / rest), scaled by a small model that predicts each player's uncertainty (`src/ranges_v3.py`), set from one year's errors and applied to the next.
Checked forward (2024 → 2025) it covered 78.6% overall with every player type within 1.5 points of 80%, but only 19 of 33 leagues stayed inside 75–85%.
Cause: Transfermarkt revalues each league at its own time, so a league's errors move as a block from year to year (league bias 2024 vs 2025: correlation 0.22).
That timing cannot be known without today's value. **Before the test**, with the user's approval, the range goal was changed from "every league" to "overall and every player type"; per-league coverage is still reported.

### 13.3 Final test – the 2026 snapshot, scored once
LightGBM retrained on 2022–2025 and scored once on 2026 (`ml_pipeline/iteration3/it3_06_final_test.py`, `models/it3_test_results.json`):

| 2026 test, 19,364 players | Iteration 3 model | Copy last year's value | Goal | |
|---|---|---|---|---|
| Median absolute % error | **25.2%** | 33.3% | ≤ 30% | met |
| R² (log) | **0.876** | 0.737 | ≥ 0.85 | met |
| MAE (log) | 0.381 | – | – | – |
| Median bias (actual − predicted, log) | −0.013 | – | – | – |
| Off by more than 2× | 15.5% | – | – | – |
| 80% range coverage, overall | **78.7%** | – | 75–85% | met |
| 80% range coverage, per player type | **77.9–78.8%** | – | 75–85% each | met |
| Leagues (≥ 200 players) inside 75–85% | 16 of 33 | – | reported only | – |

- The test matches the validation years (26.1% and 25.2%), so the forward-in-time checks were honest.
- Against iteration 1 (46.4% on its own test), the typical error is roughly halved. The two tests use different players and dates, so this is a guide, not an exact comparison.
- The iteration-2 CV (24.4% for LightGBM) was only slightly optimistic.

![Iteration 3 final test](../ml_pipeline/iteration3/figures/14_it3_final_test.png)

### 13.4 Where it still fails
Error analysis on the 2025 validation year (`models/it3_error_slices_2025.csv`):
- players without value history: **55%** (1,235 players); age ≤ 20: **50%**; age 21–23: 35%;
- leagues C1 44% and Argentina 43%; best Greece 13% and the Premier League 18%; players worth €10M+: 18–19%;
- the 500 worst misses are mostly **under-valued young breakouts** without match data: the inputs cannot see potential;
- predictions are calibrated (bias ≤ 4% per decile); copying last year's value is better only in two leagues (Norway, South Korea).

Limits: LightGBM and the per-league range idea were first chosen in iteration 2, which had seen 2026 values (a small selection bias; every setting was re-tuned on 2022–2025 only).
**Deployment (2026-12-06):** the iteration-3 model is live as the app's opening page **Fair value check** (§9). It shows the saved 2026 predictions for all 19,364 players (fair value, 80% range, verdict, SHAP reasons, value history); nothing is re-scored, and the app needs no LightGBM. The **Estimate a value** page (typed-in or what-if players) still runs iteration 1, because the new model needs value and match history as inputs.

### 13.5 Incident: the old test set was re-scored twice
The approval of the new test strategy was first written in `ml_pipeline/PIPELINE.md` as an "Override: final test" line. The guard read it as
permission to score the **iteration-1** test set again, and two runs of the test suite (`tests/test_src.py` calls `src/evaluate.py`) did so:
`test_touches` 1 → 3. It was the same frozen model with the same result (R² 0.7335), and no model, feature or setting was chosen from it.
With the user's approval the line was reworded so the old lock is closed again (the next test run left the counter at 3). The counter and
the two extra log lines were kept as the audit trail.

## References
1. D. Cariboo, *Football Data from Transfermarkt*, Kaggle (CC0). https://www.kaggle.com/datasets/davidcariboo/player-scores
2. dcaribou/transfermarkt-datasets. https://github.com/dcaribou/transfermarkt-datasets
3. Anubhav1989, *football-player-market-value-prediction* (MIT). https://github.com/Anubhav1989/football-player-market-value-prediction
4. S. M. Lundberg and S.-I. Lee (2017), *A Unified Approach to Interpreting Model Predictions*, NeurIPS (SHAP).
5. L. Breiman (2001), *Random Forests*, Machine Learning 45.
6. G. Ke et al. (2017), *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS.
7. Y. Romano, E. Patterson and E. Candès (2019), *Conformalized Quantile Regression*, NeurIPS.
8. scikit-learn documentation. https://scikit-learn.org

## Appendix
### A. How to run
```powershell
git clone https://github.com/aaaah969/football-player-value-ml.git
cd football-player-value-ml
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
# put appearances.csv in data/ (README -> "Get the large tables")
.\.venv\Scripts\python.exe scripts\run_all.py            # raw CSVs -> features -> frozen split check -> CV -> frozen test result
.\.venv\Scripts\python.exe scripts\feature_ablation.py   # §5 feature-set table (train CV only)
.\.venv\Scripts\python.exe -m pytest tests -q            # 24 tests
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

### B. Data profile
- Machine-readable: `ml_pipeline/data_profile.json`.
- Readable version: Task 1 §1.4–1.8 (dtypes, `describe()`, unique counts, missing values, value bands).

### C. Hyperparameter search spaces (`src/train.py`, 5-fold CV on train, scoring R²)
| Model | Search | Space |
|---|---|---|
| Ridge | `GridSearchCV` | `alpha` = 13 values from 10⁻³ to 10³ (log scale) |
| Random Forest | `RandomizedSearchCV`, 10 draws | `n_estimators` {200, 400}; `max_depth` {None, 15, 25}; `min_samples_leaf` {1, 2, 4, 8}; `max_features` {sqrt, 0.3, 0.5} |
| HistGB | `RandomizedSearchCV`, 20 draws | `learning_rate` log-uniform(0.02, 0.3); `max_iter` {200, 400, 800}; `max_leaf_nodes` {15, 31, 63}; `min_samples_leaf` {10, 20, 40}; `l2_regularization` {0, 0.1, 1} |

### D. Figures
All figures are in `ml_pipeline/figures/`, each with a one-line explanation in `ml_pipeline/PIPELINE.md` → *Figures*:

| Figure | What it shows |
|---|---|
| `01_missingness` | missing values per column |
| `02_target_balance` | target spread |
| `02_distributions` | distributions of the numeric columns |
| `02_correlations` | correlations between columns |
| `04_train_test_target` | target distribution in train vs test |
| `12_best_model_oof` | actual vs predicted, and residuals |
| `13_error_by_league` | error by league |
| `13_interval_coverage` | coverage of the 80% intervals |
| `13_calibration` | calibration of predictions and intervals |
| `13_shap_global` | SHAP global importance |
| `13_bias_league_nationality` | bias by league and nationality |

More plots (beeswarm, dependence, waterfalls, EDA grids) are inline in the four notebooks. Re-running the notebooks writes their figures and small result tables to `notebooks/outputs/task1/` … `task4/`; the files above remain the record of the original run.
