"""Explanations for every code cell of the 4 course notebooks.

NB[notebook] = list of (cell index, text that must appear in the cell, explanation).
The builder checks that every code cell of each notebook has exactly one explanation.
Mini-markup as in content_py.py. "Result:" lines give what the cell printed in our run.
"""

NB = {}

NB["task1_data_cleaning_eda"] = [
    (2, "import json", "**0.1 Imports.** Only what the notebook uses: pandas/NumPy, matplotlib and seaborn (charts), `scipy.stats` (z-scores), statsmodels (`variance_inflation_factor`, `add_constant` for the VIF), `display` and `json` (the run summary). Hides `FutureWarning` notes so outputs stay readable."),
    (4, "RANDOM_STATE = 42", """
**0.2 Configuration.**
- `RANDOM_STATE = 42`: fixed seed so the random sample repeats. `REF_DATE` = 2026-06-12: the project's "today" for age and contract length (the same in Tasks 2–4).
- Paths: `../data`, `../data/processed`, `CLEAN_FILE` (the frozen output, verified and never overwritten) and `OUTPUT_DIR = notebooks/outputs/task1` for this notebook's figures and tables.
- `pd.set_option(...)`: up to 40 columns, a wider line, numbers with thousands separators and 2 decimals. Prints the library versions."""),
    (6, "DATA_COLOR = \"#2a78d6\"", """
**0.3 Plot style and helpers.** One data colour, one accent colour, one fixed colour per position; no top/right frame lines, a light grid.
- `save_fig()` writes a figure to the output folder. `missing_table()` counts missing values per column. `iqr_bounds()`: the IQR rule (Q1 − 1.5·IQR … Q3 + 1.5·IQR). `outlier_summary()`: range, IQR fences, IQR outliers and |z| > 3 count per column. `years_between()`: date difference in years (÷ 365.25)."""),
    (8, "players = pd.read_csv", """
**1.1 Read data.** Loads `players.csv` and prints its size. It also reads only 2 rows of `appearances.csv` to list its columns (the full table is used in Task 2). `players.head(3)` shows the first 3 rows.
- Result: 50,149 players × 26 columns."""),
    (11, "players.sample(5", "**1.2 Random sample.** Shows 5 random rows (seeded, so always the same 5). Random rows show the data better than the first rows, e.g. retired players with last season 2012."),
    (14, "rows, cols = players.shape", "**1.3 Size.** `shape` gives (rows, columns); printed with a thousands separator. Result: 50,149 rows × 26 columns."),
    (17, "players.info(", "**1.4 Info.** For every column: non-missing count and type. `memory_usage=\"deep\"` measures the real memory (24 MB). It showed that dates are stored as text and only 41,528 players have a market value."),
    (20, "roles = {", "**1.5 Column roles.** A hand-written role for each column (ID, text, categorical, date, numeric, TARGET, LEAKAGE) shown next to its type. This decides what is kept, renamed or dropped: e.g. `highest_market_value_in_eur` is marked as leakage."),
    (23, "players.describe().T", "**1.6 Description (numbers).** Count, mean, std, min, quartiles and max of each numeric column; `.T` turns the table so columns become rows. It revealed heights of 17 cm (impossible) and a value range of €10k–€200M."),
    (24, "players.select_dtypes(exclude=", "**1.6 Description (text).** For text columns: count, number of unique values, most common value and its frequency (e.g. 202 nationalities, Brazil most common)."),
    (27, "uniq = players.nunique()", "**1.7 Unique values.** Number of different values per column and as % of rows. 100% = a pure ID (player_id, url); thousands of values = too many to use as categories (names, agents, cities)."),
    (30, "v = players[\"market_value_in_eur\"].dropna()", """
**1.8 Balance.** A regression target has no classes, so instead we cut the value into 5 bands with `pd.cut`, count players per band and draw the counts as bars (`1_8_value_bands.png`).
- `skew()` measures asymmetry (0 = symmetric). Result: skewness 11.8; 70% of players are under €0.5M and only 96 over €50M → the log transform later."""),
    (33, "has_value = players[", """
**2.0 Scope.** `pd.crosstab` counts players by last season and whether they have a value (last 5 seasons shown). Then we keep **last season 2025 and a value present** → `df`.
- Result: 50,149 → 18,404 active players with a market value."""),
    (36, "missing_table(df)", "**2.1 Missing values.** Missing count and % per column (the `missing_table` helper), only columns with missing values, sorted. Worst: national team ID 86.7%, agent 32%, caps 24.4%, contract date 18.7%."),
    (38, "caps_group = np.select(", """
**Evidence before filling.**
- `np.select` labels each player as "missing", "zero" or "has caps"; then the median value per group. Missing caps (€400k) behave like few caps, not like stars, so 0 + a flag is fair.
- Counts show `position == "Missing"` and missing `sub_position` are the **same 29 rows**.
- The 10 smallest heights show 8 values of 17–19 cm: typing errors."""),
    (41, "hi, cur = df[\"highest_market_value_in_eur\"]", "**Leakage proof.** The career-peak value is ≥ today's value in 100% of rows and equal in 38.9%; Spearman correlation 0.84. A model given this column would partly read the answer → dropped."),
    (44, "clean = df.rename(", """
**2.1 Apply the cleaning rules** (the same as `src/data.py → clean`):
- Rename the league column to `league_id`.
- `caps_missing` flag (made before filling), then caps and international goals → 0.
- `no_league` flag, then missing league → "UNKNOWN".
- Missing foot → "unknown"; position "Missing" → "Unknown"; missing sub-position → "Unknown".
- Heights < 150 cm → `NaN` (8 rows). The median fill waits for Task 2 (train only).
- Date text → real dates.
- Drop IDs, personal data, the leak column and `last_season`.
- Result: 18,404 × 15; left missing: height 713, contract date 3,434 (handled in Task 2)."""),
    (47, "print(\"Duplicate player_id:\"", "**2.2 Duplicates.** 0 duplicate IDs, 0 duplicate rows (with or without the ID). 433 rows share a name with another row, but the table shows different birth dates and countries: different people (two Aaron Ramseys), all kept."),
    (50, "age_years = years_between(", """
**2.3 Outlier detection.** `outlier_summary()` applies both rules to the value, log value, height, caps and age (age from the birth date):
- IQR rule: outside Q1 − 1.5·IQR … Q3 + 1.5·IQR. Z-score: |z| > 3 (`stats.zscore`).
- Result: 2,387 IQR outliers on the raw value but only 176 after `log1p`. Saved as `outlier_summary.csv`."""),
    (51, "fig, axes = plt.subplots(1, 4", "Boxplots of value (€M), log value, height and caps (`2_3_outlier_boxplots.png`); then the 8 most valuable players (Haaland, Yamal, Mbappé…). The extreme values are **real stars, not errors**."),
    (54, "v = clean[\"market_value_in_eur\"]", """
**2.4 Outlier treatment: 4 options compared** on the target: keep raw, cap at the IQR limit (winsorise), remove outliers, `log1p` transform. For each: rows kept, skewness, max.
- Result: log1p keeps all 18,404 rows and gives skewness 0.41 (almost symmetric); removing would delete 2,387 players, the stars scouts care most about.
- Two histograms show the raw value (a spike near 0) and the log value (a bell shape): `2_4_target_raw_vs_log.png`."""),
    (58, "def quality_profile(", """
**2.5 Save and verify.**
- `quality_profile()` counts rows, columns, missing cells, impossible heights, leakage columns and duplicate IDs; the before/after table: 26 → 15 columns, 44,966 → 4,147 missing cells, 8 → 0 impossible heights.
- `save_or_verify()` writes the clean table only if `players_task1_clean.csv` does not exist; otherwise it reloads the file (dates parsed, as Task 2 does) and asserts it equals the table rebuilt here. Result: **verified**, identical; the file used by Tasks 2–4 is never overwritten."""),
    (61, "eda = clean.assign(", "**EDA helper columns** (for charts only; Task 2 builds the real features): age, contract months left and `log_value`. `NUM` and `CAT` list the numeric and categorical columns to explore."),
    (63, "fig, axes = plt.subplots(2, 3", "**3.1 Univariate (numbers).** A histogram with a smooth curve (KDE) for each numeric column, plus mean, median, std, min, max and skew. Age ≈ 26, height almost normal, caps very skewed, log value skew 0.41."),
    (64, "fig, axes = plt.subplots(2, 2", "**3.1 Univariate (categories).** Bar charts of the 15 most common values of position, foot, league and nationality, with the total number of values in each title."),
    (67, "fig, axes = plt.subplots(2, 3, figsize=(18, 10))", """
**3.2 Feature vs target.** Six charts against log value:
- by position (boxplot, one colour per position), by age (dots + a median line per age), by league (the 12 highest medians), by foot, vs caps (log scale), vs contract months.
- Findings: the Premier League stands far above; value rises to a peak at 26–29 then falls (inverted U); longer contracts and more caps go with higher value; goalkeepers lowest."""),
    (70, "fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))", "**3.3 Feature vs feature.** Caps vs international goals (rise together), height by position (goalkeepers tallest), age vs caps (caps grow with age); then the share of each foot per position."),
    (73, "corr = eda[NUM", """
**3.4 Correlation.** Spearman correlation (rank-based, robust to skew) between numeric columns and flags, as a heatmap; then each column's correlation with log value, sorted by strength.
- Result: contract months +0.45, caps +0.25, age only −0.05: its up-then-down shape cancels out in one number, which is why `age_sq` is added later."""),
    (74, "vif_cols = [", """
**VIF (variance inflation factor):** how much a column is explained by the other columns. `add_constant` adds the intercept needed for the formula; VIF is computed for each column (index 0 = the constant is skipped).
- Rule: VIF > 5 = strong overlap. Result: all below 2 → no multicollinearity problem."""),
    (77, "eda.groupby(\"position\").agg(", "**3.5 GroupBy by position**: number of players, median and mean value, mean age and height. Attackers are worth most, goalkeepers least and are older and taller."),
    (78, "league_summary = eda.groupby(", "**GroupBy by league** (12 highest medians, full table saved as `league_summary.csv`): Premier League €12M vs €3–4M for the other top-5 leagues."),
    (79, "age_band = pd.cut(", "**Median value (€M) by position and age band** with `pivot_table`, also drawn as one line per position. In every position value peaks at 27–29 and drops after 33; goalkeepers peak later (30–32)."),
    (82, "run_summary = {", "**4.1 Run summary.** The key numbers of the run (rows, columns, impossible heights, skew before/after log, the leak column, the verified file, figure list, seed, versions) written to `outputs/task1/run_summary.json`."),
]

NB["task2_features_preprocessing"] = [
    (2, "import json", "**0.1 Imports.** pandas/NumPy, matplotlib, the scikit-learn preprocessing pieces, joblib (to read the saved preprocessor) and `guard` from `../ml_pipeline`, used here **read only** (fingerprint and overlap checks)."),
    (4, "RANDOM_STATE = 42", "**0.2 Configuration.** Seed 42 and 20% test (the frozen split), `REF_DATE` = 2026-06-12, the 365-day performance window, the 270-minute rule, the 50-player rare-category rule, the paths and `OUTPUT_DIR = notebooks/outputs/task2`. Prints the versions."),
    (6, "SPLIT_COLORS = {", """
**0.3 Plot style and helpers.** Train is always blue, test orange.
- `recreate_split()`: repeats `guard.split` without re-freezing: drop duplicates, the same `default_rng(42)` permutation, first 20% = test. It **raises** if the test fingerprint (or size) differs from `ml_pipeline/.guard_state.json`, or a row is in both sets.
- `same_table()`: same columns, equal numbers (missing = missing) and equal text."""),
    (8, "clean = pd.read_csv(PROCESSED_DIR", "**0.4 Load.** The Task 1 clean file (dates parsed as dates) and only 7 columns of `appearances.csv`. Result: clean 18,404 × 15; appearances 1,894,350 rows."),
    (11, "roles = pd.DataFrame({", "**1.1 Identify features.** Type and role of every Task 1 column: IDs kept aside, dates to become numbers, categories, numbers with missing values, the target, the flags."),
    (15, "feat = clean.copy()", """
**1.2 Create profile features** (row by row, nothing learned from other rows → safe before the split):
- `age` (days ÷ 365.25) and `age_sq` (lets a linear model bend: value peaks mid-career).
- `months` to contract end (days ÷ 30.44) → `has_contract_info`, `contract_months_left` (expired = 0, missing stays NaN for the pipeline), `contract_expiring_12m`.
- `intl_goals_per_cap`: national-team scoring rate (0 without caps).
- Shows a summary of the three new number columns."""),
    (17, "start = REF_DATE - pd.Timedelta(days=WINDOW_DAYS)", """
**Performance in the last 12 months.**
- Window: matches after 2025-06-12 and up to 2026-06-12 → 155,663 rows, 8,915 players. Never after the reference date.
- Per player: games, minutes, goals, assists, yellow and red cards.
- Per-90 rates only from 270 minutes (otherwise noise → 0); `minutes_share` = how much of each game he plays (≤ 1).
- Left join onto all players; `has_recent_games` flag; players with no match get 0 (true, not a guess).
- Result: only 45.1% of players have recent games (the table covers the main competitions only)."""),
    (20, "TARGET = \"market_value_in_eur\"", "**1.3 Review changes.** Defines the column groups (16 numeric, 5 binary, 5 categorical = 26 features) and prints the 16 added columns and the 2 date columns removed as inputs."),
    (24, "table = pd.concat(", "**2.1 Define inputs.** One table = IDs + 26 features + `log_value` = log1p(value). `X` = features, `y` = log value. Confirms one row per player."),
    (27, "train, test, frozen_state = recreate_split(", """
**2.2 The split, repeated and proved.** The split was made once (2026-12-04) by `guard.split` with 20% test, seed 42 and no validation set (5-fold CV replaces it). `guard.split` is **not** called again: it would re-freeze the test set and reset its one-time lock.
- `recreate_split()` repeats the permutation and checks the fingerprint: **True** (`cb5358cd…`, 3,681 players).
- Result: 14,723 train / 3,681 test; train and test have almost the same target statistics."""),
    (28, "fig, ax = plt.subplots(figsize=(8, 3.5))", "Plots the target distribution of train and test (step histograms, same bins) and saves it as `outputs/task2/2_2_train_test_target.png`: same shape, medians 13.30 vs 13.22 → the test set is a fair final check."),
    (31, "leak_checks = pd.Series({", "**2.3 Leakage checks.** No player in both sets; neither the target nor an ID is a feature; no appearance after the reference date was counted. All `True`."),
    (34, "print(\"Missing values in X_train", "**3.1** Missing values in the training features before preprocessing: height 572, contract months 2,727. These are the only gaps the imputer must fill."),
    (37, "numeric_pipe = Pipeline(", """
**3.2 Preprocessing** (same recipe as `src/features.py`):
- Numbers: median fill + standard scaling. Low-cardinality categories: most-frequent fill + one-hot. League and nationality: one-hot with values under 50 training players merged into `infrequent`. Flags: passthrough.
- `fit_transform(X_train)`: **learns** medians, means, stds and the category lists from train only. `transform(X_test)`: **applies** them to test, unchanged.
- Result: 133 columns in both."""),
    (39, "medians = pd.Series(", "**3.3 What was learned** from train: median height 182 cm, median contract 18.63 months; all 33 leagues kept; nationality 173 → 55 kept + 1 infrequent group (118 rare countries). A bar chart shows how many model columns each feature becomes (nationality 56, league 33, every number 1): `3_3_columns_per_feature.png`."),
    (42, "print(\"train:\", Xt_train.shape", "**4.1 Check outputs.** Shapes and the first 3 processed rows (scaled numbers, 0/1 columns)."),
    (45, "checks = {", """
**4.2 Validate.** 0 missing and 0 infinite values; train and test have the same columns in the same order; train + test = all rows; no player in both sets.
- Scaled training columns have mean 0 and std 1 exactly, test means are near 0 but not exactly 0: **proof the scaler learned from train only**."""),
    (48, "info = {", """
**4.3 Verify the saved files** (nothing is written to `data/` or `models/`): the rebuilt training split equals `task2_train.csv`; the test rows equal the frozen set (fingerprint); the processed training split equals `task2_train_processed.csv`; the saved `task2_preprocessor.joblib` has the same 133 columns and gives the same numbers on train and test; `task2_feature_info.json` equals the rebuilt description. All six `True` (asserted)."""),
    (51, "run_summary = {", "**5.1 Run summary.** Feature counts, 133 model columns, split sizes, fingerprint match, the recorded test-use count (3, unchanged), medians, rare countries, the file check, figures, seed and versions → `outputs/task2/run_summary.json`."),
]

NB["task3_model_comparison"] = [
    (3, "import json", "**1.1 Imports.** Only what the notebook uses: pandas/NumPy, matplotlib (`Patch` for legends), the 4 models, `KFold`, `GridSearchCV`, `RandomizedSearchCV`, `loguniform`, `clone`, `permutation_importance`, the metrics, and joblib."),
    (5, "RANDOM_STATE = 42", "**1.2 Configuration.** One seed (`RANDOM_STATE = 42`) for folds, forests, searches and permutation importance; 5 folds; input paths; `OUTPUT_DIR = notebooks/outputs/task3` for this notebook's figures and tables. Prints the library versions."),
    (7, "MODEL_COLORS = {", "**1.3 Plot style.** `MODEL_COLORS`: one fixed colour per model in every chart (dummy grey, Ridge blue, Random Forest orange, HistGB green); `DEFAULT_GREY` for training scores and default settings. Chart settings (no top/right frame, light grid). `stage_legend()` draws the grey-vs-coloured legend; `save_fig()` writes a PNG to the output folder."),
    (9, "feature_info = json.loads(", "**2.1 Load.** Reads the 26 feature names from `task2_feature_info.json` and **only the training split** `task2_train.csv`. Result: 14,723 players × 26 features."),
    (11, "missing = X_train.isna().sum()", "**2.2 Quality checks.** Duplicate players and rows, features with gaps, missing or impossible target, infinite numbers; then missing values per feature and the target in log and euros.\n- Result: all checks 0 except 2 planned gaps: `contract_months_left` 18.5%, `height_in_cm` 3.9% (median-filled inside the pipeline)."),
    (14, "base_preprocessor = joblib.load(", "**2.3 Feature groups.** Loads the Task 2 preprocessor and lists its 4 groups (16 numeric, 5 flags, 3 categorical, 2 high-cardinality categorical) with their treatment. The `assert` checks that the groups cover all 26 features."),
    (19, "research_summary = pd.DataFrame([", "**3.3 Research summary.** The three families as a table (family, reason, strengths, limitations, key settings, reference), saved as `research_summary.csv`."),
    (21, "def make_pipe(estimator):", "**4.1 One pipeline for every model**: `[unfitted copy of the Task 2 preprocessor → model]`, so preprocessing is re-learned on the training part of every fold. `DEFAULT_MODELS`: median dummy, Ridge, Random Forest, HistGB with defaults (only the seed set)."),
    (23, "CV = KFold(", "**4.2 CV strategy.** `KFold(5, shuffle, seed 42)`, used for every model and stage. The table shows each fold's size (≈11,778 train / 2,945 validation) and median value (€600k in every fold)."),
    (25, "GAP_OVERFIT = 0.10", """
**4.3 Helpers, written once.**
- Thresholds: gap > 0.10 = over-fitting; CV R² < 0.70 = too simple; fold std > 0.02 = unstable.
- `euro_view()`: MAE in € and median absolute % error. `cv_evaluate()`: manual fold loop with a fresh `clone` per fold; returns per-fold train/validation scores, fit time and **out-of-fold (OOF) predictions**.
- `summarize()`: one result row (mean ± std, train R², gap, errors, time). `diagnose()` / `generalization_table()`: a plain-word label per model. `plot_train_vs_val()`: train vs validation bars plus R² per fold."""),
    (27, "results, oof_preds, fold_tables = [], {}, {}", "**5.1 Defaults.** CV for the 4 default models; stores folds and OOF predictions; shows the results table.\n- Result: dummy −0.012, Ridge 0.686, Random Forest 0.683, HistGB 0.723."),
    (29, "def per_fold_table(stage):", "**5.2 R² per fold** for every model with a mean ± std row (std ≤ 0.009: the ranking is stable)."),
    (31, "fig = plot_train_vs_val(table, fold_tables, \"default\"", "**5.3 Generalization.** Chart and diagnosis table. Result: Ridge too simple (0.692 vs 0.686), Random Forest over-fitting (0.956 vs 0.683), HistGB good fit (gap 0.06)."),
    (34, "SEARCHES = {", "**6.1 Search spaces.** Ridge: 13 `alpha` values (grid). Random Forest: 10 random draws over trees, depth, leaf size, features. HistGB: 20 draws over learning rate (log-uniform 0.02–0.3), trees, leaves, leaf size, L2."),
    (36, "searches = {}", "**6.2 Run the searches** on the same folds, scored by R², seeded, `refit=True` (the best setting is refitted on all training rows).\n- Result: Ridge 0.686 (alpha 1), Random Forest 0.686, HistGB 0.726 (lr 0.069, 800 trees, 31 leaves, min leaf 40, L2 1.0)."),
    (38, "top3 = []", "**6.3** The 3 best settings of each search: within 0.001–0.004 of each other (a flat optimum)."),
    (40, "tuned_pipes = {", "**6.4 Default vs tuned.** Re-runs the tuned pipelines through the same manual CV, then a table and a chart of the gain: Ridge +0.000, Random Forest +0.004, HistGB +0.002."),
    (43, "fig = plot_train_vs_val(table, fold_tables, \"tuned\"", "**6.5 Generalization after tuning.** Same diagnosis: HistGB a good fit (0.726, std 0.005), Random Forest still over-fitting (gap 0.23)."),
    (46, "fig, axes = plt.subplots(2, 3", "**7.1 Diagnostics (OOF).** Actual vs predicted and residuals for each tuned model, in its colour, with the perfect-prediction line. Predictions are pulled towards the middle; residuals are centred on 0."),
    (49, "VALUE_BANDS = [", "**7.2 Error by value band.** `abs_pct_error()` per player; median per band and model, as a grouped bar chart. HistGB is best in every band (about 42% above €10M vs 49–58%)."),
    (52, "comparison = table.reset_index()", "**8.1 Comparison table**: every model and stage with settings and all metrics, sorted by CV R², saved as `outputs/task3/cv_comparison.csv`."),
    (54, "tuned_table = table.xs(", "**8.2 Selection rule**: highest tuned CV R², unless the lead is within the fold noise (then the faster model). Result: HistGB, lead 0.039 = 5.4× the noise. `best_pipe` is the search's refitted pipeline."),
    (56, "CRITERIA = {", "**8.3 Why this model.** Six criteria for each tuned model with ✅ on the best value: HistGB wins R², stability, median error and € error; Ridge only the gap and speed."),
    (59, "oof_best = oof_preds[", "**9.1 Worst predictions (OOF).** Minimum-value players in Argentina/Brazil predicted at €0.35–1.1M, and expensive players predicted cheaply (Kurt Zouma, Santiago Beltrán)."),
    (61, "by_league = (errors.groupby(", "**9.2 By league and match data.** Bar chart with the overall median as a dashed line: from 36% (Australia) to 64.5% (Argentina); 49.8% without match data vs 45.6% with."),
    (64, "guard_state = json.loads(", "**10.1 The single test run, read only.** Prints the guard's locked test size and logged score lines, and loads the frozen predictions `task3_test_predictions.csv` (asserting they cover all 3,681 test players). **No test features are loaded and nothing is predicted.**"),
    (66, "def regression_metrics(", "**10.2 Test vs CV.** All metrics from the frozen predictions next to the CV metrics, with the difference and the contract line. Result: test R² 0.733 vs CV 0.726; median error 46.4% (goal ≤ 40% not met)."),
    (68, "fig, (ax_a, ax_r) = plt.subplots(1, 2", "**10.3 Test plots** from the frozen predictions: they look like the OOF plots, so CV was honest."),
    (71, "train_idx, val_idx = list(CV.split", "**11. Permutation importance.** A copy of the winner is fitted on folds 1–4; on fold 5 each raw input is shuffled 5 times and the R² drop is measured. Result: league −0.18, age −0.16, then contract, games, nationality, minutes. Saved as `permutation_importance.csv`."),
    (74, "artifact = MODELS_DIR / \"task3_best_pipeline.joblib\"", "**12.1 The saved pipeline is this model.** Reloads `task3_best_pipeline.joblib` (used by the app; not overwritten) and checks the same tuned settings and the same predictions on all 14,723 training players. Both `True`."),
    (76, "card = json.loads(", "**12.2 Metadata.** Every CV and test number in `task3_model_card.json` matches this run (asserted). Writes `outputs/task3/run_summary.json` (winner, settings, scores, seed, versions)."),
    (78, "def predict_value_eur(", "**12.3 Inference.** `predict_value_eur()` refuses a table with missing columns, predicts the log value and converts it with `expm1`. A new 24-year-old Premier League striker gets about €34.4M; five training players are shown with actual and predicted values."),
]

NB["task4_reliability_explainability"] = [
    (2, "import json", "**0.1 Imports.** pandas/NumPy, matplotlib, `shap`, scikit-learn (HistGB, `KFold`, `Pipeline`, `clone`) and joblib for the saved Task 2/3 files."),
    (4, "RANDOM_STATE = 42", "**0.2 Configuration.** Seed 42 and 5 folds (the Task 3 folds), `ALPHA = 0.20` (80% interval) with the 77–83% goal, 3,000 SHAP players, the bias rule (≥ 100 players, ±20%), paths and `OUTPUT_DIR = notebooks/outputs/task4`. Prints the versions."),
    (6, "MODEL_COLOR = ", """
**0.3 Plot style and helpers.** The model keeps its Task 3 green; methods A/B/C have one colour each (B = the model's green).
- `eur()` = `expm1` (log → euros). `make_pipe()`: an unfitted copy of the Task 2 preprocessor + HistGB. `other_folds()`: rows of every fold except k.
- `interval_report()`: coverage (% inside), % below, % above, median width as a factor (high ÷ low) and in euros.
- `bias_table()`: per group (≥ 100 players): count, median signed and absolute % error, coverage, median value, flag beyond ±20%. `same_csv()`: compares a rebuilt table with a saved CSV."""),
    (8, "card = json.loads(", "**0.4 Inputs.** The model card (26 features, tuned settings), **only the training split**, the saved Task 3 pipeline and Task 2 preprocessor; the same 5 folds as Task 3."),
    (11, "oof_point = np.zeros(", """
**1.1 OOF predictions of the chosen model.** For each fold, the tuned HistGB pipeline is fitted on 4 folds and predicts the 5th. `res` = actual − OOF prediction (the honest errors).
- R² computed by hand (1 − sum of squared errors ÷ total variation) = 0.726, the same as Task 3."""),
    (14, "lo_A, hi_A = np.zeros(", """
**1.2 Three 80% interval methods**, each measured honestly (built without the fold it is scored on):
- **A, quantile models**: two extra HistGB models with `loss="quantile"` predict the 10th and 90th percentiles.
- **B, conformal**: q = the 80% quantile of |OOF error| of the **other** folds; interval = prediction ± q.
- **C, CQR**: `score` = how far the true value falls outside A's interval (negative = inside); c = its 80% quantile on the other folds; A's bounds are widened by c.
- Result: A 73.8% (too narrow), B 80.0%, C 80.0%. Saved as `interval_methods.csv`."""),
    (17, "band = pd.cut(eur(y)", "**1.3 Conditional coverage**: coverage and width of A, B and C by value band and by match data. B stays 73–84% in every band (84% for stars); A and C fail for expensive players (C only 43% above €50M)."),
    (18, "fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))", "Grouped bars of coverage by band (one colour per method) with the 77–83% goal shaded, and 400 players' B intervals (vertical lines) with actual values (dark inside, red outside). Saved as `1_3_interval_coverage.png`."),
    (21, "cal = pd.DataFrame(", """
**1.4 Calibration.**
- Point calibration: players are split into 10 groups (deciles) by predicted value; in each group mean predicted vs mean actual log value. All within 0.05 log (~5%).
- Interval calibration: for promised levels 50–95%, the real share of players inside the conformal interval (again built from the other folds). Promised = delivered.
- Both plots are saved as `1_4_calibration.png`; the decile table as `calibration_deciles.csv`."""),
    (24, "q_conformal = float(", """
**1.5 The chosen method (B) and the app's card.** q = the 80% quantile of all 14,723 |OOF errors| = 1.016 log → factor e^1.016 = 2.76. The card (q, factor, usage, coverage overall and per band, the other methods) is rebuilt and **asserted identical** to `models/task4_interval_card.json`; the file is not rewritten.
- Demo: 5 players with low, predicted, high and actual value (Milner €457k, range €165k–€1.26M, actual €500k inside)."""),
    (27, "prep, model = best_pipe.named_steps", """
**2.1 SHAP setup.**
- Splits the pipeline into preprocessing and model; gets the 133 column names.
- `owner()`: which of the 26 features each column belongs to (longest matching name wins).
- Picks 3,000 random training players (seeded), preprocesses them and runs `shap.TreeExplainer` (exact for trees).
- Sums the one-hot columns back into the 26 features. Check: start value + pushes = prediction (max gap 2e-13).
- Start value = 13.471 log = €0.71M (the average prediction)."""),
    (30, "importance = grouped.abs().mean()", "**2.2 Global importance**: the mean absolute push per feature as bars (`2_2_shap_global.png`) and each feature's share of all pushes: league 14.1%, age 11.9%, minutes 11.5%, contract 10.8%, games 10.2%."),
    (32, "plt.figure()", "**Beeswarm plot** of the 15 strongest model columns (`2_2_shap_beeswarm.png`): each dot is a player; left/right = pushes value down/up; colour = the feature's own value (red high, blue low)."),
    (35, "show = [\"age\"", "**2.3 Dependence plots**: real feature value (x) vs its push (y) for age, contract months, caps, minutes, goals per 90 and height (`2_3_shap_dependence.png`). Age is an upside-down U (peak 26–29), contract a staircase up, height almost flat."),
    (38, "league_push = grouped[", "**2.4 Domain check**: mean push per league (GB1 +0.85 highest; DK1, UKR1, SC1 lowest), per position (goalkeeper −0.28) and per age band (+0.27 at 26–29, −0.67 after 32)."),
    (42, "oof_s = oof_point[pick]", """
**2.5 Local explanations (waterfalls)** for 3 players chosen automatically: the **star** (highest prediction: Mbappé), a **typical** player (closest to the median prediction: Köbbing) and the **worst miss** (largest OOF error: Santiago Beltrán).
- `waterfall()` builds a `shap.Explanation` for one player, draws the start value, the 10 biggest pushes and the final prediction, and saves it (`2_5_waterfall_*.png`)."""),
    (45, "err = np.abs(", "**2.6 The 10 worst OOF predictions** with the two features that pushed each one most (`worst10_shap.csv`). 9 of 10 have no match data; most are young players under-valued."),
    (48, "g = train[[", """
**2.7 Bias check.** For all 14,723 OOF predictions: signed % error (+ = model too high), absolute % error, inside the interval or not, real value.
- `bias_table()` per league and per nationality; bar charts with the ±20% lines, saved as `2_7_bias_league_nationality.png`. Result: no group flagged (leagues −11% to +15%, nationalities −13% to +19%)."""),
    (51, "importance_out = (", "**2.8 The app's files.** The SHAP importance shares and the two bias tables are rebuilt with the original rounding and compared with `models/task4_shap_global.csv`, `task4_bias_by_league.csv` and `task4_bias_by_country.csv` (read by the app's \"How the model works\" tab). All four app files identical (asserted); nothing is written to `models/`."),
    (54, "run_summary = {", "**3.1 Run summary.** OOF R², coverage of A/B/C, the chosen q and factor, B's coverage per band, the largest calibration gap, SHAP additivity, the top-5 features, flagged groups, the file check, figures, seed and versions → `outputs/task4/run_summary.json`."),
]
