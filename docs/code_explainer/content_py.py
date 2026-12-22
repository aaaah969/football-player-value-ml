"""Explanations for the Python files (src/, app/, scripts/, tests/, ml_pipeline/guard.py).

Each file is a list of (anchor, text). The anchor is a piece of the FIRST line of a block; the block runs until
the next anchor. Together the blocks cover every line of the file, so no line is left without an explanation.
Text mini-markup: lines starting with "- " are bullets, `x` is code, **x** is bold.
"""

PY = {}

# ============================================================================================ src/
PY["src/__init__.py"] = [
    ('"""Project B as importable modules', """
The package docstring. A file called `__init__.py` turns the folder `src/` into a Python **package**, so other code can write `from src import data`.
- It lists the 5 modules and their job in one line each.
- `config.py` holds settings, `data.py` loads and cleans, `features.py` builds features, `train.py` runs cross-validation, `evaluate.py` is the **only** reader of the test set.
- These modules do the same steps as notebooks Task 1–3, but without the long explanations, so the whole project can be rebuilt with one command (`scripts/run_all.py`)."""),
]

PY["src/config.py"] = [
    ('"""Single place for paths', """
**Imports.** `Path` builds file paths that work on Windows and Mac. `pandas` is needed here only for `pd.Timestamp` (a date)."""),
    ("ROOT = Path(__file__)", """
**Folder paths**, computed from the location of this file, so the code works wherever the repo is copied.
- `Path(__file__).resolve().parents[1]`: `__file__` is `src/config.py`; `.parents[1]` goes up two levels to the repo root.
- `DATA` = `data/`, `PROCESSED` = `data/processed/` (Task 1–2 outputs), `MODELS` = `models/`.
- `STATE` = `ml_pipeline/`: holds `guard.py`, the test lock file `.guard_state.json` and `PIPELINE.md`."""),
    ("RANDOM_STATE = 42", """
**Fixed settings** shared by every module (one place = no mismatch between files).
- `RANDOM_STATE = 42`: the seed for every random step (split, CV folds, models). Same seed → same result every run.
- `REF_DATE` = 2026-06-12: the "today" of the project. Age, contract months and the 12-month match window are measured at this date; nothing after it may be used.
- `ACTIVE_SEASON = 2025`: a player whose last season is 2025 is still active.
- `TEST_SIZE = 0.20`: 20% of players go to the test set. `CV_FOLDS = 5`: 5-fold cross-validation.
- `MIN_MINUTES_FOR_RATES = 270`: below 3 full games, goals-per-90 is noise, so it is set to 0.
- `MIN_HEIGHT_CM = 150`: a height under 150 cm is a typing error (17 cm was found) → set to missing."""),
    ('TARGET_RAW = "market_value_in_eur"', """
**Column names and feature lists.**
- `TARGET_RAW`: the market value in euros. `TARGET = "log_value"` = `log1p(value)`, what the model actually predicts. `expm1` turns it back into euros.
- `ID_COLS`: kept to identify players, **never** given to the model.
- `NUM_COLS` (16 numbers), `BIN_COLS` (5 yes/no flags), `CAT_LOW` (3 categories with few values), `CAT_HIGH` (league and nationality, many values).
- `FEATURES` = all 26 inputs joined in one list. The order matters: the model expects columns in exactly this order."""),
    ("# Columns removed in Task 1", """
**Columns dropped in Task 1** and why:
- IDs, links and names (`player_code`, `url`, `image_url`, `current_club_id`, …): no meaning for value; a model could memorise them.
- `agent_name`, `city_of_birth`: personal data and thousands of different values. `country_of_birth` repeats citizenship.
- `highest_market_value_in_eur`: **leakage**. The career peak is always ≥ today's value (it contains the answer).
- `last_season`: after filtering it is 2025 for everyone, so it carries no information."""),
]

PY["src/data.py"] = [
    ('"""Loading, Task 1 cleaning', """
**Imports.** `json` reads the test-lock file; `sys` lets us import `guard.py` from another folder; `numpy`/`pandas` for data. `from . import config as C` loads our settings as `C`."""),
    ("sys.path.insert(0, str(C.STATE))", """
`guard.py` lives in `ml_pipeline/`, not in `src/`. Adding that folder to `sys.path` (the list of places Python searches for modules) lets us `import guard`. The `# noqa: E402` comment tells the style checker that an import after code is intended."""),
    ("def load_players()", """
`load_players()` reads the raw table `data/players.csv` (50,149 players × 26 columns) into a DataFrame."""),
    ("def load_appearances()", """
`load_appearances()` reads the match table (one row per player per match, 1.9 M rows).
- It is large and **not in git**, so the function first checks it exists and gives a clear message if not.
- `parse_dates=["date"]` turns the date text into real dates (needed for the 12-month window).
- `usecols=[...]` reads only the 7 columns we use: smaller and faster."""),
    ("def select_scope(", """
`select_scope()` keeps the players the project is about: **last season 2025** (still active) **and** a market value present (a missing target cannot be learned). 50,149 → 18,404 rows. `.copy()` makes an independent table so later edits do not warn or touch the original."""),
    ("def clean(df", """
`clean()` = the Task 1 cleaning rules. Only **fixed** fills happen here; anything that must *learn* a number (a median) waits for the training split.
- Rename the unclear `current_club_domestic_competition_id` to `league_id`.
- `caps_missing` = 1 where caps are missing (flag made **before** filling), then caps and international goals filled with 0 (missing ≈ never capped).
- `no_league` flag, then missing league → `"UNKNOWN"` (a club outside the tracked leagues is real information).
- Missing foot → `"unknown"`; position `"Missing"` and missing sub-position → `"Unknown"` (same 29 rows).
- Heights below 150 cm → `NaN` (8 typing errors); the median fill happens later on train only.
- Dates converted from text to real dates.
- Finally drop the columns listed in `config.DROP_COLS`."""),
    ("def split(table", """
`split()` **rebuilds** the train/test split made once in Task 2, **without** re-freezing it.
- Why not call `guard.split` again? It would write a new lock file and reset `test_touches` to 0, which would break the "test used once" proof.
- It repeats the same steps as `guard.split`: drop duplicates, `n_test = round(20% × n)`, a random permutation with seed 42, the first `n_test` shuffled rows = test, the rest = train (`np.sort` keeps the original row order inside each set).
- Then it **proves** it is the same split: it computes the test set's fingerprint and compares it with the one saved in `.guard_state.json`. A difference raises `TestSetTampered`.
- `guard.check_no_overlap` confirms no identical row is in both sets."""),
    ("def load_frozen_split()", """
`load_frozen_split()`: the fast path. It reads the train/test CSVs saved by Task 2, so training and the app do not need the large `appearances.csv`."""),
]

PY["src/features.py"] = [
    ('"""Task 2 features', """
**Imports** for feature building (`numpy`, `pandas`) and the scikit-learn preprocessing pieces: `ColumnTransformer` (different steps for different columns), `SimpleImputer` (fill missing values), `Pipeline` (chain steps), `OneHotEncoder` (categories → 0/1 columns), `StandardScaler` (mean 0, std 1)."""),
    ("def profile_features(", """
`profile_features()` turns profile columns into model numbers. Each row is computed **from that row only**, so it is safe before the split (nothing is learned from other players).
- `age` = days from birth to `REF_DATE` ÷ 365.25 (the .25 handles leap years). `age_sq` = age²: lets a straight-line model bend, because value peaks mid-career.
- `months` = days to contract end ÷ 30.44 (average month length). It can be negative (expired) or missing.
- `has_contract_info` = 1 when a date exists. `contract_months_left` = months with negatives clipped to 0; missing stays `NaN` and is filled inside the pipeline.
- `contract_expiring_12m` = 1 when ≤ 12 months are left (a cheap-transfer signal; missing counts as 0).
- `intl_goals_per_cap` = international goals ÷ caps, or 0 when there are no caps (`clip(lower=1)` avoids division by zero)."""),
    ("def performance_features(", """
`performance_features()` builds the **last-12-month form** from the match table.
- `start` = `REF_DATE` − 365 days. Only matches with `start < date ≤ REF_DATE` are kept: **never a match after the reference date** (that would be future information).
- `groupby("player_id").agg(...)`: one row per player with `games` (number of match rows), and the sums of minutes, goals, assists, yellow and red cards.
- `enough` = at least 270 minutes. Only then are `goals_per90` and `assists_per90` (= per full 90-minute game) computed; otherwise 0, so one lucky 10-minute goal does not become "9 goals per 90".
- `minutes_share` = minutes ÷ (games × 90), capped at 1: how much of each game the player plays (starter vs substitute)."""),
    ("def build_table(", """
`build_table()` makes the final table: **one row per player** = IDs + 26 features + target.
- Profile features are joined with the performance table on `player_id`. `how="left"` keeps every player, even with no match.
- `has_recent_games` = 1 if the player appears in the window (checked **before** filling zeros).
- Players with no match get 0 games, 0 minutes, …: true (they did not play in tracked competitions), not a guess.
- The output keeps the columns in a fixed order and adds `log_value = log1p(market value)`."""),
    ("def make_preprocessor()", """
`make_preprocessor()` builds the preprocessing recipe. It is **not fitted here**; it learns only when `.fit()` is called on training rows.
- **numeric**: missing → median of the training rows, then `StandardScaler` (mean 0, std 1). Ridge needs scaled inputs; trees do not mind.
- **low**: position, sub-position, foot: missing → most frequent value, then one-hot (one 0/1 column per value). `handle_unknown="ignore"`: a new value at prediction time becomes all zeros instead of crashing.
- **high**: league and nationality: one-hot with `min_frequency=50`. Values seen fewer than 50 times in training are merged into one `infrequent` column (173 countries → 56 columns). `infrequent_if_exist` sends unseen values to that column too.
- `"passthrough"`: the 0/1 flags go through unchanged.
- `verbose_feature_names_out=False` keeps short column names (`age` not `num__age`); `set_output(transform="pandas")` returns a DataFrame with names instead of a bare array.
- Result: 26 features → **133 model columns**."""),
]

PY["src/train.py"] = [
    ('"""Task 3 as a script', """
**Docstring:** how to run it (`python -m src.train`, or with `--search` to redo the hyperparameter searches) and the rule that the test split is never loaded here."""),
    ("from __future__ import annotations", """
**Imports.**
- `argparse` reads command-line options; `time` measures fit time; `joblib` saves the model.
- `loguniform`: a distribution for random search that tries small and large learning rates equally often.
- `clone` makes a fresh, unfitted copy of a model. `DummyRegressor`, `Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`: the 4 models.
- `r2_score`, `mean_absolute_error`: the metrics. `KFold`, `GridSearchCV`, `RandomizedSearchCV`: cross-validation and tuning.
- From our package: settings (`C`), the saved split, and the preprocessor recipe."""),
    ("CV = KFold(", """
`CV`: **5-fold cross-validation** on the training set. `shuffle=True` mixes the rows first; `random_state` makes the 5 folds identical every run, so every model is judged on exactly the same folds."""),
    ("BASE = {", """
`BASE`: the 4 models with **default settings**.
- **Dummy (median)**: always predicts the training median. The floor: a real model must beat it.
- **Ridge**: linear regression with an L2 penalty (keeps weights small and stable).
- **RandomForest**: many deep trees on random samples, averaged (bagging). `n_jobs=-1` = use all CPU cores (speed only).
- **HistGB**: trees built one after another, each fixing the last one's errors (boosting), on binned values (fast)."""),
    ("SEARCH = {", """
`SEARCH`: what to tune for each model, as (search class, settings to try, extra options). The `model__` prefix means "the `model` step inside the pipeline".
- Ridge: `GridSearchCV` tries all 13 `alpha` values from 0.001 to 1,000 (`np.logspace(-3, 3, 13)`).
- Random Forest: `RandomizedSearchCV` tries 10 random combinations of number of trees, max depth, min leaf size and features per split.
- HistGB: 20 random combinations of learning rate (0.02–0.3, log-uniform), number of trees, leaves per tree, min leaf size and L2 regularization."""),
    ("# Tuned settings found", """
`TUNED`: the winning settings found by those searches in the Task 3 notebook, written down so a normal run does not repeat the slow searches. HistGB's settings are read from the model card instead (see `main`)."""),
    ("def make_pipe(", """
`make_pipe()`: wraps any model as `[preprocessor → model]`. Because preprocessing is **inside** the pipeline, it is re-learned on every training fold, so the validation fold never influences the medians, scaling or rare categories (no leakage)."""),
    ("def cv_score(", """
`cv_score()`: **manual 5-fold CV**.
- For each fold: `clone(pipe)` (fresh copy), fit on 4/5 of the training rows, time the fit, predict the remaining 1/5.
- Scores per fold: R² (share of variation explained), MAE on the log scale, and the **median absolute % error in euros** (what a scout feels: back-transform with `expm1`, then |pred − true| ÷ true).
- Returns the mean over folds, plus the **std of R²** (`ddof=1` = sample standard deviation): how noisy the score is."""),
    ("def search_settings(", """
`search_settings()` (only with `--search`): runs the 3 searches on the training set with the same folds, scoring R².
- `refit=False`: we only need the best settings here; the final fit happens later.
- Random searches get `random_state` so they draw the same combinations every run.
- Random Forest gets `n_jobs=1` inside the search (the search itself already runs folds in parallel; nesting both would overload the CPU).
- Prints the best CV R² and returns the settings without the `model__` prefix."""),
    ("def main(search", """
`main()`: the whole Task 3 on the training set.
- `load_frozen_split()` returns (train, test); the test half is thrown away immediately (`_`).
- Settings come from the searches (`--search`) or from `TUNED` + the model card.
- For every model: CV with defaults, then CV with tuned settings. All results are collected and sorted by mean CV R².
- The best **tuned** model is refit on **all** 14,723 training rows and saved as `models/src_best_pipeline.joblib`, with the table `models/src_cv_results.csv`."""),
    ('if __name__ == "__main__":', """
Runs `main()` only when the file is executed directly (not when imported). `argparse` adds the `--search` option and prints the docstring with `--help`."""),
]

PY["src/evaluate.py"] = [
    ('"""The ONLY module that reads the test split', """
**Docstring.** This is the one place allowed to read the test set. The real (single) test evaluation already happened in the Task 3 notebook, so now this module prints that frozen result and recomputes the metrics from the predictions saved at that moment. It never takes a new look at the test set."""),
    ("from __future__ import annotations", """
**Imports**: metrics (`r2_score`, `mean_absolute_error`, `root_mean_squared_error`), settings, the saved split, and `guard` from `ml_pipeline/`."""),
    ("def metrics(", """
`metrics()`: the 5 reported numbers.
- On the log scale: R², MAE, RMSE (RMSE punishes big errors more).
- In euros (after `expm1`): MAE in € and the median absolute % error."""),
    ("def main(model_file", """
`main()`:
- Reads the frozen test split and the saved Task 3 model (`joblib.load`; safe because the file was made by this project).
- **Tries** `guard.final_test`. It checks the frame is exactly the frozen test set (fingerprint) and that it has not been used. Only the first time would it score and log the result.
- Because the test set was already used once (`test_touches = 1`), guard raises `TestSetAlreadyUsed`. The `except` branch then prints the logged line from `PIPELINE.md`, loads `task3_test_predictions.csv` (predictions saved during the single run), checks they belong to the same players in the same order, and computes the metrics from them.
- Result: R² 0.7335, the same number every time, with no second look at the test data."""),
    ('if __name__ == "__main__":', "Runs `main()` when called as `python -m src.evaluate`."),
]

# ============================================================================================ app/
PY["app/predictor.py"] = [
    ('"""Prediction logic for the Streamlit app', """
**Docstring.** All the app's logic lives here, **without Streamlit**, so it can be tested with `pytest`. The flow: what the user types → validate → rebuild the 26 features with the Task 2 rules → model → value + 80% range + SHAP reasons."""),
    ("from __future__ import annotations", """
**Imports.** `dataclass` makes a simple container class. `joblib` loads the model; `json` reads the cards and schema."""),
    ("ROOT = Path(__file__)", """
**Paths and input lists.**
- `ROOT` = repo root; `MODELS` = `models/`; `DATA` = `data/processed/`.
- `NUMERIC_INPUTS`: the 11 numbers a user types. `CATEGORY_INPUTS`: the 5 choices. `FLAG_INPUTS`: 2 tick boxes ("caps unknown", "contract unknown").
- Everything else (age², per-90 rates, flags…) is **derived** from these, exactly as in Task 2.
- `MIN_MINUTES_FOR_RATES = 270`: the same rule as Task 2."""),
    ("@dataclass", """
`Artifacts`: one object holding everything the app loads: the trained pipeline, the model card, the interval card (q), the input schema and the feature list."""),
    ("def load_artifacts(", """
`load_artifacts()` loads the 4 files from `models/`: the pipeline (`task3_best_pipeline.joblib`), the model card, the interval card and `app_schema.json`. The feature list comes from the card, so the column order always matches training."""),
    ("def load_players(", """
`load_players()` builds the searchable player list.
- Reads the train and test CSVs and adds a `split` column ("train"/"test"), so the app can say whether the model saw the player.
- `value_eur` = `expm1(log_value)` (back to euros).
- `label` = "Name — Position, League, Age y", the text shown in the search box. Sorted by name."""),
    ("------- validation", """
`validate()` checks user inputs. It returns **errors** (block the estimate) and **warnings** (shown next to it).
- **Numbers**: each must be present and inside the hard limits (physically possible). If inside the limits but outside the range seen in training, it is a warning: "less reliable". The contract number is skipped when "contract unknown" is ticked.
- **Categories**: must be present and one of the known options.
- If any error so far, return early (the next checks need valid values)."""),
    ('    if inputs["sub_position"] not in', """
**Combination checks** (each value can be fine alone but impossible together):
- The sub-position must belong to the position (no "Goalkeeper" striker).
- A rare nationality (merged into "other" by the encoder) → warning.
- Minutes > 0 with 0 games → error. More than 120 minutes per game (90 + extra time) → error.
- Goals or assists with 0 minutes → error.
- More than 2 yellow or 1 red card per game → error. More than 5 goals per game on average → warning.
- "Caps unknown" ticked but caps or goals given → error. International goals without any cap → error.
- League "Other" (`UNKNOWN`) and 0 games → warnings (the model's weak cases)."""),
    ("------- features", """
`build_features()` turns the raw inputs into the **26 model features with the same rules as Task 2**.
- "Caps unknown" → caps and international goals 0 and flag `caps_missing = 1`.
- "Contract unknown" → `contract_months_left = NaN` (the pipeline fills the training median) and `has_contract_info = 0`; otherwise negatives are clipped to 0.
- `age_sq`, `intl_goals_per_cap`, per-90 rates (only from 270 minutes), `minutes_share` (capped at 1) and the flags are computed exactly like in the notebook.
- `pd.DataFrame([row])[features]`: a one-row table with the columns in **the same order as training**.
- A test rebuilds 300 stored players this way and checks every feature matches."""),
    ("def inputs_from_player(", """
`inputs_from_player()` does the reverse: a stored player row → raw inputs. Used to prefill the what-if form ("use this player as a starting point") and by the tests. Unknown contract is shown as 0 months with the tick box on."""),
    ("------- prediction", """
`predict()`:
- `pipeline.predict(X)` gives the log value (the pipeline does all the preprocessing itself).
- The 80% range = log prediction ± q (q = 1.016 from the interval card), turned back to euros with `expm1`. Because it is ± on the log scale, the range is prediction ÷ 2.76 to × 2.76."""),
    ("class Explainer:", """
`Explainer`: SHAP explanations for one player.
- `import shap` inside `__init__`: the library is heavy, so it loads only when an explanation is needed.
- Splits the pipeline into its two steps: `prep` (preprocessing) and `model` (HistGB).
- `owner()`: for each of the 133 model columns, finds the feature it came from (for example `league_id_GB1` → `league_id`). It takes the **longest** matching name, so `position_Attack` belongs to `position`, not to a shorter name.
- `TreeExplainer`: computes exact SHAP values for tree models.
- `explain()`: preprocesses the row, gets one SHAP value per model column, **sums the one-hot columns back** into the 26 features, and returns the start value (average prediction) and the 26 pushes. Start + pushes = prediction exactly."""),
    ("def plain_reasons(", """
`plain_reasons()` turns the top 5 pushes into sentences.
- Sorts the pushes by size (absolute value) and takes the largest `n`.
- Formats the player's value (1 decimal, whole number, or "unknown" for missing).
- `factor = exp(push)`: a push on the log scale multiplies the value. +0.41 → ×1.50 (+50%); −0.36 → ×0.70 (−30%).
- Writes: "**Age = 33.9** lowers the value (×0.42)"."""),
    ("def fmt_eur(", """
`fmt_eur()` formats euros for display: ≥ 1 million → "€1.2M", ≥ 1,000 → "€450k", else "€900"."""),
]

PY["app/streamlit_app.py"] = [
    ('"""Football player market value', """
**Docstring:** the app's entry point and how to start it (`streamlit run app/streamlit_app.py`). It only sets up navigation; each page lives in `app/app_pages/`."""),
    ("from pathlib import Path", "**Imports** and the folder that holds the page files."),
    ("st.set_page_config(", "Page settings shared by every page: ⚽ icon and wide layout (use the full screen width)."),
    ("page = st.navigation(", """
**Navigation:** a bar at the top with four pages.
- **Estimate a value** (`estimate.py`, address `/estimate`): the Task 3 model explained below.
- **Value predictor** (`value_predictor.py`): runs the saved iteration-3 model on changed or typed-in inputs.
- **Data explorer** (`data_explorer.py`): the shape of the 2022–2025 data.
- **Fair value check** (`fair_value_check.py`, the default page the app opens on): the later iteration-3 model's 2026 results, read from precomputed tables (`models/fv_*`), so this page trains and scores nothing.
`page.run()` runs the chosen page's script."""),
]

PY["app/app_pages/estimate.py"] = [
    ('"""Page "Estimate a value"', """
**Docstring:** the page and how to start the app (`streamlit run app/streamlit_app.py`). Streamlit re-runs this whole script from top to bottom every time the user changes an input."""),
    ("import json", """
**Imports.** `plotly.graph_objects` draws the interactive bar charts; `streamlit` (as `st`) builds the web page."""),
    ("sys.path.insert(0, str(Path(__file__)", """
Adds the `app/` folder (one level up from `app_pages/`) to Python's search path and imports `predictor.py` as `P` (all the logic)."""),
    ("------- cached loading", """
**Caching**: without it, Streamlit would reload the model on every click.
- `@st.cache_resource`: keep **one shared object** for the whole server (the model and the SHAP explainer are loaded once).
- `@st.cache_data`: cache data tables (the player list and the 4 result CSVs for the "How the model works" tab)."""),
    ("art = get_artifacts()", """
Loads the artifacts once and takes short names from the schema: `NUM` (number limits), `CAT` (category options), `LABELS` (readable feature names) and `LEAGUE_NAMES` ("GB1" → "Premier League (England)")."""),
    ("------- shared result view", """
`push_chart()`: the SHAP bar chart.
- Sorts features by push size; shows the top 10 and adds one bar for "N other features" (their sum).
- Bars: green = raises value, red = lowers it; the label shows the multiplier (×1.52).
- Reversed lists (`[::-1]`) put the biggest bar at the top. A vertical line marks 0. The x-axis gets 25% padding so labels fit.
- Transparent background so the chart sits on the dark page."""),
    ("def _show(v, f):", """
`_show()`: formats a feature value for the chart label: "unknown" for missing, whole numbers without decimals, small numbers with 2 decimals, league codes as league names."""),
    ("def show_result(", """
`show_result()`: the result block, used by both modes.
- Three metric boxes: the estimate, the 80% range, and (for an existing player) the real value with the model-vs-real difference.
- A caption says whether the real value is inside the range, and whether the player was in the **test set** (never seen while learning) or the training set (a best case, not a test).
- Warnings from validation are shown in yellow.
- "Why this value?": the SHAP chart on the left; on the right the start value (average player) and the 5 plain-language reasons (league codes replaced by names), plus a note on how to read ×1.50."""),
    ("------- what-if form state", """
**Form memory** (`st.session_state` keeps values between re-runs):
- `ensure_defaults()`: sets each input's starting value once (the training median for numbers, schema defaults for categories). Keys start with `in_` so they can be collected later.
- `load_into_form()`: copies a real player's inputs into the form and switches to "What-if player"."""),
    ("^ensure_defaults()", "Called once at the top of every run, so the form always has values."),
    ("------- page", """
**Page header**: the shared dark design (`ui_theme.py`), title, a note that this is the first model, one-line description with the reference date, and the two tabs: "Estimate a value" and "How the model works"."""),
    ("with tab_value:", """
**Tab 1, mode "Existing player"**:
- A radio button chooses the mode (stored in `session_state["mode"]`).
- A search box lists all players by label. Nothing picked → an info message.
- When a player is picked: a button to use him as a what-if starting point; `X` = his **exact stored Task 2 features**; validation runs only to show warnings (real data); `show_result` displays the estimate with his real value and split."""),
    ("^    else:", """
**Tab 1, mode "What-if player"**: three columns of inputs.
- **Profile**: position; the sub-position list depends on the position (and resets if the old choice no longer fits); foot; age and height with the schema's limits and steps.
- **Club & country**: league (shown by name), nationality, a "contract end unknown" box that disables the months field, a "caps unknown" box that disables caps and goals.
- **Last 12 months**: games, minutes, goals, assists, yellow and red cards."""),
    ("        inputs = {k[3:]: v", """
Collects every `in_…` value from the session (removing the `in_` prefix), forces caps to 0 when unknown, and validates.
- Errors → shown in red with "Fix the inputs above". (`st.stop()` is not used: it would also blank the other tab.)
- No errors → build the 26 features and show the result."""),
    ("with tab_model:", """
**Tab 2 "How the model works"**:
- A short description of the model (algorithm, train/test sizes, target), read from the model card.
- 4 metric boxes: test R² (used once), CV R², the typical error (median APE) and the range coverage."""),
    ('    st.subheader("What drives value', """
The SHAP importance chart: the top 12 features from `task4_shap_global.csv`, with readable names, as horizontal bars with percentage labels."""),
    ('    st.subheader("Model comparison', "The CV comparison table from Task 3 (models, stages, R², train R², error, fit time), rounded to 3 decimals."),
    ('    st.subheader("Fairness check', """
The bias table by league with league names: number of players, median signed error (+ = model too high), typical error and range coverage. A caption states the result: no group beyond ±20%; Argentina's range coverage is lowest (63%)."""),
    ('    st.subheader("Limits', "The limits users must know: ~46% typical error, fame and potential not in the data, weakest without match data, league and nationality effects reflect the dataset."),
]

# ============================================================================================ scripts/
PY["scripts/run_all.py"] = [
    ('"""Rebuild everything from the raw CSVs', """
**Docstring:** the one command that rebuilds the project from the raw CSVs and proves it matches the notebooks. It never uses the test set a second time."""),
    ("import argparse", """
**Imports.** The repo root is added to `sys.path` so `from src import ...` works when the script is run from anywhere."""),
    ("def same_frame(", """
`same_frame()`: compares two tables. Same columns, same number of rows; numbers equal up to a tiny tolerance (`1e-9`, missing equals missing); text columns compared as strings."""),
    ("def main(search", """
`main()` runs the 5 steps in order and prints what happens:
1. **Data**: load, keep active players with a value, clean (50,149 → 18,404).
2. **Features**: build the 26-feature table from players + appearances.
3. **Split**: rebuild the split with `data.split` (which checks the frozen fingerprint) and compare it with the saved CSVs. If they differ, stop with an error.
4. **Train**: 5-fold CV on train only (`train.main`).
5. **Final test**: `evaluate.main`, which shows the frozen single result.
- Prints the total time (~100 s)."""),
    ('if __name__ == "__main__":', "Command-line entry point with the optional `--search` flag."),
]

PY["scripts/build_app_schema.py"] = [
    ('"""Write models/app_schema.json', """
**Docstring.** Builds the app's rule book: input limits, options and defaults, all taken from the **training split only**, so nothing from the test set leaks into the app."""),
    ("import json", "**Imports and data**: loads `task2_train.csv` (training players only)."),
    ("# label, hard min, hard max", """
`NUMERIC`: for each typed number: its label, the hard minimum and maximum (physically possible; outside = error) and the step of the input box."""),
    ("LEAGUES = {", "`LEAGUES`: readable names for the 32 league codes plus `UNKNOWN` = \"Other league (not tracked)\"."),
    ("LABELS = {", "`LABELS`: readable names for all 26 features, used in the SHAP chart and the reasons."),
    ("numeric = {}", """
For each number: the training minimum and maximum (outside them → "less reliable" warning) and the training median (the form's default)."""),
    ("# Countries the fitted encoder merged", """
Finds the **rare countries**: the nationalities the fitted encoder merged into `infrequent` (fewer than 50 training players). They are read from the encoder **inside the final Task 3 pipeline** (the one the app uses), so the warning always matches the model."""),
    ("categories = {", """
Options for each choice box, taken from the training data. Leagues keep the order of `LEAGUES`. A check stops the script if a league code has no readable name."""),
    ("schema = {", """
Puts it all together: limits, options, the sub-positions allowed for each position (from the training data), default choices, labels, reference date and source. Writes `models/app_schema.json` and prints a summary."""),
]

PY["scripts/feature_ablation.py"] = [
    ('"""Report section 5', """
**Docstring.** Answers "does each feature group help?" for report §5 with three nested feature sets, all scored with 5-fold CV on the training split only."""),
    ("import json", "**Imports**, plus our settings, the saved split and the same `cv_score` function used in `src/train.py` (same folds, same metrics)."),
    ("PROFILE = [", """
The three groups (together exactly the 26 features):
- `PROFILE` (12): what the original project called "profile": age, height, caps, contract, flags, position, league, nationality.
- `COUNTS` (6): match counts from the last 12 months.
- `NEW` (8): our engineered features: age², ratios, per-90 rates, minutes share and flags.
- `SETS`: profile → + counts → + new features."""),
    ("def preprocessor(cols)", "The same preprocessing as `features.make_preprocessor`, but only for the columns present in the chosen set."),
    ("def main():", """
- Checks the three groups add up to exactly the 26 features.
- Loads the training split (the test half is discarded).
- Runs Ridge and the tuned HistGB on each set with the same CV and prints R², MAE and median error.
- Saves `models/report_feature_ablation.csv`. Result: HistGB 0.628 → 0.724 → 0.726; Ridge 0.504 → 0.621 → 0.686."""),
    ('if __name__ == "__main__":', "Runs `main()`."),
]

PY["scripts/smoke_test.py"] = [
    ("# >> WRITTEN BY OUR TEAM", """
**What a smoke test is**: a quick check that the basics work before any real work: libraries import and the data files load. GitHub runs it on every push."""),
    ("from pathlib import Path", "**Imports**. `importlib` imports a library from its name as text."),
    ('for lib in ["numpy"', "Imports each required library and prints its version. A missing library stops the test here."),
    ("# Files our pipeline reads", "Loads the raw player table and the Task 1 and Task 2 outputs, printing their size."),
    ("import sys", """
Checks the training split has every model column, the target and `player_id`, and that no player appears twice."""),
    ('app = ROOT / "data" / "appearances.csv"', "Reports whether the large `appearances.csv` is present (needed only to rebuild features). Ends with SMOKE TEST OK."),
]

# ============================================================================================ tests/
PY["tests/test_predictor.py"] = [
    ('"""Tests for app/predictor.py', "**Tests for the app logic.** Run with `python -m pytest tests -q`. Each function starting with `test_` is one automatic check."),
    ("import sys", "**Imports** and access to `app/predictor.py`."),
    ("@pytest.fixture(scope=\"module\")", """
**Fixtures** = shared test inputs, created once.
- `art`: the loaded artifacts. `players`: the player list.
- `good`: a valid what-if player (24-year-old Premier League striker), the base that other tests modify."""),
    ("def test_rebuilt_features_match_task2(", """
**The most important app test.** For 300 random players: stored row → raw inputs → `build_features` must give back **exactly** the stored Task 2 features (text equal; numbers equal up to 0.000001; missing equals missing). This proves the app uses the same rules as training."""),
    ("def test_prediction_equals_pipeline_and_range_holds(", "For 20 players: `predict` gives the same log value as the pipeline, low < estimate < high, and the range is exactly ± q on the log scale."),
    ("def test_shap_adds_up(", "SHAP check: there is one push per feature (26) and start value + pushes = the prediction."),
    ("def test_valid_input_passes(", "A valid player gives no errors."),
    ("@pytest.mark.parametrize(", """
10 bad inputs, each must be rejected with the right message: age 70, goals with 0 minutes, minutes with 0 games, 9,000 minutes, 150 minutes per game, too many cards, international goals without caps, goalkeeper sub-position for a striker, unknown league, missing position."""),
    ("def test_warnings_for_weak_cases(", "Weak cases must give warnings: no matches, league \"Other\", rare nationality."),
    ("def test_unknown_contract_and_caps(", "\"Unknown\" boxes: contract → missing months and flags 0; caps → 0 with `caps_missing = 1`; the prediction stays a finite number."),
    ("def test_more_minutes_and_longer_contract_raise_value(", "Sanity check that directions match football (and SHAP): more minutes, a longer contract and age 27 instead of 36 all give a higher value."),
]

PY["tests/test_src.py"] = [
    ('"""Tests for the src/ modules', "**Tests for `src/`**: the modules must reproduce the notebooks exactly and never re-use the test set."),
    ("import json", "**Imports**. `HAS_APPS` is true only when the large `appearances.csv` is present (it is not on GitHub CI)."),
    ("@pytest.fixture(scope=\"module\")", "Fixtures: the cleaned players (built with `src/data.py`) and the saved frozen split."),
    ("def test_task1_cleaning_matches_saved_file(", "`src/data.py` cleaning must give exactly the Task 1 file: same columns, 18,404 rows, same values."),
    ("def test_leak_column_is_gone(", "The leak column is gone and no height below 150 cm remains."),
    ("@pytest.mark.skipif(", """
(Skipped without `appearances.csv`.) Rebuilding the features and the split with `src/` must reproduce the saved Task 2 train and test files exactly; `data.split` also raises if the test fingerprint differs."""),
    ("def test_preprocessor_matches_saved(", "A preprocessor fitted with `src/features.py` must give the same 133 column names and the same numbers as the saved Task 2 preprocessor."),
    ("def test_training_reproduces_saved_model(", "Training HistGB with the model-card settings must give the same predictions as the saved Task 3 model (on 500 players)."),
    ("def test_cv_never_sees_test_rows(", "No player is in both train and test, and the CV folds cover only training rows."),
    ("def test_evaluate_does_not_touch_test_again(", "**The test-lock test**: running `evaluate.main()` must leave `test_touches` unchanged (≥ 1) and return the frozen R² 0.7335."),
]

# ============================================================================================ ml_pipeline/guard.py
# guard.py is a 512-line library copied from the ml-pipeline tool. We show every part our project calls
# (start anchor, end anchor = first line NOT shown, text). Its step-1 helpers (profile, eda_figures) are described
# in the intro text instead of line by line.
EXCERPTS = {}
EXCERPTS["ml_pipeline/guard.py"] = [
    ('"""Runtime guard for the ml-pipeline skill', "class LeakageError", """
**What guard.py is.** A small library (copied from the ml-pipeline tool, not written for this project) that enforces two rules: a leakage-safe **split**, and a test set that can be scored **once**.
- We call 4 parts: `split` (Task 2), `final_test` (Task 3 and `src/evaluate.py`), `fig` (saves every pipeline figure) and the fingerprint helpers (also used by `src/data.py`).
- Imports: `hashlib` computes the SHA-256 fingerprint; `re` reads `PIPELINE.md` lines; `date` stamps the log.
- `STATE_FILE` is the lock file name. `STRATIFY_MAX_CLASSES = 20`: a target with ≤ 20 values would get a stratified split (ours is continuous, so it got a random split)."""),
    ("class LeakageError", "def _datetime_columns", """
**Error types and the fingerprint.**
- `LeakageError` and its children (`TemporalSplitRequired`, `OverlapLeakage`) are the errors guard raises when a rule is broken.
- `_row_hashes()`: one 64-bit hash number per row, computed from the row's values (index ignored).
- `_fingerprint()`: sorts the row hashes (so row order does not matter) and feeds them into SHA-256. The result is a 64-character code that changes if **any** value of **any** test row changes. This is what `.guard_state.json` stores.
- `check_no_overlap()`: compares the row hashes of the sets; an identical row in two sets raises `OverlapLeakage`."""),
    ("def split(", "class TestSetAlreadyUsed", """
**`split()`: used once, in Task 2** (with `test_size=0.20, val_size=0.0, seed=42`).
- Checks the sizes and that the target column exists.
- **Refuses a random split if the table has a datetime column** (time data needs a chronological split). Our table had none: dates were already turned into numbers (age, months left).
- Drops exact duplicate rows (0 for us), computes the set sizes and creates the seeded random generator.
- Chooses the split kind: time, group, stratified (≤ 20 target values) or **random** (ours: a continuous target, one row per player).
- Builds the sets, checks no row is in two sets, then writes `.guard_state.json`: the test fingerprint, its size, `test_touches = 0`, the split kind and the date. **Running it again would overwrite this file**, which is why `src/data.py` rebuilds the split without calling it."""),
    ("class TestSetAlreadyUsed", "# ------------------------------------------------------------------ profile", """
**`final_test()`: the only allowed way to score the test set.**
- `TestSetAlreadyUsed` / `TestSetTampered`: the two errors it can raise.
- `_override_allows()`: a second evaluation is possible only if `PIPELINE.md` contains an "Override: final test" line that is not negated (not "pending", "todo"…). We never wrote one.
- Steps: load the lock file → compare the given frame's fingerprint with the frozen one (a different frame → `TestSetTampered`) → if `test_touches ≥ 1` and no override → `TestSetAlreadyUsed`.
- Otherwise: score the predictions with the metric, add 1 to `test_touches`, save the file, and append "- Step 14 final test: r2_score=0.7335 (touch 1, date)" to `PIPELINE.md`."""),
    ("def _plt():", "def eda_figures", """
**`fig()`: saving figures with their explanation.**
- `_plt()`: loads matplotlib in the "Agg" mode (draws to files, not to the screen). That is why the notebooks write `%matplotlib inline` after each `guard.fig` call: to show plots in the notebook again.
- `_ledger()`: adds "- Figure name.png: explanation" to `PIPELINE.md` (only if the line is not there yet).
- `fig()`: refuses a figure without an explanation, saves it as `ml_pipeline/figures/NN_name.png` (NN = pipeline step), closes it and records the explanation."""),
]
