# Team briefing – Project B: Football Player Market Value (ML)

> **One file that explains the whole project to a teammate:** what we built, how, what went wrong, what made the model better, where we are now and what the examiners may ask.
> **Last updated:** 2026-12-22 · **Updated by:** _(name)_ · **Version:** 3.3 (four-page app with the new design; all four course notebooks restructured in the reference style; iteration 3 live in the app as "Fair value check"; team handbook PDF)
>
> **Prefer one file?** [`docs/TEAM_HANDBOOK.pdf`](TEAM_HANDBOOK.pdf) contains this briefing plus definitions, every figure, app screenshots and all the code.

---

## 0. How to use this file

**To read it:** go top to bottom. Sections 1–4 tell the story, 5–7 the details, 8 is the current state, 9 the decision log, 10 the viva questions.

**To use it with an AI:** copy the whole file into ChatGPT, Claude or Gemini and put this prompt above it:

```
You are my teammate on a university Machine Learning project. Below is our full team briefing.
Read it carefully. Then:
1. Explain the project to me in simple words, step by step, as if I missed every meeting.
2. Quiz me with the viva questions in section 10, one at a time. Wait for my answer, then correct me
   using ONLY the facts in this file. If the file does not say something, say "not in the briefing".
3. Never invent numbers. Every number you use must come from this file.
```

**How to update it (do this after EVERY new step or decision):**
1. Add one row at the bottom of the **Decision log (section 9)**: date, what, why, who.
2. If a number changed, fix it in **section 8 (Status board)** and **section 7 (What made the model better)**.
3. If it is a new problem we hit, add a row to **section 6 (Errors)**.
4. If it raises a new examiner question, add it to **section 10**.
5. Change "Last updated" and add 1 to "Version" at the top. Commit together with the change itself.

Rule: **never delete old rows.** If something was wrong, add a new row that corrects it. The history is our proof of honest work.

---

## 1. The project in one paragraph

We predict a football player's **market value in euros** (a **regression** task) from public Transfermarkt data: profile (age, position, height, foot, nationality), league, contract, international caps, and the last 12 months of matches (games, minutes, goals, assists, cards). The model also gives an **80% value range** ("between €X and €Y") and a **SHAP explanation** ("league pushed the price up ×1.8, age pushed it down …"). It is live as a **Streamlit app** with two pages: **Fair value check** (the opening page: the upgraded iteration-3 model's fair value and 80% range for all 19,364 players valued in 2026, next to Transfermarkt's number) and **Estimate a value** (the graded iteration-1 model for any existing or invented player). Users: scouts, club recruitment staff, agents, analysts.

- Repo: https://github.com/aaaah969/football-player-value-ml (public)
- Live app: https://football-player-value-ml.streamlit.app (four pages: Fair value check opens first, then `/value_predictor`, `/data_explorer` and `/estimate`; every push to `main` redeploys it)
- Data: Kaggle `davidcariboo/player-scores` (= `dcaribou/transfermarkt-datasets`), snapshot to 2026-06-12
- Base project we started from: `Anubhav1989/football-player-market-value-prediction` (MIT licence, credited)

---

## 2. Where everything is (short map)

The full ranked file guide is in **`START_HERE.md`**. The most important parts:

| What | Where |
|---|---|
| The 4 course notebooks (the graded work) | `notebooks/task1_…` → `task4_…` |
| Same pipeline as Python modules (re-runnable) | `src/` (`config`, `data`, `features`, `train`, `evaluate`) + `scripts/run_all.py` |
| The app | `app/streamlit_app.py` (navigation) → `app/app_pages/fair_value_check.py` (opening page) + `value_predictor.py` + `data_explorer.py` + `estimate.py`; tested logic in `src/predictor.py`, `src/feature_inputs.py`, `app/eda_view.py`, `app/fair_value.py`, `app/fv_charts.py`, `app/predictor.py` |
| App data for Fair value check | `models/fv_*` (made once by `scripts/build_fair_value_data.py` from the saved 2026 predictions) |
| **Everything in one PDF** | `docs/TEAM_HANDBOOK.pdf` (rebuild: `python docs/team_handbook/build_handbook.py`) |
| Index of all docs | `docs/README.md` |
| App screenshots | `report/screenshots/` |
| Tests (run in CI on every push) | `tests/` |
| Step-by-step pipeline record + gate approvals | `ml_pipeline/PIPELINE.md` (iteration 1), `ml_pipeline/iteration2/PIPELINE.md`, `ml_pipeline/iteration3/PIPELINE.md` |
| Final report | `report/REPORT.md` |
| Every line of code explained + 94 viva questions | `docs/CODE_EXPLAINED.html` (open in a browser) |
| Upgrade plan (weaknesses + what to improve) | `docs/history/UPGRADE_PLAN.md` |
| Older planning docs (team plan, day-1 baseline) | `docs/history/` |
| Log of every change we made | `WHAT_WE_CHANGED.md` |
| Original author's files (kept for credit) | `original_project/` |

---

## 3. The story: what we did, in order

We followed a strict **16-step ML pipeline** with **4 approval gates (A–D)**. Rule: nobody may train a model before the earlier steps are done and approved, and the **test set is used only once**.

| Date | Phase | What happened |
|---|---|---|
| 2026-12-02 | Setup | Cloned the base project, new venv (Python 3.11), clean `requirements.txt` + exact `requirements-lock.txt`, smoke test, CI, README, change log, team plan. Downloaded the extra tables (appearances, valuations, clubs, games). |
| 2026-12-03 | Day 1 baseline | Re-ran the original 8 notebooks: all published numbers reproduced (R² 0.736). Found their problems (see section 5). |
| 2026-12-04 | **Task 1** – steps 1–4 → **Gate A** | Data inspection, cleaning, EDA, problem contract. |
| 2026-12-04 | **Task 2** – steps 5–8 → **Gate B** | 26 leak-free features, locked 80/20 split, preprocessing learned on train only. |
| 2026-12-04 | **Task 3** – steps 9–12 → **Gate C** | Baselines, 3 model families, 5-fold CV, tuning. |
| 2026-12-04 | Steps 13–14 | Error analysis, then the **single test**: R² 0.733. |
| 2026-12-04 | **Task 4** | 80% ranges, calibration, SHAP, bias check by league and nationality. |
| 2026-12-04 | Step 15 | Streamlit app built, tested, deployed. `src/` modules + 24 tests in CI. |
| 2026-12-04 | Step 16 → **Gate D** | Monitoring plan + wrap-up. Gates A–D approved and tagged in git (`gate-A` … `gate-D`). |
| 2026-12-05 | Docs | Report written, files sorted (ours vs original), code explainer page + viva section. |
| 2026-12-05 → now | **Upgrade (iterations 2 and 3)** | Found the weaknesses, added value history and club strength, now re-testing honestly on a later year (sections 7–8). |
| 2026-12-06 | **Iteration 3** – Gates A–C, steps 1–16 | Yearly snapshots 2022–2025, LightGBM chosen on forward-in-time folds, **2026 tested once: median error 25.2%, R² 0.876** (copy last year 33.3%). All goals met. Committed on branch `iteration-3-temporal-test` (not merged). |
| 2026-12-06 | Docs | Report §13, model card and this briefing updated with the iteration-3 result. |
| 2026-12-06 | **Step 15 (it3): app view** | New page **Fair value check**: market board (filters, KPIs, scatter, league bars, discount/premium boards), player view (range rail, reasons, value history), "Can you trust it?". Built from the saved 2026 predictions; the reloaded model reproduces them (tolerance 1e-6); 17 new tests (48 in total). Clean-install test without LightGBM passed. |
| 2026-12-06 | **Merged and live** | With the user's OK, `iteration-3-temporal-test` was fast-forwarded into `main` (`665ba12`); CI passed; the live app shows both pages. |
| 2026-12-06 | Opening page | Users saw "no difference" because the app still opened on the old page. **Fair value check** became the opening page (`0156fa5`); Estimate a value moved to `/estimate`. |
| 2026-12-06 | Docs + handbook | Docs tidied (`docs/history/`, `docs/README.md`), app screenshots added to the report, all Markdown files updated, `docs/TEAM_HANDBOOK.pdf` built. |
| 2026-12-22 | True vs predicted table | Report section 5.6 added from the frozen 2026 predictions (nothing re-scored): **89.8%** of players land in their true value group (always guessing "under €1M": 63.0%). Weakest for €50M or more: 85 of 129. |
| 2026-12-22 | New app version | Merged the teammate's work from `football-value-discussion` into this app: dark design, player photos and flags, **Value predictor** and **Data explorer** pages. Estimate a value kept as the fourth page. No model retrained, no test re-scored; tests 48 → 133. |

---

## 4. How we did each step (simple words + key code)

### Step 1–2: Look at the data (Task 1)
- 50,149 players in `players.csv`. We kept **18,404 active players** (last season 2025) **who have a market value**.
- The target is very skewed (a few players worth €100M+, most under €1M; skew 8.1). So we model **`log1p(value)`** (skew 0.41) and turn predictions back with `expm1`:
  ```python
  y = np.log1p(df["market_value_in_eur"])      # train on log scale
  value_eur = np.expm1(model.predict(X))        # back to euros
  ```
- EDA findings: league, contract length, caps, position and age (an upside-down U: value peaks at 26–29) drive value.

### Step 3: The problem contract
Target, who we predict for, the **reference date 2026-06-12** (we may only use what was known on that date), the metric and the success goals:
- **R² (log) ≥ 0.70** and **median % error ≤ 40%**, and we must beat a dummy baseline.

### Step 4: Cleaning (no rows deleted)
- 8 impossible heights (< 150 cm) → missing.
- Missing caps → 0 plus a flag `caps_missing`. Missing league → `UNKNOWN` plus a flag `no_league`.
- **Dropped `highest_market_value_in_eur`**: the career-peak value often *is* today's value, so it leaks the answer.
- 0 duplicates.

### Step 5–7: Features and split (Task 2)
- From `appearances.csv`, the **last 12 months before 2026-06-12**: games, minutes, goals, assists, yellow and red cards, per-90 rates, minutes share.
- Profile features: `age`, `age_sq` (to bend the age curve), contract months left, contract-expiring flag, international goals per cap.
- 26 features in total; **none uses the target**.
- **Split before anything is fitted**, with the guard library, which freezes a fingerprint of the test set:
  ```python
  train, _, test = guard.split(df, target="log_value", ...)   # 14,723 train / 3,681 test, seed 42
  ```
  Since 2026-12-07 the notebook **does not call `guard.split` again** (that would re-freeze the test set and reset its one-time lock): `recreate_split()` repeats the same seed-42 permutation and stops unless the test fingerprint equals the frozen one (`cb5358cd…`).

### Step 8: Preprocessing (learned on train only)
`ColumnTransformer`:
- numbers: median impute + `StandardScaler`;
- categories: one-hot, with countries that have fewer than 50 training players grouped into "Other".

Result: **133 columns, 0 missing values**. It sits inside a `Pipeline` with the model, so the app uses exactly the same steps.

### Step 9–12: Models (Task 3)
Every model is scored on the **same 5 cross-validation folds on train only**:

| Model | CV R² | Note |
|---|---|---|
| Median dummy (baseline) | −0.012 | the floor |
| Ridge (simple linear) | 0.686 | baseline to beat |
| Random Forest (bagging) | 0.683 | overfits (train R² 0.956) |
| **HistGradientBoosting (boosting)** | **0.723 → 0.726 tuned** | **winner** |

- Tuning: `GridSearchCV` / `RandomizedSearchCV` on the train folds. It gained only **+0.002 to +0.004**.
- Lesson: **the data, not the settings, limits the model.**
- **Diagnosis** (train vs validation R², fixed limits: gap > 0.10 = over-fitting, CV R² < 0.70 with a small gap = too simple): Ridge too simple (0.692 vs 0.686), Random Forest over-fitting (0.956 vs 0.683), HistGB a good fit (gap 0.06).
- **Why HistGB:** best on 4 of 6 criteria (validation R², stability, median error, € error); lead 0.039 R² = **5.4× the fold noise**.
- **Feature importance** (permutation, on a held-out training fold): league −0.18 R², age −0.16, then contract, games, nationality, minutes (the same top two as SHAP in Task 4).
- **Notebook layout (since 2026-12-07):** `notebooks/task3_model_comparison.ipynb` has 13 numbered sections (01 setup … 10 final test … 13 conclusion and checklist), an *Interpretation* after every result and one colour per model. Section 10 only **reads** the frozen test predictions; section 12 proves the saved `task3_best_pipeline.joblib` gives the same predictions as a fresh run. Re-running it changes no model file and no test counter.

### Step 13–14: Error analysis + the single test
- Weakest cases: cheap players in Argentina and Brazil, young prospects (potential is not in the data), famous veterans, and players without match data.
- **Test set, used once** (`guard.final_test`):
  - **R² 0.733** (CV said 0.726, so no overfitting);
  - MAE €1.37M; **median error 46.4%**.
- Goals: R² ≥ 0.70 **met**, error ≤ 40% **not met**.

### Task 4: Trust and explanations
- **80% range** with **split-conformal**: prediction ÷/× **2.76** (q = 1.016 on the log scale). Out-of-fold it covers exactly 80.0% (73–84% per price band). We also compared quantile models and CQR, then chose conformal.
- **SHAP** top drivers: league, age, minutes, contract months left, games.
- **Bias check:** no league or nationality has a median error beyond ±20%.

### Step 15: The app – page "Estimate a value" (iteration 1)
- Pick a real player or invent a "what-if" player. The app checks the inputs, then shows the estimate, the 80% range and the top reasons in plain words.
- Logic lives in `app/predictor.py` so it can be tested: 17 tests, including "the app rebuilds the training features exactly".

### Step 15 (iteration 3): the app – page "Fair value check" (opening page)
- **What it answers:** "Is this player's Transfermarkt value in line with what his data says?" For each of the 19,364 players valued in the year to 12 June 2026 it shows the model's **fair value**, the **80% range** and a **verdict**: *below range* (blue), *within range* (gray), *above range* (red).
- **Three views:** *Market board* (filters by league, position, verdict, age and value; KPIs; scatter of Transfermarkt vs model value; league bars; boards of the biggest discounts and premiums), *Player view* (search, range rail, the six biggest SHAP reasons as ×multipliers, value history since 2018), *Can you trust it?* (test error vs baselines, range coverage per league, limits).
- **Never re-scores the test:** the page reads only `models/fv_*`, written once from the saved 2026 predictions. The build script first proves that the reloaded model gives the same numbers:
  ```python
  # scripts/build_fair_value_data.py
  booster = lgb.Booster(model_file=str(C.MODELS / "it3_lightgbm.txt"))
  contrib = booster.predict(X, pred_contrib=True)   # SHAP pushes per feature; last column = base value
  pred = contrib.sum(axis=1)                        # = the prediction on the log scale
  saved = pd.read_csv(C.MODELS / "it3_test_predictions.csv")
  assert np.allclose(pred, saved["pred_log"], atol=1e-6), "model file does not reproduce the 2026 predictions"
  ```
- **Ranking the boards:** players are ranked by how far *outside* their range they sit (`outside_factor` = Transfermarkt value ÷ nearest range edge), and only players worth ≥ €1M on either number are listed, so cheap noise does not fill the top.
- **Light app:** no LightGBM on the server, so a clean install of `app/requirements.txt` is enough (checked in a fresh environment).

---

## 5. What was wrong in the original project and how we fixed it

| Original problem | Why it matters | Our fix |
|---|---|---|
| The test set was reused across notebooks | Test score becomes optimistic, because models get chosen on it | Guard library: test fingerprinted and locked, scored once |
| Height missing values filled using ALL rows (test included) | Small leak from test into train | Imputation inside the pipeline, fitted on train only |
| `highest_market_value_in_eur` used as a feature | It contains the answer (leak) | Dropped |
| `red` column computed but never used | Sloppy feature handling | Documented; later dropped (SHAP 0) |
| README promised `app.py` – the file did not exist | No working deployment | Built and deployed a tested Streamlit app |
| No uncertainty, no explanations, no bias check | Course asks for them | Conformal ranges, SHAP, bias table |
| Only notebooks, no reproducible pipeline | Cannot re-run reliably | `src/` modules + `run_all.py` + 24 tests in CI |
| 100-package pip freeze full of Jupyter internals | Hard to install | Short `requirements.txt` + exact `requirements-lock.txt` |

---

## 6. Errors and incidents we hit (and the fix)

| # | Problem | Fix |
|---|---|---|
| E1 | The downloaded `best_model.joblib` came from the internet (pickles can run code) | Never loaded it; we retrain everything ourselves |
| E2 | `pip` failed with `CERTIFICATE_VERIFY_FAILED` | `--use-feature=truststore` (in the README) |
| E3 | Windows crash `UnicodeEncodeError` (cp1252) when printing notebooks | Run with `PYTHONIOENCODING=utf-8` |
| E4 | `appearances.csv` (needed by the features) is not in the repo, ~45 MB | Download script in the README; file ignored by git |
| E5 | The downloaded tables are a newer snapshot (2026-09-05) than players.csv | Every feature filters dates ≤ 2026-06-12; noted in the report |
| E6 | Model card said "800 trees" but early stopping stopped at **157** | Listed in `UPGRADE_PLAN.md` to correct; explain this in the viva |
| E7 | Local Python 3.11 vs Streamlit Cloud Python 3.12 | App has its own pinned `app/requirements.txt`; works on both |
| E8 | Screenshots of the live app came out blank (headless browser) | Placeholders left in the report; take real screenshots by hand. **Fixed in E21.** |
| E9 | Two wrong facts in the viva notes (RF features per split, number of leagues) | Corrected before publishing: RF default uses all features (tuned: 50%); app offers 32 leagues + "Other" |
| E10 | **Upgrade, iteration 2:** its CV used all 18,404 players, the 3,681 old test players included | Its numbers are labelled **information only**; iteration 3 re-tests honestly on a later year |
| E11 | **Test-lock incident (2026-12-06):** an approval line was worded as an "override", so two test-suite runs re-scored the old test set (`test_touches` 1 → 3) | Same frozen model, same R² 0.7335, nothing chosen from it. Line reworded with the user's OK; counter kept as an audit trail. **Say this honestly if asked.** |
| E12 | Plan was to test on a future data release, but the source **paused updates** (data ends 2026-06-12) | Switched to a temporal holdout: train on 2022–2025, test once on 2026 |
| E13 | **Iteration 3:** the per-league 80% range did not carry over a year later (2024 → 2025: only 18 of 33 leagues in 75–85%; 10 methods tried, best 19) | Cause: Transfermarkt revalues each league at its own time. Before the test, with the user's OK, the goal became "overall and per player type"; per league is reported only |
| E14 | The 33-of-33-leagues range from iteration 2 (section 7) was measured on shuffled folds | Forward in time it was 18 of 33 (E13); the iteration-2 claim is information only |
| E15 | **App:** the value filter crashed (`between()` got one number) | The slider was in single-value mode; range mode needs a `(low, high)` starting value. Fixed and tested |
| E16 | **App:** money labels read "€1.0M", "€10.0M" | Formatter rewritten (€1M, €2.5M, €45K); tests added |
| E17 | **App:** "Biggest discounts" was full of €25K players | Rank by distance outside the range, list only players worth ≥ €1M |
| E18 | Fresh install failed (SSL certificate error, then a timeout) | `--use-feature=truststore` and `--timeout 120 --retries 10` |
| E19 | The live app was asleep after the push (Streamlit Cloud sleeps idle apps) | Woken from the page; first load takes about a minute |
| E20 | Users saw **no difference** after going live: the app still opened on the old page, and the new page hid behind a small link (behind **»** on phones) | Made Fair value check the opening page; old `/fair-value` links still work |
| E21 | Report screenshots | Taken from a local run (retaken 2026-12-22 in the new design, six pictures); saved in `report/screenshots/` and used in report §9 and the handbook |
| E22 | `pytest` run from the repo root also collected `ml_pipeline/iteration3/it3_06_final_test.py` (2026-12-07) | Its own lock (`assert test_touches == 0`) stopped it on import, before any data was read; counters stayed 3 and 1. **Always run `pytest tests`** (as CI does) |

---

## 7. What made the model better (and what did not)

### Iteration 1 (the graded model)
| Change | Effect |
|---|---|
| log1p target | made the skewed target learnable; keeps the stars as real players |
| 12-month match features | CV R² 0.628 (profile only) → 0.724 (+ match counts) → 0.726 (all 26) for HistGB |
| Boosting instead of Ridge or RF | +0.04 R², about 5× the fold noise |
| Tuning | only +0.002 → the inputs, not the settings, were the limit |

### Upgrade (iterations 2–3): the real jump came from new **inputs**
Found by 5-fold CV on the training data (`docs/history/UPGRADE_PLAN.md`):

| Change | CV R² | Median error |
|---|---|---|
| Iteration-1 model | 0.726 | 47.8% |
| **+ last year's value and trend** (dated ≥ 1 year before the reference date) | **0.876** | **27.2%** |
| + club strength (alone) | 0.769 | 41.8% |
| + 2-year form (alone) | 0.747 | 45.5% |
| All new inputs together | 0.887 | 25.9% |
| Iteration 2, best: blend of LightGBM + HistGB + CatBoost | 0.890 | 24.0% *(information only)* |

- **The leak trap:** a value dated *on* the reference date gives R² 0.999, because it *is* the answer. That is why value history must stop **365 days before** the reference date, and a test enforces it.
- **Fair ranges:** one global 80% range fit only 11 of 33 leagues. A range per league × player type fits **33 of 33**, and is narrower *(information only)*.
- **No help:** target encoding, a separate model for players without match data, stacking. Other libraries (LightGBM, XGBoost, CatBoost) are within 0.5 points of HistGB.
- **New baseline to beat:** "just copy last year's value" gives about 30–35% error. A good model must clearly beat that.

### Iteration 3: the honest test (train on the past, test on a later year)
| | Error 2024 (val) | Error 2025 (val) | **2026 test (once)** |
|---|---|---|---|
| Copy last year's value | 33.3% | 33.3% | 33.3% (R² 0.737) |
| Ridge | 31.7% | 31.0% | – |
| **LightGBM (chosen)** | **26.1%** | **25.2%** | **25.2% (R² 0.876)** |
| HistGB / XGBoost / CatBoost | 26.3–26.8% | 25.5% | – |

- The test equals the validation years, so the forward checks were honest. Iteration 2's 24.4% was only slightly optimistic.
- Without caps and contract the model still holds (they leaked the future for past years).
- 80% range on 2026: 78.7% overall, 77.9–78.8% per player type, 16 of 33 leagues inside 75–85% (E13).
- Still hard: no value history (~55%), age ≤ 20 (~50%), C1 and Argentina (~43%). Fixing that needs new data (youth/loan stats), not tuning.

---

## 8. Status board (keep this current)

| Item | Status |
|---|---|
| **Official graded model** | Iteration 1, tuned HistGB, **test R² 0.733**, median error 46.4%. Live in the app. |
| Report `report/REPORT.md` | Written, incl. §13 (upgrade) and 4 app screenshots. Missing: team names, course/instructor, contributions table. |
| Iteration 2 (upgrade on 2026 data) | Done, but **information only** (CV included the old test players). |
| **Iteration 3 (honest temporal test)** | **Done.** Gates A–C approved, Gate D wrap-up 2026-12-06. LightGBM trained on 2022–2025, **2026 tested once: median error 25.2%, R² 0.876, range 78.7%** (copy last year 33.3%). Record: `ml_pipeline/iteration3/PIPELINE.md`; report §13. |
| Iteration 3 success goals (on the 2026 test) | median error ≤ 30% **met**, R² ≥ 0.85 **met**, clearly better than copy-last-year **met**, 80% range 75–85% overall and per player type **met** (goal changed from "every league" before the test, E13) |
| Iteration-3 code and results | **Merged into `main`** (2026-12-06, `665ba12`) with the user's OK; CI passed. Large tables `data/processed/it3_*.pkl` stay local (not in git) |
| Live app | **Four pages.** Opens on **Fair value check** (iteration 3, saved 2026 predictions); **Value predictor** (the saved iteration-3 model on changed or new inputs); **Data explorer** (2022–2025 data); **Estimate a value** (iteration 1) at `/estimate`. |
| Team handbook | `docs/TEAM_HANDBOOK.pdf` – everything in one file; rebuild after doc changes |
| Task 3 notebook | Restructured into 13 sections (2026-12-07); same models, settings and results, verified by a full re-run |
| Tasks 1, 2, 4 notebooks | Restructured in the same style (2026-12-07): setup, task-sheet sections kept (§01–03 / §01–04 / §01–02), an interpretation after every result, labelled figures in `notebooks/outputs/`, conclusion and checklist. Same numbers; the files the later tasks and the app use are verified, not rewritten; all four ran in order |

---

## 9. Decision log (add a row for every new step or decision – never delete rows)

| Date | Decision | Why | Who |
|---|---|---|---|
| 2026-12-02 | Start from the Anubhav1989 repo, keep the original as `upstream` | Good base, MIT licence, credit preserved | team |
| 2026-12-02 | Do not load the downloaded pickle; retrain everything | Pickles from the internet can run code; we must prove our own results | team |
| 2026-12-04 | Target = `log1p(value)`, keep all stars | Skew 8.1 → 0.41; outliers are real players | Gate A |
| 2026-12-04 | Drop `highest_market_value_in_eur` | Leaks the target | Gate A |
| 2026-12-04 | Random 80/20 split + 5-fold CV, test locked | One row per player, one date | Gate B |
| 2026-12-04 | HistGB as final model | Best CV R² 0.726; lead ≈ 5× fold noise; RF overfits | Gate C |
| 2026-12-04 | Conformal 80% range (÷/× 2.76) | Only method that kept ~80% coverage for expensive players too | Task 4 |
| 2026-12-04 | Deploy on Streamlit Community Cloud | Free, auto-redeploys on push | team |
| 2026-12-05 | Start an upgrade round (iteration 2) | 40% error goal missed; value history was unused | user |
| 2026-12-05 | Test strategy: future snapshot → **dropped**, no newer data exists | Source paused updates | user |
| 2026-12-05 | Test strategy: **temporal holdout** | Only way to get a real test number for the upgrade | user |
| 2026-12-06 | Iteration 2 numbers = information only; iteration 3 rebuilt as yearly snapshots, 2026 tested once | Iteration 2 CV used the old test players | user (Gate A/B it3) |
| 2026-12-06 | Drop caps and contract end in iteration 3 | Stored only as of 2026 → would leak the future into past years | Gate A it3 |
| 2026-12-06 | Reworded the approval line after the test-lock incident (E11) | Keep the iteration-1 lock closed | user |
| 2026-12-06 | LightGBM as the iteration-3 model; blend not used | Best mean error on the two forward folds; blend not better on both | Gate C it3 |
| 2026-12-06 | 80% range goal: overall + per player type (per league reported only) | Per league cannot hold a year later (E13); changed before any look at 2026 | user |
| 2026-12-06 | 2026 test scored once: 25.2%, R² 0.876, all goals met | Final step 14 | Gate D it3 |
| 2026-12-06 | Commit iterations 2–3 on a separate branch, no push | `main` push redeploys the live app | user |
| 2026-12-06 | Build the iteration-3 app view from saved predictions, not a live model | No re-scoring of the test; no LightGBM on the server | user |
| 2026-12-06 | Merge `iteration-3-temporal-test` into `main` and push (redeploys the app) | Iteration 3 passed its test; page checked locally and in a clean install | user |
| 2026-12-06 | Make Fair value check the opening page | Users did not find the new page | user |
| 2026-12-06 | Move planning docs to `docs/history/`, add `docs/README.md`, build `docs/TEAM_HANDBOOK.pdf` | One clear place for the team to read everything | user |
| 2026-12-07 | Restructure the Task 3 notebook in the reference style (13 sections, interpretations, one colour per model, diagnosis, selection table, permutation importance); results unchanged, test read from frozen predictions, saved model not overwritten | Clearer for graders and the team; no new test scoring | user |
| 2026-12-07 | Restructure the Task 1, 2 and 4 notebooks in the same reference style; keep the task-sheet section numbers; verify `players_task1_clean.csv`, the Task 2 files (split by fingerprint, no `guard.split`) and the four Task 4 app files instead of rewriting them | Same layout in all four notebooks for graders and the team; no data, model or test-set change | user |
| | _next decision here_ | | |

---

## 10. The most important viva questions (with short answers)

**About the problem**
1. *What do you predict and why is it regression?* A player's market value in euros: a continuous number.
2. *Why log of the value?* Values run from €10k to €200M (skew 8.1). The log makes errors relative (20% off counts the same for cheap and expensive players) and the target almost symmetric (skew 0.41).
3. *Why R² on the log scale and median % error?* R² shows how much of the variation we explain. Median % error is what a scout understands ("usually off by 46%"). The median is not dragged by a few huge misses.
4. *What is the reference date and why does it matter?* 2026-06-12. Inputs may only use information known then; anything later would be cheating (leakage).

**About data and leakage**

5. *What is data leakage? Give one you found.* Using information the model would not have in real life. Example: `highest_market_value_in_eur` (career peak = often today's value). And: a valuation dated on the reference date gives R² 0.999, because it is the answer.
6. *Why split before preprocessing?* So medians, scalers and encoders learn only from train. Otherwise test information leaks into training.
7. *Why random split in iteration 1 but time-based in iteration 3?* Iteration 1 has one row per player on one date, so there is no time order. Iteration 3 has the same player in several years, so we must train on the past and test on the future, never shuffle.
8. *How do you prove the test set was used once?* The guard library freezes a fingerprint of the test set and counts every use in `.guard_state.json`. Be honest about incident E11: two automatic re-scores, same model, same R², no decision taken from them.
9. *How did you handle missing values?* Never deleted rows. Median impute inside the pipeline plus a flag column (e.g. `caps_missing`, `has_prev_value`) so the model knows the value was missing.

**About models**

10. *Why these three models?* Three different families, as the course asks: linear (Ridge), bagging (Random Forest), boosting (HistGB).
11. *Bagging vs boosting?* Bagging trains many deep trees independently on bootstrap samples and averages them (lowers variance). Boosting trains small trees one after another, each fixing the previous errors (lowers bias).
12. *Why did HistGB win?* Best CV R² (0.726) with a lead about 5× the fold noise. RF overfit (train 0.956 vs CV 0.683). Ridge cannot bend the age curve or mix league × minutes.
13. *Why cross-validation instead of one validation set?* 5 scores instead of 1, so we see the noise (± 0.005) and do not get lucky on one split.
14. *Grid vs random search?* Grid tries every combination (fine for 1–2 settings). Random samples combinations (better for many settings at the same budget).
15. *Tuning only gained +0.002. Why?* The model was already good at using the inputs; the limit was missing information (no value history, missing match data).
16. *What is early stopping? (E6)* Boosting stops adding trees when an inner validation score stops improving. Our model was allowed 800 trees but stopped at 157.

**About results**

17. *Test R² 0.733 vs CV 0.726: is that suspicious?* No. They are within noise, which shows no overfitting and no leakage.
18. *You missed the 40% error goal. Why, and what fixes it?* We lacked the strongest signal, last year's value. Adding it (dated ≥ 1 year earlier) drops the error to about 27% in CV. That is the upgrade.
19. *Where does the model fail?* Players without match data (whole leagues missing in the source), young prospects (potential is not in the data), famous veterans, Argentina.
20. *Is the model biased?* We checked the median signed error per league and per nationality (≥ 100 players). None is beyond ±20%.

**About trust and explanation**

21. *What is the 80% range and how did you build it?* Split-conformal: take the out-of-fold errors, find the size q that covers 80% of them, then show prediction ÷/× e^q (= 2.76). It covered 80.0%.
22. *Why conformal and not quantile regression?* Quantile models covered only 73.8%. Conformal and CQR both hit 80%, but only conformal stayed near 80% for expensive players.
23. *What is SHAP?* It splits one prediction into the push from each feature, fairly (Shapley values from game theory). Ours: league, age, minutes, contract months left, games.
24. *Do the explanations make football sense?* Yes: a top league raises value, value peaks at age 26–29, regular starters are worth more, an expiring contract lowers value.

**About the upgrade**

25. *What is the copy-last-year baseline and why does it matter?* Predict "same as a year ago": about 30–35% error. Any model using value history must clearly beat it, or it adds nothing.
26. *Why are iteration-2 numbers "information only"?* Its CV included the 3,681 old test players, so they are not a clean test.
27. *Why drop caps and contract in iteration 3?* The data stores them only as of 2026. Using them for 2022–2025 would leak the future.
28. *What does the iteration-3 test prove?* Train on 2022–2025, predict 2026 once, a year the model never saw. That is the real use.
28a. *What was the iteration-3 result?* Median error 25.2% and R² 0.876 on 19,364 players in 2026, against 33.3% for copying last year's value and 46.4% for iteration 1 (different players and date). All goals met.
28b. *Why LightGBM?* Lowest mean error on the two forward folds (26.1% / 25.2%). HistGB, XGBoost and CatBoost were within 0.5 points, so the inputs matter more than the library.
28c. *You changed a goal. Isn't that cheating?* The per-league range goal was changed **before** anyone looked at 2026, with the user's approval, because development data showed it cannot hold a year later (Transfermarkt revalues leagues at different times). Per-league coverage is still reported (16 of 33).
28d. *Why not test on a random split again?* The same player appears in several years. A random split would let the model see a player's later value while predicting an earlier one.

**About the app**

30a. *What does the Fair value check page show?* For every player valued in 2026: Transfermarkt's value, the model's fair value, the 80% range and a verdict (below / within / above range), plus the reasons (SHAP) and the value history.
30b. *Does the app re-run the test?* No. Fair value check reads predictions saved once from the single 2026 test. Value predictor runs the saved model on inputs you change or type in, but no page computes a score, so `test_touches` stays 1. A test checks that the reloaded model reproduces the saved predictions.
30c. *Is a player "below range" a bargain?* Not necessarily: a gap is a question, not an answer. Transfermarkt knows things the data lacks (injuries, contract, potential, news after June 2025). By design about 2 in 10 players sit outside their 80% range.
30d. *Why does the app have two models?* Estimate a value is the course's first model (iteration 1, typical error 46%): it needs no past values. The other pages use the stronger iteration-3 model (typical error 25%), which reads value and match history; Value predictor asks for that history or treats it as missing, with a wider range.

**About engineering**

29. *How can someone re-run everything?* `scripts/run_all.py` rebuilds from the raw CSVs, checks the split is the frozen one, and reproduces CV R² 0.726. CI runs the tests on every push.
30. *What did YOU change vs the original?* See section 5 and `WHAT_WE_CHANGED.md` (one row per change).

More (94 questions plus comparison tables): open `docs/CODE_EXPLAINED.html` → **Viva prep**.

---

## 11. Mini glossary
- **R²:** share of the variation explained (1 = perfect, 0 = no better than the average).
- **MAE:** average absolute error.
- **Median APE:** the typical % error.
- **CV (cross-validation):** split train into 5 parts, train on 4 and score on 1, five times.
- **OOF (out-of-fold):** each player's prediction from the fold that did not train on them.
- **Leakage:** the model sees information it would not have in real use.
- **Pipeline:** preprocessing and model stuck together, so train and app do the exact same steps.
- **Conformal range:** an error band sized from real past errors to hit a promised coverage.
- **SHAP:** a fair split of one prediction into each feature's push.
- **Gate:** a stop where the team approves the step before moving on.
- **Temporal holdout:** train on earlier dates, test on a later date.
- **Snapshot:** all players valued in the 365 days before 12 June of a year, with their inputs as of that date (iteration 3).
- **Fair value:** the model's estimate of what a player's data says he is worth.
- **Verdict:** where Transfermarkt's value sits against the model's 80% range: below, within or above.
- **Copy-last-year baseline:** predict a player's value as his value a year earlier; the bar any value-history model must beat.
