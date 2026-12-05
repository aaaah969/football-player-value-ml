# Baseline run: the original notebooks on our laptop (Day 1)

> The original notebooks, data files, model and Flask files now live in `original_project/` (moved 2026-12-05). Paths below are the ones used on the day of the run.

**Goal:** prove the original project runs unchanged before we change anything. These numbers are the "before" column for the report.

| | |
|---|---|
| Date | 2026-12-03 |
| Code | original notebooks 01–08 (commit `2d600bb`), executed top to bottom with `jupyter nbconvert --execute` |
| Machine | Windows 10 laptop, Python 3.11.9, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.4.6 |
| Where | A scratch copy of the repo. Notebook 07 overwrites `models/best_model.joblib` and the charts, so running in a copy left the repo's tracked files untouched. |
| Runtime | About 21 minutes. Notebook 07 (tuning) took 15 of them; the rest took about 5 minutes together. |

## Results vs the original README (test set, log value)

| Model | R² profile only: original / ours | R² + performance: original / ours | MAE € + performance: original / ours |
|---|---|---|---|
| Baseline (median) | -0.016 / -0.016 | -0.016 / -0.016 | 2,786,903 / 2,786,903 |
| Linear Regression | 0.530 / 0.530 | 0.653 / 0.653 | 1,962,993 / 1,962,993 |
| Ridge | 0.530 / 0.530 | 0.653 / 0.653 | 1,963,025 / 1,963,025 |
| Lasso | 0.525 / 0.525 | 0.648 / 0.648 | 1,970,852 / 1,970,852 |
| Random Forest | 0.588 / **0.587** | 0.696 / 0.696 | 1,630,743 / **1,632,672** |
| Gradient Boosting | 0.623 / 0.623 | 0.719 / 0.719 | 1,646,288 / 1,646,288 |
| **Tuned Gradient Boosting** | – | **0.736 / 0.736** | **1,417,827 / 1,417,827** |

Tuning (notebook 07) also matches:
- Default model, 5-fold CV: R² 0.688.
- Best randomized search, 3-fold CV: R² 0.730, with 500 trees, depth 6, learning rate 0.05, subsample 0.8.

**Every number reproduces exactly**, except Random Forest in the 3rd decimal. Random Forest's internals changed slightly between scikit-learn versions; all the other models are deterministic.

**Error by value bucket (notebook 08, tuned model):**
- The median percentage error is about 81% for players worth under €200k.
- It is 36–47% for everyone else.
- So the model is weakest on cheap players. That is a point for our error analysis.

## What this run confirms for our plan

- **We can retrain instead of trusting the downloaded pickle.** Our retrained model gives the same scores, so the app will use a model we trained ourselves (the downloaded `best_model.joblib` is never loaded).
- **The test set is used again and again.**
  - Notebooks 04, 06 and 07 all score on the same `random_state=42` test split.
  - The tuned model was chosen partly by looking at it.
  - The tuned test R² (0.736) is slightly above its CV R² (0.730).
  - Our pipeline will choose by CV and open the test set once (B-M1, B-M4).
- **`red` is created but never used.** It is in `X`, but not in any column list, so `ColumnTransformer` silently drops it. That is worth one line in the report.

## Problem we hit on Windows

| Problem | Cause | Fix |
|---|---|---|
| Notebook 07 "failed" with `KeyError: ...joblib_memmapping_folder...` | Known joblib issue on Windows: at shutdown it cannot clean up the temp folder it used for parallel searches (`n_jobs=-1`). It happened after every cell had finished and the model was saved. | No code change needed: the results were complete. If it bothers you, rerun 07 or set `n_jobs=1` (much slower). |

## Run it on your laptop (Day 1 checklist)

```powershell
git clone https://github.com/aaaah969/football-player-value-ml.git
cd football-player-value-ml
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
# Download the large tables: README -> "Get the large tables"
.\.venv\Scripts\python.exe scripts\smoke_test.py         # expect SMOKE TEST OK
.\.venv\Scripts\jupyter.exe lab                          # run notebooks 01 -> 08 in order
```

Expect R² 0.719 in notebook 06 and 0.736 / €1,417,827 in notebook 08. Notebook 07 takes about 15 minutes. Then tick your name below.

| Member | Smoke test | Notebooks 01–08 run | Read all 8 notebooks |
|---|---|---|---|
| Main laptop (repo owner) | ✅ | ✅ | |
| … | | | |
