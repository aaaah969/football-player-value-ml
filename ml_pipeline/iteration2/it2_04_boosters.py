# %% [markdown]
# # Iteration 2 – steps 10–12 (part 2): LightGBM, XGBoost, CatBoost, ExtraTrees and a blend vs scikit-learn HistGB
#
# Run after it2_03_model.py:  .venv\Scripts\python.exe ml_pipeline\iteration2\it2_04_boosters.py   (~20–30 min)
# Same 5 folds (it2_folds.csv), same 48 features, same score (median abs % error), same tuning budget for every
# library (random search, 15 draws, squared vs absolute loss included). Categories are handled natively by each
# library (their main strength); the category list is the column's distinct values, never the target.
# Winner is re-scored on different folds (seed 7) to remove the selection-on-same-folds bias.

# %%
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, ParameterSampler, PredefinedSplit
from sklearn.pipeline import Pipeline
from scipy.stats import loguniform, randint, uniform

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[2]
IT2 = ROOT / "ml_pipeline" / "iteration2"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402
from src import features_v2 as F  # noqa: E402

plt = guard._plt()
RS = C.RANDOM_STATE
N_DRAWS = 15

table = pd.read_csv(C.PROCESSED / "it2_table.csv")
folds = pd.read_csv(IT2 / "it2_folds.csv")
assert (folds["player_id"].to_numpy() == table["player_id"].to_numpy()).all()
y = table[C.TARGET].reset_index(drop=True)
CATS = F.CAT_LOW + F.CAT_HIGH
Xc = table[F.FEATURES].copy()                       # native-category frame for the boosting libraries
for c in CATS:
    Xc[c] = pd.Categorical(Xc[c].fillna("Unknown"))
CV = PredefinedSplit(folds["fold"].to_numpy())
CV7 = KFold(5, shuffle=True, random_state=7)


def median_ape(y_log, p_log) -> float:
    t, p = np.expm1(np.asarray(y_log)), np.expm1(np.asarray(p_log))
    return float(np.median(np.abs(p - t) / t) * 100)


# %% model factories: params -> unfitted estimator
def make_lgb(p):
    return lgb.LGBMRegressor(random_state=RS, n_jobs=-1, verbose=-1, **p)


def make_xgb(p):
    return xgb.XGBRegressor(random_state=RS, n_jobs=-1, tree_method="hist", enable_categorical=True,
                            max_cat_to_onehot=1, **p)


def make_cat(p):
    return CatBoostRegressor(random_seed=RS, thread_count=-1, verbose=0, cat_features=CATS, **p)


SPACES = {
    "LightGBM": (make_lgb, {"objective": ["regression", "regression_l1"], "learning_rate": loguniform(0.01, 0.1),
                            "n_estimators": [600, 1000, 1500, 2500], "num_leaves": [15, 31, 63, 127],
                            "min_child_samples": [10, 20, 40, 80], "subsample": [0.7, 0.85, 1.0], "subsample_freq": [1],
                            "colsample_bytree": [0.5, 0.7, 0.9], "reg_lambda": [0.0, 1.0, 5.0],
                            "cat_smooth": [10, 30], "min_data_per_group": [50, 100]}),
    "XGBoost": (make_xgb, {"objective": ["reg:squarederror", "reg:absoluteerror"], "learning_rate": loguniform(0.01, 0.1),
                           "n_estimators": [600, 1000, 1500, 2500], "max_depth": [4, 6, 8],
                           "min_child_weight": [1, 5, 10, 20], "subsample": [0.7, 0.85, 1.0],
                           "colsample_bytree": [0.5, 0.7, 0.9], "reg_lambda": [1.0, 5.0, 10.0]}),
    "CatBoost": (make_cat, {"loss_function": ["RMSE", "MAE"], "learning_rate": loguniform(0.02, 0.15),
                            "iterations": [800, 1500, 2500], "depth": [4, 6, 8], "l2_leaf_reg": [1, 3, 10],
                            "random_strength": [0.5, 1, 2], "bagging_temperature": [0, 0.5, 1]}),
}


def run(make, params, cv=CV, X=Xc):
    oof = np.zeros(len(y))
    ape, r2, t = [], [], []
    for tr, va in cv.split(X):
        t0 = time.perf_counter()
        m = make(params)
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[va])
        t.append(time.perf_counter() - t0)
        oof[va] = p
        ape.append(median_ape(y.iloc[va], p)); r2.append(r2_score(y.iloc[va], p))
    return {"median APE (%)": np.mean(ape), "APE std": np.std(ape, ddof=1), "CV R2": np.mean(r2),
            "R2 std": np.std(r2, ddof=1), "fit s/fold": np.mean(t)}, oof


# %% tuning: same budget per library
rows, oofs, best_params, search_log = [], {}, {}, []
for lib, (make, space) in SPACES.items():
    best = None
    for i, p in enumerate(ParameterSampler(space, n_iter=N_DRAWS, random_state=RS)):
        p = {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v)
             for k, v in p.items()}
        res, oof = run(make, p)
        search_log.append({"library": lib, "draw": i, **res, "params": json.dumps(p)})
        print(f"{lib:9s} draw {i:2d}  APE {res['median APE (%)']:5.2f}%  R2 {res['CV R2']:.4f}  ({res['fit s/fold']:.1f}s/fold)",
              flush=True)
        if best is None or res["median APE (%)"] < best[0]["median APE (%)"]:
            best = (res, oof, p)
    res, oof, p = best
    rows.append({"model": f"{lib} tuned", **res}); oofs[f"{lib} tuned"] = oof; best_params[lib] = p
pd.DataFrame(search_log).round(4).to_csv(C.MODELS / "it2_booster_search.csv", index=False)

# %% ExtraTrees (sklearn, one-hot pipeline) – one more family, fixed sensible settings
et = Pipeline([("prep", F.make_preprocessor_v2()),
               ("model", ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5,
                                             random_state=RS, n_jobs=-1))])
res, oof = run(lambda _: clone(et), None, X=table[F.FEATURES])
rows.append({"model": "ExtraTrees", **res}); oofs["ExtraTrees"] = oof
print("ExtraTrees", res, flush=True)

# %% sklearn results from it2_03 (same folds) and an equal-weight blend of the best models (no weights fitted)
sk = pd.read_csv(C.MODELS / "it2_cv_comparison.csv")
sk_oof = pd.read_csv(C.MODELS / "it2_oof.csv")
oofs["HistGB tuned"] = sk_oof["HistGB tuned"].to_numpy()
fold = folds["fold"].to_numpy()


def score_oof(o):
    ape = [median_ape(y[fold == k], o[fold == k]) for k in range(5)]
    r2 = [r2_score(y[fold == k], o[fold == k]) for k in range(5)]
    return {"median APE (%)": np.mean(ape), "APE std": np.std(ape, ddof=1), "CV R2": np.mean(r2), "R2 std": np.std(r2, ddof=1)}


cands = ["HistGB tuned", "LightGBM tuned", "XGBoost tuned", "CatBoost tuned"]
ranked = sorted(cands, key=lambda m: score_oof(oofs[m])["median APE (%)"])
blend_members = ranked[:3]
oofs["Blend (mean of top 3)"] = np.mean([oofs[m] for m in blend_members], axis=0)
rows.append({"model": "Blend (mean of top 3)", **score_oof(oofs["Blend (mean of top 3)"]),
             "fit s/fold": np.nan, "members": ", ".join(blend_members)})

allrows = pd.concat([sk[~sk["model"].str.contains("seed 7")], pd.DataFrame(rows)], ignore_index=True)
allrows = allrows.sort_values("median APE (%)").reset_index(drop=True)
print(allrows[["model", "median APE (%)", "APE std", "CV R2", "R2 std"]].round(4).to_string(index=False), flush=True)

# %% honesty check: top single models re-scored on different folds (seed 7)
check = []
singles = [m for m in allrows["model"] if m in ("HistGB tuned", "LightGBM tuned", "XGBoost tuned", "CatBoost tuned")][:2]
for m in singles:
    if m == "HistGB tuned":
        hp = json.loads((IT2 / "it2_tuned_params.json").read_text())
        pipe = Pipeline([("prep", F.make_preprocessor_v2()),
                         ("model", HistGradientBoostingRegressor(**hp, early_stopping=False, random_state=RS))])
        res, _ = run(lambda _: clone(pipe), None, CV7, X=table[F.FEATURES])
    else:
        lib = m.split()[0]
        res, _ = run(SPACES[lib][0], best_params[lib], CV7)
    check.append({"model": f"{m}, other folds (seed 7)", **res})
    print(check[-1], flush=True)

out = pd.concat([allrows, pd.DataFrame(check)], ignore_index=True)
out.round(4).to_csv(C.MODELS / "it2_all_algorithms.csv", index=False)
(IT2 / "it2_booster_params.json").write_text(json.dumps(best_params, indent=2))
oof_df = pd.read_csv(C.MODELS / "it2_oof.csv")
for k, v in oofs.items():
    oof_df[k] = v
oof_df.to_csv(C.MODELS / "it2_oof.csv", index=False)

# %% step 12 figure: every algorithm on the same folds
main = allrows[allrows["model"] != "Dummy (median)"]
f, ax = plt.subplots(1, 2, figsize=(13, 5.5))
ax[0].barh(main["model"], main["median APE (%)"], xerr=main["APE std"], color="tab:blue")
ax[0].axvline(30, color="red", ls="--", label="goal 30%"); ax[0].axvline(47.8, color="gray", ls=":", label="iteration 1")
ax[0].invert_yaxis(); ax[0].set(xlabel="median abs % error (5-fold CV)", title="Lower is better"); ax[0].legend()
ax[1].barh(main["model"], main["CV R2"], xerr=main["R2 std"], color="tab:green")
ax[1].axvline(0.85, color="red", ls="--", label="goal 0.85"); ax[1].invert_yaxis(); ax[1].set_yticklabels([])
ax[1].set(xlabel="R2 on log value (5-fold CV)", title="Higher is better", xlim=(0.6, 0.95)); ax[1].legend()
w = allrows.iloc[0]
second = allrows.iloc[1]
copy_ape = allrows.set_index("model").loc["Copy last year's value", "median APE (%)"]
guard.fig(12, "it2_all_algorithms", f,
          f"All {len(main)} models on the same 5 folds: best is {w['model']} ({w['median APE (%)']:.1f}% median error, "
          f"R2 {w['CV R2']:.3f}), next {second['model']} ({second['median APE (%)']:.1f}%). The gap is "
          f"{second['median APE (%)'] - w['median APE (%)']:.1f} points against a fold spread of about "
          f"{w['APE std']:.1f}; copying last year's value gives "
          f"{copy_ape:.1f}%.", state_dir=IT2)
print("done", flush=True)
