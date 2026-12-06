# %% [markdown]
# # Iteration 3 – steps 9–12: baselines, 4 boosting libraries re-tuned on the two temporal folds, blend, 80% range
#
# Run:  .venv\Scripts\python.exe -u ml_pipeline\iteration3\it3_03_model.py > ml_pipeline\iteration3\it3_03_model.log
# Development data only (data/processed/it3_dev.pkl, snapshots 2022–2025). The 2026 test is not read here.
# Fold 1: train 2022–23 -> validate 2024.  Fold 2: train 2022–24 -> validate 2025.
# Score = median absolute % error in euros, mean of the two folds (lower is better).

# %%
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[2]
IT3 = ROOT / "ml_pipeline" / "iteration3"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402
from src import features_v3 as F  # noqa: E402

plt = guard._plt()
RS = C.RANDOM_STATE
import os  # noqa: E402
SMOKE = os.environ.get("IT3_SMOKE") == "1"          # quick end-to-end check: tiny data, 1 draw, outputs to scratch
OUT_M = Path(os.environ["IT3_SMOKE_DIR"]) if SMOKE else C.MODELS
OUT_S = OUT_M if SMOKE else IT3

dev = pd.read_pickle(C.PROCESSED / "it3_dev.pkl")      # our own file (it3_02_prep.py); development years only
if SMOKE:
    dev = dev.groupby(dev["ref_date"].dt.year, group_keys=False).sample(3000, random_state=RS).reset_index(drop=True)
assert dev["ref_date"].dt.year.max() == 2025
year = dev["ref_date"].dt.year.to_numpy()
y = dev[C.TARGET].to_numpy()
Xn = F.native_frame(dev)
Xs = dev[F.FEATURES]
FOLDS = {1: ([2022, 2023], 2024), 2: ([2022, 2023, 2024], 2025)}
IDX = {k: (np.isin(year, tr), year == va) for k, (tr, va) in FOLDS.items()}


def median_ape(t_log, p_log) -> float:
    t, p = np.expm1(np.asarray(t_log)), np.expm1(np.asarray(p_log))
    return float(np.median(np.abs(p - t) / t) * 100)


def run(name, fit_predict, params=None):
    """fit_predict(train_mask, valid_mask, params) -> predictions for the valid rows."""
    res, preds = {"model": name}, {}
    for k, (tr, va) in IDX.items():
        t0 = time.perf_counter()
        p = fit_predict(tr, va, params)
        res[f"fold {k} s"] = round(time.perf_counter() - t0, 1)
        preds[k] = p
        res[f"APE fold {k}"] = median_ape(y[va], p)
        res[f"R2 fold {k}"] = r2_score(y[va], p)
        res[f"MAE fold {k}"] = mean_absolute_error(y[va], p)
    res["median APE (%)"] = (res["APE fold 1"] + res["APE fold 2"]) / 2
    res["R2"] = (res["R2 fold 1"] + res["R2 fold 2"]) / 2
    print(f"{name:42s} APE {res['APE fold 1']:5.2f} / {res['APE fold 2']:5.2f} -> {res['median APE (%)']:5.2f}%  "
          f"R2 {res['R2 fold 1']:.4f} / {res['R2 fold 2']:.4f}  ({res['fold 1 s']:.0f}s + {res['fold 2 s']:.0f}s)",
          flush=True)
    return res, preds


# %% step 9: baselines
def fp_dummy(tr, va, _):
    return DummyRegressor(strategy="median").fit(Xs[tr], y[tr]).predict(Xs[va])


def fp_copy(tr, va, _):
    return dev.loc[va, "prev_log_value"].fillna(np.median(y[tr])).to_numpy()


def fp_ridge(tr, va, _):
    pipe = Pipeline([("prep", F.make_preprocessor_v3()), ("model", Ridge(alpha=1.0))])
    return pipe.fit(Xs[tr], y[tr]).predict(Xs[va])


rows, PRED = [], {}
for name, fp in [("Dummy (median)", fp_dummy), ("Copy last year's value", fp_copy), ("Ridge", fp_ridge)]:
    r, p = run(name, fp); rows.append(r); PRED[name] = p


# %% steps 10–11: four boosting libraries, random search on the two temporal folds
def mk_lgb(p):
    return lgb.LGBMRegressor(random_state=RS, n_jobs=-1, verbose=-1, **p)


def mk_hgb(p):
    return HistGradientBoostingRegressor(categorical_features="from_dtype", early_stopping=False, random_state=RS, **p)


def mk_xgb(p):
    return xgb.XGBRegressor(random_state=RS, n_jobs=-1, tree_method="hist", enable_categorical=True,
                            max_cat_to_onehot=1, **p)


def mk_cat(p):
    return CatBoostRegressor(random_seed=RS, thread_count=-1, verbose=0, cat_features=F.CATS, **p)


SPACES = {
    "LightGBM": (mk_lgb, 20, {"objective": ["regression", "regression_l1"], "learning_rate": loguniform(0.01, 0.1),
                              "n_estimators": [600, 1000, 1500, 2500], "num_leaves": [15, 31, 63, 127],
                              "min_child_samples": [10, 20, 40, 80], "subsample": [0.7, 0.85, 1.0],
                              "subsample_freq": [1], "colsample_bytree": [0.5, 0.7, 0.9],
                              "reg_lambda": [0.0, 1.0, 5.0], "cat_smooth": [10, 30], "min_data_per_group": [50, 100]}),
    "HistGB": (mk_hgb, 12, {"loss": ["squared_error", "absolute_error"], "learning_rate": loguniform(0.015, 0.1),
                            "max_iter": [600, 1000, 1500, 2000], "max_leaf_nodes": [15, 31, 63],
                            "min_samples_leaf": [10, 20, 40, 80], "l2_regularization": [0.0, 0.1, 1.0, 5.0],
                            "max_features": [0.5, 0.8, 1.0]}),
    "XGBoost": (mk_xgb, 12, {"objective": ["reg:squarederror", "reg:absoluteerror"],
                             "learning_rate": loguniform(0.01, 0.1), "n_estimators": [600, 1000, 1500, 2500],
                             "max_depth": [4, 6, 8], "min_child_weight": [1, 5, 10, 20],
                             "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.5, 0.7, 0.9],
                             "reg_lambda": [1.0, 5.0, 10.0]}),
    "CatBoost": (mk_cat, 6, {"loss_function": ["RMSE", "MAE"], "learning_rate": loguniform(0.02, 0.15),
                             "iterations": [800, 1500, 2500], "depth": [4, 6, 8], "l2_leaf_reg": [1, 3, 10],
                             "random_strength": [0.5, 1, 2], "bagging_temperature": [0, 0.5, 1]}),
}


def fp_lib(make):
    def fp(tr, va, p):
        return make(p).fit(Xn[tr], y[tr]).predict(Xn[va])
    return fp


search, best_params = [], {}
for lib, (make, n_draws, space) in SPACES.items():
    best = None
    for i, p in enumerate(ParameterSampler(space, n_iter=1 if SMOKE else n_draws, random_state=RS)):
        p = {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v)
             for k, v in p.items()}
        if SMOKE:
            p = {**p, **{k: 50 for k in ("n_estimators", "max_iter", "iterations") if k in p}}
        r, pr = run(f"{lib} draw {i}", fp_lib(make), p)
        search.append({**r, "library": lib, "params": json.dumps(p)})
        pd.DataFrame(search).round(4).to_csv(OUT_M / "it3_search.csv", index=False)   # saved as it goes
        if best is None or r["median APE (%)"] < best[0]["median APE (%)"]:
            best = (r, pr, p)
    r, pr, p = best
    r = {**r, "model": f"{lib} tuned"}
    rows.append(r); PRED[f"{lib} tuned"] = pr; best_params[lib] = p
(OUT_S / "it3_best_params.json").write_text(json.dumps(best_params, indent=2))

# %% blend of the top 3 tuned libraries (equal weights, nothing fitted)
tab = pd.DataFrame(rows)
singles = tab[tab["model"].str.endswith("tuned")].sort_values("median APE (%)")
top3 = singles["model"].head(3).tolist()
bl = {k: np.mean([PRED[m][k] for m in top3], axis=0) for k in IDX}
r = {"model": "Blend (mean of top 3)", "members": ", ".join(top3)}
for k, (tr, va) in IDX.items():
    r[f"APE fold {k}"] = median_ape(y[va], bl[k]); r[f"R2 fold {k}"] = r2_score(y[va], bl[k])
    r[f"MAE fold {k}"] = mean_absolute_error(y[va], bl[k])
r["median APE (%)"] = (r["APE fold 1"] + r["APE fold 2"]) / 2; r["R2"] = (r["R2 fold 1"] + r["R2 fold 2"]) / 2
rows.append(r); PRED["Blend (mean of top 3)"] = bl
tab = pd.DataFrame(rows).sort_values("median APE (%)").reset_index(drop=True)
tab.round(4).to_csv(OUT_M / "it3_comparison.csv", index=False)
print(tab[["model", "APE fold 1", "APE fold 2", "median APE (%)", "R2 fold 1", "R2 fold 2"]].round(3).to_string(index=False))

best_single = singles.iloc[0]
blend_wins = all(r[f"APE fold {k}"] < best_single[f"APE fold {k}"] for k in IDX)
choice = {"model": "Blend (mean of top 3)" if blend_wins else best_single["model"],
          "members": top3 if blend_wins else [best_single["model"]],
          "params": {m.split()[0]: best_params[m.split()[0]] for m in (top3 if blend_wins else [best_single["model"]])},
          "rule": "blend only if it beats the best single model on both folds"}
print("CHOICE:", json.dumps(choice), flush=True)
win = choice["model"]

# %% 80% range (method C: per league x player type). Forward check: calibrate on 2024 errors, test on 2025.
segment = np.select([dev["has_prev_value"].to_numpy() == 0, dev["age"].to_numpy() <= 21],
                    ["no history", "age <= 21"], "rest")
league = dev["league_id"].astype(str).to_numpy()


def range_table(res, seg, lg, min_cell=60, min_seg=50):
    d = pd.DataFrame({"r": res, "seg": seg, "cell": pd.Series(lg) + "|" + pd.Series(seg)})
    g = np.quantile(res, [0.1, 0.9])
    segq = d.groupby("seg")["r"].quantile([0.1, 0.9]).unstack()
    segn = d.groupby("seg").size()
    cellq = d.groupby("cell")["r"].quantile([0.1, 0.9]).unstack()
    celln = d.groupby("cell").size()
    return {"global": g.tolist(), "segment": segq[segn >= min_seg].to_dict("index"),
            "cell": cellq[celln >= min_cell].to_dict("index")}


def apply_range(tbl, seg, lg):
    lo, hi = np.full(len(seg), tbl["global"][0]), np.full(len(seg), tbl["global"][1])
    for i, (s, l_) in enumerate(zip(seg, lg)):
        q = tbl["cell"].get(f"{l_}|{s}") or tbl["segment"].get(s)
        if q:
            lo[i], hi[i] = q[0.1], q[0.9]
    return lo, hi


va1, va2 = IDX[1][1], IDX[2][1]
res1 = y[va1] - PRED[win][1]
res2 = y[va2] - PRED[win][2]
t1 = range_table(res1, segment[va1], league[va1])
lo, hi = apply_range(t1, segment[va2], league[va2])
cov = (res2 >= lo) & (res2 <= hi)
cov_lg = pd.Series(cov).groupby(league[va2]).agg(["mean", "size"])
cov_lg = cov_lg[cov_lg["size"] >= 200]
cov_lg["mean"] *= 100
cov_seg = pd.Series(cov).groupby(segment[va2]).mean() * 100
range_check = {"calibrated on": "2024 validation errors (fold 1)", "checked on": "2025 validation (fold 2)",
               "overall coverage %": round(cov.mean() * 100, 1),
               "leagues in 75-85%": int(((cov_lg["mean"] >= 75) & (cov_lg["mean"] <= 85)).sum()),
               "leagues": int(len(cov_lg)), "lowest league": [cov_lg["mean"].idxmin(), round(cov_lg["mean"].min(), 1)],
               "highest league": [cov_lg["mean"].idxmax(), round(cov_lg["mean"].max(), 1)],
               "per player type %": cov_seg.round(1).to_dict(),
               "median high/low ratio": round(float(np.median(np.exp(hi - lo))), 2)}
final_range = range_table(res2, segment[va2], league[va2])            # for the 2026 test: calibrated on 2025
(OUT_S / "it3_range_2025.json").write_text(json.dumps(
    {"global": final_range["global"],
     "segment": {k: [v[0.1], v[0.9]] for k, v in final_range["segment"].items()},
     "cell": {k: [v[0.1], v[0.9]] for k, v in final_range["cell"].items()}}, indent=2))
cov_lg.round(2).to_csv(OUT_M / "it3_range_check_by_league.csv")
choice["range_check"] = range_check
(OUT_S / "it3_choice.json").write_text(json.dumps(choice, indent=2, default=str))
print(json.dumps(range_check, indent=2), flush=True)

val_pred = dev.loc[va1 | va2, ["player_id", "ref_date", C.TARGET]].copy()
for m in PRED:
    col = np.full(len(dev), np.nan); col[va1] = PRED[m][1]; col[va2] = PRED[m][2]
    val_pred[m] = col[va1 | va2]
val_pred.to_csv(OUT_M / "it3_validation_predictions.csv", index=False)

# %% step 12 figures
main = tab[tab["model"] != "Dummy (median)"]
f, ax = plt.subplots(1, 2, figsize=(14, 5.5))
yy = np.arange(len(main))
ax[0].barh(yy - 0.2, main["APE fold 1"], 0.4, label="validate 2024 (fold 1)", color="tab:blue")
ax[0].barh(yy + 0.2, main["APE fold 2"], 0.4, label="validate 2025 (fold 2)", color="tab:cyan")
ax[0].set_yticks(yy, main["model"]); ax[0].invert_yaxis()
ax[0].axvline(30, color="red", ls="--", label="goal 30%"); ax[0].legend(fontsize=8)
ax[0].set(xlabel="median abs % error", title="Lower is better")
ax[1].barh(yy - 0.2, main["R2 fold 1"], 0.4, color="tab:green"); ax[1].barh(yy + 0.2, main["R2 fold 2"], 0.4, color="lightgreen")
ax[1].axvline(0.85, color="red", ls="--"); ax[1].invert_yaxis(); ax[1].set_yticks(yy, [""] * len(yy))
ax[1].set(xlabel="R2 on log value", title="Higher is better", xlim=(0.6, 0.95))
f.tight_layout()
w = tab.set_index("model").loc[win]
cp = tab.set_index("model").loc["Copy last year's value"]
guard.fig(12, "it3_model_comparison", f,
          f"Forward-in-time validation. Chosen: {win} with median error {w['APE fold 1']:.1f}% (2024) and "
          f"{w['APE fold 2']:.1f}% (2025), R2 {w['R2 fold 1']:.3f} / {w['R2 fold 2']:.3f}; copying last year's value "
          f"gives {cp['APE fold 1']:.1f}% / {cp['APE fold 2']:.1f}%. Top libraries are within "
          f"{singles['median APE (%)'].iloc[min(2, len(singles) - 1)] - singles['median APE (%)'].iloc[0]:.1f} points.",
          state_dir=OUT_S)

p2 = PRED[win][2]
f, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].hexbin(y[va2], p2, gridsize=60, bins="log", cmap="viridis")
ax[0].plot([y[va2].min(), y[va2].max()], [y[va2].min(), y[va2].max()], "r-", lw=1)
ax[0].set(xlabel="actual log value (2025)", ylabel="predicted (trained on 2022-24)", title=f"{win}: fold 2")
ax[1].hexbin(p2, y[va2] - p2, gridsize=60, bins="log", cmap="viridis"); ax[1].axhline(0, color="red", lw=1)
ax[1].set(xlabel="predicted log value", ylabel="actual - predicted", title="Residuals (2025)")
r2_ = y[va2] - p2
guard.fig(12, "it3_fold2_fit", f,
          f"Trained on 2022-24, predicting 2025: residuals centred at {np.median(r2_):+.3f} log (no systematic shift "
          f"from market drift if near 0), spread (IQR) {np.subtract(*np.quantile(r2_, [0.75, 0.25])):.2f} log.",
          state_dir=OUT_S)

f, ax = plt.subplots(figsize=(9, max(4, 0.28 * len(cov_lg))))
s_ = cov_lg["mean"].sort_values()
ax.barh(s_.index, s_.values, color=np.where((s_ >= 75) & (s_ <= 85), "tab:green", "tab:red"))
ax.axvspan(75, 85, color="green", alpha=0.1); ax.axvline(80, color="black", lw=1)
ax.set(xlabel="% of 2025 players inside the 80% range set from 2024 errors", title="80% range, forward check")
guard.fig(12, "it3_range_forward_check", f,
          f"Range per league x player type set from 2024 errors, checked on 2025: overall "
          f"{range_check['overall coverage %']}% inside, {range_check['leagues in 75-85%']} of {range_check['leagues']} "
          f"leagues in 75-85% (lowest {range_check['lowest league'][0]} {range_check['lowest league'][1]}%, highest "
          f"{range_check['highest league'][0]} {range_check['highest league'][1]}%). For 2026 it is re-set from 2025 errors.",
          state_dir=OUT_S)
print("done", flush=True)
