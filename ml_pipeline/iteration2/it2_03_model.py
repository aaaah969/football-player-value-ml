# %% [markdown]
# # Iteration 2 – steps 9–12: baselines, candidates, tuning, evaluation (5-fold CV on all 18,404 players)
#
# Run:  .venv\Scripts\python.exe ml_pipeline\iteration2\it2_03_model.py      (about 10–15 min)
# Folds: ml_pipeline/iteration2/it2_folds.csv. Preprocessing is refitted inside every fold.
# The final test is Test B (future snapshot), which does not exist yet; no test data is used here.

# %%
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, PredefinedSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
IT2 = ROOT / "ml_pipeline" / "iteration2"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402
from src import features_v2 as F  # noqa: E402

plt = guard._plt()
RS = C.RANDOM_STATE

# %%
table = pd.read_csv(C.PROCESSED / "it2_table.csv")
folds = pd.read_csv(IT2 / "it2_folds.csv")
assert (folds["player_id"].to_numpy() == table["player_id"].to_numpy()).all()
X, y = table[F.FEATURES], table[C.TARGET]
CV = PredefinedSplit(folds["fold"].to_numpy())


def median_ape(y_log, p_log) -> float:
    t, p = np.expm1(np.asarray(y_log)), np.expm1(np.asarray(p_log))
    return float(np.median(np.abs(p - t) / t) * 100)


def pipe(est) -> Pipeline:
    return Pipeline([("prep", F.make_preprocessor_v2()), ("model", est)])


def run(name: str, model, cv=CV) -> dict:
    """OOF predictions + per-fold metrics. ``model`` is a Pipeline or the string 'copy'."""
    oof = np.zeros(len(y))
    r2, mae, ape, t, trees = [], [], [], [], []
    for tr, va in cv.split(X):
        t0 = time.perf_counter()
        if model == "copy":                         # baseline: last year's value; median of train fold if none
            p = X["prev_log_value"].iloc[va].fillna(y.iloc[tr].median()).to_numpy()
        else:
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            p = m.predict(X.iloc[va])
            trees.append(getattr(m.named_steps["model"], "n_iter_", None) or np.nan)
        t.append(time.perf_counter() - t0)
        oof[va] = p
        r2.append(r2_score(y.iloc[va], p)); mae.append(mean_absolute_error(y.iloc[va], p))
        ape.append(median_ape(y.iloc[va], p))
    res = {"model": name, "median APE (%)": np.mean(ape), "APE std": np.std(ape, ddof=1),
           "CV R2": np.mean(r2), "R2 std": np.std(r2, ddof=1), "MAE (log)": np.mean(mae),
           "trees": np.nanmean(trees) if trees else np.nan, "fit s/fold": np.mean(t)}
    print(f"{name:45s} APE {res['median APE (%)']:5.1f}% ± {res['APE std']:.1f}  R2 {res['CV R2']:.4f} ± {res['R2 std']:.4f}")
    return res, oof


# %% [markdown]
# ## Steps 9–10 – baselines and candidates with fixed settings

# %%
HGB1 = dict(l2_regularization=1.0, learning_rate=0.0688, max_iter=800, max_leaf_nodes=31, min_samples_leaf=40,
            random_state=RS)
runs = {
    "Dummy (median)": pipe(DummyRegressor(strategy="median")),
    "Copy last year's value": "copy",
    "Ridge": pipe(Ridge(alpha=1.0)),
    "RandomForest (iter-1 tuned)": pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5,
                                                              random_state=RS, n_jobs=-1)),
    "HistGB iter-1 settings (early stop)": pipe(HistGradientBoostingRegressor(**HGB1)),
    "HistGB no early stop, lr 0.03, 1500": pipe(HistGradientBoostingRegressor(
        **{**HGB1, "early_stopping": False, "learning_rate": 0.03, "max_iter": 1500})),
    "HistGB absolute error, no early stop": pipe(HistGradientBoostingRegressor(
        **{**HGB1, "loss": "absolute_error", "early_stopping": False, "learning_rate": 0.03, "max_iter": 1500})),
}
rows, oofs = [], {}
for name, model in runs.items():
    res, oof = run(name, model)
    rows.append(res); oofs[name] = oof

# %% [markdown]
# ## Step 11 – tuning HistGB (early stopping off) on the same folds, scored on median % error

# %%
space = {"model__loss": ["squared_error", "absolute_error"],
         "model__learning_rate": loguniform(0.015, 0.1), "model__max_iter": [600, 1000, 1500, 2000],
         "model__max_leaf_nodes": [15, 31, 63], "model__min_samples_leaf": [10, 20, 40, 80],
         "model__l2_regularization": [0.0, 0.1, 1.0, 5.0], "model__max_features": [0.5, 0.8, 1.0]}
scorer = make_scorer(median_ape, greater_is_better=False)
search = RandomizedSearchCV(pipe(HistGradientBoostingRegressor(early_stopping=False, random_state=RS)), space,
                            n_iter=25, cv=CV, scoring={"ape": scorer, "r2": "r2"}, refit=False, n_jobs=-1,
                            random_state=RS).fit(X, y)
sr = pd.DataFrame(search.cv_results_)
best_i = int(sr["rank_test_ape"].idxmin())
best = {k.replace("model__", ""): v for k, v in sr.loc[best_i, "params"].items()}
best = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in best.items()}
print("best:", best, "APE", -sr.loc[best_i, "mean_test_ape"], "R2", sr.loc[best_i, "mean_test_r2"])
sr[["params", "mean_test_ape", "std_test_ape", "mean_test_r2"]].sort_values("mean_test_ape", ascending=False) \
    .to_csv(C.MODELS / "it2_search_results.csv", index=False)

tuned = pipe(HistGradientBoostingRegressor(**best, early_stopping=False, random_state=RS))
res, oof = run("HistGB tuned", tuned)
rows.append(res); oofs["HistGB tuned"] = oof

# honesty check: the tuned settings re-scored on DIFFERENT folds (seed 7) – removes the selection-on-same-folds bias
res7, _ = run("HistGB tuned, other folds (seed 7)", tuned, KFold(5, shuffle=True, random_state=7))
rows.append(res7)
ref7, _ = run("HistGB no early stop, other folds (seed 7)", runs["HistGB no early stop, lr 0.03, 1500"],
              KFold(5, shuffle=True, random_state=7))
rows.append(ref7)

table_cv = pd.DataFrame(rows)
table_cv.round(4).to_csv(C.MODELS / "it2_cv_comparison.csv", index=False)
(IT2 / "it2_tuned_params.json").write_text(json.dumps(best, indent=2))
pd.DataFrame({"player_id": table["player_id"], "fold": folds["fold"], "y": y,
              **{k: v for k, v in oofs.items()}}).to_csv(C.MODELS / "it2_oof.csv", index=False)

# %% [markdown]
# ## Step 12 – evaluation figures

# %%
main = table_cv[~table_cv["model"].str.contains("seed 7")].sort_values("median APE (%)")
f, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].barh(main["model"], main["median APE (%)"], xerr=main["APE std"], color="tab:blue")
ax[0].axvline(30, color="red", ls="--", label="goal 30%"); ax[0].axvline(47.8, color="gray", ls=":", label="iteration 1")
ax[0].invert_yaxis(); ax[0].set(xlabel="median abs % error (5-fold CV)", title="Lower is better"); ax[0].legend()
ax[1].barh(main["model"], main["CV R2"].clip(lower=0), xerr=main["R2 std"], color="tab:green")
ax[1].axvline(0.85, color="red", ls="--", label="goal 0.85"); ax[1].invert_yaxis()
ax[1].set(xlabel="R2 on log value (5-fold CV)", title="Higher is better"); ax[1].legend()
ax[1].set_yticklabels([])
win = main.iloc[0]
copy_row = table_cv.set_index("model").loc["Copy last year's value"]
guard.fig(12, "it2_model_comparison", f,
          f"Best: {win['model']} with median error {win['median APE (%)']:.1f}% and R2 {win['CV R2']:.3f}, against "
          f"{copy_row['median APE (%)']:.1f}% / {copy_row['CV R2']:.3f} for copying last year's value and 47.8% / 0.726 "
          "for iteration 1. Error bars are fold-to-fold spread.", state_dir=IT2)

wo = oofs[win["model"]]
f, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].hexbin(y, wo, gridsize=60, bins="log", cmap="viridis")
ax[0].plot([y.min(), y.max()], [y.min(), y.max()], color="red", lw=1)
ax[0].set(xlabel="actual log value", ylabel="predicted log value (OOF)", title=f"{win['model']}: OOF fit")
ax[1].hexbin(wo, y - wo, gridsize=60, bins="log", cmap="viridis"); ax[1].axhline(0, color="red", lw=1)
ax[1].set(xlabel="predicted log value", ylabel="residual (actual - predicted)", title="Residuals")
resid = y - wo
guard.fig(12, "it2_best_model_oof", f,
          f"Out-of-fold predictions follow the diagonal (R2 {r2_score(y, wo):.3f}); residuals are centred at "
          f"{resid.median():+.3f} log with spread (IQR) {resid.quantile(0.75) - resid.quantile(0.25):.2f}, about half "
          "of iteration 1. The widest misses are still cheap players.", state_dir=IT2)

bands = pd.cut(np.expm1(y), [0, 5e5, 2e6, 1e7, 5e7, 1e9], labels=["<0.5M", "0.5-2M", "2-10M", "10-50M", ">50M"])
cmp = ["Copy last year's value", win["model"]]
band_tab = pd.DataFrame({m: pd.Series(oofs[m]).groupby(bands.to_numpy(), observed=True)
                         .apply(lambda s: median_ape(y[s.index], s)) for m in cmp})
band_tab["players"] = pd.Series(bands).value_counts().reindex(band_tab.index)
f, ax = plt.subplots(figsize=(8, 4))
band_tab[cmp].plot.bar(ax=ax, rot=0)
ax.set(xlabel="actual value band (EUR)", ylabel="median abs % error (OOF)", title="Error by value band")
guard.fig(12, "it2_error_by_band", f,
          "Median error per value band: " + ", ".join(f"{b} {band_tab.loc[b, win['model']]:.0f}%" for b in band_tab.index)
          + "; copy baseline: " + ", ".join(f"{b} {band_tab.loc[b, cmp[0]]:.0f}%" for b in band_tab.index)
          + ". The band where the model helps least shows where value history alone already explains most.",
          state_dir=IT2)
band_tab.round(2).to_csv(C.MODELS / "it2_error_by_band.csv")
print(band_tab.round(1)); print(table_cv.round(4).to_string(index=False))
