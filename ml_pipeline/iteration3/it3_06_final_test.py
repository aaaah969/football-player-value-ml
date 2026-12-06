# %% [markdown]
# # Iteration 3 – step 14: final model on 2022–2025, scored ONCE on the locked 2026 snapshot
#
# Run ONCE:  .venv\Scripts\python.exe -u ml_pipeline\iteration3\it3_06_final_test.py
# guard.final_test refuses a second call. Everything that does not need the test is prepared first; the test
# predictions are written to disk inside the scoring call, so a later crash never needs a second look.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
IT3 = ROOT / "ml_pipeline" / "iteration3"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402
from src import features_v3 as F  # noqa: E402
from src import ranges_v3 as R  # noqa: E402

plt = guard._plt()
RS = C.RANDOM_STATE
import os  # noqa: E402
DRY = os.environ.get("IT3_DRY") == "1"     # rehearsal: 2025 validation rows stand in for the test, outputs to scratch
OUT = Path(os.environ["IT3_DRY_DIR"]) if DRY else C.MODELS
OUT_S = OUT if DRY else IT3
state = json.loads((IT3 / guard.STATE_FILE).read_text())
assert state["test_touches"] == 0, "the 2026 test was already scored: never run this again"
PRED_FILE = OUT / "it3_test_predictions.csv"
assert not PRED_FILE.exists()


def median_ape(t_log, p_log) -> float:
    t, p = np.expm1(np.asarray(t_log)), np.expm1(np.asarray(p_log))
    return float(np.median(np.abs(p - t) / t) * 100)


# %% everything that needs no test data
dev = pd.read_pickle(C.PROCESSED / "it3_dev.pkl")      # our own file (it3_02_prep.py)
year = dev["ref_date"].dt.year.to_numpy()
y = dev[C.TARGET].to_numpy()
Xd = F.native_frame(dev)
CATEGORIES = {c: Xd[c].cat.categories for c in F.CATS}


def native(df):
    X = df[F.FEATURES].copy()
    for c in F.CATS:
        X[c] = pd.Categorical(X[c].fillna("Unknown"), categories=CATEGORIES[c])
    return X


params = json.loads((IT3 / "it3_choice.json").read_text())["params"]["LightGBM"]
model = lgb.LGBMRegressor(random_state=RS, n_jobs=-1, verbose=-1, **params).fit(Xd, y)
model.booster_.save_model(str(OUT / "it3_lightgbm.txt"))

# 80% range (method chosen in it3_04_range.py): spread model trained on 2024 errors, quantiles from 2025 errors
vp = pd.read_csv(C.MODELS / "it3_validation_predictions.csv", parse_dates=["ref_date"])
vp = vp.merge(dev[["player_id", "ref_date"]].reset_index(), on=["player_id", "ref_date"])
pv = np.full(len(dev), np.nan); pv[vp["index"].to_numpy()] = vp["LightGBM tuned"].to_numpy()
res = y - pv
y24, y25 = year == 2024, year == 2025
spread = lgb.LGBMRegressor(objective="regression_l1", n_estimators=300, learning_rate=0.05, num_leaves=15,
                           min_child_samples=50, colsample_bytree=0.7, random_state=RS, verbose=-1, n_jobs=-1) \
    .fit(Xd[y24].assign(pred=pv[y24]), np.abs(res[y24]))
spread.booster_.save_model(str(OUT / "it3_spread.txt"))
sp25 = np.clip(spread.predict(Xd[y25].assign(pred=pv[y25])), 0.05, None)
seg_d = R.player_type(dev["has_prev_value"], dev["age"])
range_tbl = R.fit_range(res[y25] / sp25, seg_d[y25], dev.loc[y25, "league_id"], k=300, cells=True)
(OUT_S / "it3_range_final.json").write_text(json.dumps(range_tbl, indent=2))
copy_fill = float(np.median(y))

# %% the one look at 2026
test = None if DRY else pd.read_pickle(C.PROCESSED / "it3_test.pkl")    # our own frozen file (it3_02_prep.py), fingerprint checked by guard
captured = {}


def predict(features: pd.DataFrame) -> np.ndarray:
    p = model.predict(native(features))
    captured["pred"] = p
    pd.DataFrame({"player_id": features["player_id"], "pred_log": p}).to_csv(PRED_FILE, index=False)
    return p


if DRY:
    test = dev[y25].reset_index(drop=True)                 # rehearsal only: in-sample rows, numbers mean nothing
    score = median_ape(test[C.TARGET], predict(test.drop(columns=[C.TARGET])))
else:
    score = guard.final_test(predict, test, target=C.TARGET, metric_fn=median_ape, state_dir=IT3,
                             pipeline_md=IT3 / "PIPELINE.md")
print(f"FINAL TEST (2026, once): median abs % error = {score:.2f}%", flush=True)

# %% full report from the same predictions (no second scoring)
p, t = captured["pred"], test[C.TARGET].to_numpy()
copy = test["prev_log_value"].fillna(copy_fill).to_numpy()
seg = R.player_type(test["has_prev_value"], test["age"])
sp = np.clip(spread.predict(native(test).assign(pred=p)), 0.05, None)
lo, hi = R.apply_range(range_tbl, seg, test["league_id"])
lo, hi = lo * sp, hi * sp
r = t - p
inside = (r >= lo) & (r <= hi)
by_type = pd.Series(inside).groupby(seg).mean() * 100
lg = pd.Series(inside).groupby(test["league_id"].astype(str).to_numpy()).agg(["mean", "size"])
lg = lg[lg["size"] >= 200]; lg["mean"] *= 100
results = {
    "test rows": int(len(test)), "model": "LightGBM (iteration 3), trained on 2022-2025 snapshots",
    "median APE %": score, "R2 (log)": float(r2_score(t, p)), "MAE (log)": float(mean_absolute_error(t, p)),
    "copy last year: median APE %": median_ape(t, copy), "copy last year: R2 (log)": float(r2_score(t, copy)),
    "median log bias (actual - pred)": float(np.median(r)), "off by > 2x %": float((np.abs(r) > np.log(2)).mean() * 100),
    "80% range coverage %": float(inside.mean() * 100), "coverage by player type %": by_type.round(2).to_dict(),
    "leagues (>= 200 players) in 75-85%": int(((lg["mean"] >= 75) & (lg["mean"] <= 85)).sum()),
    "leagues (>= 200 players)": int(len(lg)), "median range high/low": float(np.median(np.exp(hi - lo))),
    "goals": {"median APE <= 30%": bool(score <= 30), "R2 >= 0.85": bool(r2_score(t, p) >= 0.85),
              "beats copy baseline": bool(score < median_ape(t, copy)),
              "coverage 75-85% overall": bool(75 <= inside.mean() * 100 <= 85),
              "coverage 75-85% every player type": bool(((by_type >= 75) & (by_type <= 85)).all())},
}
(OUT / "it3_test_results.json").write_text(json.dumps(results, indent=2, default=float))
lg.round(2).to_csv(OUT / "it3_test_coverage_by_league.csv")
pd.DataFrame({"player_id": test["player_id"], "actual_log": t, "pred_log": p, "lo_log": p + lo, "hi_log": p + hi,
              "league_id": test["league_id"], "player_type": seg}).to_csv(PRED_FILE, index=False)
print(json.dumps(results, indent=2, default=float))

f, ax = plt.subplots(1, 3, figsize=(16, 4.8))
ax[0].hexbin(t, p, gridsize=60, bins="log", cmap="viridis"); ax[0].plot([t.min(), t.max()], [t.min(), t.max()], "r-", lw=1)
ax[0].set(xlabel="actual log value (2026)", ylabel="predicted (trained on 2022-25)", title="2026 test, scored once")
bars = {"model": score, "copy last year": median_ape(t, copy), "iteration 1": 46.4}
ax[1].bar(list(bars), list(bars.values()), color=["tab:blue", "gray", "lightgray"]); ax[1].axhline(30, color="red", ls="--")
ax[1].set(ylabel="median abs % error", title="Median error on 2026")
s_ = lg["mean"].sort_values()
ax[2].barh(s_.index, s_.values, color=np.where((s_ >= 75) & (s_ <= 85), "tab:green", "tab:gray"))
ax[2].axvspan(75, 85, color="green", alpha=0.1); ax[2].axvline(80, color="black", lw=1)
ax[2].set(xlabel="% inside the 80% range", title="Range per league (reported, not a goal)"); ax[2].tick_params(labelsize=7)
f.tight_layout()
guard.fig(14, "it3_final_test", f,
          f"One-time 2026 test ({len(test):,} players): median error {score:.1f}%, R2 {results['R2 (log)']:.3f}, against "
          f"{results['copy last year: median APE %']:.1f}% for copying last year's value. 80% range: "
          f"{results['80% range coverage %']:.1f}% overall, player types "
          f"{by_type.min():.0f}-{by_type.max():.0f}%, {results['leagues (>= 200 players) in 75-85%']} of {len(lg)} leagues in 75-85%.",
          state_dir=OUT_S)
print("done")
