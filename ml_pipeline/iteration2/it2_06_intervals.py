# %% [markdown]
# # Iteration 2 – step 13 follow-up: an 80% range that holds in every league (INFORMATION ONLY)
#
# Run after it2_05_errors.py:  .venv\Scripts\python.exe ml_pipeline\iteration2\it2_06_intervals.py   (~2 min)
# Input: LightGBM out-of-fold (OOF) predictions in models/it2_oof.csv. Every range for fold k is built ONLY from
# the other 4 folds (cross-fold conformal), so no player sets their own range.
# Methods compared:
#   A  one global range (the step-13 result)
#   B  a range per league
#   C  a range per league x player type (no value history / age <= 21 / rest), small cells fall back to the type
#   D  a "spread model": LightGBM predicts how uncertain each player is; the range scales with it
#   E  D + per-league adjustment
# INFORMATION ONLY: the CV included the 3,681 retired iteration-1 test players.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IT2 = ROOT / "ml_pipeline" / "iteration2"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402
from src import features_v2 as F  # noqa: E402

plt = guard._plt()
RS = C.RANDOM_STATE
MAIN = "LightGBM tuned"
Q_LO, Q_HI = 0.10, 0.90

table = pd.read_csv(C.PROCESSED / "it2_table.csv")
oof = pd.read_csv(C.MODELS / "it2_oof.csv")
assert (oof["player_id"].to_numpy() == table["player_id"].to_numpy()).all()
y = table[C.TARGET].to_numpy()
p = oof[MAIN].to_numpy()
res = y - p                                                     # actual - predicted (log)
fold = oof["fold"].to_numpy()
league = table["league_id"].fillna("UNKNOWN").astype(str).to_numpy()
segment = np.select([table["has_prev_value"].to_numpy() == 0, table["age"].to_numpy() <= 21],
                    ["no history", "age <= 21"], "rest")
CATS = F.CAT_LOW + F.CAT_HIGH
Xc = table[F.FEATURES].copy()
for c in CATS:
    Xc[c] = pd.Categorical(Xc[c].fillna("Unknown"))
Xc["oof_pred"] = p                                              # the spread model also sees the predicted value


def grouped_q(train: np.ndarray, keys: np.ndarray, scores: np.ndarray, min_n: int, fallback: np.ndarray):
    """Per-key (q10, q90) of scores on train rows; rows whose key has < min_n train rows use `fallback`."""
    lo, hi = fallback[:, 0].copy(), fallback[:, 1].copy()
    s = pd.Series(scores[train]).groupby(keys[train])
    n = s.size()
    q = s.quantile([Q_LO, Q_HI]).unstack()
    ok = n[n >= min_n].index
    for k in ok:
        m = keys == k
        lo[m], hi[m] = q.loc[k, Q_LO], q.loc[k, Q_HI]
    return lo, hi


def spread_fit(rows: np.ndarray):
    m = lgb.LGBMRegressor(objective="regression_l1", n_estimators=300, learning_rate=0.05, num_leaves=15,
                          min_child_samples=50, colsample_bytree=0.7, random_state=RS, verbose=-1, n_jobs=-1)
    return m.fit(Xc.iloc[rows], np.abs(res[rows]))


# %% build the 5 methods, fold by fold
LO = {k: np.empty(len(y)) for k in "ABCDE"}
HI = {k: np.empty(len(y)) for k in "ABCDE"}
for k in range(5):
    te, tr = fold == k, fold != k
    g = np.quantile(res[tr], [Q_LO, Q_HI])
    glob = np.tile(g, (len(y), 1))
    LO["A"][te], HI["A"][te] = g
    lo, hi = grouped_q(tr, league, res, 100, glob); LO["B"][te], HI["B"][te] = lo[te], hi[te]
    seg_lo, seg_hi = grouped_q(tr, segment, res, 50, glob)
    cell = np.char.add(np.char.add(league, "|"), segment)
    lo, hi = grouped_q(tr, cell, res, 60, np.c_[seg_lo, seg_hi]); LO["C"][te], HI["C"][te] = lo[te], hi[te]

    # D/E: spread model. Calibration scores for train rows come from inner cross-fitting (model never saw the row).
    spread = np.full(len(y), np.nan)
    for j in [f for f in range(5) if f != k]:
        inner = tr & (fold != j)
        spread[fold == j] = spread_fit(np.where(inner)[0]).predict(Xc[fold == j])
    spread[te] = spread_fit(np.where(tr)[0]).predict(Xc[te])
    spread = np.clip(spread, 0.05, None)
    score = res / spread
    gq = np.quantile(score[tr], [Q_LO, Q_HI])
    LO["D"][te], HI["D"][te] = gq[0] * spread[te], gq[1] * spread[te]
    lo, hi = grouped_q(tr, league, score, 100, np.tile(gq, (len(y), 1)))
    LO["E"][te], HI["E"][te] = lo[te] * spread[te], hi[te] * spread[te]
    print(f"fold {k} done", flush=True)

# %% score every method
NAMES = {"A": "A one global range", "B": "B per league", "C": "C per league x player type",
         "D": "D spread model", "E": "E spread model + per league"}
big = pd.Series(league).value_counts()
big = big[big >= 200].index
rows, per_league = [], {}
for k in "ABCDE":
    cov = (res >= LO[k]) & (res <= HI[k])
    width = np.exp(HI[k] - LO[k])                               # high end / low end of the range in euros
    lg = pd.Series(cov).groupby(league).mean().loc[big] * 100
    sg = pd.Series(cov).groupby(segment).mean() * 100
    per_league[k] = lg
    rows.append({"method": NAMES[k], "coverage (%)": cov.mean() * 100,
                 "leagues in 75-85%": int(((lg >= 75) & (lg <= 85)).sum()), "leagues": len(lg),
                 "lowest league (%)": lg.min(), "highest league (%)": lg.max(),
                 "no history (%)": sg["no history"], "age <= 21 (%)": sg["age <= 21"], "rest (%)": sg["rest"],
                 "median high/low ratio": np.median(width)})
out = pd.DataFrame(rows)
out.round(2).to_csv(C.MODELS / "it2_interval_methods.csv", index=False)
pd.DataFrame(per_league).rename(columns=NAMES).round(1).to_csv(C.MODELS / "it2_interval_by_league.csv")
print(out.round(1).to_string(index=False))

# pick: most leagues in range, then segments closest to 80, then narrowest
out["seg_gap"] = out[["no history (%)", "age <= 21 (%)", "rest (%)"]].sub(80).abs().max(axis=1)
best_i = out.sort_values(["leagues in 75-85%", "seg_gap", "median high/low ratio"],
                         ascending=[False, True, True]).index[0]
best = "ABCDE"[best_i]
bi = out.loc[best_i]
pd.DataFrame({"player_id": table["player_id"], "pred_eur": np.expm1(p),
              "low_eur": np.expm1(p + LO[best]), "high_eur": np.expm1(p + HI[best])}) \
    .round(0).to_csv(C.MODELS / "it2_intervals.csv", index=False)

# %% figure
lgA, lgB = per_league["A"].sort_values(), per_league[best]
f, ax = plt.subplots(1, 2, figsize=(14, max(5, 0.3 * len(lgA))), gridspec_kw={"width_ratios": [2, 1.3]})
yy = np.arange(len(lgA))
ax[0].axvspan(75, 85, color="green", alpha=0.1); ax[0].axvline(80, color="black", lw=1)
ax[0].scatter(lgA.values, yy, color="tab:red", label="A one global range")
ax[0].scatter(lgB.loc[lgA.index].values, yy, color="tab:green", label=NAMES[best])
ax[0].set_yticks(yy, lgA.index); ax[0].set_xlabel("% of players whose real value is inside the 80% range")
ax[0].set_title("Coverage per league (>= 200 players)"); ax[0].legend(loc="lower right", fontsize=8)
ax[1].barh(out["method"], out["leagues in 75-85%"], color=["tab:green" if i == best_i else "tab:gray"
                                                            for i in out.index])
ax[1].invert_yaxis(); ax[1].set(xlabel=f"leagues inside 75-85% (of {len(big)})", title="Methods")
f.tight_layout()
a = out.loc[0]
guard.fig(13, "it2_interval_fix", f,
          f"Information only. A single global 80% range fits {a['leagues in 75-85%']} of {len(big)} leagues; "
          f"{NAMES[best]} fits {bi['leagues in 75-85%']} (lowest {bi['lowest league (%)']:.0f}%, highest "
          f"{bi['highest league (%)']:.0f}%), with {bi['no history (%)']:.0f}% coverage for players without value "
          f"history (was {a['no history (%)']:.0f}%). Overall coverage {bi['coverage (%)']:.1f}%; typical range "
          f"high/low ratio {bi['median high/low ratio']:.2f}. Every range is set from the other 4 folds only.",
          state_dir=IT2)
print("best:", NAMES[best]); print(per_league[best].sort_values().round(1).to_string())
print("done", flush=True)
