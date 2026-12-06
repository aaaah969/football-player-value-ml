# %% [markdown]
# # Iteration 2 – step 13: error analysis (INFORMATION ONLY)
#
# Run after it2_04_boosters.py:  .venv\Scripts\python.exe ml_pipeline\iteration2\it2_05_errors.py   (< 1 min)
# Uses the saved out-of-fold (OOF) predictions in models/it2_oof.csv: no model is fitted here.
# INFORMATION ONLY: the 5-fold CV included the 3,681 retired iteration-1 test players, so these numbers are not a
# test result. They show WHERE the model fails, not how well it will do on new data.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IT2 = ROOT / "ml_pipeline" / "iteration2"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402

plt = guard._plt()
MAIN, COPY, BLEND = "LightGBM tuned", "Copy last year's value", "Blend (mean of top 3)"

table = pd.read_csv(C.PROCESSED / "it2_table.csv")
oof = pd.read_csv(C.MODELS / "it2_oof.csv")
assert (oof["player_id"].to_numpy() == table["player_id"].to_numpy()).all()
df = table.copy()
df["fold"] = oof["fold"]
y = df[C.TARGET].to_numpy()
for m in (MAIN, COPY, BLEND):
    df[f"err_{m}"] = oof[m].to_numpy() - y                         # log error: + = over-valued, - = under-valued
    df[f"ape_{m}"] = np.abs(np.expm1(oof[m]) - np.expm1(y)) / np.expm1(y) * 100
df["actual_eur"], df["pred_eur"] = np.expm1(y), np.expm1(oof[MAIN])
df["abs_err"] = df[f"err_{MAIN}"].abs()

# %% slices
df["value band"] = pd.cut(df["actual_eur"], [0, 5e5, 2e6, 1e7, 5e7, 1e9],
                          labels=["<0.5M", "0.5-2M", "2-10M", "10-50M", ">50M"])
df["age group"] = pd.cut(df["age"], [0, 20, 23, 27, 31, 50], labels=["<=20", "21-23", "24-27", "28-31", "32+"])
df["value history"] = np.where(df["has_prev_value"] == 1, "has last-year value", "no value history")
df["stale history"] = np.where(df["has_prev_value"] == 0, "no history",
                               np.where(df["prev_days_old"] > 365, "last value > 1 y before cut", "fresh"))
df["match data (12 m)"] = np.where(df["games"] > 0, "has matches", "no matches")
df["club results"] = np.where(df["has_club_results"] == 1, "has club results", "no club results")


def summarise(col: str) -> pd.DataFrame:
    g = df.groupby(col, observed=True)
    out = pd.DataFrame({
        "players": g.size(),
        "median APE model (%)": g[f"ape_{MAIN}"].median(),
        "median APE copy (%)": g[f"ape_{COPY}"].median(),
        "bias (median log err)": g[f"err_{MAIN}"].median(),
        "share off by > 2x (%)": g["abs_err"].apply(lambda s: (s > np.log(2)).mean() * 100),
    })
    out.insert(0, "slice", col)
    return out.reset_index().rename(columns={col: "group"})


slices = ["value band", "age group", "value history", "stale history", "match data (12 m)", "club results", "position"]
tab = pd.concat([summarise(s) for s in slices], ignore_index=True)
league = summarise("league_id").sort_values("median APE model (%)", ascending=False)
tab.round(2).to_csv(C.MODELS / "it2_error_slices.csv", index=False)
league.round(2).to_csv(C.MODELS / "it2_error_by_league.csv", index=False)
print(tab.round(1).to_string(index=False))
print(league.round(1).to_string(index=False))

# %% figure 1: error by slice
f, axes = plt.subplots(2, 4, figsize=(17, 8))
for ax, s in zip(axes.flat, slices + ["league_id"]):
    t = league.head(12) if s == "league_id" else tab[tab["slice"] == s]
    ax.barh(t["group"].astype(str), t["median APE copy (%)"], color="lightgray", label="copy last year")
    ax.barh(t["group"].astype(str), t["median APE model (%)"], color="tab:blue", height=0.5, label=MAIN)
    ax.axvline(30, color="red", ls="--", lw=1); ax.invert_yaxis()
    ax.set_title(s if s != "league_id" else "12 worst leagues"); ax.set_xlabel("median abs % error")
    for i, n in enumerate(t["players"]):
        ax.text(1, i, f"n={n}", va="center", fontsize=7, color="white")
axes.flat[0].legend(fontsize=8)
f.suptitle("Where the model misses (OOF, information only)")
f.tight_layout()
worst_slice = tab.sort_values("median APE model (%)", ascending=False).iloc[0]
nohist = tab[(tab["slice"] == "value history") & (tab["group"] == "no value history")].iloc[0]
hist = tab[(tab["slice"] == "value history") & (tab["group"] == "has last-year value")].iloc[0]
worst_lg = league[league["players"] >= 200].iloc[0]
guard.fig(13, "it2_error_by_slice", f,
          f"Information only (CV included the retired test players). Hardest group: {worst_slice['slice']} = "
          f"{worst_slice['group']} ({worst_slice['median APE model (%)']:.0f}% error, n={worst_slice['players']}). "
          f"Players without value history: {nohist['median APE model (%)']:.0f}% vs {hist['median APE model (%)']:.0f}% "
          f"with it. Worst league with >= 200 players: {worst_lg['group']} ({worst_lg['median APE model (%)']:.0f}%). "
          "Gray bars = copy-last-year baseline.", state_dir=IT2)

# %% figure 2: calibration – does the model over- or under-value at each price level?
df["pred decile"] = pd.qcut(df["pred_eur"], 10, labels=False)
cal = df.groupby("pred decile").agg(pred=("pred_eur", "median"), actual=("actual_eur", "median"),
                                    bias=(f"err_{MAIN}", "median"), n=("pred_eur", "size"))
f, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].loglog(cal["pred"], cal["actual"], "o-", label=MAIN)
lim = [cal[["pred", "actual"]].min().min() * 0.8, cal[["pred", "actual"]].max().max() * 1.2]
ax[0].plot(lim, lim, "r--", lw=1, label="perfect"); ax[0].legend()
ax[0].set(xlabel="median predicted value (EUR), per decile", ylabel="median actual value (EUR)",
          title="Calibration by predicted decile")
ax[1].bar(cal.index, cal["bias"], color=np.where(cal["bias"] > 0, "tab:red", "tab:blue"))
ax[1].axhline(0, color="black", lw=1)
ax[1].set(xlabel="predicted-value decile (0 = cheapest)", ylabel="median log error (+ = over-valued)",
          title="Bias by decile")
guard.fig(13, "it2_calibration", f,
          f"Median log bias per predicted decile ranges {cal['bias'].min():+.3f} to {cal['bias'].max():+.3f} "
          f"(about {np.expm1(cal['bias'].abs().max()) * 100:.0f}% at most), so predictions are close to calibrated "
          "at every price level. Information only.", state_dir=IT2)

# %% honest 80% range: residual quantiles from the OTHER 4 folds applied to each fold (no fold sets its own range)
lo = np.empty(len(df)); hi = np.empty(len(df))
res = df[f"err_{MAIN}"].to_numpy() * -1                              # actual - predicted
for k in range(5):
    m = df["fold"].to_numpy() == k
    q10, q90 = np.quantile(res[~m], [0.10, 0.90])
    lo[m], hi[m] = q10, q90
covered = (res >= lo) & (res <= hi)
df["covered"] = covered
cov_lg = df.groupby("league_id").agg(players=("covered", "size"), coverage=("covered", "mean"))
cov_lg = cov_lg[cov_lg["players"] >= 200].sort_values("coverage")
cov_lg["coverage"] *= 100
cov_hist = df.groupby("value history")["covered"].mean() * 100
cov_lg.round(2).to_csv(C.MODELS / "it2_interval_coverage.csv")
n_ok = int(((cov_lg["coverage"] >= 75) & (cov_lg["coverage"] <= 85)).sum())
f, ax = plt.subplots(figsize=(9, max(4, 0.28 * len(cov_lg))))
ax.barh(cov_lg.index.astype(str), cov_lg["coverage"],
        color=np.where((cov_lg["coverage"] >= 75) & (cov_lg["coverage"] <= 85), "tab:green", "tab:red"))
ax.axvspan(75, 85, color="green", alpha=0.1); ax.axvline(80, color="black", lw=1)
ax.set(xlabel="share of players whose real value is inside the 80% range (%)",
       title="80% range coverage per league (>= 200 players)")
guard.fig(13, "it2_interval_coverage", f,
          f"One global 80% range: overall coverage {covered.mean() * 100:.1f}%, but only {n_ok} of {len(cov_lg)} "
          f"leagues land in the 75-85% target (lowest {cov_lg.index[0]} {cov_lg['coverage'].iloc[0]:.0f}%, highest "
          f"{cov_lg.index[-1]} {cov_lg['coverage'].iloc[-1]:.0f}%); without value history coverage is "
          f"{cov_hist.get('no value history', np.nan):.0f}%. A range that widens per league or per history group "
          "is needed. Information only.", state_dir=IT2)

# %% figure 4: the worst misses
cols = ["name", "age", "position", "league_id", "actual_eur", "pred_eur", "prev_log_value", "prev_days_old",
        "games", "has_prev_value", f"err_{MAIN}"]
worst = df.reindex(df["abs_err"].sort_values(ascending=False).index)[cols].head(25).copy()
worst["prev_value_eur"] = np.expm1(worst.pop("prev_log_value"))
worst.round(3).to_csv(C.MODELS / "it2_worst_predictions.csv", index=False)
top = df.nlargest(500, "abs_err")
share = {
    "no value history": (top["has_prev_value"] == 0).mean() * 100,
    "no matches (12 m)": (top["games"] == 0).mean() * 100,
    "value < 0.5M": (top["actual_eur"] < 5e5).mean() * 100,
    "age <= 20": (top["age"] <= 20).mean() * 100,
    "over-valued": (top[f"err_{MAIN}"] > 0).mean() * 100,
}
base = {
    "no value history": (df["has_prev_value"] == 0).mean() * 100,
    "no matches (12 m)": (df["games"] == 0).mean() * 100,
    "value < 0.5M": (df["actual_eur"] < 5e5).mean() * 100,
    "age <= 20": (df["age"] <= 20).mean() * 100,
    "over-valued": (df[f"err_{MAIN}"] > 0).mean() * 100,
}
f, ax = plt.subplots(figsize=(9, 4))
xs = np.arange(len(share))
ax.bar(xs - 0.2, list(base.values()), 0.4, color="lightgray", label="all players")
ax.bar(xs + 0.2, list(share.values()), 0.4, color="tab:red", label="500 worst misses")
ax.set_xticks(xs, list(share.keys())); ax.set_ylabel("% of players"); ax.legend()
ax.set_title("Who the 500 worst predictions are")
over = (df["abs_err"] > np.log(2)).mean() * 100
guard.fig(13, "it2_worst_cases", f,
          f"{over:.1f}% of players are off by more than 2x. Among the 500 worst: "
          + ", ".join(f"{k} {v:.0f}% (vs {base[k]:.0f}% overall)" for k, v in share.items())
          + ". Big misses are mostly UNDER-valued young players with no value history and no match "
          "data: breakouts the inputs cannot see. Information only.", state_dir=IT2)

print(cal.round(3)); print(cov_lg.round(1)); print("overall coverage", covered.mean())
print(pd.Series(share).round(1)); print(worst.to_string(index=False))
print("done", flush=True)
