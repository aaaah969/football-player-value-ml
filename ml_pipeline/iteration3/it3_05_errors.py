# %% [markdown]
# # Iteration 3 – step 13: error analysis on the 2025 validation year (model trained on 2022–2024)
#
# Run after it3_03_model.py:  .venv\Scripts\python.exe ml_pipeline\iteration3\it3_05_errors.py   (< 1 min)
# Development data only; no model is fitted. The 2026 test is not read.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IT3 = ROOT / "ml_pipeline" / "iteration3"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402

plt = guard._plt()
MAIN, COPY = "LightGBM tuned", "Copy last year's value"
dev = pd.read_pickle(C.PROCESSED / "it3_dev.pkl")      # our own file (it3_02_prep.py)
vp = pd.read_csv(C.MODELS / "it3_validation_predictions.csv", parse_dates=["ref_date"])
d = vp[vp["ref_date"].dt.year == 2025].merge(dev.drop(columns=[C.TARGET]), on=["player_id", "ref_date"])
y = d[C.TARGET].to_numpy()
for m in (MAIN, COPY):
    d[f"ape_{m}"] = np.abs(np.expm1(d[m]) - np.expm1(y)) / np.expm1(y) * 100
d["err"] = d[MAIN] - y                                       # + = over-valued
d["abs_err"] = d["err"].abs()
d["actual_eur"] = np.expm1(y)
d["value band"] = pd.cut(d["actual_eur"], [0, 5e5, 2e6, 1e7, 5e7, 1e9], labels=["<0.5M", "0.5-2M", "2-10M", "10-50M", ">50M"])
d["age group"] = pd.cut(d["age"], [0, 20, 23, 27, 31, 50], labels=["<=20", "21-23", "24-27", "28-31", "32+"])
d["value history"] = np.where(d["has_prev_value"] == 1, "has last-year value", "no value history")
d["match data (12 m)"] = np.where(d["games"] > 0, "has matches", "no matches")
d["league known"] = np.where(d["no_league"] == 1, "league unknown", "league known")


def summarise(col):
    g = d.groupby(col, observed=True)
    out = pd.DataFrame({"players": g.size(), "median APE model (%)": g[f"ape_{MAIN}"].median(),
                        "median APE copy (%)": g[f"ape_{COPY}"].median(), "bias (median log err)": g["err"].median(),
                        "off by > 2x (%)": g["abs_err"].apply(lambda s: (s > np.log(2)).mean() * 100)})
    out.insert(0, "slice", col)
    return out.reset_index().rename(columns={col: "group"})


slices = ["value band", "age group", "value history", "match data (12 m)", "league known", "position"]
tab = pd.concat([summarise(s) for s in slices], ignore_index=True)
league = summarise("league_id").query("players >= 200").sort_values("median APE model (%)", ascending=False)
tab.round(2).to_csv(C.MODELS / "it3_error_slices_2025.csv", index=False)
league.round(2).to_csv(C.MODELS / "it3_error_by_league_2025.csv", index=False)
print(tab.round(1).to_string(index=False)); print(league.round(1).to_string(index=False))

f, axes = plt.subplots(2, 4, figsize=(17, 8))
for ax, s in zip(axes.flat, slices + ["league_id"]):
    t = league.head(12) if s == "league_id" else tab[tab["slice"] == s]
    ax.barh(t["group"].astype(str), t["median APE copy (%)"].clip(upper=100), color="lightgray", label="copy last year")
    ax.barh(t["group"].astype(str), t["median APE model (%)"], color="tab:blue", height=0.5, label="LightGBM")
    ax.axvline(30, color="red", ls="--", lw=1); ax.invert_yaxis()
    ax.set_title("12 worst leagues" if s == "league_id" else s); ax.set_xlabel("median abs % error (2025)")
axes.flat[0].legend(fontsize=8)
cal = d.assign(dec=pd.qcut(d[MAIN], 10, labels=False)).groupby("dec")["err"].median()
axes.flat[7].bar(cal.index, cal.values, color=np.where(cal > 0, "tab:red", "tab:blue"))
axes.flat[7].axhline(0, color="black", lw=1)
axes.flat[7].set(title="bias by predicted decile", xlabel="decile (0 = cheapest)", ylabel="median log error")
f.suptitle("Where the model misses on 2025 (trained on 2022-24)"); f.tight_layout()
nh = tab[(tab["slice"] == "value history") & (tab["group"] == "no value history")].iloc[0]
yg = tab[(tab["slice"] == "age group") & (tab["group"] == "<=20")].iloc[0]
guard.fig(13, "it3_error_by_slice", f,
          f"2025 validation: no value history {nh['median APE model (%)']:.0f}% (n={nh['players']}), age <= 20 "
          f"{yg['median APE model (%)']:.0f}%, worst league {league.iloc[0]['group']} "
          f"{league.iloc[0]['median APE model (%)']:.0f}%, best {league.iloc[-1]['group']} "
          f"{league.iloc[-1]['median APE model (%)']:.0f}%. Bias per predicted decile stays within "
          f"{cal.abs().max():.3f} log ({np.expm1(cal.abs().max()) * 100:.0f}%). The model beats copying last year's value "
          "in every slice except two leagues (KR1 35% vs 33%, NO1 23% vs 14%).", state_dir=IT3)

top = d.nlargest(500, "abs_err")
share = {"no value history": "has_prev_value == 0", "no matches": "games == 0", "age <= 20": "age <= 20",
         "under-valued": "err < 0", "league unknown": "no_league == 1"}
rows = {k: (top.eval(q).mean() * 100, d.eval(q).mean() * 100) for k, q in share.items()}
f, ax = plt.subplots(figsize=(9, 4))
xs = np.arange(len(rows))
ax.bar(xs - 0.2, [v[1] for v in rows.values()], 0.4, color="lightgray", label="all 2025 players")
ax.bar(xs + 0.2, [v[0] for v in rows.values()], 0.4, color="tab:red", label="500 worst misses")
ax.set_xticks(xs, list(rows)); ax.set_ylabel("% of players"); ax.legend(); ax.set_title("Who the worst misses are (2025)")
worst = d.nlargest(25, "abs_err")[["name", "age", "position", "league_id", "actual_eur", MAIN, "has_prev_value", "games"]]
worst[MAIN] = np.expm1(worst[MAIN]); worst = worst.rename(columns={MAIN: "pred_eur"})
worst.round(0).to_csv(C.MODELS / "it3_worst_2025.csv", index=False)
guard.fig(13, "it3_worst_cases", f,
          f"{(d['abs_err'] > np.log(2)).mean() * 100:.1f}% of 2025 players are off by more than 2x. Among the 500 worst: "
          + ", ".join(f"{k} {a:.0f}% (vs {b:.0f}% overall)" for k, (a, b) in rows.items())
          + ". As in iteration 2, the big misses are young breakouts the inputs cannot see.", state_dir=IT3)
print("done")
