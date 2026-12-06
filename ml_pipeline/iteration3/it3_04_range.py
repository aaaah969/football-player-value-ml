# %% [markdown]
# # Iteration 3 – step 12 follow-up: a steadier 80% range (development data only)
#
# Run after it3_03_model.py:  .venv\Scripts\python.exe -u ml_pipeline\iteration3\it3_04_range.py   (~3 min)
# Every method is set from EARLIER years' errors and checked on a LATER year, as it will be used on 2026.
# Errors come from the chosen LightGBM: fold 0 (train 2022 -> 2023, added here), fold 1 (-> 2024), fold 2 (-> 2025).
# Checks:  A) set from 2023 -> check 2024    B) set from 2024 (or 2023+2024) -> check 2025.
# The 2026 test is not read.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IT3 = ROOT / "ml_pipeline" / "iteration3"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402
from src import features_v3 as F  # noqa: E402
from src import ranges_v3 as R  # noqa: E402

plt = guard._plt()
RS = C.RANDOM_STATE
dev = pd.read_pickle(C.PROCESSED / "it3_dev.pkl")      # our own file (it3_02_prep.py); development years only
year = dev["ref_date"].dt.year.to_numpy()
y = dev[C.TARGET].to_numpy()
Xn = F.native_frame(dev)
choice = json.loads((IT3 / "it3_choice.json").read_text())
params = choice["params"]["LightGBM"]

# validation predictions of the chosen model: 2024 and 2025 from it3_03, 2023 from a new fold 0 (train 2022)
pred = np.full(len(dev), np.nan)
vp = pd.read_csv(C.MODELS / "it3_validation_predictions.csv", parse_dates=["ref_date"])
key = dev[["player_id", "ref_date"]].reset_index()
vp = vp.merge(key, on=["player_id", "ref_date"])
pred[vp["index"].to_numpy()] = vp["LightGBM tuned"].to_numpy()
m0 = lgb.LGBMRegressor(random_state=RS, n_jobs=-1, verbose=-1, **params).fit(Xn[year == 2022], y[year == 2022])
pred[year == 2023] = m0.predict(Xn[year == 2023])
assert not np.isnan(pred[year >= 2023]).any()
res = y - pred
seg = R.player_type(dev["has_prev_value"], dev["age"])
lg = dev["league_id"].astype(str).to_numpy()


def score(lo, hi, rows):
    r = res[rows]
    cov = (r >= lo) & (r <= hi)
    s = pd.Series(cov).groupby(lg[rows]).agg(["mean", "size"])
    s = s[s["size"] >= 200]
    s["mean"] *= 100
    t = pd.Series(cov).groupby(seg[rows]).mean() * 100
    return {"coverage %": cov.mean() * 100, "leagues in 75-85%": int(((s["mean"] >= 75) & (s["mean"] <= 85)).sum()),
            "leagues": len(s), "lowest": s["mean"].min(), "highest": s["mean"].max(),
            "worst type gap": float((t - 80).abs().max()), "high/low ratio": float(np.median(np.exp(hi - lo))),
            "_by_league": s["mean"]}


# %% table methods: (name, cells?, k, years used to set the range)
METHODS = [("1 type only (no league)", False, 0, 1), ("2 league x type, plain", True, 0, 1),
           ("3 league x type, shrink k=100", True, 100, 1), ("4 league x type, shrink k=300", True, 300, 1),
           ("5 league x type, shrink k=1000", True, 1000, 1),
           ("6 plain, 2 years of errors", True, 0, 2), ("7 shrink k=300, 2 years", True, 300, 2),
           ("8 shrink k=1000, 2 years", True, 1000, 2)]
rows, by_league = [], {}
for name, cells, k, n_years in METHODS:
    out = {"method": name}
    for check, cal_years in [("A", [2023]), ("B", [2024] if n_years == 1 else [2023, 2024])]:
        if check == "A" and n_years == 2:
            continue                                                   # no 2-year history before 2024
        chk_year = {"A": 2024, "B": 2025}[check]
        cal, rows_chk = np.isin(year, cal_years), year == chk_year
        tbl = R.fit_range(res[cal], seg[cal], lg[cal], k=k, cells=cells)
        lo, hi = R.apply_range(tbl, seg[rows_chk], lg[rows_chk])
        sc = score(lo, hi, rows_chk)
        if check == "B":
            by_league[name] = sc["_by_league"]
        out.update({f"{check} {c}": v for c, v in sc.items() if not c.startswith("_")})
    rows.append(out)


# %% spread model: LightGBM learns how uncertain each player is (trained on 2023 errors), quantiles set on 2024
def spread_model(train_rows):
    X = Xn[train_rows].assign(pred=pred[train_rows])
    return lgb.LGBMRegressor(objective="regression_l1", n_estimators=300, learning_rate=0.05, num_leaves=15,
                             min_child_samples=50, colsample_bytree=0.7, random_state=RS, verbose=-1,
                             n_jobs=-1).fit(X, np.abs(res[train_rows]))


sm = spread_model(year == 2023)
sp = np.clip(sm.predict(Xn.assign(pred=pred)), 0.05, None)
for name, per_league in [("9 spread model", False), ("10 spread model + league x type, shrink k=300", True)]:
    cal, chk = year == 2024, year == 2025
    z = res / sp
    tbl = R.fit_range(z[cal], seg[cal], lg[cal], k=300 if per_league else 0, cells=per_league)
    lo, hi = R.apply_range(tbl, seg[chk], lg[chk])
    sc = score(lo * sp[chk], hi * sp[chk], chk)
    by_league[name] = sc["_by_league"]
    rows.append({"method": name, **{f"B {c}": v for c, v in sc.items() if not c.startswith("_")}})

tab = pd.DataFrame(rows)
tab.round(2).to_csv(C.MODELS / "it3_range_methods.csv", index=False)
pd.DataFrame(by_league).round(1).to_csv(C.MODELS / "it3_range_methods_by_league.csv")
print(tab.round(1).to_string(index=False))

# pick on the 2025 check: most leagues in 75-85, then player types closest to 80, then narrowest
tab["_order"] = list(range(len(tab)))
best = tab.sort_values(["B leagues in 75-85%", "B worst type gap", "B high/low ratio"],
                       ascending=[False, True, True]).iloc[0]
print("BEST:", best["method"])

# %% figure
f, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
yy = np.arange(len(tab))
ax[0].barh(yy, tab["B leagues in 75-85%"], color=["tab:green" if m == best["method"] else "tab:gray"
                                                   for m in tab["method"]])
ax[0].scatter(tab["A leagues in 75-85%"], yy, color="black", zorder=3, label="check A: 2023 -> 2024")
ax[0].set_yticks(yy, tab["method"]); ax[0].invert_yaxis(); ax[0].legend(fontsize=8)
ax[0].set(xlabel=f"leagues inside 75-85% (bars: check B, set before 2025 -> 2025; of {int(tab['B leagues'].iloc[0])})",
          title="Which range holds a year later?")
cur, new = by_league["2 league x type, plain"].sort_values(), by_league[best["method"]]
yl = np.arange(len(cur))
ax[1].axvspan(75, 85, color="green", alpha=0.1); ax[1].axvline(80, color="black", lw=1)
ax[1].scatter(cur.values, yl, color="tab:red", label="2 plain (Gate C version)")
ax[1].scatter(new.loc[cur.index].values, yl, color="tab:green", label=best["method"])
ax[1].set_yticks(yl, cur.index); ax[1].set(xlabel="% of 2025 players inside the range", title="Per league, 2025")
ax[1].legend(fontsize=8, loc="lower right")
f.tight_layout()
plain = tab.set_index("method").loc["2 league x type, plain"]
guard.fig(12, "it3_range_fix", f,
          f"All ranges set from earlier years' errors and checked on 2025. The Gate C version (league x type, plain) fits "
          f"{int(plain['B leagues in 75-85%'])} of {int(plain['B leagues'])} leagues; {best['method']} fits "
          f"{int(best['B leagues in 75-85%'])} (lowest {best['B lowest']:.0f}%, highest {best['B highest']:.0f}%), overall "
          f"{best['B coverage %']:.1f}%, player types within {best['B worst type gap']:.1f} points of 80, high/low ratio "
          f"{best['B high/low ratio']:.2f}. With 200-700 players per league, 1-3 leagues outside 75-85% are expected by "
          "chance alone.", state_dir=IT3)
(IT3 / "it3_range_choice.json").write_text(json.dumps(best.drop("_order").to_dict(), indent=2, default=float))
print("done")
