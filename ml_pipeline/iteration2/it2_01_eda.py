# %% [markdown]
# # Iteration 2 – steps 1–3: inspect the new data sources, EDA, problem contract v2
#
# Run:  .venv\Scripts\python.exe ml_pipeline\iteration2\it2_01_eda.py
# (Cells are marked with "# %%", so VS Code / Jupyter can run it cell by cell too.)
#
# Read-only on the raw data. No fitting. The old locked test set (data/processed/task2_test.csv) is not read:
# the table here is rebuilt from players.csv, as Task 1 did in iteration 1 (EDA on all 18,404 players).
# The new test ("Test B") is a future Transfermarkt snapshot that is NOT downloaded yet.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IT2 = ROOT / "ml_pipeline" / "iteration2"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402
from src.data import clean, load_players, select_scope  # noqa: E402
from src.features import profile_features  # noqa: E402
from upgrade_experiments import (PREV2_CUT, PREV_CUT, club_features, form_features,  # noqa: E402
                                 load_apps, prev_value_features)

plt = guard._plt()

# %% [markdown]
# ## Step 1 – raw sources: size, date range, coverage

# %%
players_raw = load_players()
scope = clean(select_scope(players_raw))                     # 18,404 active players (Task 1 rules)
ids = scope["player_id"]
val = pd.read_csv(C.DATA / "player_valuations.csv", parse_dates=["date"])
games = pd.read_csv(C.DATA / "games.csv", parse_dates=["date"])
clubs = pd.read_csv(C.DATA / "clubs.csv")
apps = load_apps()                                           # dates <= REF_DATE only

val_s = val[val["player_id"].isin(ids)]
sources = {
    "players_in_scope": int(len(scope)),
    "player_valuations": {"rows": int(len(val)), "rows_scope_players": int(len(val_s)),
                          "date_min": str(val["date"].min().date()), "date_max": str(val["date"].max().date()),
                          "share_scope_with_value_le_ref_minus_365d": round(float(val_s[val_s["date"] <= PREV_CUT]["player_id"].nunique() / len(scope)), 4),
                          "share_scope_with_value_le_ref_minus_730d": round(float(val_s[val_s["date"] <= PREV2_CUT]["player_id"].nunique() / len(scope)), 4),
                          "duplicated_player_date": int(val_s.duplicated(["player_id", "date"]).sum())},
    "games": {"rows": int(len(games)), "date_min": str(games["date"].min().date()), "date_max": str(games["date"].max().date()),
              "domestic_league_games_last_12m": int(((games["date"] > PREV_CUT) & (games["date"] <= C.REF_DATE)
                                                     & (games["competition_type"] == "domestic_league")).sum()),
              "rows_after_ref_date": int((games["date"] > C.REF_DATE).sum())},
    "clubs": {"rows": int(len(clubs)), "columns_not_allowed": ["total_market_value (contains the player's own value)"]},
    "appearances_le_ref": {"rows": int(len(apps)), "date_max": str(apps["date"].max().date())},
}
print(json.dumps(sources, indent=2))

# %% [markdown]
# ## Step 1 – one row per player with the candidate new inputs, then guard.profile
# `LEAK_last_value_le_ref` is added on purpose (the last valuation on or before the reference date):
# the profile should flag it, and the contract forbids it.

# %%
base = profile_features(scope)
prev = prev_value_features(ids, PREV_CUT)
form = form_features(apps)
club = club_features(players_raw[["player_id", "current_club_id"]], ids)
leak = prev_value_features(ids, C.REF_DATE, "LEAK_last")[["LEAK_last_log_value"]].rename(
    columns={"LEAK_last_log_value": "LEAK_last_value_le_ref"})
perf_cols = ["games", "minutes"]
perf = apps[(apps["date"] > PREV_CUT)].groupby("player_id").agg(games=("date", "size"), minutes=("minutes_played", "sum"))

table = (base.set_index("player_id")[["age", "contract_months_left", "international_caps", "league_id", "position"]]
         .join(perf).join(prev).join(form).join(club).join(leak))
table[perf_cols + list(form.columns)] = table[perf_cols + list(form.columns)].fillna(0)
table["log_value"] = np.log1p(scope.set_index("player_id")[C.TARGET_RAW])
table = table.reset_index()
assert table["player_id"].is_unique and len(table) == len(scope)
table.to_csv(IT2 / "it2_eda_table.csv", index=False)

prof = guard.profile(table.drop(columns=["player_id"]), target="log_value", state_dir=IT2)
print("leakage suspects:", prof["leakage_suspects"])
(IT2 / "sources_summary.json").write_text(json.dumps(sources, indent=2))

# %% [markdown]
# ## Step 2 – EDA figures (the 4 standard ones + 6 for the new inputs)

# %%
guard.eda_figures(table.drop(columns=["player_id"]), target="log_value", state_dir=IT2)

y = table["log_value"]
has_prev = table["prev_log_value"].notna()
x = table.loc[has_prev, "prev_log_value"]
r2_copy = 1 - ((y[has_prev] - x) ** 2).sum() / ((y[has_prev] - y[has_prev].mean()) ** 2).sum()
ape_copy = np.median(np.abs(np.expm1(x) - np.expm1(y[has_prev])) / np.expm1(y[has_prev])) * 100
corr_prev = float(np.corrcoef(x, y[has_prev])[0, 1])

f, ax = plt.subplots(figsize=(6, 5))
ax.hexbin(x, y[has_prev], gridsize=60, bins="log", cmap="viridis")
lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
ax.plot([lo, hi], [lo, hi], color="red", lw=1)
ax.set(xlabel="log value 1 year earlier (last valuation <= 2025-06-12)", ylabel="log value now (target)",
       title="Value now vs value a year earlier")
guard.fig(2, "it2_prev_vs_current", f,
          f"{has_prev.mean():.1%} of players have a value from >= 1 year earlier; correlation with today's value is "
          f"{corr_prev:.2f}. Simply copying it gives R2 {r2_copy:.2f} and median error {ape_copy:.0f}%, already better "
          "than the iteration-1 model (47.8%), so it becomes the baseline to beat.", state_dir=IT2)

cov = table.assign(has_games=table["games"] > 0).groupby("league_id")["has_games"].mean().sort_values()
f, ax = plt.subplots(figsize=(7, 8))
ax.barh(cov.index, cov.to_numpy(), color=["tab:red" if v < 0.3 else "tab:blue" for v in cov])
ax.set(xlabel="share of players with >= 1 game in appearances.csv (last 12 months)", title="Match-data coverage by league")
low = cov[cov < 0.3]
guard.fig(2, "it2_match_coverage_by_league", f,
          f"{len(low)} of {len(cov)} league groups have match data for < 30% of players (e.g. "
          f"{', '.join(low.index[:5])}), against > 90% in leagues like ES1. Missing match data is a coverage gap of "
          "the source, so value history and club results must carry these leagues.", state_dir=IT2)

days = table["prev_days_old"].dropna()
f, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(days.clip(upper=730), bins=50)
ax[0].set(xlabel="days between last valuation and 2025-06-12 (clipped at 730)", ylabel="players", title="Age of the previous value")
ax[1].hist(table["prev_n_valuations"].clip(upper=60), bins=60)
ax[1].set(xlabel="valuations before 2025-06-12 (clipped at 60)", title="Valuation history length")
guard.fig(2, "it2_valuation_recency", f,
          f"The previous value is fresh for most players (median {days.median():.0f} days before the cut-off; "
          f"{(days > 365).mean():.1%} older than a year). {(table['prev_n_valuations'] == 0).mean():.1%} have no "
          "history at all (mostly new young players): they need a flag and remain the weak case.", state_dir=IT2)

chg = (y - table["prev_log_value"]).where(has_prev)
bins = pd.cut(table["age"], [15, 19, 21, 23, 25, 27, 29, 31, 33, 35, 45])
med = chg.groupby(bins, observed=True).median()
q1 = chg.groupby(bins, observed=True).quantile(0.25)
q3 = chg.groupby(bins, observed=True).quantile(0.75)
f, ax = plt.subplots(figsize=(8, 4))
xs = np.arange(len(med))
ax.bar(xs, med.to_numpy(), yerr=[med - q1, q3 - med], capsize=3)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(xs, [str(i) for i in med.index], rotation=45)
ax.set(xlabel="age on 2026-06-12", ylabel="log change in value over the year", title="One-year value change by age (median, IQR)")
guard.fig(2, "it2_value_change_by_age", f,
          f"Young players gain value (median log change {med.iloc[0]:+.2f} under 19) and players over 31 lose it "
          f"({med.iloc[-1]:+.2f} at 35+). The model must learn age x previous value, which boosting trees do; "
          "this is also why copying last year's value is not enough.", state_dir=IT2)

tm = table["teammates_mean_log_value_1y"]
ok = tm.notna()
corr_tm = float(np.corrcoef(tm[ok], y[ok])[0, 1])
f, ax = plt.subplots(figsize=(6, 5))
ax.hexbin(tm[ok], y[ok], gridsize=50, bins="log", cmap="magma")
ax.set(xlabel="mean log value of teammates 1 year earlier (player excluded)", ylabel="log value now",
       title="Club strength vs player value")
guard.fig(2, "it2_club_strength_vs_value", f,
          f"Teammates' value a year earlier (player excluded, so no target inside) correlates {corr_tm:.2f} with the "
          f"player's value (a moderate, extra signal next to league) and is computed for every player, but players with no teammate value get a placeholder 0 (to fix in step 4). "
          "Club total_market_value is not used: it contains the player's own value.", state_dir=IT2)

per_year = val.assign(year=val["date"].dt.year).groupby("year").size()
f, ax = plt.subplots(figsize=(8, 4))
ax.bar(per_year.index, per_year.to_numpy())
ax.axvline(PREV_CUT.year + 0.45, color="red", ls="--", label="input cut-off 2025-06-12")
ax.set(xlabel="year", ylabel="valuations", title="Valuations per year in player_valuations.csv")
ax.legend()
guard.fig(2, "it2_valuation_temporal_coverage", f,
          f"Valuations run from {val['date'].min().year} to {val['date'].max().date()} (the last date equals the "
          "target snapshot). Inputs may only use dates <= 2025-06-12; Test B needs a newer download made after the "
          "model is frozen.", state_dir=IT2)

summary = {"copy_last_year": {"R2": round(float(r2_copy), 4), "median_APE_pct": round(float(ape_copy), 1),
                              "players": int(has_prev.sum())},
           "corr_prev_value": round(corr_prev, 3), "corr_teammates_value": round(corr_tm, 3),
           "share_no_history": round(float((table["prev_n_valuations"] == 0).mean()), 4),
           "leagues_low_match_coverage": list(low.index)}
(IT2 / "eda_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
