# %% [markdown]
# # Iteration 3 – steps 1–3: the honest temporal test. Inspect yearly snapshots, EDA, problem contract v3
#
# Run:  .venv\Scripts\python.exe ml_pipeline\iteration3\it3_01_eda.py      (~2 min)
#
# Idea: rebuild the data as yearly "snapshots". A snapshot on date R = every player valued in the 365 days
# before R; target = the player's latest value on or before R; inputs = only what was known at R
# (value history <= R - 365 days, matches <= R). Train/validate on 2022-2025, test ONCE on 2026-06-12.
#
# Read-only, no fitting. The 2026 snapshot is the future test: here only its SIZE and COVERAGE are looked at,
# never its target values. The iteration-1 test file (data/processed/task2_test.csv) is not read.

# %%
from __future__ import annotations

import json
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
YEARS = [2022, 2023, 2024, 2025, 2026]
TRAIN_YEARS = YEARS[:-1]
TEST_YEAR = YEARS[-1]

# %% [markdown]
# ## Step 1 – sources and one EDA row per player per snapshot

# %%
players = pd.read_csv(C.DATA / "players.csv")
val = pd.read_csv(C.DATA / "player_valuations.csv", parse_dates=["date"])
val = val[val["market_value_in_eur"] > 0]
apps = pd.read_csv(C.DATA / "appearances.csv", parse_dates=["date"],
                   usecols=["game_id", "player_id", "date", "minutes_played"])
games = pd.read_csv(C.DATA / "games.csv", usecols=["game_id", "competition_type"])
apps = apps.merge(games, on="game_id", how="left")
static = players.set_index("player_id")[["date_of_birth", "height_in_cm", "position", "foot",
                                          "country_of_citizenship", "international_caps",
                                          "contract_expiration_date"]]
static["date_of_birth"] = pd.to_datetime(static["date_of_birth"])
static["contract_expiration_date"] = pd.to_datetime(static["contract_expiration_date"])


def snapshot(year: int, with_target: bool) -> pd.DataFrame:
    R = pd.Timestamp(f"{year}-06-12")
    cut = R - pd.Timedelta(days=365)
    recent = val[(val["date"] > cut) & (val["date"] <= R)].sort_values("date").groupby("player_id").tail(1)
    snap = recent.set_index("player_id")[["date", "player_club_domestic_competition_id", "current_club_id"]]
    snap = snap.rename(columns={"date": "label_date", "player_club_domestic_competition_id": "league_id",
                                "current_club_id": "club_id"})
    if with_target:
        snap["log_value"] = np.log1p(recent.set_index("player_id")["market_value_in_eur"])
    old = val[val["date"] <= cut].sort_values("date").groupby("player_id").tail(1).set_index("player_id")
    snap["prev_log_value"] = np.log1p(old["market_value_in_eur"]).reindex(snap.index)
    snap["prev_days_old"] = (cut - old["date"]).dt.days.reindex(snap.index)
    w = apps[(apps["date"] > cut) & (apps["date"] <= R)]
    agg = w.groupby("player_id").agg(games_12m=("date", "size"), minutes_12m=("minutes_played", "sum"))
    snap = snap.join(agg)
    snap[["games_12m", "minutes_12m"]] = snap[["games_12m", "minutes_12m"]].fillna(0)
    nt = apps[(apps["date"] <= R) & (apps["competition_type"] == "national_team_competition")]
    snap["nat_team_games_to_date"] = nt.groupby("player_id").size().reindex(snap.index).fillna(0)
    s = static.reindex(snap.index)
    snap["age"] = (R - s["date_of_birth"]).dt.days / 365.25
    snap[["height_in_cm", "position", "foot", "country_of_citizenship"]] = \
        s[["height_in_cm", "position", "foot", "country_of_citizenship"]]
    # the two profile fields that are only known as of the 2026 download (kept here only to measure the problem)
    snap["caps_2026_download"] = s["international_caps"]
    snap["contract_known_2026"] = s["contract_expiration_date"]
    snap["label_days_old"] = (R - snap["label_date"]).dt.days
    snap["ref_date"] = R
    snap["league_id"] = snap["league_id"].fillna("UNKNOWN")
    return snap.reset_index()


panel = pd.concat([snapshot(y, True) for y in TRAIN_YEARS], ignore_index=True)
test_shape = snapshot(TEST_YEAR, with_target=False)                       # size and coverage only, no target
assert "log_value" not in test_shape

summary = {}
for y, d in [*((y, panel[panel["ref_date"].dt.year == y]) for y in TRAIN_YEARS), (TEST_YEAR, test_shape)]:
    summary[y] = {"players": int(len(d)), "with_value_history_%": round(d["prev_log_value"].notna().mean() * 100, 1),
                  "with_matches_12m_%": round((d["games_12m"] > 0).mean() * 100, 1),
                  "league_known_%": round((d["league_id"] != "UNKNOWN").mean() * 100, 1),
                  "median_label_days_old": float(d["label_days_old"].median())}
print(json.dumps(summary, indent=2))

prof_cols = ["player_id", "ref_date", "log_value", "prev_log_value", "prev_days_old", "games_12m", "minutes_12m",
             "nat_team_games_to_date", "age", "height_in_cm", "position", "foot", "league_id"]
prof = guard.profile(panel[prof_cols], target="log_value", time_col="ref_date", group_col="player_id",
                     state_dir=IT3)
print("leakage suspects:", prof["leakage_suspects"])

# %% [markdown]
# ## Step 2 – EDA (training snapshots only; 2026 only size/coverage)

# %%
guard.eda_figures(panel[prof_cols].drop(columns=["player_id"]), target="log_value", time_col="ref_date",
                  state_dir=IT3)

# figure: snapshots side by side
s = pd.DataFrame(summary).T
f, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].bar(s.index.astype(str), s["players"], color=["tab:blue"] * 4 + ["tab:orange"])
ax[0].set(title="Players per snapshot (orange = test, 2026)", ylabel="players")
for c, m in [("with_value_history_%", "o-"), ("with_matches_12m_%", "s-"), ("league_known_%", "^-")]:
    ax[1].plot(s.index.astype(str), s[c], m, label=c.replace("_", " "))
ax[1].set(ylim=(0, 100), ylabel="% of players", title="Coverage per snapshot"); ax[1].legend(fontsize=8)
guard.fig(2, "it3_snapshots", f,
          f"Training snapshots 2022-2025 have {int(s.loc[TRAIN_YEARS, 'players'].sum()):,} player-rows "
          f"({int(s.loc[2025, 'players']):,} in 2025); the 2026 test has {int(s.loc[2026, 'players']):,}. Value "
          f"history is stable ({s['with_value_history_%'].min():.0f}-{s['with_value_history_%'].max():.0f}%), but "
          f"match data grows from {s.loc[2022, 'with_matches_12m_%']:.0f}% (2022) to "
          f"{s.loc[2026, 'with_matches_12m_%']:.0f}% (2026): the test has more match data than training, "
          "so features must work with and without it.", state_dir=IT3)

# figure: does a year's value change look the same every year? (temporal transfer)
panel["change"] = panel["log_value"] - panel["prev_log_value"]
panel["age_group"] = pd.cut(panel["age"], [0, 20, 23, 27, 31, 50], labels=["<=20", "21-23", "24-27", "28-31", "32+"])
chg = panel.dropna(subset=["change"]).groupby([panel["ref_date"].dt.year, "age_group"], observed=True)["change"] \
    .median().unstack()
f, ax = plt.subplots(figsize=(8, 4.2))
for y in chg.index:
    ax.plot(chg.columns.astype(str), chg.loc[y], "o-", label=str(y))
ax.axhline(0, color="black", lw=1); ax.legend(title="snapshot")
ax.set(xlabel="age group", ylabel="median log change vs value 1 year earlier", title="Value change by age, per year")
spread = (chg.max() - chg.min())
guard.fig(2, "it3_value_change_by_year", f,
          f"The age pattern (young players gain, older players lose) repeats every year; per age group the yearly "
          f"median moves by at most {spread.max():.2f} log ({np.expm1(spread.max()) * 100:.0f}%). A model trained on "
          "earlier years should transfer to the next one, with some market drift.", state_dir=IT3)

# figure: copy-last-year baseline per snapshot (the bar to beat, every year)
def median_ape(t_log, p_log):
    t, p = np.expm1(t_log), np.expm1(p_log)
    return float(np.median(np.abs(p - t) / t) * 100)


base = panel.dropna(subset=["prev_log_value"]).groupby(panel["ref_date"].dt.year) \
    .apply(lambda d: pd.Series({"copy APE %": median_ape(d["log_value"], d["prev_log_value"]),
                                "corr": d["log_value"].corr(d["prev_log_value"])}))
f, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(base.index.astype(str), base["copy APE %"], color="gray")
ax.axhline(30, color="red", ls="--", label="goal 30%"); ax.legend()
ax.set(ylabel="median abs % error", title="Copy last year's value, per snapshot (players with history)")
guard.fig(2, "it3_copy_baseline_by_year", f,
          "Copying the value from a year earlier gives median error "
          + ", ".join(f"{y} {r['copy APE %']:.0f}%" for y, r in base.iterrows())
          + ". It is the baseline to beat in every year, and on the 2026 test.", state_dir=IT3)

# figure: the two 2026-only profile fields
p25 = panel[panel["ref_date"].dt.year == 2025]
expired = (p25["contract_known_2026"] <= pd.Timestamp("2025-06-12")).mean() * 100
after = (p25["contract_known_2026"] > pd.Timestamp("2026-06-12")).mean() * 100
capped = (p25["caps_2026_download"] > 0).mean() * 100
dated = (p25["nat_team_games_to_date"] > 0).mean() * 100
f, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].bar(["caps > 0\n(2026 download)", "dated national-team game\n(match data, <= 2025-06-12)"], [capped, dated],
          color=["tab:red", "tab:green"])
ax[0].set(ylabel="% of 2025-snapshot players", title="Caps: no dated source to rebuild them")
yrs = (p25["contract_known_2026"] - pd.Timestamp("2025-06-12")).dt.days / 365.25
ax[1].hist(yrs.dropna(), bins=40, color="tab:purple")
ax[1].axvline(1, color="red", ls="--", label="signed after 2025-06-12 likely beyond here")
ax[1].set(xlabel="years from 2025-06-12 to the contract end in the 2026 download", ylabel="players",
          title="Contract end as seen in 2026, for the 2025 snapshot"); ax[1].legend(fontsize=8)
guard.fig(2, "it3_profile_fields_2026_only", f,
          f"players.csv stores caps and contract end only as of 2026. For the 2025 snapshot, {after:.0f}% of "
          f"contracts end after 2026-06-12 (many signed after the snapshot date), and {capped:.0f}% have caps while "
          f"the match data has a dated national-team game for only {dated:.1f}% (World Cup and AFCON only). Using "
          "either field for past snapshots would leak the future, so contract v3 drops both.", state_dir=IT3)

repeat = p25["player_id"].isin(panel.loc[panel["ref_date"].dt.year < 2025, "player_id"]).mean() * 100
summary_out = {"snapshots": summary, "copy_baseline": base.round(3).to_dict(),
               "share_2025_players_seen_before_%": round(repeat, 1),
               "contracts_ending_after_2026_in_2025_snapshot_%": round(after, 1),
               "contracts_already_expired_at_2025_%": round(expired, 1),
               "caps_gt0_%": round(capped, 1), "dated_national_game_%": round(dated, 2)}
(IT3 / "eda_summary.json").write_text(json.dumps(summary_out, indent=2, default=str))
print(json.dumps(summary_out, indent=2, default=str)); print(chg.round(2))
print("done")
