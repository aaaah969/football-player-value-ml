# %% [markdown]
# # Iteration 3 – steps 4–8: cleaning, snapshot table, locked 2026 test, temporal folds, preprocessing
#
# Run:  .venv\Scripts\python.exe ml_pipeline\iteration3\it3_02_prep.py      (~3–5 min)
# No model is trained. The only fit is the scikit-learn preprocessor on one fold's training rows, as a check.
# The 2026 test rows are frozen here by guard.split (new state file in ml_pipeline/iteration3/) and written to
# data/processed/it3_test.pkl. Nothing below looks at their target values.

# %%
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IT3 = ROOT / "ml_pipeline" / "iteration3"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402
from src import features_v2 as F2  # noqa: E402
from src import features_v3 as F  # noqa: E402

plt = guard._plt()
assert not (IT3 / guard.STATE_FILE).exists(), "the 2026 test is already frozen: never split again"

# %% steps 4–5: one row per player per snapshot
players = pd.read_csv(C.DATA / "players.csv")
val = pd.read_csv(C.DATA / "player_valuations.csv", parse_dates=["date"],
                  usecols=["player_id", "date", "market_value_in_eur", "current_club_id",
                           "player_club_domestic_competition_id"])
apps, games = F2.load_appearances(), F2.load_games()
panel, audits = F.build_panel(players, val, apps, games)
year = panel["ref_date"].dt.year
assert not panel.duplicated(["player_id", "ref_date"]).any()
for y, a in audits.items():
    assert a.max_valuation_date_used <= a.value_cut and a.max_match_date_used <= a.ref, y
    assert a.cleaning["label_date_max"] <= a.ref, y
    assert a.max_club_game_date_used <= a.ref, y

clean_counts = {}
for y in F.SNAPSHOT_YEARS:
    d = panel[year == y]
    clean_counts[y] = {
        "rows": int(len(d)),
        "not in players.csv (no birth date/profile)": audits[y].cleaning["players_not_in_players_csv"],
        "height < 150 cm -> missing or unknown": int(d["height_in_cm"].isna().sum()),
        "league unknown (flag no_league)": int(d["no_league"].sum()),
        "no value history (flag has_prev_value = 0)": int((d["has_prev_value"] == 0).sum()),
        "teammates' value missing": audits[y].cleaning["teammates_value_missing"],
        "club results missing (flag has_club_results = 0)": audits[y].cleaning["club_results_missing"],
        "valuations of 0 dropped": audits[y].cleaning["valuations_zero_dropped"],
    }
print(json.dumps(clean_counts, indent=2))

# %% step 6: freeze the 2026 snapshot as the test set (chronological split, latest snapshot = test)
n, n_test, n_val = len(panel), int((year == F.TEST_YEAR).sum()), int((year == F.TEST_YEAR - 1).sum())
train, valid, test = guard.split(panel, target=C.TARGET, time_col="ref_date", test_size=n_test / n,
                                 val_size=n_val / n, state_dir=IT3)
assert len(test) == n_test and (test["ref_date"].dt.year == F.TEST_YEAR).all()
assert len(valid) == n_val and (valid["ref_date"].dt.year == F.TEST_YEAR - 1).all()
assert train["ref_date"].dt.year.max() == F.TEST_YEAR - 2
# pickle = our own file, written and read only by this project (exact bytes keep the test fingerprint valid)
test.to_pickle(C.PROCESSED / "it3_test.pkl")                       # exact bytes for guard.final_test at step 14
state = json.loads((IT3 / guard.STATE_FILE).read_text())
assert guard._fingerprint(pd.read_pickle(C.PROCESSED / "it3_test.pkl")) == state["test_fingerprint"]
dev = pd.concat([train, valid], ignore_index=True)
dev.to_pickle(C.PROCESSED / "it3_dev.pkl")
dev.to_csv(C.PROCESSED / "it3_dev.csv", index=False)
del test                                                           # not used again until step 14

# %% temporal folds (development only)
dy = dev["ref_date"].dt.year
FOLDS = {"fold 1": ([2022, 2023], 2024), "fold 2": ([2022, 2023, 2024], 2025)}
fold_info = {k: {"train years": tr, "validate year": va, "train rows": int(dy.isin(tr).sum()),
                 "validate rows": int((dy == va).sum()),
                 "validate players also in train %": round(dev.loc[dy == va, "player_id"]
                                                           .isin(dev.loc[dy.isin(tr), "player_id"]).mean() * 100, 1)}
             for k, (tr, va) in FOLDS.items()}
(IT3 / "it3_folds.json").write_text(json.dumps(fold_info, indent=2))
print(json.dumps(fold_info, indent=2))

per_year = dev.groupby(dy).agg(rows=("player_id", "size"), median_log=(C.TARGET, "median"),
                               history=("has_prev_value", "mean"), matches=("games", lambda s: (s > 0).mean()))
f, ax = plt.subplots(1, 2, figsize=(13, 4.2))
roles = {"fold 1": {2022: "train", 2023: "train", 2024: "validate"},
         "fold 2": {2022: "train", 2023: "train", 2024: "train", 2025: "validate"},
         "final": {2022: "train", 2023: "train", 2024: "train", 2025: "train", 2026: "TEST (once)"}}
colors = {"train": "tab:blue", "validate": "tab:green", "TEST (once)": "tab:orange"}
for i, (name, r) in enumerate(roles.items()):
    for y_, role in r.items():
        ax[0].barh(i, 1, left=y_ - 0.5, color=colors[role], edgecolor="white")
        ax[0].text(y_, i, role, ha="center", va="center", color="white", fontsize=8)
ax[0].set_yticks(range(3), ["fold 1", "fold 2", "final model"]); ax[0].invert_yaxis()
ax[0].set(xlabel="snapshot year", title="Every validation year comes after its training years")
ax[1].plot(per_year.index.astype(str), per_year["median_log"], "o-", label="median log value")
ax2 = ax[1].twinx()
ax2.plot(per_year.index.astype(str), per_year["history"] * 100, "s--", color="tab:gray", label="% with value history")
ax2.plot(per_year.index.astype(str), per_year["matches"] * 100, "^--", color="tab:red", label="% with matches")
ax[1].set(title="Development snapshots", ylabel="median log value"); ax2.set_ylabel("%")
ax[1].legend(loc="upper left", fontsize=8); ax2.legend(loc="lower right", fontsize=8)
f.tight_layout()
guard.fig(4, "it3_temporal_folds", f,
          f"Two development folds, both forward in time: train 2022-23 -> validate 2024 ({fold_info['fold 1']['validate rows']:,} "
          f"rows), train 2022-24 -> validate 2025 ({fold_info['fold 2']['validate rows']:,} rows); the final model trains "
          f"on 2022-25 and is scored once on 2026 (frozen, {n_test:,} rows). Median log value per year "
          f"{per_year['median_log'].min():.2f}-{per_year['median_log'].max():.2f}; match coverage rises from "
          f"{per_year['matches'].min() * 100:.0f}% to {per_year['matches'].max() * 100:.0f}%, so later folds see more match data.",
          state_dir=IT3)

# %% step 8: preprocessing check on fold 2's training rows only
tr_rows = dev[dy.isin(FOLDS["fold 2"][0])]
pre = F.make_preprocessor_v3().fit(tr_rows[F.FEATURES])
out = pre.transform(dev.loc[dy == 2025, F.FEATURES])
Xn = F.native_frame(tr_rows)
prep_info = {"features": len(F.FEATURES), "numeric": len(F.NUM_COLS), "flags": len(F.BIN_COLS), "categorical": len(F.CATS),
             "sklearn columns after one-hot": int(out.shape[1]), "NaN after preprocessing": int(out.isna().sum().sum()),
             "native category levels": {c: int(Xn[c].cat.categories.size) for c in F.CATS},
             "missing share (dev)": dev[F.FEATURES].isna().mean().loc[lambda s: s > 0].round(4).to_dict()}
(IT3 / "it3_prep_info.json").write_text(json.dumps(prep_info, indent=2))
(IT3 / "it3_build_audit.json").write_text(json.dumps({"audits": {y: asdict(a) for y, a in audits.items()},
                                                      "cleaning": clean_counts, "guard_state": state}, indent=2,
                                                     default=str))
print(json.dumps(prep_info, indent=2)); print(state)
print("done")
