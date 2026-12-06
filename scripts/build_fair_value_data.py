"""Build the small tables behind the app's "Fair value check" page (iteration-3 model, 2026 snapshot).

Run once from the repo root:  .venv\\Scripts\\python.exe scripts\\build_fair_value_data.py
Inputs: models/it3_lightgbm.txt, models/it3_test_predictions.csv (the one-time 2026 scoring, re-used, not re-scored),
data/processed/it3_test.pkl + it3_dev.pkl (our own files), data/players.csv, data/player_valuations.csv.
Outputs (read by app/fair_value.py; the app needs no LightGBM):
  models/fv_players.csv.gz   one row per 2026 player: profile, Transfermarkt value, model value, 80% range, verdict
  models/fv_reasons.csv.gz   top 6 feature pushes per player (LightGBM pred_contrib = SHAP values for trees)
  models/fv_history.csv.gz   value history per player (valuations dated 2018-06-12 .. 2026-06-12)
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src import features_v3 as F  # noqa: E402

REF = F.ref_date(F.TEST_YEAR)
TOP_REASONS = 6

# our own pickles (written by ml_pipeline/iteration3/it3_02_prep.py)
dev = pd.read_pickle(C.PROCESSED / "it3_dev.pkl")
test = pd.read_pickle(C.PROCESSED / "it3_test.pkl")
cats = {c: F.native_frame(dev)[c].cat.categories for c in F.CATS}
X = test[F.FEATURES].copy()
for c in F.CATS:
    X[c] = pd.Categorical(X[c].fillna("Unknown").where(X[c].fillna("Unknown").isin(cats[c])), categories=cats[c])  # unseen -> missing

booster = lgb.Booster(model_file=str(C.MODELS / "it3_lightgbm.txt"))
contrib = booster.predict(X, pred_contrib=True)                      # n x (features + 1); last column = base value
pred = contrib.sum(axis=1)
saved = pd.read_csv(C.MODELS / "it3_test_predictions.csv")
assert (saved["player_id"].to_numpy() == test["player_id"].to_numpy()).all()
assert np.allclose(pred, saved["pred_log"], atol=1e-6), "model file does not reproduce the 2026 predictions"

# ---------------------------------------------------------------- players
val = pd.read_csv(C.DATA / "player_valuations.csv", parse_dates=["date"],
                  usecols=["player_id", "date", "market_value_in_eur", "current_club_name"])
val = val[(val["date"] <= REF) & (val["market_value_in_eur"] > 0)]
club = val.sort_values("date").groupby("player_id").tail(1).set_index("player_id")["current_club_name"]



actual = np.expm1(saved["actual_log"].to_numpy())
p = pd.DataFrame({
    "player_id": test["player_id"].to_numpy(),
    "name": test["name"].fillna("Unknown player").to_numpy(),
    "club": test["player_id"].map(club).fillna("Unknown club").to_numpy(),
    "league_id": test["league_id"].astype(str).to_numpy(),
    "position": test["position"].to_numpy(), "sub_position": test["sub_position"].to_numpy(),
    "country": test["country_of_citizenship"].to_numpy(), "age": test["age"].round(1).to_numpy(),
    "games_12m": test["games"].to_numpy(), "minutes_12m": test["minutes"].to_numpy(),
    "goals_12m": test["goals"].to_numpy(), "assists_12m": test["assists"].to_numpy(),
    "has_history": test["has_prev_value"].to_numpy(),
    "value_year_ago_eur": np.expm1(test["prev_log_value"]).round(-3).to_numpy(),
    "tm_value_eur": actual.round(0),
    "model_value_eur": np.expm1(saved["pred_log"]).round(-3).to_numpy(),
    "low_eur": np.expm1(saved["lo_log"]).round(-3).to_numpy(),
    "high_eur": np.expm1(saved["hi_log"]).round(-3).to_numpy(),
    "player_type": saved["player_type"].to_numpy(),
})
p["gap_pct"] = ((p["tm_value_eur"] / p["model_value_eur"] - 1) * 100).round(1)
p["verdict"] = np.select([p["tm_value_eur"] < p["low_eur"], p["tm_value_eur"] > p["high_eur"]],
                         ["below", "above"], "within")
p.to_csv(C.MODELS / "fv_players.csv.gz", index=False)

# ---------------------------------------------------------------- reasons (top pushes per player)
names = np.array(F.FEATURES)
c = contrib[:, :-1]
order = np.argsort(-np.abs(c), axis=1)[:, :TOP_REASONS]
rows = []
for i in range(len(test)):
    for rank, j in enumerate(order[i]):
        v = test.iloc[i][names[j]]
        rows.append((p.at[i, "player_id"], rank, names[j],
                     v if isinstance(v, str) else (None if pd.isna(v) else round(float(v), 3)), round(float(c[i, j]), 4)))
reasons = pd.DataFrame(rows, columns=["player_id", "rank", "feature", "value", "push"])
reasons.to_csv(C.MODELS / "fv_reasons.csv.gz", index=False)
base = pd.Series({"base_log_value": float(contrib[0, -1])})
base.to_json(C.MODELS / "fv_base.json")

# ---------------------------------------------------------------- value history
h = val[val["player_id"].isin(p["player_id"]) & (val["date"] >= "2018-06-12")]
h = h[["player_id", "date", "market_value_in_eur"]].rename(columns={"market_value_in_eur": "value_eur"})
h.to_csv(C.MODELS / "fv_history.csv.gz", index=False)

print(p["verdict"].value_counts(normalize=True).round(3).to_dict())
print({f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in C.MODELS.glob("fv_*")})
