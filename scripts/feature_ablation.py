"""Report section 5: does each feature group help? 5-fold CV on the TRAINING split only (the test set is never read).

    python scripts/feature_ablation.py

Three nested feature sets, each run with Ridge and the tuned HistGB from models/task3_model_card.json:
  1. profile only       - what the original project called "profile" (age, height, caps, contract, position, league ...)
  2. + 12-month counts  - games, minutes, goals, assists, cards from appearances.csv
  3. + our new features - age_sq, ratios, per-90 rates, minutes share and the contract / match-data flags (= all 26)
Writes models/report_feature_ablation.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.data import load_frozen_split  # noqa: E402
from src.train import cv_score  # noqa: E402

PROFILE = ["age", "height_in_cm", "international_caps", "international_goals", "contract_months_left",
           "caps_missing", "no_league", "position", "sub_position", "foot", "league_id", "country_of_citizenship"]
COUNTS = ["games", "minutes", "goals", "assists", "yellow", "red"]
NEW = ["age_sq", "intl_goals_per_cap", "has_contract_info", "contract_expiring_12m",
       "goals_per90", "assists_per90", "minutes_share", "has_recent_games"]
SETS = {"1. Profile only": PROFILE, "2. + 12-month counts": PROFILE + COUNTS,
        "3. + our new features (all 26)": PROFILE + COUNTS + NEW}


def preprocessor(cols):
    num = [c for c in C.NUM_COLS if c in cols]
    bin_ = [c for c in C.BIN_COLS if c in cols]
    low = [c for c in C.CAT_LOW if c in cols]
    high = [c for c in C.CAT_HIGH if c in cols]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("bin", "passthrough", bin_),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), low),
        ("cat_high", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False), high),
    ])


def main():
    assert sorted(PROFILE + COUNTS + NEW) == sorted(C.FEATURES)
    train, _ = load_frozen_split()                         # the test half is discarded here
    y = train[C.TARGET]
    params = json.loads((C.MODELS / "task3_model_card.json").read_text())["tuned_params"]
    models = {"Ridge": Ridge(alpha=1.0),
              "HistGB (tuned)": HistGradientBoostingRegressor(random_state=C.RANDOM_STATE, **params)}
    rows = []
    for set_name, cols in SETS.items():
        for m_name, est in models.items():
            pipe = Pipeline([("prep", preprocessor(cols)), ("model", est)])
            res = cv_score(pipe, train[cols], y)
            rows.append({"feature set": set_name, "n features": len(cols), "model": m_name, **res})
            print(f"{set_name:32s} {m_name:15s} CV R2 {res['CV R2 mean']:.3f} ± {res['CV R2 std']:.3f}  "
                  f"MAE(log) {res['CV MAE (log)']:.3f}  median APE {res['median APE (%)']:.1f}%")
    out = pd.DataFrame(rows).round(4)
    out.to_csv(C.MODELS / "report_feature_ablation.csv", index=False)
    print("Saved models/report_feature_ablation.csv")


if __name__ == "__main__":
    main()
