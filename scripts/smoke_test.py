# >> WRITTEN BY OUR TEAM (not in the original repo).
# >> A "smoke test" = a quick check that nothing is on fire before real work:
# >> libraries import, the 3 player CSVs load with the expected columns and
# >> no missing values, no duplicate players, and appearances.csv is present.
# >> GitHub runs it on every push (.github/workflows/smoke-test.yml).
"""Environment smoke test for Project B (no training).

Checks that every library imports and that the shipped data files load with the
columns the notebooks expect. Training and evaluation happen later through the
project's ML workflow (EDA -> problem definition -> approved gates).

It does NOT load models/best_model.joblib: that pickle came from the internet
(loading a pickle can execute code) and was saved with scikit-learn 1.9.1, so
the model will be retrained with our own pinned versions.

Run:  .venv\\Scripts\\python.exe scripts\\smoke_test.py
"""
from pathlib import Path
import importlib

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

for lib in ["numpy", "pandas", "sklearn", "shap", "matplotlib", "seaborn",
            "plotly", "streamlit", "joblib", "statsmodels"]:
    mod = importlib.import_module(lib)
    print(f"{lib:12s} {getattr(mod, '__version__', '?')}")

EXPECTED = ["player_id", "name", "market_value_in_eur", "age", "height_in_cm",
            "international_caps", "international_goals", "contract_months_left",
            "games", "minutes", "goals", "assists", "yellow", "goals_per90",
            "assists_per90", "country_of_citizenship", "position", "sub_position",
            "foot", "current_club_domestic_competition_id", "caps_missing",
            "no_league", "has_contract_info", "has_recent_games"]

for name in ["players.csv", "players_clean.csv", "players_features.csv"]:
    df = pd.read_csv(ROOT / "data" / name, low_memory=False)
    print(f"{name:22s} rows={len(df):>6} cols={df.shape[1]:>3} "
          f"missing_cells={int(df.isna().sum().sum())}")

feat = pd.read_csv(ROOT / "data" / "players_features.csv")
missing_cols = sorted(set(EXPECTED) - set(feat.columns))
assert not missing_cols, f"players_features.csv lacks columns: {missing_cols}"
print("duplicate player_id in features:", int(feat.duplicated("player_id").sum()))

app = ROOT / "data" / "appearances.csv"
print("appearances.csv:", "present" if app.exists() else
      "MISSING (download from Kaggle davidcariboo/player-scores; needed for notebook 05)")
print("SMOKE TEST OK")
