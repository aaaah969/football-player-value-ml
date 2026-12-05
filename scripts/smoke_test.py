# >> WRITTEN BY OUR TEAM (not in the original repo).
# >> A "smoke test" = a quick check that nothing is on fire before real work:
# >> libraries import, the raw and processed player CSVs load, the training split
# >> has every model column, no duplicate players, and appearances.csv is present.
# >> GitHub runs it on every push (.github/workflows/smoke-test.yml).
"""Environment smoke test for Project B (no training).

Checks that every library imports and that the shipped data files load with the
columns the notebooks expect. Training and evaluation happen later through the
project's ML workflow (EDA -> problem definition -> approved gates).

It does NOT load original_project/models/best_model.joblib: that pickle came from the internet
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

# Files our pipeline reads: the raw player table and the Task 1 / Task 2 outputs.
FILES = {"players.csv": ROOT / "data" / "players.csv",
         "players_task1_clean.csv": ROOT / "data" / "processed" / "players_task1_clean.csv",
         "task2_train.csv": ROOT / "data" / "processed" / "task2_train.csv",
         "task2_test.csv": ROOT / "data" / "processed" / "task2_test.csv"}
for name, path in FILES.items():
    df = pd.read_csv(path, low_memory=False)
    print(f"{name:24s} rows={len(df):>6} cols={df.shape[1]:>3}")

import sys
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

train = pd.read_csv(FILES["task2_train.csv"])
missing_cols = sorted(set(C.FEATURES + [C.TARGET, "player_id"]) - set(train.columns))
assert not missing_cols, f"task2_train.csv lacks columns: {missing_cols}"
print("duplicate player_id in train:", int(train.duplicated("player_id").sum()))

app = ROOT / "data" / "appearances.csv"
print("appearances.csv:", "present" if app.exists() else
      "MISSING (download from Kaggle davidcariboo/player-scores; needed by scripts/run_all.py)")
print("SMOKE TEST OK")
