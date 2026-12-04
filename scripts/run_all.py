"""Rebuild everything from the raw CSVs with the src/ modules, in order, and check it matches the notebooks.

    python scripts/run_all.py            # data -> features -> split check -> CV/train -> frozen test result
    python scripts/run_all.py --search   # same, but rerun the hyperparameter searches

Needs data/appearances.csv (git-ignored, see README). Nothing here touches the test set a second time.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C, data, evaluate, features, train  # noqa: E402


def same_frame(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x):
            if not np.allclose(x.to_numpy(float), y.to_numpy(float), equal_nan=True, atol=1e-9):
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


def main(search: bool = False):
    t0 = time.perf_counter()
    print("1. Data: load, scope, clean (Task 1)")
    players = data.load_players()
    scoped = data.select_scope(players)
    clean = data.clean(scoped)
    print(f"   {len(players):,} players -> {len(scoped):,} active with a value -> {clean.shape[1]} clean columns")

    print("2. Features (Task 2)")
    table = features.build_table(clean, data.load_appearances())
    print(f"   table {table.shape}: {len(C.FEATURES)} features, has match data {table['has_recent_games'].mean():.1%}")

    print("3. Split: rebuild and prove it is the frozen Task 2 split")
    tr, te = data.split(table)
    saved_tr, saved_te = data.load_frozen_split()
    ok = same_frame(tr, saved_tr) and same_frame(te, saved_te)
    print(f"   train {len(tr):,} / test {len(te):,}; test fingerprint matches; identical to saved CSVs: {ok}")
    if not ok:
        raise SystemExit("rebuilt split differs from data/processed/task2_*.csv")

    print("4. Train (Task 3): 5-fold CV on train only")
    train.main(search=search)

    print("5. Final test (frozen, single use)")
    evaluate.main()
    print(f"\nDone in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", action="store_true")
    main(**vars(ap.parse_args()))
