"""Loading, Task 1 cleaning and the frozen train/test split."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import config as C

sys.path.insert(0, str(C.STATE))
import guard  # noqa: E402  (ml_pipeline/guard.py: test-set fingerprint and one-time lock)


def load_players() -> pd.DataFrame:
    return pd.read_csv(C.DATA / "players.csv")


def load_appearances() -> pd.DataFrame:
    """One row per player per match. Large and git-ignored: see README 'Get the large tables'."""
    path = C.DATA / "appearances.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; download it as described in the README")
    return pd.read_csv(path, parse_dates=["date"],
                       usecols=["player_id", "date", "goals", "assists", "minutes_played", "yellow_cards", "red_cards"])


def select_scope(players: pd.DataFrame) -> pd.DataFrame:
    """Active players (last season 2025) that have a market value: 50,149 -> 18,404 rows."""
    keep = (players["last_season"] == C.ACTIVE_SEASON) & players[C.TARGET_RAW].notna()
    return players[keep].copy()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Task 1 cleaning. Only fills that need no learning; median fills wait for the train split."""
    out = df.rename(columns={"current_club_domestic_competition_id": "league_id"})
    out["caps_missing"] = out["international_caps"].isna().astype(int)
    out[["international_caps", "international_goals"]] = out[["international_caps", "international_goals"]].fillna(0)
    out["no_league"] = out["league_id"].isna().astype(int)
    out["league_id"] = out["league_id"].fillna("UNKNOWN")
    out["foot"] = out["foot"].fillna("unknown")
    out["position"] = out["position"].replace("Missing", "Unknown")
    out["sub_position"] = out["sub_position"].fillna("Unknown")
    out.loc[out["height_in_cm"] < C.MIN_HEIGHT_CM, "height_in_cm"] = np.nan
    out["date_of_birth"] = pd.to_datetime(out["date_of_birth"])
    out["contract_expiration_date"] = pd.to_datetime(out["contract_expiration_date"])
    return out.drop(columns=C.DROP_COLS)


def split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recreate the train/test split made once in Task 2 (guard.split, random, seed 42) WITHOUT re-freezing it.

    guard.split writes a new state file (and would reset the one-time test lock), so it must never run again.
    This function repeats the same permutation and then proves it is the same split by comparing the
    test-set fingerprint with the one frozen in ml_pipeline/.guard_state.json.
    """
    df = table.drop_duplicates().reset_index(drop=True)
    n = len(df)
    n_test = int(round(n * C.TEST_SIZE))
    perm = np.random.default_rng(C.RANDOM_STATE).permutation(n)
    train = df.iloc[np.sort(perm[n_test:])].reset_index(drop=True)
    test = df.iloc[np.sort(perm[:n_test])].reset_index(drop=True)

    state = json.loads((C.STATE / guard.STATE_FILE).read_text())
    if guard._fingerprint(test) != state["test_fingerprint"]:
        raise guard.TestSetTampered("rebuilt test set differs from the one frozen in Task 2")
    guard.check_no_overlap(train, test)
    return train, test


def load_frozen_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The saved Task 2 split (fast path, no appearances.csv needed)."""
    return pd.read_csv(C.PROCESSED / "task2_train.csv"), pd.read_csv(C.PROCESSED / "task2_test.csv")
