"""Leakage tests for the iteration-2 features (src/features_v2.py).

Small synthetic tables: fast, no large CSV needed. Each test plants a "future" row that must be ignored.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features_v2 as F  # noqa: E402

REF = pd.Timestamp("2026-06-12")
CUT = REF - pd.Timedelta(days=365)
IDS = pd.Index([1, 2, 3], name="player_id")


def _val():
    return pd.DataFrame({
        "player_id": [1, 1, 1, 2, 2, 3],
        "date": pd.to_datetime(["2024-01-01", "2025-06-12", "2026-06-12",   # player 1: last one = target date
                                "2025-06-13", "2026-01-01",                 # player 2: only values after the cut
                                "2023-01-01"]),
        "market_value_in_eur": [1e6, 2e6, 9e9, 5e6, 7e6, 3e5],
    })


def test_value_history_ignores_values_after_cut():
    audit = F.Audit(ref=str(REF.date()), value_cut=str(CUT.date()))
    out = F.value_history(_val(), IDS, REF, audit)
    assert np.isclose(out.loc[1, "prev_log_value"], np.log1p(2e6))         # 2025-06-12 is allowed (= cut)
    assert np.isclose(out.loc[1, "prev_peak_log_value"], np.log1p(2e6))    # the 9e9 future value never used
    assert out.loc[2, "has_prev_value"] == 0 and np.isnan(out.loc[2, "prev_log_value"])
    assert audit.max_valuation_date_used <= audit.value_cut


def test_teammates_value_excludes_self_and_future():
    players = pd.DataFrame({"player_id": [1, 2, 3], "current_club_id": [10, 10, 20]})
    games = pd.DataFrame(columns=["game_id", "date", "competition_type", "home_club_id", "away_club_id",
                                  "home_club_goals", "away_club_goals", "home_club_position", "away_club_position"])
    games["date"] = pd.to_datetime(games["date"])
    audit = F.Audit(ref=str(REF.date()), value_cut=str(CUT.date()))
    out = F.club_strength(games, players, _val(), IDS, REF, audit)
    # player 1's teammate is player 2, who has no value dated <= cut -> missing, not 0
    assert np.isnan(out.loc[1, "teammates_mean_log_value_1y"])
    # player 2's teammate is player 1 (last allowed value 2e6), not player 2's own value
    assert np.isclose(out.loc[2, "teammates_mean_log_value_1y"], np.log1p(2e6))
    # player 3 is alone at club 20 -> missing
    assert np.isnan(out.loc[3, "teammates_mean_log_value_1y"])


def test_form_history_ignores_matches_after_ref():
    apps = pd.DataFrame({"game_id": [1, 2], "player_id": [1, 1],
                         "date": pd.to_datetime(["2025-01-01", "2026-06-13"]),
                         "goals": [1, 5], "assists": [0, 0], "minutes_played": [90, 90],
                         "yellow_cards": [0, 0], "red_cards": [0, 0]})
    audit = F.Audit(ref=str(REF.date()), value_cut=str(CUT.date()))
    out = F.form_history(apps, IDS, REF, audit)
    assert out.loc[1, "career_games"] == 1 and audit.max_match_date_used <= audit.ref


def test_feature_list_has_no_forbidden_columns():
    banned = {"highest_market_value_in_eur", "total_market_value", "market_value_in_eur", "log_value"}
    assert banned.isdisjoint(F.FEATURES)
    assert len(F.FEATURES) == len(set(F.FEATURES)) == 48
