"""Leakage tests for the iteration-3 snapshot features (src/features_v3.py). Small synthetic tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features_v3 as F  # noqa: E402

REF = F.ref_date(2025)                      # 2025-06-12


def _val():
    return pd.DataFrame({
        "player_id": [1, 1, 1, 1, 2, 2, 3],
        "date": pd.to_datetime(["2023-06-01", "2024-06-01", "2025-03-01", "2025-09-01",   # p1: last one is AFTER R
                                "2024-01-01", "2025-06-12",                                # p2: label exactly on R
                                "2024-03-01"]),                                            # p3: not valued in window
        "market_value_in_eur": [1e6, 2e6, 3e6, 9e9, 5e5, 7e5, 4e5],
        "current_club_id": [10, 10, 10, 99, 10, 20, 10],
        "player_club_domestic_competition_id": ["GB1", "GB1", "GB1", "ES1", "GB1", "IT1", "GB1"],
    })


def test_population_and_label_use_only_window_up_to_ref():
    pop = F.snapshot_population(_val(), REF)
    assert set(pop.index) == {1, 2}                                   # p3 has no value in (R-365, R]
    assert pop.loc[1, "market_value_in_eur"] == 3e6                   # the 2025-09 value (9e9) is never the label
    assert pop.loc[1, "current_club_id"] == 10 and pop.loc[1, "league_id"] == "GB1"   # club of the label record
    assert pop.loc[2, "league_id"] == "IT1" and pop["label_date"].max() <= REF


def test_snapshot_inputs_respect_cutoffs():
    players = pd.DataFrame({"player_id": [1, 2, 3], "name": ["a", "b", "c"],
                            "date_of_birth": ["2000-06-12", "1990-01-01", "1995-01-01"], "height_in_cm": [180, 120, 175],
                            "position": ["Attack", "Missing", "Defender"], "sub_position": [None, None, None],
                            "foot": [None, "left", "right"], "country_of_citizenship": ["X", "Y", None],
                            "international_caps": [50, 0, 3], "contract_expiration_date": ["2030-06-30", None, None]})
    apps = pd.DataFrame({"game_id": [1, 2], "player_id": [1, 1], "date": pd.to_datetime(["2025-01-01", "2025-06-13"]),
                         "goals": [1, 5], "assists": [0, 0], "minutes_played": [90, 90],
                         "yellow_cards": [0, 0], "red_cards": [0, 0]})
    games = pd.DataFrame({"game_id": [1, 2], "date": pd.to_datetime(["2025-01-01", "2025-06-13"]),
                          "competition_type": ["domestic_league"] * 2, "home_club_id": [10, 10], "away_club_id": [30, 30],
                          "home_club_goals": [1, 1], "away_club_goals": [0, 0],
                          "home_club_position": [1, 1], "away_club_position": [5, 5]})
    snap, audit = F.build_snapshot(2025, players, _val(), apps, games)
    s = snap.set_index("player_id")
    assert s.loc[1, "games"] == 1 and s.loc[1, "goals"] == 1          # the match after R is ignored
    assert np.isclose(s.loc[1, "age"], 25.0, atol=0.01)
    assert np.isclose(s.loc[1, "prev_log_value"], np.log1p(2e6))      # value dated <= R - 365 (2024-06-12)
    assert np.isnan(s.loc[2, "height_in_cm"]) and s.loc[2, "position"] == "Unknown"
    assert np.isclose(s.loc[1, "log_value"], np.log1p(3e6))
    assert audit.max_valuation_date_used <= audit.value_cut and audit.max_match_date_used <= audit.ref
    # p1's teammate at club 10 in this snapshot is nobody (p2 is at club 20) -> missing, not 0
    assert np.isnan(s.loc[1, "teammates_mean_log_value_1y"])


def test_no_banned_or_future_only_columns():
    assert F.BANNED.isdisjoint(F.FEATURES)
    assert len(F.FEATURES) == len(set(F.FEATURES))
