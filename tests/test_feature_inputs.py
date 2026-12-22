"""Tests for src/feature_inputs.py: a new player's features must follow the training pipeline's rules."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src import features_v3 as F  # noqa: E402
from src import feature_inputs as FI  # noqa: E402


@pytest.fixture(scope="module")
def test_rows():
    return pd.read_csv(C.PROCESSED / "it3_test.csv.gz")


def _from_row(r: pd.Series) -> FI.NewPlayer:
    """Re-enter a 2026 test player's totals as a person would type them."""
    has_val = bool(r["has_prev_value"])
    return FI.NewPlayer(
        age=r["age"], position=r["position"], league_id=r["league_id"], sub_position=r["sub_position"],
        foot=r["foot"], country=r["country_of_citizenship"], height_cm=r["height_in_cm"],
        has_match_data=True, games=r["games"], minutes=r["minutes"], goals=r["goals"], assists=r["assists"],
        yellow=r["yellow"], min_domestic_league=r["min12_domestic_league"], min_domestic_cup=r["min12_domestic_cup"],
        min_international_cup=r["min12_international_cup"], min_national_team=r["min12_national_team_competition"],
        min_other=r["min12_other"], games_y2=r["games_y2"], minutes_y2=r["minutes_y2"], goals_y2=r["goals_y2"],
        assists_y2=r["assists_y2"], career_games=r["career_games"], career_minutes=r["career_minutes"],
        career_years=r["career_years"], has_value_history=has_val,
        last_value_eur=np.expm1(r["prev_log_value"]) if has_val else None,
        last_value_date=FI.VALUE_CUT - pd.Timedelta(days=r["prev_days_old"]) if has_val else None,
        peak_value_eur=np.expm1(r["prev_peak_log_value"]) if has_val else None,
        n_valuations=int(r["prev_n_valuations"]) if has_val else None,
        value_year_before_eur=np.expm1(r["prev_log_value_1y_before"])
        if has_val and pd.notna(r["prev_log_value_1y_before"]) else None)


DERIVED = ["age", "games", "minutes", "goals_per90", "assists_per90", "minutes_share", "prev_log_value",
           "prev_days_old", "prev_peak_log_value", "prev_n_valuations", "prev_log_value_1y_before", "prev_trend_1y",
           "has_prev_value", "no_league", "min12_domestic_league", "career_years"]


def test_rebuilds_training_features_from_totals(test_rows):
    """Parity: totals of 500 real 2026 rows -> the same derived features the pipeline computed from raw tables."""
    rows = test_rows[(test_rows["games"] > 0)].sample(400, random_state=1)
    rows = pd.concat([rows, test_rows[test_rows["has_prev_value"] == 0].head(50),
                      test_rows[test_rows["no_league"] == 1].head(50)])
    for _, r in rows.iterrows():
        if r["games"] == 0:
            continue
        row, _ = FI.build_row(_from_row(r))
        for c in DERIVED:
            a, b = row.iloc[0][c], r[c]
            assert (pd.isna(a) and pd.isna(b)) or np.isclose(float(a), float(b), atol=1e-6), (r["player_id"], c, a, b)


def test_club_table_matches_snapshot(test_rows):
    """Club results are taken from the snapshot; teammates' value is the club mean of past values."""
    t = FI.club_table()
    assert t[["club", "league_id"]].duplicated().sum() == 0
    names = pd.read_csv(C.MODELS / "fv_players.csv.gz", usecols=["player_id", "club"])
    d = test_rows.merge(names, on="player_id").merge(t, on=["club", "league_id"], suffixes=("", "_tbl"))
    same = np.isclose(d["club_ppg"], d["club_ppg_tbl"]) | (d["club_ppg"].isna() & d["club_ppg_tbl"].isna())
    assert same.mean() > 0.99                                   # a few club names are shared by two clubs
    # teammates: the table's club mean is close to each member's training value (self is excluded in training)
    both = d["teammates_mean_log_value_1y"].notna() & d["teammates_mean_log_value_1y_tbl"].notna()
    diff = (d.loc[both, "teammates_mean_log_value_1y"] - d.loc[both, "teammates_mean_log_value_1y_tbl"]).abs()
    assert diff.median() < 0.05


def test_required_inputs_have_no_default():
    for missing in ("age", "position", "league_id"):
        p = FI.NewPlayer(age=24, position="Attack", league_id="GB1")
        setattr(p, missing, None)
        with pytest.raises(FI.InputError):
            FI.build_row(p)


def test_missing_optional_inputs_follow_training_conventions_and_are_reported():
    row, notes = FI.build_row(FI.NewPlayer(age=24, position="Attack", league_id="GB1"))
    r = row.iloc[0]
    assert list(row.columns) == F.FEATURES
    assert r["games"] == 0 and r["career_minutes"] == 0 and r["min12_other"] == 0     # no match data -> 0
    assert pd.isna(r["prev_log_value"]) and r["has_prev_value"] == 0 and r["prev_n_valuations"] == 0
    assert pd.isna(r["club_ppg"]) and r["has_club_results"] == 0 and pd.isna(r["teammates_mean_log_value_1y"])
    assert pd.isna(r["height_in_cm"])
    assert r["sub_position"] == "Unknown" and r["foot"] == "unknown" and r["country_of_citizenship"] == "Unknown"
    text = " ".join(notes)
    for word in ("No match data", "No value history", "Club not listed", "Height not given", "Foot not given"):
        assert word in text


def test_value_newer_than_cutoff_is_refused():
    p = FI.NewPlayer(age=24, position="Attack", league_id="GB1", has_value_history=True, last_value_eur=5e6,
                     last_value_date="2026-01-01", peak_value_eur=5e6, n_valuations=3)
    with pytest.raises(FI.InputError, match="2025-06-12"):
        FI.build_row(p)


@pytest.mark.parametrize("change,msg", [
    ({"games": 3, "minutes": 2000}, "impossible"),
    ({"career_games": 1}, "Career games"),
    ({"min_domestic_league": 100}, "add up"),
])
def test_impossible_match_inputs_are_refused(change, msg):
    base = dict(age=24, position="Attack", league_id="GB1", has_match_data=True, games=30, minutes=2400, goals=10,
                assists=5, yellow=2, games_y2=25, minutes_y2=2000, career_games=150, career_minutes=11000,
                career_years=6)
    with pytest.raises(FI.InputError, match=msg):
        FI.build_row(FI.NewPlayer(**{**base, **change}))


def test_club_must_belong_to_league():
    club = FI.clubs_in("GB1")[0]
    row, _ = FI.build_row(FI.NewPlayer(age=24, position="Attack", league_id="GB1", club=club))
    assert row.iloc[0]["has_club_results"] == 1 and row.iloc[0]["teammates_n_valued"] > 0
    with pytest.raises(FI.InputError):
        FI.build_row(FI.NewPlayer(age=24, position="Attack", league_id="ES1", club=club))


def test_rates_below_270_minutes_are_zero():
    row, notes = FI.build_row(FI.NewPlayer(age=20, position="Attack", league_id="GB1", has_match_data=True, games=5,
                                           minutes=200, goals=2, career_games=5, career_minutes=200, career_years=1))
    assert row.iloc[0]["goals_per90"] == 0 and any("270" in n for n in notes)


def test_whatif_without_edits_is_identical(test_rows):
    base = test_rows.iloc[42]
    row, _ = FI.whatif_row(base, {})
    for c in F.FEATURES:
        a, b = row.iloc[0][c], base[c]
        assert (pd.isna(a) and pd.isna(b)) or a == b or np.isclose(float(a), float(b)), c


def test_whatif_recomputes_dependent_features(test_rows):
    base = test_rows[(test_rows["games"] >= 10) & (test_rows["min12_international_cup"] == 0)].iloc[0]
    before = base.copy()
    row, notes = FI.whatif_row(base, {"games": base["games"] + 5, "minutes": base["minutes"] + 450,
                                      "goals": base["goals"] + 3})
    r = row.iloc[0]
    assert r["goals_per90"] == pytest.approx((base["goals"] + 3) / (base["minutes"] + 450) * 90)
    assert r["minutes_share"] == pytest.approx(min((base["minutes"] + 450) / ((base["games"] + 5) * 90), 1))
    assert r["career_games"] == base["career_games"] + 5 and r["career_minutes"] == base["career_minutes"] + 450
    assert r["min12_domestic_league"] == base["min12_domestic_league"] + 450
    assert r["prev_log_value"] == base["prev_log_value"] or pd.isna(base["prev_log_value"])
    assert base.equals(before)                                      # the saved record is not changed


def test_whatif_refuses_unknown_or_impossible_edits(test_rows):
    base = test_rows.iloc[0]
    with pytest.raises(FI.InputError):
        FI.whatif_row(base, {"prev_log_value": 20})
    with pytest.raises(FI.InputError):
        FI.whatif_row(base, {"games": 1, "minutes": 500})
    with pytest.raises(FI.InputError):
        FI.whatif_row(base, {"age": 60})


def test_whatif_large_minute_cut_scales_other_competitions(test_rows):
    base = test_rows[(test_rows["min12_domestic_cup"] > 0) & (test_rows["min12_domestic_league"] > 500)].iloc[0]
    new_min = base["min12_domestic_cup"] / 2 + base["min12_international_cup"]
    row, notes = FI.whatif_row(base, {"minutes": new_min})
    r = row.iloc[0]
    comp = ["min12_domestic_league", "min12_domestic_cup", "min12_international_cup",
            "min12_national_team_competition", "min12_other"]
    assert r["min12_domestic_league"] == 0 and np.isclose(sum(r[c] for c in comp), new_min)
    assert (r[comp] >= 0).all() and any("scaled down" in n for n in notes)
    with pytest.raises(FI.InputError):
        FI.whatif_row(base, {"minutes": 10, "min12_international_cup": 100})
