"""Tests for app/predictor.py.  Run from the repo root:  python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import predictor as P  # noqa: E402


@pytest.fixture(scope="module")
def art():
    return P.load_artifacts()


@pytest.fixture(scope="module")
def players():
    return P.load_players()


@pytest.fixture
def good():
    return {"age": 24.0, "height_in_cm": 183.0, "international_caps": 10.0, "international_goals": 2.0,
            "contract_months_left": 36.0, "games": 35.0, "minutes": 2800.0, "goals": 12.0, "assists": 6.0,
            "yellow": 4.0, "red": 0.0, "position": "Attack", "sub_position": "Centre-Forward", "foot": "right",
            "league_id": "GB1", "country_of_citizenship": "England", "caps_unknown": False, "contract_unknown": False}


def test_rebuilt_features_match_task2(art, players):
    """Inputs -> build_features must reproduce the stored Task 2 features exactly (same rules as the notebook)."""
    sample = players.sample(300, random_state=0)
    for _, p in sample.iterrows():
        rebuilt = P.build_features(P.inputs_from_player(p), art.features).iloc[0]
        stored = p[art.features]
        for f in art.features:
            a, b = rebuilt[f], stored[f]
            if isinstance(b, str):
                assert a == b, f
            else:
                assert (pd.isna(a) and pd.isna(b)) or np.isclose(float(a), float(b), atol=1e-6), (p["name"], f, a, b)


def test_prediction_equals_pipeline_and_range_holds(art, players):
    X = players.loc[players.index[:20], art.features]
    for i in range(len(X)):
        res = P.predict(art, X.iloc[[i]])
        assert np.isclose(res["log"], art.pipeline.predict(X.iloc[[i]])[0])
        assert res["low"] < res["value"] < res["high"]
        assert np.isclose(np.log1p(res["high"]) - np.log1p(res["value"]), art.interval["q_log"])


def test_shap_adds_up(art, good):
    X = P.build_features(good, art.features)
    base, pushes = P.Explainer(art).explain(X)
    assert list(pushes.index) == art.features
    assert np.isclose(base + pushes.sum(), P.predict(art, X)["log"], atol=1e-6)


def test_valid_input_passes(art, good):
    errors, _ = P.validate(good, art.schema)
    assert errors == []


@pytest.mark.parametrize("change, message", [
    ({"age": 70.0}, "between"),
    ({"games": 0.0, "minutes": 0.0, "goals": 3.0}, "Goals must be 0"),
    ({"games": 0.0}, "Minutes played must be 0"),
    ({"minutes": 9000.0}, "between"),
    ({"games": 2.0, "minutes": 300.0}, "impossible"),
    ({"red": 4.0, "games": 2.0, "minutes": 180.0}, "cards"),
    ({"international_caps": 0.0, "international_goals": 3.0}, "need at least one cap"),
    ({"sub_position": "Goalkeeper"}, "does not belong"),
    ({"league_id": "XX9"}, "not a known"),
    ({"position": None}, "required"),
])
def test_invalid_inputs_are_rejected(art, good, change, message):
    errors, _ = P.validate({**good, **change}, art.schema)
    assert any(message in e for e in errors), errors


def test_warnings_for_weak_cases(art, good):
    _, warns = P.validate({**good, "games": 0.0, "minutes": 0.0, "goals": 0.0, "assists": 0.0, "yellow": 0.0,
                           "league_id": "UNKNOWN", "country_of_citizenship": art.schema["categories"]
                           ["country_of_citizenship"]["rare"][0]}, art.schema)
    text = " ".join(warns)
    assert "No matches" in text and "Other" in text and "other" in text


def test_unknown_contract_and_caps(art, good):
    X = P.build_features({**good, "contract_unknown": True, "caps_unknown": True,
                          "international_caps": 0.0, "international_goals": 0.0}, art.features).iloc[0]
    assert np.isnan(X["contract_months_left"]) and X["has_contract_info"] == 0 and X["contract_expiring_12m"] == 0
    assert X["caps_missing"] == 1 and X["international_caps"] == 0
    assert np.isfinite(P.predict(art, P.build_features({**good, "contract_unknown": True}, art.features))["value"])


def test_more_minutes_and_longer_contract_raise_value(art, good):
    """Sanity: directions match the SHAP findings of Task 4."""
    v = lambda **kw: P.predict(art, P.build_features({**good, **kw}, art.features))["value"]
    assert v(games=35.0, minutes=3000.0) > v(games=5.0, minutes=300.0, goals=1.0, assists=0.0)
    assert v(contract_months_left=48.0) > v(contract_months_left=2.0)
    assert v(age=27.0) > v(age=36.0)
