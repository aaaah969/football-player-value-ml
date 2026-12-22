"""Tests for src/predictor.py: the reloaded model must reproduce the one-time 2026 scoring exactly.

These tests only re-read saved files; nothing is fitted and the locked test is not scored again (no metric is
computed, and ml_pipeline/iteration3/.guard_state.json is never touched).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src import features_v3 as F  # noqa: E402
from src import predictor as P  # noqa: E402


@pytest.fixture(scope="module")
def test_rows():
    return pd.read_csv(C.PROCESSED / "it3_test.csv.gz")


@pytest.fixture(scope="module")
def saved():
    return pd.read_csv(C.MODELS / "it3_test_predictions.csv")


def test_reproduces_saved_2026_predictions_and_ranges(test_rows, saved):
    out = P.predict(test_rows)
    assert (test_rows["player_id"].to_numpy() == saved["player_id"].to_numpy()).all()
    assert np.allclose(out["pred_log"], saved["pred_log"], atol=1e-9)
    assert np.allclose(out["lo_log"], saved["lo_log"], atol=1e-9)
    assert np.allclose(out["hi_log"], saved["hi_log"], atol=1e-9)
    assert (out["player_type"].to_numpy() == saved["player_type"].to_numpy()).all()
    assert (out["low_eur"] <= out["value_eur"]).all() and (out["value_eur"] <= out["high_eur"]).all()


def test_guard_state_untouched():
    state = json.loads((ROOT / "ml_pipeline" / "iteration3" / ".guard_state.json").read_text())
    assert state["test_touches"] == 1


def test_shap_sums_to_prediction(test_rows):
    rows = test_rows.sample(50, random_state=0)
    shap, base = P.explain(rows)
    assert list(shap.columns) == F.FEATURES
    assert np.allclose(shap.sum(axis=1) + base, P.predict(rows)["pred_log"], atol=1e-9)
    base_saved = json.loads((C.MODELS / "fv_base.json").read_text())["base_log_value"]
    assert base == pytest.approx(base_saved, abs=1e-6)


def test_top_reasons_match_saved_reasons(test_rows):
    saved_r = pd.read_csv(C.MODELS / "fv_reasons.csv.gz")
    pid = int(test_rows.iloc[123]["player_id"])
    mine = P.top_reasons(test_rows.iloc[[123]])
    theirs = saved_r[saved_r["player_id"] == pid].sort_values("rank")
    assert mine["feature"].tolist() == theirs["feature"].tolist()
    assert np.allclose(mine["push"], theirs["push"], atol=1e-4)


def test_unseen_category_becomes_missing_and_is_reported(test_rows):
    row = test_rows.iloc[[0]].copy()
    row["country_of_citizenship"] = "Atlantis"
    X, check = P.to_model_frame(row)
    assert pd.isna(X["country_of_citizenship"].iloc[0])
    assert check.unseen == {"country_of_citizenship": ["Atlantis"]}
    assert not check.ok and "not seen in training" in check.messages()[0]
    # missing category -> "Unknown" (a real training level for countries)
    row["country_of_citizenship"] = None
    X, check = P.to_model_frame(row)
    assert X["country_of_citizenship"].iloc[0] == "Unknown" and check.ok


def test_out_of_range_numbers_are_reported(test_rows):
    row = test_rows.iloc[[0]].copy()
    row["prev_log_value"] = np.log1p(5e8)          # far above the largest past value seen in training
    _, check = P.to_model_frame(row)
    assert "prev_log_value" in check.out_of_range
    assert "outside the training range" in check.messages()[0]


def test_missing_column_is_an_error(test_rows):
    with pytest.raises(KeyError):
        P.to_model_frame(test_rows.drop(columns=["age"]).head(1))


def test_bounds_come_from_model_header():
    b = P.load().bounds
    assert set(b) <= set(F.NUM_COLS + F.BIN_COLS)
    assert b["age"][0] < 17 and b["age"][1] > 45
    assert b["height_in_cm"] == (155.0, 210.0)
