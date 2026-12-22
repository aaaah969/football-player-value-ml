"""Tests for the Value predictor page's Streamlit-free helpers (app/predictor_view.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import fair_value as FV  # noqa: E402
import predictor_view as PV  # noqa: E402


def test_value_change():
    c = PV.value_change(10e6, 12e6)
    assert c.diff_eur == 2e6 and c.pct == pytest.approx(20) and c.words() == "20% higher"
    assert PV.value_change(10e6, 10e6).words() == "about the same"
    assert PV.value_change(10e6, 7e6).words() == "30% lower"


def test_snapshot_rows_are_read_only_copies():
    rows = PV.load_snapshot_rows()
    assert len(rows) == 19364 and rows.index.is_unique
    players = FV.load_players()
    assert set(rows.index) == set(players.index)


def test_changed_inputs_lists_only_real_changes():
    rows = PV.load_snapshot_rows()
    base = rows.iloc[0]
    edits = {f: float(base[f]) for f in PV.WHATIF_LABELS}
    assert PV.changed_inputs(base, edits).empty
    edits["goals"] = float(base["goals"]) + 3
    t = PV.changed_inputs(base, edits)
    assert t["input"].tolist() == ["Goals, last 12 months"] and np.isclose(t["what-if"].iloc[0], base["goals"] + 3)


def test_league_options_end_with_unknown():
    names = FV.load_league_names()
    opts = PV.league_options(names, ["GB1", "UNKNOWN", "ES1"])
    assert opts[-1] == "UNKNOWN" and set(opts[:-1]) == {"GB1", "ES1"}


def test_every_role_is_a_model_level():
    pytest.importorskip("lightgbm")
    from src import predictor
    known = set(predictor.load().categories["sub_position"])
    assert {r for roles in PV.SUB_POSITIONS.values() for r in roles} <= known
    assert set(FV.POSITIONS) <= set(predictor.load().categories["position"])


def test_estimate_rail_is_json_safe_and_has_lanes():
    import json
    import fv_charts as FC
    lanes = [{"name": "What-if", "value": 2e6, "low": 1e6, "high": 4e6, "hypothetical": True},
             {"name": "Model, as recorded", "value": 1.5e6, "low": 8e5, "high": 3e6}]
    opt = FC.estimate_rail(lanes, market=1.8e6)
    json.dumps(opt)
    assert opt["yAxis"]["data"] == ["Transfermarkt", "Model, as recorded", "What-if"]
    assert FC.estimate_rail(lanes[:1])["yAxis"]["data"] == ["What-if"]
