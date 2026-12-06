"""Tests for the "Fair value check" page logic and chart options (app/fair_value.py, app/fv_charts.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import fair_value as FV  # noqa: E402
import fv_charts as FC  # noqa: E402


@pytest.fixture(scope="module")
def players():
    return FV.load_players()


@pytest.fixture(scope="module")
def names():
    return FV.load_league_names()


def test_players_table_is_consistent(players):
    assert players["player_id"].is_unique and len(players) == 19364
    assert (players["low_eur"] <= players["model_value_eur"]).all()
    assert (players["model_value_eur"] <= players["high_eur"]).all()
    below = players["tm_value_eur"] < players["low_eur"]
    above = players["tm_value_eur"] > players["high_eur"]
    assert (players.loc[below, "verdict"] == "below").all() and (players.loc[above, "verdict"] == "above").all()
    assert (players.loc[~below & ~above, "verdict"] == "within").all()
    # same coverage as the one-time 2026 test reported
    reported = json.loads((FV.MODELS / "it3_test_results.json").read_text())["80% range coverage %"]
    assert (players["verdict"] == "within").mean() * 100 == pytest.approx(reported, abs=0.15)


def test_every_league_has_a_name(players, names):
    assert set(players["league_id"]) <= set(names)


def test_filters_empty_lists_mean_all(players):
    f = FV.Filters([], [], [], (0, 99), (0, 1e10))
    assert len(FV.apply_filters(players, f)) == len(players)
    f = FV.Filters(["GB1"], ["Attack"], ["below"], (18, 25), (1e6, 1e8))
    out = FV.apply_filters(players, f)
    assert len(out) > 0
    assert (out["league_id"] == "GB1").all() and (out["position"] == "Attack").all()
    assert (out["verdict"] == "below").all() and out["age"].between(18, 25).all()


def test_kpis_and_league_table(players, names):
    k = FV.kpis(players)
    assert k["players"] == len(players) and sum(k["share"].values()) == pytest.approx(1)
    t = FV.league_table(players, names)
    assert t["players"].sum() == len(players)
    assert np.allclose(t[["below", "within", "above"]].sum(axis=1), 1)
    assert FV.kpis(players.iloc[0:0])["players"] == 0
    assert FV.league_table(players.iloc[0:0], names).empty


def test_ranked_boards(players):
    b = FV.ranked(players, "below", 10)
    a = FV.ranked(players, "above", 10)
    assert (b["verdict"] == "below").all() and b["outside"].is_monotonic_decreasing
    assert (a["verdict"] == "above").all() and a["outside"].is_monotonic_decreasing
    for t in (a, b):
        assert (t["outside"] > 1).all()
        assert (np.maximum(t["tm_value_eur"], t["model_value_eur"]) >= FV.BOARD_MIN_EUR).all()
    assert (FV.outside_factor(players[players["verdict"] == "within"]) == 1).all()


def test_search_ignores_case_and_accents(players):
    row = players[players["name"].str.contains("é", na=False)].iloc[0]
    plain = FV._fold(row["name"])
    hits = FV.search(players, plain.upper())
    assert row["player_id"] in hits["player_id"].to_numpy()
    assert FV.search(players, "   ").empty


def test_reasons_are_plain_words(players, names):
    reasons = FV.load_reasons()
    pid = int(players.sort_values("tm_value_eur").iloc[-1]["player_id"])
    r = FV.reasons_for(reasons, pid, names)
    assert 1 <= len(r) <= 6
    assert r["text"].str.contains("raises|lowers").all()
    assert set(r["feature"]) <= set(FV.FEATURES)
    assert not r["shown"].str.contains("nan").any()


@pytest.mark.parametrize("feature,value,expected", [
    ("prev_log_value", np.log1p(2_500_000), "€2.5M"), ("prev_trend_1y", np.log(1.5), "+50%"),
    ("minutes_share", 0.42, "42%"), ("has_prev_value", 1.0, "yes"), ("league_id", "GB1", "Premier League (England)"),
    ("age", None, "unknown"),
])
def test_show_value(feature, value, expected, names):
    assert FV.show_value(feature, value, names) == expected


def test_fmt_and_story(players):
    assert FV.fmt_eur(1_300_000) == "€1.3M" and FV.fmt_eur(45_000) == "€45K"
    assert FV.fmt_eur(180_000_000) == "€180M" and FV.fmt_eur(None) == "–"
    assert FV.fmt_eur(1_000_000) == "€1M" and FV.fmt_eur(10_000_000) == "€10M" and FV.fmt_eur(98_300_000) == "€98M"
    for k in FV.VERDICT_ORDER:
        row = players[players["verdict"] == k].iloc[0]
        assert FV.VERDICTS[k].label.lower() in FV.player_story(row) or k == "within"


def test_chart_options_are_json_safe(players, names):
    """ECharts options must be JSON-only (no callables); dataframes go in dataset.source."""
    def check(opt):
        def walk(o):
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            else:
                assert not callable(o)
        walk(opt)

    row = players.iloc[0]
    check(FC.range_rail(row))
    scatter, src = FC.market_scatter(players)
    check(scatter)
    check(FC.league_bars(FV.league_table(players, names)))
    reasons = FV.reasons_for(FV.load_reasons(), int(row["player_id"]), names)
    check(FC.reason_bars(reasons))
    hist = FV.load_history()
    check(FC.history_chart(hist[hist["player_id"] == row["player_id"]], row))
    h = FV.load_honesty()
    check(FC.error_bars(h["results"], h["comparison"]))
    check(FC.coverage_bars(h["by_league"], names))


def test_scatter_selection_maps_back_to_player(players):
    _, src = FC.market_scatter(players)
    rows = src[src["verdict"] == "above"]
    sel = [{"series_name": FV.VERDICTS["above"].label, "data_indices": [3]}]
    assert FC.selected_player(sel, src) == int(rows.iloc[3]["player_id"])
    assert FC.selected_player([], src) is None


def test_rail_without_history(players):
    row = players[players["has_history"] == 0].iloc[0]
    names_ = [s["name"] for s in FC.range_rail(row)["series"]]
    assert "A year earlier" not in names_
