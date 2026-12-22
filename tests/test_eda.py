"""The EDA extras: scripts/build_eda_report.py, its saved numbers, and the Data explorer page's helpers."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
import eda_view as EV  # noqa: E402

S, DOTS = EV.load_summary(), EV.load_dots()
GROUPS = [g["name"] for g in S["pca"]["clusters"]]


@pytest.fixture(scope="module")
def dev():
    return pd.read_csv(ROOT / "data" / "processed" / "it3_dev.csv.gz")


def test_saved_shapes_match_the_development_data(dev):
    assert S["rows"] == len(dev)
    for c in S["columns"]:
        x = (np.expm1(dev["log_value"]) if c["column"] == EV.TARGET else dev[c["column"]]).dropna()
        if c["constant"]:
            assert x.nunique() == 1
            continue
        assert c["transforms"]["raw"]["skew"] == pytest.approx(x.skew(), abs=1e-3)
        assert c["transforms"]["raw"]["kurtosis"] == pytest.approx(x.kurt(), abs=1e-3)
        assert all(sum(h["counts"]) == len(x) for h in c["histograms"].values())


def test_log_makes_the_target_nearly_symmetric():
    t = EV.usable_columns(S)[EV.TARGET]["transforms"]
    assert t["raw"]["skew"] > 5 and abs(t["log1p"]["skew"]) < 1


def test_no_2026_data(dev):
    assert dev["ref_date"].max() < "2026"
    assert S["years"] == [2022, 2025]
    d25 = dev[dev["ref_date"].str.startswith("2025")].set_index("player_id")["log_value"]
    assert np.allclose(np.log1p(DOTS[EV.TARGET]), d25.loc[DOTS["player_id"]], atol=1e-3)
    assert "it3_test" not in (ROOT / "scripts" / "build_eda_report.py").read_text(encoding="utf-8")


def test_pca_and_groups_are_consistent():
    p = S["pca"]
    assert sum(p["explained"]) == pytest.approx(1, abs=1e-3)
    assert p["explained"] == sorted(p["explained"], reverse=True)
    assert sum(g["players"] for g in p["clusters"]) == p["players"]
    assert p["silhouette"][str(p["k"])] == max(p["silhouette"].values())
    assert len(p["clusters"]) == p["k"] <= len(EV.GROUP_COLORS)
    assert EV.TARGET not in p["columns"] and "log_value" not in p["columns"]


def test_charts_are_plain_json():
    cols = [EV.TARGET, "age", "games"]
    pair = EV.pairplot(DOTS, cols, GROUPS)
    assert len(pair["grid"]) == 9 and len(pair["series"]) == 3 + 6 * len(GROUPS)
    some = EV.usable_columns(S)["goals"]["histograms"]["log1p"]
    for option in (pair, EV.pca_scatter(DOTS, S["pca"]), EV.loading_bars(S["pca"]), EV.silhouette_line(S["pca"]),
                   EV.linear_bars(S), EV.histogram(some, "#fff", "Goals")):
        json.dumps(option, allow_nan=False)


def test_report_is_self_contained():
    html = EV.REPORT.read_text(encoding="utf-8")
    assert html.count('src="data:image/png;base64,') == 4
    assert "http://" not in html and "https://" not in html
