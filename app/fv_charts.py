"""Apache ECharts options for the "Fair value check" page (plain dicts, no Streamlit, so they can be tested).

Color jobs (one meaning per hue on this page):
  verdict  below = blue, within = gray, above = red (diverging around "in line"), always with a text label
  model    violet: the model value, its 80% range and the reasons behind it
  market   neutral ink-gray: Transfermarkt's own value history
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import fair_value as FV

# Dark-surface steps, validated with the dataviz validator on the #111111 card surface (dark mode).
SURFACE = "#111111"                                # card background: 2 px rings around marks use it
MODEL = "#a855f7"
MODEL_BAND = "rgba(168, 85, 247, 0.24)"
MARKET = "#a1a1aa"
NEUTRAL = "#71717a"
# Text in charts: the flag font first so league flags draw on Windows too (see app/league_flags.py).
FONT = "'Twemoji Country Flags', Barlow, sans-serif"
_GRID = {"left": 8, "right": 24, "top": 40, "bottom": 8, "containLabel": True}
_LEGEND = {"top": 0, "left": 0, "icon": "roundRect", "itemWidth": 10, "itemHeight": 10}
_SPLIT = {"lineStyle": {"opacity": 0.5}}
_TEXT = {"fontFamily": FONT}


def _log_bounds(values, pad: float = 1.8) -> tuple[float, float]:
    v = np.asarray([x for x in values if x is not None and not pd.isna(x) and x > 0], dtype=float)
    lo, hi = v.min() / pad, v.max() * pad
    return float(10 ** np.floor(np.log10(lo))), float(10 ** np.ceil(np.log10(hi)))


# --------------------------------------------------------------------------- the range rail (player view)
RAIL_MARKET, RAIL_MODEL = "Transfermarkt", "Model range"


def range_rail(row: pd.Series) -> dict[str, Any]:
    """Two lanes on one log euro axis: the model's 80% range with its estimate, and Transfermarkt's value
    (with last year's value and an arrow showing how it moved). Dashed lines carry the range across both lanes,
    so the question "is the pin inside the lines?" reads at a glance."""
    v = FV.VERDICTS[row["verdict"]]
    lo, hi, model, tm = (float(row[c]) for c in ("low_eur", "high_eur", "model_value_eur", "tm_value_eur"))
    prev = row.get("value_year_ago_eur")
    has_prev = prev is not None and not pd.isna(prev) and prev > 0
    xmin, xmax = _log_bounds([lo, hi, model, tm, prev if has_prev else None])
    lanes = [RAIL_MARKET, RAIL_MODEL]   # category axis runs bottom-up: model lane on top
    series: list[dict[str, Any]] = [
        {   # the 80% band, drawn as a thick line, plus dashed edges across both lanes
            "name": "80% range", "type": "lines", "coordinateSystem": "cartesian2d", "silent": True,
            "lineStyle": {"width": 26, "opacity": 1, "color": MODEL_BAND, "cap": "round"},
            "data": [{"coords": [[lo, RAIL_MODEL], [hi, RAIL_MODEL]]}],
            "markLine": {"silent": True, "symbol": ["none", "none"],
                         "lineStyle": {"color": MODEL, "type": "dashed", "opacity": 0.55, "width": 1},
                         "label": {"show": False},
                         "data": [{"name": f"low {FV.fmt_eur(lo)}", "xAxis": lo},
                                  {"name": f"high {FV.fmt_eur(hi)}", "xAxis": hi}]},
        },
        {
            "name": "Model value", "type": "scatter", "symbol": "rect", "symbolSize": [4, 34],
            "itemStyle": {"color": MODEL}, "z": 5,
            "label": {"show": True, "position": "top", "distance": 4, "fontWeight": 600,
                      "formatter": f"Model {FV.fmt_eur(model)}"},
            "data": [[model, RAIL_MODEL]],
        },
        {
            "name": "Transfermarkt value", "type": "scatter", "symbol": "pin", "symbolSize": 34,
            "itemStyle": {"color": v.hex, "borderColor": SURFACE, "borderWidth": 2}, "z": 6,
            "label": {"show": True, "position": "right", "distance": 10, "fontWeight": 600,
                      "formatter": f"Transfermarkt {FV.fmt_eur(tm)}"},
            "data": [[tm, RAIL_MARKET]],
        },
    ]
    if has_prev:
        series += [
            {"name": "Move since a year earlier", "type": "lines", "coordinateSystem": "cartesian2d", "silent": True,
             "symbol": ["none", "arrow"], "symbolSize": 8, "z": 3,
             "lineStyle": {"color": MARKET, "width": 1.5, "type": "dotted", "opacity": 0.9},
             "data": [{"coords": [[float(prev), RAIL_MARKET], [tm, RAIL_MARKET]]}]},
            {"name": "A year earlier", "type": "scatter", "symbol": "emptyCircle", "symbolSize": 11, "z": 4,
             "itemStyle": {"color": MARKET, "borderWidth": 2},
             "label": {"show": True, "position": "bottom", "distance": 6, "fontSize": 11,
                       "formatter": f"a year earlier {FV.fmt_eur(prev)}"},
             "data": [[float(prev), RAIL_MARKET]]},
        ]
    return {
        "textStyle": _TEXT,
        "animationDuration": 600,
        "grid": {"left": 8, "right": 120, "top": 24, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "item", "valueFormatter": "euro"},
        "xAxis": {"type": "log", "min": xmin, "max": xmax, "axisLabel": {"formatter": "compact"},
                  "splitLine": _SPLIT},
        "yAxis": {"type": "category", "data": lanes, "axisTick": {"show": False},
                  "axisLine": {"show": False}, "axisLabel": {"fontWeight": 600}},
        "series": series,
    }


# --------------------------------------------------------------------------- market scatter
def market_scatter(p: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Log-log scatter: model value (x) vs Transfermarkt value (y), one series per verdict.

    Returns the option and the source frame, so a selection (series name + row positions among that verdict's
    rows) can be mapped back to a player with ``selected_player``."""
    src = pd.DataFrame({
        "model": p["model_value_eur"].to_numpy(), "transfermarkt": p["tm_value_eur"].to_numpy(),
        "player": p["name"].to_numpy(), "club": p["club"].to_numpy(),
        "gap": (p["gap_pct"] / 100).round(3).to_numpy(), "verdict": p["verdict"].to_numpy(),
        "player_id": p["player_id"].to_numpy(),
    })
    lo, hi = _log_bounds(np.r_[src["model"], src["transfermarkt"]], pad=1.2) if len(src) else (1e4, 2e8)
    datasets: list[dict[str, Any]] = [{"source": src}]
    series: list[dict[str, Any]] = []
    for k in FV.VERDICT_ORDER:
        v = FV.VERDICTS[k]
        datasets.append({"transform": {"type": "filter", "config": {"dimension": "verdict", "=": k}}})
        series.append({
            "name": v.label, "type": "scatter", "datasetIndex": len(datasets) - 1,
            "symbolSize": 5 if k == "within" else 7, "selectedMode": "single",
            "itemStyle": {"color": v.hex, "opacity": 0.7 if k == "within" else 0.85},
            "emphasis": {"focus": "series", "itemStyle": {"opacity": 1, "borderColor": SURFACE, "borderWidth": 1}},
            "select": {"itemStyle": {"borderColor": SURFACE, "borderWidth": 2, "opacity": 1}},
            "encode": {"x": "model", "y": "transfermarkt", "tooltip": ["player", "club", "transfermarkt", "model"]},
            "z": 2 if k == "within" else 3,
        })
    series.append({   # the "in line" diagonal: Transfermarkt = model
        "name": "Transfermarkt = model", "type": "line", "silent": True, "showSymbol": False, "z": 1,
        "lineStyle": {"color": NEUTRAL, "type": "dashed", "width": 1}, "tooltip": {"show": False},
        "data": [[lo, lo], [hi, hi]],
    })
    option = {
        "textStyle": _TEXT,
        "dataset": datasets,
        "legend": {**_LEGEND, "data": [FV.VERDICTS[k].label for k in FV.VERDICT_ORDER]},
        "grid": {**_GRID, "top": 36},
        "tooltip": {"trigger": "item", "valueFormatter": "euro"},
        "xAxis": {"type": "log", "min": lo, "max": hi, "name": "Model value", "nameLocation": "middle",
                  "nameGap": 28, "axisLabel": {"formatter": "compact"}, "splitLine": _SPLIT},
        "yAxis": {"type": "log", "min": lo, "max": hi, "name": "Transfermarkt value", "nameLocation": "middle",
                  "nameGap": 44, "axisLabel": {"formatter": "compact"}, "splitLine": _SPLIT},
        "dataZoom": [{"type": "inside", "xAxisIndex": 0}, {"type": "inside", "yAxisIndex": 0}],
        "series": series,
    }
    return option, src


def selected_player(event_selected: list[dict], src: pd.DataFrame) -> int | None:
    """Map an ECharts selection on ``market_scatter`` back to a player id."""
    label_to_key = {FV.VERDICTS[k].label: k for k in FV.VERDICT_ORDER}
    for group in event_selected or []:
        k = label_to_key.get(group.get("series_name"))
        idx = group.get("data_indices") or []
        if k is not None and idx:
            rows = src[src["verdict"] == k]
            if idx[0] < len(rows):
                return int(rows.iloc[idx[0]]["player_id"])
    return None


# --------------------------------------------------------------------------- leagues
def league_bars(table: pd.DataFrame) -> dict[str, Any]:
    """100% stacked bars per league: share below / within / above the range. Click a league to filter on it."""
    src = table[["league", "below", "within", "above"]].iloc[::-1].reset_index(drop=True)   # biggest league on top
    series = []
    for k in FV.VERDICT_ORDER:
        v = FV.VERDICTS[k]
        series.append({"name": v.label, "type": "bar", "stack": "share", "barWidth": 14, "selectedMode": "single",
                       "itemStyle": {"color": v.hex, "opacity": 0.95,
                                     "borderColor": "transparent", "borderWidth": 1},
                       "encode": {"y": "league", "x": k}})
    return {
        "textStyle": _TEXT,
        "dataset": {"source": src},
        "legend": {**_LEGEND, "data": [FV.VERDICTS[k].label for k in FV.VERDICT_ORDER]},
        "grid": {**_GRID, "top": 30, "right": 16},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "percent"},
        "xAxis": {"type": "value", "max": 1, "axisLabel": {"formatter": "percent"}, "splitLine": _SPLIT},
        "yAxis": {"type": "category", "axisTick": {"show": False}},
        "series": series,
    }


def league_height(n: int) -> int:
    return 70 + 22 * max(n, 1)


# --------------------------------------------------------------------------- reasons
def reason_bars(r: pd.DataFrame) -> dict[str, Any]:
    """Horizontal bars of each reason's push on the log scale, labelled as a multiplier (×1.45 = +45%)."""
    rows = r.iloc[::-1]
    names = [f"{lab}: {val}" for lab, val in zip(rows["label"], rows["shown"])]
    # per-item label text: JSON-only options cannot run a formatter function
    data = [{"value": round(float(p), 4), "label": {"position": "right" if p > 0 else "left", "formatter": eff},
             "itemStyle": {"color": MODEL, "opacity": 0.9 if p > 0 else 0.45}}
            for p, eff in zip(rows["push"], rows["effect"])]
    span = float(np.abs(r["push"]).max()) if len(r) else 1.0
    return {
        "textStyle": _TEXT,
        "grid": {"left": 8, "right": 8, "top": 8, "bottom": 8, "containLabel": True},
        "tooltip": {"show": False},
        "xAxis": {"type": "value", "min": -span * 1.4, "max": span * 1.4, "axisLabel": {"show": False},
                  "splitLine": {"show": False}},
        "yAxis": {"type": "category", "data": names, "axisTick": {"show": False}},
        "series": [{"type": "bar", "barWidth": 14, "data": data, "label": {"show": True, "fontWeight": 600},
                    "markLine": {"silent": True, "symbol": ["none", "none"], "label": {"show": False},
                                 "lineStyle": {"color": NEUTRAL, "type": "solid"}, "data": [{"xAxis": 0}]}}],
    }


def reason_height(n: int) -> int:
    return 30 + 38 * max(n, 1)


# --------------------------------------------------------------------------- value history
def history_chart(h: pd.DataFrame, row: pd.Series) -> dict[str, Any]:
    """Transfermarkt's valuations over time (step line), the date the model's value history stops, and the
    model's 2026 value with its 80% range."""
    src = h[["date", "value_eur"]].rename(columns={"value_eur": "Transfermarkt"}).sort_values("date")
    ref = FV.REF_DATE.strftime("%Y-%m-%d")
    lo, hi = _log_bounds(list(src["Transfermarkt"]) + [row["low_eur"], row["high_eur"]], pad=1.4)
    start = min(src["date"].min(), FV.DATA_CUTOFF - pd.Timedelta(days=200)) if len(src) else FV.DATA_CUTOFF
    return {
        "textStyle": _TEXT,
        "dataset": {"source": src.reset_index(drop=True)},
        "legend": {**_LEGEND, "data": ["Transfermarkt", "Model value 2026", "80% range 2026"]},
        "grid": {**_GRID, "top": 36, "right": 30},
        "tooltip": {"trigger": "axis", "valueFormatter": "euro"},
        "xAxis": {"type": "time", "min": start.strftime("%Y-%m-%d"), "max": "2026-09-30",
                  "splitLine": {"show": False}},
        "yAxis": {"type": "log", "min": lo, "max": hi, "axisLabel": {"formatter": "compact"}, "splitLine": _SPLIT},
        "series": [
            {"name": "Transfermarkt", "type": "line", "step": "end", "showSymbol": True, "symbolSize": 5,
             "lineStyle": {"width": 2, "color": MARKET}, "itemStyle": {"color": MARKET},
             "encode": {"x": "date", "y": "Transfermarkt"},
             "markLine": {"silent": True, "symbol": ["none", "none"],
                          "lineStyle": {"color": NEUTRAL, "type": "dashed"},
                          "label": {"position": "insideEndTop", "fontSize": 11, "formatter": "{b}"},
                          "data": [{"name": "model's value history ends", "xAxis": FV.DATA_CUTOFF.strftime("%Y-%m-%d")}]}},
            {"name": "80% range 2026", "type": "lines", "coordinateSystem": "cartesian2d", "silent": True,
             "lineStyle": {"width": 12, "opacity": 1, "color": MODEL_BAND, "cap": "round"},
             "data": [{"coords": [[ref, float(row["low_eur"])], [ref, float(row["high_eur"])]]}],
             "itemStyle": {"color": MODEL_BAND}},
            {"name": "Model value 2026", "type": "scatter", "symbol": "rect", "symbolSize": [22, 4], "z": 5,
             "itemStyle": {"color": MODEL}, "data": [[ref, float(row["model_value_eur"])]]},
        ],
    }


# --------------------------------------------------------------------------- honesty
def error_bars(results: dict, comparison: pd.DataFrame) -> dict[str, Any]:
    """Typical (median) % error: the old model, copying last year's value, and this model on validation and test."""
    val = comparison.set_index("model")
    src = pd.DataFrame({
        "method": ["Old model (iteration 1)", "Copy last year's value", "This model, 2024-25 checks",
                   "This model, 2026 test"],
        "typical error": [0.464, results["copy last year: median APE %"] / 100,
                          val.loc["LightGBM tuned", "median APE (%)"] / 100, results["median APE %"] / 100],
    })
    src["typical error"] = src["typical error"].round(3)          # labels read 46.4%, 33.3%, ...
    colors = [NEUTRAL, NEUTRAL, MODEL_BAND.replace("0.24", "0.55"), MODEL]
    return {
        "textStyle": _TEXT,
        "dataset": {"source": src},
        "grid": {"left": 8, "right": 48, "top": 8, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "percent"},
        "xAxis": {"type": "value", "axisLabel": {"formatter": "percent"}, "splitLine": _SPLIT},
        "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}},
        "series": [{"type": "bar", "barWidth": 16, "encode": {"y": "method", "x": "typical error"},
                    "colorBy": "data", "color": colors,
                    "label": {"show": True, "position": "right", "formatter": "percent", "fontWeight": 600}}],
    }


def coverage_bars(by_league: pd.DataFrame, league_names: dict[str, str]) -> dict[str, Any]:
    """Dot plot: share of 2026 players inside their 80% range, per league (leagues with >= 200 players), with the
    75-85% target band."""
    src = by_league.assign(league=by_league["league_id"].map(lambda c: league_names.get(c, c)),
                           inside=by_league["coverage_pct"] / 100).sort_values("inside")
    src = src[["league", "inside", "players"]].reset_index(drop=True)
    return {
        "textStyle": _TEXT,
        "dataset": {"source": src},
        "grid": {"left": 8, "right": 30, "top": 24, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "percent"},
        "xAxis": {"type": "value", "min": 0.5, "max": 1, "axisLabel": {"formatter": "percent"}, "splitLine": _SPLIT},
        "yAxis": {"type": "category", "axisTick": {"show": False}, "splitLine": {"show": True, "lineStyle": {"opacity": 0.35}}},
        # dots, not bars: the axis starts at 50%, and a bar must start at zero
        "series": [{"name": "Inside the range", "type": "scatter", "symbolSize": 10, "itemStyle": {"color": MODEL},
                    "encode": {"y": "league", "x": "inside", "tooltip": ["inside", "players"]},
                    "markArea": {"silent": True, "itemStyle": {"color": "rgba(154,154,154,0.16)"},
                                 "label": {"position": "top", "fontSize": 11},
                                 "data": [[{"name": "target zone 75–85%", "xAxis": 0.75}, {"xAxis": 0.85}]]},
                    "markLine": {"silent": True, "symbol": ["none", "none"],
                                 "lineStyle": {"color": NEUTRAL, "type": "dashed"}, "label": {"show": False},
                                 "data": [{"xAxis": 0.8}]}}],
    }


# --------------------------------------------------------------------------- value predictor
HYPO = "#d28e05"                                   # hypothetical estimate (amber: "not a real value")
HYPO_BAND = "rgba(210, 142, 5, 0.24)"


def estimate_rail(lanes: list[dict[str, Any]], market: float | None = None) -> dict[str, Any]:
    """Estimates with their 80% ranges on one log euro axis, one lane each (top lane first), plus an optional
    Transfermarkt pin. Each lane: {"name", "value", "low", "high", "hypothetical": bool}."""
    vals = [v for ln in lanes for v in (ln["value"], ln["low"], ln["high"])] + ([market] if market else [])
    xmin, xmax = _log_bounds(vals)
    names = ([RAIL_MARKET] if market else []) + [ln["name"] for ln in reversed(lanes)]   # category axis: bottom-up
    series: list[dict[str, Any]] = []
    for ln in lanes:
        color, band = (HYPO, HYPO_BAND) if ln.get("hypothetical") else (MODEL, MODEL_BAND)
        series += [
            {"name": f"{ln['name']} 80% range", "type": "lines", "coordinateSystem": "cartesian2d", "silent": True,
             "lineStyle": {"width": 22, "opacity": 1, "color": band, "cap": "round"},
             "data": [{"coords": [[float(ln["low"]), ln["name"]], [float(ln["high"]), ln["name"]]]}]},
            {"name": ln["name"], "type": "scatter", "symbol": "rect", "symbolSize": [4, 30], "z": 5,
             "itemStyle": {"color": color},
             "label": {"show": True, "position": "top", "distance": 4, "fontWeight": 600,
                       "formatter": f"{FV.fmt_eur(ln['value'])}  ({FV.fmt_eur(ln['low'])} – {FV.fmt_eur(ln['high'])})"},
             "data": [[float(ln["value"]), ln["name"]]]},
        ]
    if market:
        series.append({"name": "Transfermarkt value", "type": "scatter", "symbol": "pin", "symbolSize": 30, "z": 6,
                       "itemStyle": {"color": MARKET, "borderColor": SURFACE, "borderWidth": 2},
                       "label": {"show": True, "position": "right", "distance": 8, "fontWeight": 600,
                                 "formatter": f"Transfermarkt {FV.fmt_eur(market)}"},
                       "data": [[float(market), RAIL_MARKET]]})
    return {
        "textStyle": _TEXT,
        "animationDuration": 400,
        "grid": {"left": 8, "right": 130, "top": 28, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "item", "valueFormatter": "euro"},
        "xAxis": {"type": "log", "min": xmin, "max": xmax, "axisLabel": {"formatter": "compact"}, "splitLine": _SPLIT},
        "yAxis": {"type": "category", "data": names, "axisTick": {"show": False}, "axisLine": {"show": False},
                  "axisLabel": {"fontWeight": 600}},
        "series": series,
    }


def estimate_height(n_lanes: int, market: bool) -> int:
    return 70 + 62 * (n_lanes + int(market))
