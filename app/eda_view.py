"""Logic and chart options behind the "Data explorer" page (plain dicts, no Streamlit, so they can be tested).

Everything is read from two files written by scripts/build_eda_report.py from the 2022-2025 development data:
  models/eda_summary.json          skewness, kurtosis, histograms, PCA and cluster numbers (all players)
  models/eda_players_2025.csv.gz   1,500 random players of the 2025 snapshot (the dots)
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import fair_value as FV
from fv_charts import _GRID, _LEGEND, _SPLIT, _TEXT, MARKET, MODEL, NEUTRAL

REPORT = FV.ROOT / "report" / "eda_report.html"
# Group colors: purple, teal, amber. All pairs pass the color-blindness check on the #111111 card surface.
GROUP_COLORS = ["#A855F7", "#00A888", "#D28E05"]
TARGET = "market_value_eur"
PAIR_LABELS = {TARGET: "Market value", "age": "Age", "games": "Games", "goals": "Goals",
               "career_minutes": "Career minutes", "prev_log_value": "Last known value"}
PAIR_LOG = {TARGET, "games", "goals", "career_minutes"}          # drawn as log(1 + x)
ALREADY_LOG = {"prev_log_value"}


def load_summary() -> dict[str, Any]:
    return json.loads((FV.MODELS / "eda_summary.json").read_text(encoding="utf-8"))


def load_dots() -> pd.DataFrame:
    return pd.read_csv(FV.MODELS / "eda_players_2025.csv.gz")


def usable_columns(summary: dict) -> dict[str, dict]:
    """Columns with more than one value, most skewed first (the target leads)."""
    cols = [c for c in summary["columns"] if not c["constant"]]
    cols.sort(key=lambda c: (c["column"] != TARGET, -abs(c["transforms"]["raw"]["skew"])))
    return {c["column"]: c for c in cols}


def shape_words(skew: float) -> str:
    side = "right" if skew > 0 else "left"
    if abs(skew) <= 0.5:
        return "roughly symmetric"
    return f"{'strongly' if abs(skew) > 1 else 'moderately'} skewed to the {side}"


def shape_table(summary: dict) -> pd.DataFrame:
    names = summary["transform_names"]
    return pd.DataFrame([{
        "Column": c["label"], "Skewness": c["transforms"]["raw"]["skew"],
        "Kurtosis": c["transforms"]["raw"]["kurtosis"],
        **{f"Skew, {names[k]}": c["transforms"].get(k, {}).get("skew") for k in ("sqrt", "log1p", "yeo_johnson")},
        "Closest to 0": names[c["best"]], "Zeros": c["zero_pct"] / 100, "Missing": c["missing_pct"] / 100,
    } for c in usable_columns(summary).values()]).round(3)


# --------------------------------------------------------------------------- charts
def histogram(h: dict, color: str, name: str) -> dict[str, Any]:
    mid = [(a + b) / 2 for a, b in zip(h["edges"], h["edges"][1:])]
    return {
        "textStyle": _TEXT, "animationDuration": 400, "grid": {**_GRID, "top": 12, "bottom": 28},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "xAxis": {"type": "category", "data": [f"{m:,.0f}" if abs(m) >= 100 else f"{m:.2f}" for m in mid], "name": name,
                  "nameLocation": "middle", "nameGap": 28, "axisTick": {"show": False}, "axisLabel": {"interval": 9}},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}, "splitLine": _SPLIT},
        "series": [{"name": "Player rows", "type": "bar", "barCategoryGap": "8%", "data": h["counts"],
                    "itemStyle": {"color": color, "borderRadius": [2, 2, 0, 0]}}],
    }


def linear_bars(summary: dict) -> dict[str, Any]:
    rows = summary["linear_check"]
    best = min(r["median_error_pct"] for r in rows)
    return {
        "textStyle": _TEXT, "grid": {"left": 8, "right": 56, "top": 8, "bottom": 8, "containLabel": True},
        "tooltip": {"show": False},
        "xAxis": {"type": "value", "axisLabel": {"show": False}, "splitLine": {"show": False}},
        "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}, "data": [r["setup"] for r in rows]},
        "series": [{"type": "bar", "barWidth": 16, "data": [
            {"value": r["median_error_pct"], "itemStyle": {"color": MODEL if r["median_error_pct"] == best else NEUTRAL,
                                                           "borderRadius": [0, 4, 4, 0]},
             "label": {"show": True, "position": "right", "fontWeight": 600,
                       "formatter": f"{r['median_error_pct']:.0f}%"}} for r in rows]}],
    }


def pair_label(col: str) -> str:
    return PAIR_LABELS[col] + (" (log)" if col in PAIR_LOG | ALREADY_LOG else "")


def pair_height(n: int) -> int:
    return 70 + 165 * n


def pairplot(dots: pd.DataFrame, cols: list[str], groups: list[str]) -> dict[str, Any]:
    """Every pair of the chosen columns as a small scatter, each column's histogram on the diagonal."""
    n = len(cols)
    v = pd.DataFrame({c: np.log1p(dots[c]) if c in PAIR_LOG else dots[c] for c in cols}).round(3)
    lim = {c: (float(np.floor(v[c].min())), float(np.ceil(v[c].max()))) for c in cols}
    left, top, right, bottom, gap = 5.0, 7.0, 1.0, 6.0, 1.2                                     # % of the chart
    w, h = (100 - left - right - gap * (n - 1)) / n, (100 - top - bottom - gap * (n - 1)) / n
    grids, xs, ys, series = [], [], [], []
    for i, y in enumerate(cols):
        for j, x in enumerate(cols):
            k = i * n + j
            grids.append({"left": f"{left + j * (w + gap):.2f}%", "top": f"{top + i * (h + gap):.2f}%",
                          "width": f"{w:.2f}%", "height": f"{h:.2f}%", "show": True, "borderColor": "#262626"})
            quiet = {"axisLabel": {"show": False}, "axisTick": {"show": False}, "splitLine": {"show": False},
                     "axisLine": {"show": False}, "nameLocation": "middle", "nameGap": 12}
            xs.append({**quiet, "type": "value", "gridIndex": k, "min": lim[x][0], "max": lim[x][1],
                       "name": pair_label(x) if i == n - 1 else ""})
            ys.append({**quiet, "type": "value", "gridIndex": k,
                       **({} if i == j else {"min": lim[y][0], "max": lim[y][1]}),
                       "name": pair_label(y) if j == 0 else ""})
            if i == j:
                # bars on a value axis get hairline widths, so the diagonal uses named bins
                counts, edges = np.histogram(v[x].dropna(), bins=20, range=lim[x])
                xs[-1] = {**quiet, "type": "category", "gridIndex": k, "name": xs[-1]["name"],
                          "data": [f"{m:.2f}" for m in (edges[:-1] + edges[1:]) / 2]}
                series.append({"name": pair_label(x), "type": "bar", "xAxisIndex": k, "yAxisIndex": k, "silent": True,
                               "barCategoryGap": "10%", "itemStyle": {"color": MARKET, "opacity": 0.75},
                               "tooltip": {"show": False},
                               "data": counts.tolist()})
                continue
            for g, name in enumerate(groups):
                m = (dots["cluster"] == g) & v[x].notna() & v[y].notna()
                series.append({"name": name, "type": "scatter", "xAxisIndex": k, "yAxisIndex": k, "symbolSize": 4,
                               "itemStyle": {"color": GROUP_COLORS[g], "opacity": 0.55}, "z": 5 - g,
                               "data": [{"name": nm, "value": [a, b]} for nm, a, b in
                                        zip(dots.loc[m, "name"], v.loc[m, x].tolist(), v.loc[m, y].tolist())]})
    return {"textStyle": _TEXT, "animation": False, "legend": {**_LEGEND, "data": groups},
            "tooltip": {"trigger": "item", "formatter": "{b}"}, "grid": grids, "xAxis": xs, "yAxis": ys, "series": series}


def pca_scatter(dots: pd.DataFrame, pca: dict) -> dict[str, Any]:
    e = pca["explained"]
    axis = {"type": "value", "nameLocation": "middle", "splitLine": _SPLIT, "scale": True}
    series = []
    for g in pca["clusters"]:
        d = dots[dots["cluster"] == g["cluster"]]
        series.append({"name": g["name"], "type": "scatter", "symbolSize": 7, "z": 5 - g["cluster"],
                       "itemStyle": {"color": GROUP_COLORS[g["cluster"]], "opacity": 0.65},
                       "data": [{"name": f"{n}, {FV.fmt_eur(v)}", "value": [a, b]} for n, v, a, b in
                                zip(d["name"], d[TARGET], d["pc1"].tolist(), d["pc2"].tolist())]})
    return {"textStyle": _TEXT, "legend": {**_LEGEND, "data": [g["name"] for g in pca["clusters"]]},
            "grid": {**_GRID, "top": 36, "bottom": 28, "left": 28}, "tooltip": {"trigger": "item", "formatter": "{b}"},
            "xAxis": {**axis, "name": f"PC1, {e[0]:.0%} of the variance", "nameGap": 28},
            "yAxis": {**axis, "name": f"PC2, {e[1]:.0%} of the variance", "nameGap": 30}, "series": series}


def loading_bars(pca: dict) -> dict[str, Any]:
    rows = pca["loadings"][::-1]
    return {"textStyle": _TEXT, "legend": {**_LEGEND, "data": ["PC1", "PC2"]}, "grid": {**_GRID, "top": 32, "right": 16},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "xAxis": {"type": "value", "splitLine": _SPLIT},
            "yAxis": {"type": "category", "data": [r["label"] for r in rows], "axisTick": {"show": False},
                      "axisLine": {"onZero": False}},
            "series": [{"name": n, "type": "bar", "barWidth": 8, "barGap": "25%", "itemStyle": {"color": c},
                        "data": [r[k] for r in rows]}
                       for n, k, c in (("PC2", "pc2", GROUP_COLORS[1]), ("PC1", "pc1", GROUP_COLORS[0]))]}


def silhouette_line(pca: dict) -> dict[str, Any]:
    sil, k = pca["silhouette"], str(pca["k"])
    return {"textStyle": _TEXT, "grid": {**_GRID, "top": 28, "bottom": 28}, "tooltip": {"trigger": "axis"},
            "xAxis": {"type": "category", "data": list(sil), "name": "Number of groups", "nameLocation": "middle",
                      "nameGap": 28, "axisTick": {"show": False}},
            "yAxis": {"type": "value", "min": 0, "splitLine": _SPLIT},
            "series": [{"name": "Silhouette score", "type": "line", "lineStyle": {"width": 2, "color": MARKET},
                        "itemStyle": {"color": MARKET}, "data": [
                            {"value": v, "symbolSize": 13, "itemStyle": {"color": MODEL},
                             "label": {"show": True, "position": "top", "fontWeight": 600, "formatter": f"{v:.2f}"}}
                            if i == k else {"value": v, "symbolSize": 7} for i, v in sil.items()]}]}
