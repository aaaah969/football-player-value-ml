"""80% ranges for iteration 3: residual quantiles per league x player type, with shrinkage.

A range is (lo, hi) on the log scale, added to the prediction. It is set from past validation errors
(actual - predicted) and applied to a later year. Small or noisy cells are pulled toward their
player-type range: weight = n / (n + k).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Q = (0.10, 0.90)


def player_type(has_prev_value, age) -> np.ndarray:
    return np.select([np.asarray(has_prev_value) == 0, np.asarray(age) <= 21], ["no history", "age <= 21"], "rest")


def fit_range(res, seg, league, k: float = 0.0, min_cell: int = 60, cells: bool = True) -> dict:
    """k = 0 -> plain cell quantiles (cells with < min_cell rows use the type); k > 0 -> shrink every cell."""
    d = pd.DataFrame({"r": np.asarray(res), "seg": np.asarray(seg), "lg": np.asarray(league).astype(str)})
    glob = np.quantile(d["r"], Q).tolist()
    segq = {s: np.quantile(g["r"], Q).tolist() for s, g in d.groupby("seg")}
    cellq = {}
    if cells:
        for (lg, s), g in d.groupby(["lg", "seg"]):
            n = len(g)
            if k == 0 and n < min_cell:
                continue
            q = np.quantile(g["r"], Q)
            w = 1.0 if k == 0 else n / (n + k)
            cellq[f"{lg}|{s}"] = (w * q + (1 - w) * np.asarray(segq[s])).tolist()
    return {"global": glob, "segment": segq, "cell": cellq, "k": k, "min_cell": min_cell}


def apply_range(tbl: dict, seg, league) -> tuple[np.ndarray, np.ndarray]:
    seg, league = np.asarray(seg), np.asarray(league).astype(str)
    lo, hi = np.full(len(seg), tbl["global"][0]), np.full(len(seg), tbl["global"][1])
    for i, (s, lg) in enumerate(zip(seg, league)):
        q = tbl["cell"].get(f"{lg}|{s}") or tbl["segment"].get(s)
        if q:
            lo[i], hi[i] = q
    return lo, hi
