"""Score feature rows with the saved iteration-3 model: value, 80% range and SHAP explanation.

One place turns a table of the 41 features (src/features_v3.FEATURES) into the model's input, so the app, the
scripts and the tests all feed LightGBM the same way the final test did (ml_pipeline/iteration3/it3_06_final_test.py):

  - columns in FEATURES order, numbers as float;
  - categories: missing -> "Unknown", then any value the model never saw -> missing (explicitly, before building the
    Categorical, because pandas will refuse unknown values in a future version), with the model's own category lists;
  - 80% range: spread model (models/it3_spread.txt) x residual quantiles per league x player type
    (ml_pipeline/iteration3/it3_range_final.json, src/ranges_v3.py).

Nothing here fits, re-scores the locked 2026 test, or writes any file. Needs LightGBM (the app imports it lazily).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import features_v3 as F
from . import ranges_v3 as R

MODEL_FILE = C.MODELS / "it3_lightgbm.txt"
SPREAD_FILE = C.MODELS / "it3_spread.txt"
RANGE_FILE = C.ROOT / "ml_pipeline" / "iteration3" / "it3_range_final.json"
SPREAD_FLOOR = 0.05                      # same floor as it3_06_final_test.py


@dataclass
class Artifacts:
    booster: object
    spread: object
    range_table: dict
    categories: dict[str, list[str]]
    bounds: dict[str, tuple[float, float]]     # numeric feature -> (training min, training max)


def _numeric_bounds(model_file: Path) -> dict[str, tuple[float, float]]:
    """Training min/max per numeric feature, read from the model file header (no tree parsing)."""
    names, infos = None, None
    with open(model_file, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("feature_names="):
                names = line.strip().split("=", 1)[1].split(" ")
            elif line.startswith("feature_infos="):
                infos = line.strip().split("=", 1)[1].split(" ")
            elif line.startswith("Tree="):
                break
    if names is None or infos is None:
        raise ValueError(f"{model_file} has no feature_names / feature_infos header")
    out = {}
    for n, info in zip(names, infos):
        m = re.fullmatch(r"\[(-?[\d.eE+-]+):(-?[\d.eE+-]+)\]", info)
        if m:
            out[n] = (float(m.group(1)), float(m.group(2)))
    return out


@lru_cache(maxsize=1)
def load() -> Artifacts:
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(MODEL_FILE))
    if list(booster.feature_name()) != F.FEATURES:
        raise ValueError("the saved model's features do not match src/features_v3.FEATURES")
    spread = lgb.Booster(model_file=str(SPREAD_FILE))
    categories = dict(zip(F.CATS, booster.pandas_categorical))
    return Artifacts(booster=booster, spread=spread, range_table=json.loads(RANGE_FILE.read_text()),
                     categories=categories, bounds=_numeric_bounds(MODEL_FILE))


# --------------------------------------------------------------------------- input frame
@dataclass
class InputCheck:
    unseen: dict[str, list[str]] = field(default_factory=dict)            # feature -> values the model never saw
    out_of_range: dict[str, list[float]] = field(default_factory=dict)    # feature -> values outside training min/max

    @property
    def ok(self) -> bool:
        return not self.unseen and not self.out_of_range

    def messages(self, labels: dict[str, str] | None = None) -> list[str]:
        labels = labels or {}
        art = load()
        msgs = [f"{labels.get(f, f)}: '{', '.join(v)}' was not seen in training, so the model treats it as unknown."
                for f, v in self.unseen.items()]
        for f, vals in self.out_of_range.items():
            lo, hi = art.bounds[f]
            msgs.append(f"{labels.get(f, f)}: {', '.join(f'{v:g}' for v in vals)} is outside the training range "
                        f"({lo:g} to {hi:g}); the model cannot extrapolate and answers as for the nearest edge.")
        return msgs


def to_model_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, InputCheck]:
    """The 41 features in model order and dtypes, plus a report of unseen categories and out-of-range numbers."""
    missing = [c for c in F.FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"missing feature columns: {missing}")
    art = load()
    check = InputCheck()
    X = pd.DataFrame(index=df.index)
    for c in F.FEATURES:
        if c in F.CATS:
            known = art.categories[c]
            s = df[c].astype(object).where(df[c].notna(), "Unknown").astype(str)
            unseen = sorted(set(s[~s.isin(known)]))
            if unseen:
                check.unseen[c] = unseen
            X[c] = pd.Categorical(s.where(s.isin(known)), categories=known)
        else:
            x = pd.to_numeric(df[c], errors="coerce").astype(float)
            X[c] = x
            if c in art.bounds:
                lo, hi = art.bounds[c]
                bad = x[(x < lo) | (x > hi)]
                if len(bad):
                    check.out_of_range[c] = sorted(set(bad.round(4).tolist()))
    return X, check


# --------------------------------------------------------------------------- prediction
def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Model value and 80% range for every row of ``df`` (raw feature values, as in data/processed/it3_*.csv.gz)."""
    art = load()
    X, _ = to_model_frame(df)
    pred = art.booster.predict(X)
    spread = np.clip(art.spread.predict(X.assign(pred=pred)), SPREAD_FLOOR, None)
    ptype = R.player_type(pd.to_numeric(df["has_prev_value"]).fillna(0).to_numpy(), df["age"].to_numpy())
    league = df["league_id"].astype(object).where(df["league_id"].notna(), "UNKNOWN").astype(str).to_numpy()
    lo, hi = R.apply_range(art.range_table, ptype, league)
    out = pd.DataFrame({"pred_log": pred, "lo_log": pred + lo * spread, "hi_log": pred + hi * spread,
                        "player_type": ptype}, index=df.index)
    for k, src in (("value_eur", "pred_log"), ("low_eur", "lo_log"), ("high_eur", "hi_log")):
        out[k] = np.expm1(out[src])
    return out


def explain(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """SHAP values (log scale) per row and feature, and the base value. Row sums + base = pred_log."""
    art = load()
    X, _ = to_model_frame(df)
    contrib = art.booster.predict(X, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=F.FEATURES, index=df.index), float(contrib[0, -1])


def top_reasons(df_row: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    """The ``n`` biggest pushes for ONE row, in the same layout as models/fv_reasons.csv.gz
    (rank, feature, value, push), so the app's existing reason helpers can show them."""
    if len(df_row) != 1:
        raise ValueError("top_reasons takes exactly one row")
    shap, _ = explain(df_row)
    s = shap.iloc[0]
    order = s.abs().sort_values(ascending=False).index[:n]
    row = df_row.iloc[0]
    vals = [None if pd.isna(row[f]) else (row[f] if isinstance(row[f], str) else round(float(row[f]), 3))
            for f in order]
    return pd.DataFrame({"player_id": row.get("player_id", -1), "rank": range(len(order)), "feature": list(order),
                         "value": pd.array([None if v is None else str(v) for v in vals], dtype="string"),
                         "push": [round(float(s[f]), 4) for f in order]})
