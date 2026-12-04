"""Prediction logic for the Streamlit app, kept free of Streamlit so it can be tested.

Flow: raw inputs (what a scout types) -> validate -> build the 26 model features with the SAME rules as
notebooks/task2_features_preprocessing.ipynb -> Task 3 pipeline -> value in euros, an 80% range
(Task 4 conformal interval) and SHAP pushes grouped back to the 26 features.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DATA = ROOT / "data" / "processed"

# Raw inputs the user types. Everything else is derived from them (see build_features).
NUMERIC_INPUTS = ["age", "height_in_cm", "international_caps", "international_goals", "contract_months_left",
                  "games", "minutes", "goals", "assists", "yellow", "red"]
CATEGORY_INPUTS = ["position", "sub_position", "foot", "league_id", "country_of_citizenship"]
FLAG_INPUTS = ["caps_unknown", "contract_unknown"]
MIN_MINUTES_FOR_RATES = 270          # Task 2 rule: fewer than 3 full games -> per-90 rates set to 0


@dataclass
class Artifacts:
    pipeline: object                 # Task 3: preprocessing + HistGradientBoosting
    card: dict                       # Task 3 model card
    interval: dict                   # Task 4 interval card (q on the log scale)
    schema: dict                     # app_schema.json: input limits, options, defaults
    features: list


def load_artifacts(models_dir: Path = MODELS) -> Artifacts:
    # joblib uses pickle: safe here because the app only loads model files this project created and committed.
    pipeline = joblib.load(models_dir / "task3_best_pipeline.joblib")
    card = json.loads((models_dir / "task3_model_card.json").read_text(encoding="utf-8"))
    interval = json.loads((models_dir / "task4_interval_card.json").read_text(encoding="utf-8"))
    schema = json.loads((models_dir / "app_schema.json").read_text(encoding="utf-8"))
    return Artifacts(pipeline, card, interval, schema, card["features"])


def load_players(data_dir: Path = DATA) -> pd.DataFrame:
    """Train + test players with their features, real value and which split they were in."""
    parts = []
    for split in ("train", "test"):
        df = pd.read_csv(data_dir / f"task2_{split}.csv")
        parts.append(df.assign(split=split))
    players = pd.concat(parts, ignore_index=True)
    players["value_eur"] = np.expm1(players["log_value"])
    players["label"] = (players["name"] + " — " + players["position"] + ", " + players["league_id"]
                        + ", " + players["age"].round().astype(int).astype(str) + " y")
    return players.sort_values("name").reset_index(drop=True)


# --------------------------------------------------------------------------- validation
def validate(inputs: dict, schema: dict) -> tuple[list[str], list[str]]:
    """Returns (errors, warnings). Errors block the prediction; warnings are shown next to it."""
    errors, warnings = [], []
    limits = schema["numeric"]

    for col in NUMERIC_INPUTS:
        if col == "contract_months_left" and inputs.get("contract_unknown"):
            continue
        v = inputs.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            errors.append(f"'{limits[col]['label']}' is required.")
            continue
        lo, hi = limits[col]["min_allowed"], limits[col]["max_allowed"]
        if not lo <= v <= hi:
            errors.append(f"'{limits[col]['label']}' must be between {lo:g} and {hi:g} (got {v:g}).")
        elif not limits[col]["train_min"] <= v <= limits[col]["train_max"]:
            warnings.append(f"'{limits[col]['label']}' = {v:g} is outside the training data "
                            f"({limits[col]['train_min']:g}–{limits[col]['train_max']:g}); the estimate is less reliable.")

    for col in CATEGORY_INPUTS:
        v = inputs.get(col)
        options = schema["categories"][col]["options"]
        if v is None or v == "":
            errors.append(f"'{schema['categories'][col]['label']}' is required.")
        elif v not in options:
            errors.append(f"'{v}' is not a known {schema['categories'][col]['label'].lower()}.")
    if errors:
        return errors, warnings

    if inputs["sub_position"] not in schema["sub_positions"][inputs["position"]]:
        errors.append(f"Sub-position '{inputs['sub_position']}' does not belong to position '{inputs['position']}'.")
    if inputs["country_of_citizenship"] in schema["categories"]["country_of_citizenship"].get("rare", []):
        warnings.append(f"Few training players are from {inputs['country_of_citizenship']}; the model treats "
                        "this nationality as 'other'.")

    g, m = inputs["games"], inputs["minutes"]
    if g == 0 and m > 0:
        errors.append("Minutes played must be 0 when games is 0.")
    if m > g * 120:
        errors.append(f"{m:g} minutes in {g:g} games is impossible (max 120 per game, with extra time).")
    for col, name in (("goals", "Goals"), ("assists", "Assists")):
        if inputs[col] > 0 and m == 0:
            errors.append(f"{name} must be 0 when minutes played is 0.")
    if inputs["yellow"] > 2 * g or inputs["red"] > g:
        errors.append("More cards than games allow (max 2 yellow and 1 red per game).")
    if inputs["goals"] > 5 * g and g > 0:
        warnings.append("More than 5 goals per game on average is very unusual.")
    if inputs.get("caps_unknown"):
        if inputs["international_caps"] or inputs["international_goals"]:
            errors.append("Caps and international goals must be 0 when 'caps unknown' is ticked.")
    elif inputs["international_goals"] > 0 and inputs["international_caps"] == 0:
        errors.append("International goals need at least one cap.")
    if inputs["league_id"] == "UNKNOWN":
        warnings.append("League 'Other' covers players outside the 32 tracked leagues; these estimates are wider.")
    if g == 0:
        warnings.append("No matches in the last 12 months: the model cannot see current form (its weakest case).")
    return errors, warnings


# --------------------------------------------------------------------------- features
def build_features(inputs: dict, features: list) -> pd.DataFrame:
    """One-row DataFrame with the 26 model features, built with the Task 2 rules."""
    age = float(inputs["age"])
    caps_unknown = bool(inputs.get("caps_unknown"))
    caps = 0.0 if caps_unknown else float(inputs["international_caps"])
    i_goals = 0.0 if caps_unknown else float(inputs["international_goals"])
    contract_known = not inputs.get("contract_unknown")
    months = max(float(inputs["contract_months_left"]), 0.0) if contract_known else np.nan
    games, minutes = float(inputs["games"]), float(inputs["minutes"])
    goals, assists = float(inputs["goals"]), float(inputs["assists"])
    enough = minutes >= MIN_MINUTES_FOR_RATES

    row = {
        "age": age, "age_sq": age ** 2, "height_in_cm": float(inputs["height_in_cm"]),
        "international_caps": caps, "international_goals": i_goals,
        "intl_goals_per_cap": i_goals / max(caps, 1) if caps > 0 else 0.0,
        "contract_months_left": months,
        "games": games, "minutes": minutes, "goals": goals, "assists": assists,
        "yellow": float(inputs["yellow"]), "red": float(inputs["red"]),
        "goals_per90": goals / minutes * 90 if enough else 0.0,
        "assists_per90": assists / minutes * 90 if enough else 0.0,
        "minutes_share": min(minutes / (games * 90), 1.0) if games > 0 else 0.0,
        "caps_missing": int(caps_unknown),
        "no_league": int(inputs["league_id"] == "UNKNOWN"),
        "has_contract_info": int(contract_known),
        "contract_expiring_12m": int(contract_known and months <= 12),
        "has_recent_games": int(games > 0),
        "position": inputs["position"], "sub_position": inputs["sub_position"], "foot": inputs["foot"],
        "league_id": inputs["league_id"], "country_of_citizenship": inputs["country_of_citizenship"],
    }
    return pd.DataFrame([row])[features]          # SAME column order as training


def inputs_from_player(player: pd.Series) -> dict:
    """Turn a stored player row back into raw inputs (used to prefill the what-if form)."""
    out = {c: float(player[c]) if c in NUMERIC_INPUTS else player[c] for c in NUMERIC_INPUTS + CATEGORY_INPUTS}
    out["caps_unknown"] = bool(player["caps_missing"])
    out["contract_unknown"] = not bool(player["has_contract_info"])
    if out["contract_unknown"]:
        out["contract_months_left"] = 0.0
    return out


# --------------------------------------------------------------------------- prediction
def predict(art: Artifacts, X: pd.DataFrame) -> dict:
    """Point estimate plus the 80% conformal range, in euros."""
    log_pred = float(art.pipeline.predict(X)[0])
    q = art.interval["q_log"]
    return {"log": log_pred, "value": float(np.expm1(log_pred)),
            "low": float(np.expm1(log_pred - q)), "high": float(np.expm1(log_pred + q)),
            "coverage": art.interval["nominal_coverage"]}


class Explainer:
    """SHAP pushes per feature (one-hot columns summed back to their source feature)."""

    def __init__(self, art: Artifacts):
        import shap                                 # imported here: heavy, only needed for explanations
        self.prep = art.pipeline.named_steps["prep"]
        self.model = art.pipeline.named_steps["model"]
        self.features = art.features
        cols = list(self.prep.get_feature_names_out())
        owner = lambda c: max((f for f in self.features if c == f or c.startswith(f + "_")), key=len)
        self.owner = pd.Series({c: owner(c) for c in cols})
        self.cols = cols
        self.explainer = shap.TreeExplainer(self.model)

    def explain(self, X: pd.DataFrame) -> tuple[float, pd.Series]:
        sv = self.explainer(self.prep.transform(X))
        grouped = pd.Series(sv.values[0], index=self.cols).groupby(self.owner).sum()[self.features]
        return float(sv.base_values[0]), grouped


def plain_reasons(pushes: pd.Series, X: pd.DataFrame, labels: dict, n: int = 5) -> list[str]:
    """Top pushes in words: 'League = GB1 → ×2.3'."""
    top = pushes.reindex(pushes.abs().sort_values(ascending=False).index)[:n]
    out = []
    for f, v in top.items():
        raw = X.iloc[0][f]
        shown = f"{raw:.1f}" if isinstance(raw, (float, np.floating)) and not float(raw).is_integer() else (
            "unknown" if isinstance(raw, float) and np.isnan(raw) else str(raw if not isinstance(raw, float) else int(raw)))
        factor = np.exp(v)
        word = "raises" if v > 0 else "lowers"
        out.append(f"**{labels.get(f, f)} = {shown}** {word} the value (×{factor:.2f})")
    return out


def fmt_eur(v: float) -> str:
    if v >= 1e6:
        return f"€{v / 1e6:,.1f}M"
    if v >= 1e3:
        return f"€{v / 1e3:,.0f}k"
    return f"€{v:,.0f}"
