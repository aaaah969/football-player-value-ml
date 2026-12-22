"""Logic behind the "Value predictor" page, kept free of Streamlit so it can be tested.

The ML work is in src/predictor.py (scoring, range, SHAP) and src/feature_inputs.py (turning inputs into the 41
features). This module only reads the saved 2026 snapshot rows, describes changes and picks the page's wording.
Nothing here writes a file: the saved player records are never changed.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src import feature_inputs as FI  # noqa: E402

SNAPSHOT_LABEL = "12 June 2026"
WHATIF_LABELS = {
    "age": ("Age (years)", 0.5), "games": ("Games, last 12 months", 1), "minutes": ("Minutes, last 12 months", 10),
    "goals": ("Goals, last 12 months", 1), "assists": ("Assists, last 12 months", 1),
    "yellow": ("Yellow cards, last 12 months", 1),
    "min12_international_cup": ("European / international club minutes", 10),
    "games_y2": ("Games, 12-24 months ago", 1), "minutes_y2": ("Minutes, 12-24 months ago", 10),
    "goals_y2": ("Goals, 12-24 months ago", 1), "assists_y2": ("Assists, 12-24 months ago", 1),
}
assert list(WHATIF_LABELS) == FI.WHATIF_FIELDS

# median error per player type on the 2025 validation year (ml_pipeline/iteration3/PIPELINE.md, step 13)
RELIABILITY = {
    "no history": "Players without a value history had about 55% median error in validation: treat this as a rough "
                  "guide.",
    "age <= 21": "Young players are hard to value: players aged 20 or under had about 50% median error in "
                 "validation.",
    "rest": "For players with a value history the model's median error was about 25% on the 2026 test.",
}


def load_snapshot_rows() -> pd.DataFrame:
    """The 2026 snapshot's feature rows, indexed by player_id (read-only copy of data/processed/it3_test.csv.gz)."""
    t = pd.read_csv(C.PROCESSED / "it3_test.csv.gz")
    return t.set_index("player_id", drop=False)


@dataclass(frozen=True)
class Change:
    diff_eur: float
    pct: float

    def words(self) -> str:
        if abs(self.pct) < 0.5:
            return "about the same"
        return f"{abs(self.pct):.0f}% {'higher' if self.pct > 0 else 'lower'}"


def value_change(old: float, new: float) -> Change:
    return Change(float(new - old), float((new / old - 1) * 100) if old else float("nan"))


def changed_inputs(base: pd.Series, edits: dict[str, float]) -> pd.DataFrame:
    """The inputs the user actually changed: label, original, new."""
    rows = [(WHATIF_LABELS[k][0], float(base[k]), float(v)) for k, v in edits.items()
            if not np.isclose(float(base[k]), float(v))]
    return pd.DataFrame(rows, columns=["input", "original", "what-if"])


def league_options(league_names: dict[str, str], known: list[str]) -> list[str]:
    """League codes the model knows, biggest names first alphabetically, 'UNKNOWN' last."""
    codes = sorted((c for c in known if c != FI.UNKNOWN_LEAGUE), key=lambda c: league_names.get(c, c))
    return codes + [FI.UNKNOWN_LEAGUE]


SUB_POSITIONS = {
    "Goalkeeper": ["Goalkeeper"],
    "Defender": ["Centre-Back", "Left-Back", "Right-Back"],
    "Midfield": ["Defensive Midfield", "Central Midfield", "Attacking Midfield", "Left Midfield", "Right Midfield"],
    "Attack": ["Centre-Forward", "Left Winger", "Right Winger", "Second Striker"],
}
