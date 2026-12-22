"""Logic behind the "Fair value check" page, kept free of Streamlit so it can be tested.

The tables come from scripts/build_fair_value_data.py: the iteration-3 LightGBM model (trained on the 2022-2025
snapshots) scored once on the 2026 snapshot. The page re-reads those saved results; it never scores anything.

Words used on the page
  Transfermarkt value  the value Transfermarkt published (latest valuation up to 12 June 2026)
  model value          what similar players' data says the value should be (the model's estimate)
  80% range            the model's honest range: about 8 in 10 players' Transfermarkt value falls inside it
  verdict              below / within / above the range
  gap                  Transfermarkt value compared with the model value, in % (+ = Transfermarkt is higher)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REF_DATE = pd.Timestamp("2026-06-12")
DATA_CUTOFF = pd.Timestamp("2025-06-12")     # the model saw value history up to one year before the snapshot


# --------------------------------------------------------------------------- verdicts
@dataclass(frozen=True)
class Verdict:
    key: str
    label: str            # short label for chips and legends
    title: str            # one-line verdict for the player view
    icon: str             # Material Symbols name
    color: str            # Streamlit badge color
    hex: str              # chart color (dark #111111 surface; "within" is the recessive gray midpoint)
    meaning: str


VERDICTS = {
    "below": Verdict("below", "Below range", "Transfermarkt values him below what his data says",
                     "arrow_downward", "blue", "#338ced",
                     "Transfermarkt's value is lower than the model's range. Either he is cheap for what he does, or "
                     "something the data cannot see (injury, contract, form after June 2025) holds his value down."),
    "within": Verdict("within", "Within range", "Transfermarkt's value is in line with his data",
                      "check", "gray", "#5a5a5a",
                      "Transfermarkt's value is inside the model's 80% range: nothing unusual."),
    "above": Verdict("above", "Above range", "Transfermarkt values him above what his data says",
                     "arrow_upward", "red", "#eb6263",
                     "Transfermarkt's value is higher than the model's range. Either the market pays a premium, or "
                     "something the data cannot see (potential, fame, a breakout after June 2025) lifts his value."),
}
VERDICT_ORDER = ["below", "within", "above"]
POSITIONS = ["Goalkeeper", "Defender", "Midfield", "Attack"]


# --------------------------------------------------------------------------- loading
def load_players(models_dir: Path = MODELS) -> pd.DataFrame:
    p = pd.read_csv(models_dir / "fv_players.csv.gz")
    p["player_id"] = p["player_id"].astype(int)
    p["value_year_ago_eur"] = p["value_year_ago_eur"].where(p["has_history"] == 1)
    return p.set_index("player_id", drop=False)


def load_reasons(models_dir: Path = MODELS) -> pd.DataFrame:
    return pd.read_csv(models_dir / "fv_reasons.csv.gz", dtype={"value": "string"})


def load_history(models_dir: Path = MODELS) -> pd.DataFrame:
    return pd.read_csv(models_dir / "fv_history.csv.gz", parse_dates=["date"])


def load_base_value(models_dir: Path = MODELS) -> float:
    """Value of the model's starting point (an average player), in euros."""
    return float(np.expm1(json.loads((models_dir / "fv_base.json").read_text())["base_log_value"]))


def load_honesty(models_dir: Path = MODELS) -> dict:
    results = json.loads((models_dir / "it3_test_results.json").read_text())
    comparison = pd.read_csv(models_dir / "it3_comparison.csv")
    by_league = (pd.read_csv(models_dir / "it3_test_coverage_by_league.csv", index_col=0)
                 .rename(columns={"mean": "coverage_pct", "size": "players"}))
    by_league.index.name = "league_id"
    return {"results": results, "comparison": comparison, "by_league": by_league.reset_index()}


def load_league_names(models_dir: Path = MODELS) -> dict[str, str]:
    schema = json.loads((models_dir / "app_schema.json").read_text(encoding="utf-8"))
    return {**schema["categories"]["league_id"]["names"], "UNKNOWN": "League unknown"}


# --------------------------------------------------------------------------- formatting
def fmt_eur(v: float | None) -> str:
    if v is None or pd.isna(v):
        return "–"
    v = float(v)
    if v >= 1e6:     # €2.5M, €1M, €45M
        m = v / 1e6
        return f"€{m:.1f}M".replace(".0M", "M") if m < 9.95 else f"€{m:.0f}M"
    if v >= 1e3:
        return f"€{v / 1e3:.0f}K"
    return f"€{v:.0f}"


def gap_words(gap_pct: float) -> str:
    """'40% below the model value' / 'in line with the model value'."""
    if abs(gap_pct) < 0.5:
        return "the same as the model value"
    return f"{abs(gap_pct):.0f}% {'above' if gap_pct > 0 else 'below'} the model value"


# --------------------------------------------------------------------------- filtering and summaries
@dataclass
class Filters:
    leagues: list[str]
    positions: list[str]
    verdicts: list[str]
    age: tuple[float, float]
    value: tuple[float, float]           # Transfermarkt value bounds in euros

    def describe(self, league_names: dict[str, str]) -> str:
        parts = [", ".join(league_names.get(c, c) for c in self.leagues) if self.leagues else "all leagues",
                 ", ".join(p.lower() + "s" if p != "Attack" else "attackers" for p in self.positions)
                 if self.positions else "all positions",
                 "age {:.0f}–{:.0f}".format(*_pair(self.age)),
                 "Transfermarkt value {}–{}".format(*map(fmt_eur, _pair(self.value)))]
        if self.verdicts:
            parts.append(" or ".join(VERDICTS[v].label.lower() for v in self.verdicts))
        return "; ".join(parts)


def _pair(v) -> tuple[float, float]:
    """A range widget gives (low, high); a single value means exactly that value."""
    if isinstance(v, (list, tuple)):
        return (float(v[0]), float(v[-1]))
    return (float(v), float(v))


def apply_filters(p: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Empty lists mean 'all'."""
    keep = p["age"].between(*_pair(f.age)) & p["tm_value_eur"].between(*_pair(f.value))
    if f.leagues:
        keep &= p["league_id"].isin(f.leagues)
    if f.positions:
        keep &= p["position"].isin(f.positions)
    if f.verdicts:
        keep &= p["verdict"].isin(f.verdicts)
    return p[keep]


def kpis(p: pd.DataFrame) -> dict:
    n = len(p)
    share = p["verdict"].value_counts(normalize=True).reindex(VERDICT_ORDER, fill_value=0.0) if n else \
        pd.Series(0.0, index=VERDICT_ORDER)
    return {"players": n, "share": share.to_dict(),
            "count": p["verdict"].value_counts().reindex(VERDICT_ORDER, fill_value=0).to_dict(),
            "median_gap_pct": float(p["gap_pct"].median()) if n else float("nan"),
            "tm_total_eur": float(p["tm_value_eur"].sum()), "model_total_eur": float(p["model_value_eur"].sum())}


def league_table(p: pd.DataFrame, league_names: dict[str, str], min_players: int = 1) -> pd.DataFrame:
    """One row per league: how many players sit below / within / above their range."""
    if p.empty:
        return pd.DataFrame(columns=["league_id", "league", "players", "below", "within", "above",
                                     "median_gap_pct", "tm_total_eur"])
    g = p.groupby("league_id")
    t = pd.crosstab(p["league_id"], p["verdict"], normalize="index").reindex(columns=VERDICT_ORDER, fill_value=0.0)
    t["players"] = g.size()
    t["median_gap_pct"] = g["gap_pct"].median()
    t["tm_total_eur"] = g["tm_value_eur"].sum()
    t = t[t["players"] >= min_players].reset_index()
    t.insert(1, "league", t["league_id"].map(lambda c: league_names.get(c, c)))
    return t.sort_values("tm_total_eur", ascending=False).reset_index(drop=True)


BOARD_MIN_EUR = 1e6


def outside_factor(p: pd.DataFrame) -> pd.Series:
    """How far outside the range Transfermarkt's value sits, as a factor (2.0 = twice past the nearest edge;
    1.0 = inside). Fairer than the raw gap, because the range is wider for players the model is less sure about."""
    below = p["low_eur"] / p["tm_value_eur"]
    above = p["tm_value_eur"] / p["high_eur"]
    return np.maximum(np.maximum(below, above), 1.0)


def ranked(p: pd.DataFrame, board: str, n: int = 50, min_eur: float = BOARD_MIN_EUR) -> pd.DataFrame:
    """'below': biggest discounts first; 'above': biggest premiums first; 'all': most valuable first.

    Discount and premium boards keep players worth at least ``min_eur`` on either number (Transfermarkt's or the
    model's): below that, Transfermarkt uses round floor values and a big % gap means little."""
    if board == "all":
        return p.sort_values("tm_value_eur", ascending=False).head(n)
    big = np.maximum(p["tm_value_eur"], p["model_value_eur"]) >= min_eur
    q = p[(p["verdict"] == board) & big]
    return q.assign(outside=outside_factor(q)).sort_values("outside", ascending=False).head(n)


def search(p: pd.DataFrame, text: str, limit: int = 40) -> pd.DataFrame:
    """Players whose name or club contains every word of ``text`` (accents and case ignored), most valuable first."""
    words = [_fold(w) for w in text.split() if w.strip()]
    if not words:
        return p.iloc[0:0]
    hay = (p["name"].fillna("") + " " + p["club"].fillna("")).map(_fold)
    keep = np.logical_and.reduce([hay.str.contains(w, regex=False) for w in words])
    return p[keep].sort_values("tm_value_eur", ascending=False).head(limit)


def _fold(s: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def player_label(row: pd.Series, league_names: dict[str, str]) -> str:
    return f"{row['name']} · {row['club']} · {league_names.get(row['league_id'], row['league_id'])}"


# --------------------------------------------------------------------------- reasons in plain words
# feature -> (label, kind). kinds: eur_log (log value -> euros), pct_log (log change -> %), int, num, share, days,
# flag, cat, years
FEATURES = {
    "age": ("Age", "years"), "height_in_cm": ("Height (cm)", "int"),
    "games": ("Games, last 12 months", "int"), "minutes": ("Minutes, last 12 months", "int"),
    "goals": ("Goals, last 12 months", "int"), "assists": ("Assists, last 12 months", "int"),
    "yellow": ("Yellow cards, last 12 months", "int"), "goals_per90": ("Goals per 90 min", "num"),
    "assists_per90": ("Assists per 90 min", "num"), "minutes_share": ("Share of each game played", "share"),
    "prev_log_value": ("Transfermarkt value a year earlier", "eur_log"),
    "prev_days_old": ("Age of that valuation (days)", "int"),
    "prev_peak_log_value": ("Career-high value (to a year earlier)", "eur_log"),
    "prev_n_valuations": ("Number of past valuations", "int"),
    "prev_log_value_1y_before": ("Value two years earlier", "eur_log"),
    "prev_trend_1y": ("Value trend in the year before", "pct_log"),
    "games_y2": ("Games, 12-24 months ago", "int"), "minutes_y2": ("Minutes, 12-24 months ago", "int"),
    "goals_y2": ("Goals, 12-24 months ago", "int"), "assists_y2": ("Assists, 12-24 months ago", "int"),
    "career_games": ("Career games (in the data)", "int"), "career_minutes": ("Career minutes (in the data)", "int"),
    "career_years": ("Years with match data", "num"),
    "min12_domestic_league": ("League minutes, last 12 months", "int"),
    "min12_domestic_cup": ("Domestic cup minutes", "int"),
    "min12_international_cup": ("European / international club minutes", "int"),
    "min12_national_team_competition": ("National-team tournament minutes", "int"),
    "min12_other": ("Other competition minutes", "int"),
    "club_ppg": ("Club points per game", "num"), "club_gd_pg": ("Club goal difference per game", "num"),
    "club_last_pos": ("Club's last league position", "int"),
    "teammates_mean_log_value_1y": ("Typical teammate value", "eur_log"),
    "teammates_n_valued": ("Valued teammates", "int"), "no_league": ("League unknown", "flag"),
    "has_prev_value": ("Has a value a year earlier", "flag"), "has_club_results": ("Club results known", "flag"),
    "position": ("Position", "cat"), "sub_position": ("Role", "cat"), "foot": ("Foot", "cat"),
    "league_id": ("League", "cat"), "country_of_citizenship": ("Nationality", "cat"),
}


def show_value(feature: str, value, league_names: dict[str, str] | None = None) -> str:
    kind = FEATURES.get(feature, (feature, "num"))[1]
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return "unknown"
    if kind == "cat":
        return (league_names or {}).get(str(value), str(value)) if feature == "league_id" else str(value)
    v = float(value)
    if kind == "eur_log":
        return fmt_eur(np.expm1(v))
    if kind == "pct_log":
        return f"{np.expm1(v) * 100:+.0f}%"
    if kind == "share":
        return f"{v * 100:.0f}%"
    if kind == "flag":
        return "yes" if v >= 0.5 else "no"
    if kind in ("int", "years"):
        return f"{v:,.0f}"
    return f"{v:.2f}"


def reasons_for(reasons: pd.DataFrame, player_id: int, league_names: dict[str, str]) -> pd.DataFrame:
    """The player's biggest pushes, as multipliers, in plain words. ×1.50 = +50%, ×0.70 = −30%."""
    r = reasons[reasons["player_id"] == player_id].sort_values("rank").copy()
    raw = r["value"].astype(object).where(r["value"].notna(), None)
    r["label"] = r["feature"].map(lambda f: FEATURES.get(f, (f, "num"))[0])
    r["shown"] = [show_value(f, _num_or_str(v), league_names) for f, v in zip(r["feature"], raw)]
    r["factor"] = np.exp(r["push"])
    r["effect"] = r["factor"].map(lambda x: f"×{x:.2f}")
    r["text"] = [f"{lab}: {val} {'raises' if p > 0 else 'lowers'} the value ({eff})"
                 for lab, val, p, eff in zip(r["label"], r["shown"], r["push"], r["effect"])]
    return r.reset_index(drop=True)


def _num_or_str(v):
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def player_story(row: pd.Series) -> str:
    """Two plain sentences for the player view."""
    v = VERDICTS[row["verdict"]]
    s = (f"Transfermarkt has him at **{fmt_eur(row['tm_value_eur'])}**. Players with his data are typically worth "
         f"about **{fmt_eur(row['model_value_eur'])}**, and the model's 80% range is "
         f"**{fmt_eur(row['low_eur'])} – {fmt_eur(row['high_eur'])}**, so his value is {gap_words(row['gap_pct'])}")
    return s + (", inside the range." if v.key == "within" else f" and {v.label.lower()}.")
