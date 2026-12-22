"""Turn football inputs for a NEW player into the model's 41 features, with the training pipeline's own rules.

The training rows were built from raw match and valuation tables (src/features_v3.py, src/features_v2.py). A person
filling a form has totals instead, so this module repeats the same formulas on totals:

  age                      years at the snapshot date (12 June 2026)
  goals_per90 / assists_per90   per 90 minutes, 0 below 270 minutes            (features_v3.match_12m)
  minutes_share            minutes / (games x 90), capped at 1, 0 without games (features_v3.match_12m)
  prev_* value history     only a value dated at least 365 days before the snapshot (features_v2.value_history)
  club strength            the club's numbers as they stand in the 2026 snapshot (see club_table)
  no_league                league unknown

Missing data follows the training conventions exactly and is always reported back as a note, never hidden:
  - no match data      -> every match feature 0 (training: a player with no appearance in the data has 0s);
  - no value history   -> prev_* missing, prev_n_valuations 0, has_prev_value 0;
  - club not listed    -> club results and teammates' value missing (training: club without league results).
Required inputs (age, position, league) have no default: leaving one out is an error.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from . import features_v2 as F2
from . import features_v3 as F

SNAPSHOT = F.ref_date(F.TEST_YEAR)                                   # 2026-06-12: the model's latest snapshot
VALUE_CUT = SNAPSHOT - pd.Timedelta(days=F2.VALUE_GAP_DAYS)         # 2025-06-12: newest value the model may see
BEFORE_CUT = VALUE_CUT - pd.Timedelta(days=365)                     # 2024-06-12: "value a year before that"
MAX_MINUTES_PER_GAME = 120                                          # extra time included
UNKNOWN_LEAGUE = "UNKNOWN"


class InputError(ValueError):
    """The inputs are impossible or incomplete; the message says what to fix."""


@dataclass
class Club:
    club_ppg: float = np.nan
    club_gd_pg: float = np.nan
    club_last_pos: float = np.nan
    teammates_mean_log_value_1y: float = np.nan
    teammates_n_valued: float = 0.0


@dataclass
class NewPlayer:
    # profile (age, position and league are required)
    age: float | None = None
    position: str | None = None
    league_id: str | None = None                      # a league code, or "UNKNOWN" for a league outside the data
    sub_position: str | None = None
    foot: str | None = None
    country: str | None = None
    height_cm: float | None = None
    club: str | None = None                           # a club name from club_table(league), or None = not listed
    # last 12 months (only used when has_match_data)
    has_match_data: bool = False
    games: int = 0
    minutes: int = 0
    goals: int = 0
    assists: int = 0
    yellow: int = 0
    min_domestic_league: int | None = None            # None = all minutes in the domestic league
    min_domestic_cup: int = 0
    min_international_cup: int = 0
    min_national_team: int = 0
    min_other: int = 0
    # 12-24 months ago and career (in the data)
    games_y2: int = 0
    minutes_y2: int = 0
    goals_y2: int = 0
    assists_y2: int = 0
    career_games: int = 0
    career_minutes: int = 0
    career_years: float = 0.0
    # value history: only values dated on or before VALUE_CUT
    has_value_history: bool = False
    last_value_eur: float | None = None
    last_value_date: pd.Timestamp | str | None = None
    peak_value_eur: float | None = None
    n_valuations: int | None = None
    value_year_before_eur: float | None = None        # a value dated on or before BEFORE_CUT, if any


# --------------------------------------------------------------------------- club table
@lru_cache(maxsize=1)
def club_table() -> pd.DataFrame:
    """One row per club (name x league) in the 2026 snapshot, from files already in the repo.

    Club results (points and goal difference per game, last league position) are the same for every player of a
    club in data/processed/it3_test.csv.gz; the club name comes from models/fv_players.csv.gz. Teammates' value =
    mean of the club's players' values dated <= 2025-06-12 (their prev_log_value), the same rule as training; a new
    player is not a member yet, so no one is excluded.
    """
    t = pd.read_csv(C.PROCESSED / "it3_test.csv.gz",
                    usecols=["player_id", "league_id", "club_ppg", "club_gd_pg", "club_last_pos", "prev_log_value"])
    names = pd.read_csv(C.MODELS / "fv_players.csv.gz", usecols=["player_id", "club"])
    d = t.merge(names, on="player_id", how="inner")
    d["v"] = np.expm1(d["prev_log_value"])
    rows = []
    for (club, league), g in d.groupby(["club", "league_id"], sort=True):
        stats = g[["club_ppg", "club_gd_pg", "club_last_pos"]]
        key = pd.Series(list(zip(*(stats[c].round(6).fillna(-1e9) for c in stats))), index=stats.index)
        s = stats.loc[key == key.mode().iloc[0]].iloc[0]                  # most common set of results
        n = int(g["v"].notna().sum())
        rows.append({"club": club, "league_id": league, "players": len(g), "club_ppg": s["club_ppg"],
                     "club_gd_pg": s["club_gd_pg"], "club_last_pos": s["club_last_pos"],
                     "teammates_n_valued": n,
                     "teammates_mean_log_value_1y": float(np.log1p(g["v"].sum() / n)) if n else np.nan})
    return pd.DataFrame(rows)


def clubs_in(league_id: str) -> list[str]:
    t = club_table()
    return t.loc[t["league_id"] == league_id].sort_values("players", ascending=False)["club"].tolist()


def club_features(club: str | None, league_id: str) -> tuple[Club, list[str]]:
    if not club:
        return Club(), ["Club not listed: club results and teammates' value are left missing, as in training for "
                        "clubs without league results."]
    t = club_table()
    hit = t[(t["club"] == club) & (t["league_id"] == league_id)]
    if hit.empty:
        raise InputError(f"'{club}' is not a club of league {league_id} in the 2026 snapshot.")
    r = hit.iloc[0]
    notes = []
    if pd.isna(r["club_ppg"]):
        notes.append(f"{club} has no league results in the data: club results are missing (as in training).")
    return Club(float(r["club_ppg"]), float(r["club_gd_pg"]), float(r["club_last_pos"]),
                float(r["teammates_mean_log_value_1y"]), float(r["teammates_n_valued"])), notes


# --------------------------------------------------------------------------- derivation
def _per90(x: float, minutes: float) -> float:
    return x / minutes * 90 if minutes >= C.MIN_MINUTES_FOR_RATES else 0.0


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise InputError(msg)


def build_row(p: NewPlayer) -> tuple[pd.DataFrame, list[str]]:
    """One-row frame with the 41 features (raw values, as in data/processed/it3_*.csv.gz) and the notes that say
    which training convention was applied to anything left out."""
    notes: list[str] = []
    _check(p.age is not None and not pd.isna(p.age), "Age is required.")
    _check(15 <= float(p.age) <= 46, "Age must be between 15 and 46 (the range of the training players).")
    _check(bool(p.position), "Position is required.")
    _check(bool(p.league_id), "League is required (choose 'League not in the data' if it is not listed).")

    f: dict[str, object] = {c: np.nan for c in F.FEATURES}
    f.update(age=float(p.age), position=p.position, league_id=p.league_id,
             sub_position=p.sub_position or "Unknown", foot=p.foot or "unknown",
             country_of_citizenship=p.country or "Unknown")
    if not p.sub_position:
        notes.append("Role not given: treated as 'Unknown', a level the model learned.")
    if not p.foot:
        notes.append("Foot not given: treated as 'unknown', a level the model learned.")
    if not p.country:
        notes.append("Nationality not given: treated as 'Unknown', a level the model learned.")
    if p.height_cm is None or pd.isna(p.height_cm):
        notes.append("Height not given: left missing (the model handles a missing height).")
    else:
        f["height_in_cm"] = float(p.height_cm) if p.height_cm >= C.MIN_HEIGHT_CM else np.nan
    f["no_league"] = int(p.league_id == UNKNOWN_LEAGUE)

    # ---- matches
    if p.has_match_data:
        for name in ("games", "minutes", "goals", "assists", "yellow", "games_y2", "minutes_y2", "goals_y2",
                     "assists_y2", "career_games", "career_minutes", "career_years", "min_domestic_cup",
                     "min_international_cup", "min_national_team", "min_other"):
            _check(getattr(p, name) is not None and getattr(p, name) >= 0, f"{name} must be 0 or more.")
        _check(p.minutes <= p.games * MAX_MINUTES_PER_GAME,
               f"{p.minutes} minutes in {p.games} games is impossible (at most {MAX_MINUTES_PER_GAME} per game).")
        _check(p.minutes_y2 <= p.games_y2 * MAX_MINUTES_PER_GAME, "Minutes 12-24 months ago exceed games x 120.")
        _check(p.career_games >= p.games + p.games_y2,
               "Career games must include the games of the last two years.")
        _check(p.career_minutes >= p.minutes + p.minutes_y2,
               "Career minutes must include the minutes of the last two years.")
        _check(p.career_years <= p.age, "Years with match data cannot exceed the player's age.")
        dom = p.minutes - (p.min_domestic_cup + p.min_international_cup + p.min_national_team + p.min_other) \
            if p.min_domestic_league is None else p.min_domestic_league
        _check(dom >= 0, "Minutes by competition add up to more than the 12-month minutes.")
        _check(dom + p.min_domestic_cup + p.min_international_cup + p.min_national_team + p.min_other == p.minutes,
               "Minutes by competition must add up to the 12-month minutes.")
        f.update(games=p.games, minutes=p.minutes, goals=p.goals, assists=p.assists, yellow=p.yellow,
                 goals_per90=_per90(p.goals, p.minutes), assists_per90=_per90(p.assists, p.minutes),
                 minutes_share=min(p.minutes / (p.games * 90), 1.0) if p.games else 0.0,
                 games_y2=p.games_y2, minutes_y2=p.minutes_y2, goals_y2=p.goals_y2, assists_y2=p.assists_y2,
                 career_games=p.career_games, career_minutes=p.career_minutes, career_years=float(p.career_years),
                 min12_domestic_league=dom, min12_domestic_cup=p.min_domestic_cup,
                 min12_international_cup=p.min_international_cup,
                 min12_national_team_competition=p.min_national_team, min12_other=p.min_other)
        if 0 < p.minutes < C.MIN_MINUTES_FOR_RATES:
            notes.append(f"Under {C.MIN_MINUTES_FOR_RATES} minutes: goals and assists per 90 set to 0, as in training.")
    else:
        for c in ("games", "minutes", "goals", "assists", "yellow", "goals_per90", "assists_per90", "minutes_share",
                  *F2.FORM_NUM, *F2.COMP_NUM):
            f[c] = 0.0
        notes.append("No match data: every match feature is 0, exactly how training stored players without "
                     "appearances in the data (about 7 in 10 training rows). This makes the estimate less reliable.")

    # ---- value history (only values dated at least a year before the snapshot)
    if p.has_value_history:
        _check(p.last_value_eur is not None and p.last_value_eur > 0, "Last known value must be above 0.")
        _check(p.last_value_date is not None, "The date of the last known value is required.")
        d = pd.Timestamp(p.last_value_date)
        _check(d <= VALUE_CUT, f"The last known value must be dated on or before {VALUE_CUT.date()} (at least a year "
                               "before the 12 June 2026 snapshot). A newer value is the answer the model estimates.")
        _check(p.peak_value_eur is not None and p.peak_value_eur >= p.last_value_eur,
               "Career-high value (up to that date) is required and must be at least the last known value.")
        _check(p.n_valuations is not None and p.n_valuations >= 1, "Number of past valuations must be 1 or more.")
        f.update(prev_log_value=np.log1p(p.last_value_eur), prev_days_old=float((VALUE_CUT - d).days),
                 prev_peak_log_value=np.log1p(p.peak_value_eur), prev_n_valuations=float(p.n_valuations),
                 has_prev_value=1)
        if p.value_year_before_eur is not None:
            _check(p.value_year_before_eur > 0, "The earlier value must be above 0.")
            _check(p.peak_value_eur >= p.value_year_before_eur, "Career-high value must be at least the earlier value.")
            _check(p.n_valuations >= 2, "With an earlier value there are at least 2 past valuations.")
            f["prev_log_value_1y_before"] = np.log1p(p.value_year_before_eur)
            f["prev_trend_1y"] = f["prev_log_value"] - f["prev_log_value_1y_before"]
        else:
            notes.append(f"No value dated on or before {BEFORE_CUT.date()}: that value and the trend are left missing.")
    else:
        f.update(prev_n_valuations=0.0, has_prev_value=0)
        notes.append("No value history: the value features are left missing, as in training for players without a "
                     "past valuation. Such players had about 55% median error in validation.")

    # ---- club
    club, club_notes = club_features(p.club, p.league_id)
    notes += club_notes
    f.update(club_ppg=club.club_ppg, club_gd_pg=club.club_gd_pg, club_last_pos=club.club_last_pos,
             teammates_mean_log_value_1y=club.teammates_mean_log_value_1y,
             teammates_n_valued=club.teammates_n_valued, has_club_results=int(not pd.isna(club.club_ppg)))

    row = pd.DataFrame([f], columns=F.FEATURES)
    return row, notes


# --------------------------------------------------------------------------- what-if on an existing player
# Inputs a user may change for a player already in the 2026 snapshot. Value history, club and profile stay as they
# are: they are facts dated before the snapshot. Derived features are recomputed with the training formulas.
WHATIF_FIELDS = ["age", "games", "minutes", "goals", "assists", "yellow", "min12_international_cup",
                 "games_y2", "minutes_y2", "goals_y2", "assists_y2"]


def whatif_row(base: pd.Series, edits: dict[str, float]) -> tuple[pd.DataFrame, list[str]]:
    """A copy of ``base`` (one row of data/processed/it3_test.csv.gz) with ``edits`` applied and every dependent
    feature recomputed. ``base`` itself is never changed."""
    unknown = set(edits) - set(WHATIF_FIELDS)
    if unknown:
        raise InputError(f"These inputs cannot be changed in a what-if: {sorted(unknown)}")
    r = base[F.FEATURES].copy()
    old = r.copy()
    for k, v in edits.items():
        _check(v is not None and not pd.isna(v) and v >= 0, f"{k} must be 0 or more.")
        r[k] = float(v)
    _check(15 <= r["age"] <= 46, "Age must be between 15 and 46 (the range of the training players).")
    _check(r["minutes"] <= r["games"] * MAX_MINUTES_PER_GAME,
           f"{r['minutes']:.0f} minutes in {r['games']:.0f} games is impossible (at most 120 per game).")
    _check(r["minutes_y2"] <= r["games_y2"] * MAX_MINUTES_PER_GAME, "Minutes 12-24 months ago exceed games x 120.")
    notes: list[str] = []
    # career totals and competition minutes move with the changed recent totals
    for c, parts in (("career_games", ("games", "games_y2")), ("career_minutes", ("minutes", "minutes_y2"))):
        r[c] = old[c] + sum(r[p] - old[p] for p in parts)
    if r["minutes"] != old["minutes"] or r["min12_international_cup"] != old["min12_international_cup"]:
        _check(r["min12_international_cup"] <= r["minutes"],
               "International club minutes cannot exceed the 12-month minutes.")
        dom = old["min12_domestic_league"] + (r["minutes"] - old["minutes"]) \
            - (r["min12_international_cup"] - old["min12_international_cup"])
        rest = ["min12_domestic_cup", "min12_national_team_competition", "min12_other"]
        if dom >= 0:
            notes.append("Changed minutes are counted as domestic-league minutes (international club minutes as "
                         "entered).")
        else:                                  # fewer minutes than the cups etc. already used: scale those down
            room = r["minutes"] - r["min12_international_cup"]
            used = sum(old[c] for c in rest)
            for c in rest:
                r[c] = old[c] * room / used
            dom = 0.0
            notes.append("Total minutes fell below the recorded cup, national-team and other minutes: those were "
                         "scaled down in proportion and league minutes set to 0.")
        r["min12_domestic_league"] = dom
    total = sum(r[c] for c in F2.COMP_NUM)
    _check(np.isclose(total, r["minutes"]), "Minutes by competition no longer add up to the 12-month minutes.")
    r["goals_per90"] = _per90(r["goals"], r["minutes"])
    r["assists_per90"] = _per90(r["assists"], r["minutes"])
    r["minutes_share"] = min(r["minutes"] / (r["games"] * 90), 1.0) if r["games"] else 0.0
    if r["career_games"] > 0 and old["career_games"] == 0:
        notes.append("The player had no match data; 'years with match data' stays at 0 as recorded.")
    return pd.DataFrame([r.to_numpy()], columns=F.FEATURES).astype({c: float for c in F.NUM_COLS + F.BIN_COLS}), notes
