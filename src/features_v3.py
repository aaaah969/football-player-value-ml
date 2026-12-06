"""Iteration 3 features: one row per player per yearly snapshot date R (contract v3).

A snapshot on R holds every player with a valuation dated in (R - 365 days, R]; the target is the latest one.
Everything else is known at R:
  - value history: valuations dated <= R - 365 days            (features_v2.value_history)
  - matches dated <= R: 12 months, the year before, career, competition mix (features_v2 builders)
  - club and league at R: club/league fields of the player's latest valuation record <= R (never its value)
  - club strength: the club's league results in the 12 months before R; teammates = players of the same
    snapshot at the same club, their value dated <= R - 365 days, self excluded  (features_v2.club_strength)
  - static profile: age at R, height, position, sub-position, foot, citizenship.
Not used (contract v3): international caps/goals and contract end (stored only as of 2026), highest value,
clubs.total_market_value, IDs and names.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import features_v2 as F2

SNAPSHOT_YEARS = [2022, 2023, 2024, 2025, 2026]
TEST_YEAR = 2026
WINDOW_DAYS = 365


def ref_date(year: int) -> pd.Timestamp:
    return pd.Timestamp(f"{year}-06-12")


BASE_NUM = ["age", "height_in_cm", "games", "minutes", "goals", "assists", "yellow",
            "goals_per90", "assists_per90", "minutes_share"]
BASE_BIN = ["no_league"]
NUM_COLS = BASE_NUM + F2.VALUE_NUM + F2.FORM_NUM + F2.COMP_NUM + F2.CLUB_NUM
BIN_COLS = BASE_BIN + F2.VALUE_BIN + F2.CLUB_BIN
CAT_LOW = ["position", "sub_position", "foot"]
CAT_HIGH = ["league_id", "country_of_citizenship"]
CATS = CAT_LOW + CAT_HIGH
FEATURES = NUM_COLS + BIN_COLS + CATS
BANNED = {"international_caps", "international_goals", "intl_goals_per_cap", "caps_missing",
          "contract_months_left", "has_contract_info", "contract_expiring_12m",
          "highest_market_value_in_eur", "total_market_value", "market_value_in_eur", C.TARGET}


def static_profile(players: pd.DataFrame) -> pd.DataFrame:
    """Fields that do not change over time, with the Task 1 cleaning rules."""
    s = players.set_index("player_id")[["name", "date_of_birth", "height_in_cm", "position", "sub_position",
                                        "foot", "country_of_citizenship"]].copy()
    s["date_of_birth"] = pd.to_datetime(s["date_of_birth"])
    s.loc[s["height_in_cm"] < C.MIN_HEIGHT_CM, "height_in_cm"] = np.nan
    s["position"] = s["position"].replace("Missing", "Unknown").fillna("Unknown")
    s["sub_position"] = s["sub_position"].fillna("Unknown")
    s["foot"] = s["foot"].fillna("unknown")
    s["country_of_citizenship"] = s["country_of_citizenship"].fillna("Unknown")
    return s


def snapshot_population(val: pd.DataFrame, ref: pd.Timestamp) -> pd.DataFrame:
    """Players valued in (ref - 365 d, ref]: label = latest value; club and league from that same record."""
    w = val[(val["date"] > ref - pd.Timedelta(days=WINDOW_DAYS)) & (val["date"] <= ref)
            & (val["market_value_in_eur"] > 0)]
    last = w.sort_values(["player_id", "date"]).groupby("player_id").tail(1).set_index("player_id")
    return pd.DataFrame({"label_date": last["date"], "market_value_in_eur": last["market_value_in_eur"],
                         "current_club_id": last["current_club_id"],
                         "league_id": last["player_club_domestic_competition_id"]})


def match_12m(apps: pd.DataFrame, ids: pd.Index, ref: pd.Timestamp) -> pd.DataFrame:
    """Iteration-1 12-month match features (same formulas as src/features.py)."""
    w = apps[(apps["date"] > ref - pd.Timedelta(days=WINDOW_DAYS)) & (apps["date"] <= ref)]
    perf = w.groupby("player_id").agg(games=("date", "size"), minutes=("minutes_played", "sum"),
                                      goals=("goals", "sum"), assists=("assists", "sum"), yellow=("yellow_cards", "sum"))
    enough = perf["minutes"] >= C.MIN_MINUTES_FOR_RATES
    perf["goals_per90"] = np.where(enough, perf["goals"] / perf["minutes"] * 90, 0.0)
    perf["assists_per90"] = np.where(enough, perf["assists"] / perf["minutes"] * 90, 0.0)
    perf["minutes_share"] = (perf["minutes"] / (perf["games"] * 90)).clip(upper=1)
    return pd.DataFrame(index=ids).join(perf).fillna(0)


def build_snapshot(year: int, players: pd.DataFrame, val: pd.DataFrame, apps: pd.DataFrame,
                   games: pd.DataFrame) -> tuple[pd.DataFrame, F2.Audit]:
    ref = ref_date(year)
    audit = F2.Audit(ref=str(ref.date()), value_cut=str((ref - pd.Timedelta(days=F2.VALUE_GAP_DAYS)).date()))
    pop = snapshot_population(val, ref)
    ids = pop.index
    stat = static_profile(players).reindex(ids)
    t = pop.join(stat)
    t["age"] = (ref - t["date_of_birth"]).dt.days / 365.25
    t["no_league"] = t["league_id"].isna().astype(int)
    t["league_id"] = t["league_id"].fillna("UNKNOWN")
    members = pop[["current_club_id"]].reset_index()
    t = (t.join(match_12m(apps, ids, ref))
         .join(F2.value_history(val, ids, ref, audit))
         .join(F2.form_history(apps, ids, ref, audit))
         .join(F2.competition_minutes(apps, games, ids, ref))
         .join(F2.club_strength(games, members, val, ids, ref, audit)))
    audit.cleaning["players_not_in_players_csv"] = int(stat["date_of_birth"].isna().sum())
    audit.cleaning["label_date_max"] = str(t["label_date"].max().date())
    out = t[["name"] + FEATURES].copy()
    out[C.TARGET] = np.log1p(t["market_value_in_eur"])
    out.insert(0, "ref_date", ref)
    out = out.reset_index().rename(columns={"index": "player_id"})
    assert out["player_id"].is_unique
    return out, audit


def build_panel(players, val, apps, games, years=SNAPSHOT_YEARS):
    parts, audits = [], {}
    for y in years:
        snap, audit = build_snapshot(y, players, val, apps, games)
        parts.append(snap); audits[y] = audit
    return pd.concat(parts, ignore_index=True), audits


def native_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Feature frame for the boosting libraries: categories as pandas Categorical."""
    X = df[FEATURES].copy()
    for c in CATS:
        X[c] = pd.Categorical(X[c].fillna("Unknown"))
    return X


def make_preprocessor_v3():
    """For scikit-learn models (Ridge baseline): median impute + scale, one-hot (rare countries grouped)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    low = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    high = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False)
    return ColumnTransformer([("num", numeric, NUM_COLS), ("bin", "passthrough", BIN_COLS),
                              ("cat", low, CAT_LOW), ("cat_high", high, CAT_HIGH)],
                             verbose_feature_names_out=False).set_output(transform="pandas")
