"""Iteration 2 features: value history, multi-year form, competition mix and club strength.

Everything is computed relative to a reference date ``ref`` so the same code builds
  - the development table at ref = 2026-06-12 (config.REF_DATE), and
  - Test B later, at a new ref date T2, from a newer Transfermarkt download.

Leakage rules (contract v2, ml_pipeline/iteration2/PIPELINE.md):
  - valuations: only dates <= ref - 365 days (the last valuation on ref IS the target);
  - matches and club results: only dates <= ref;
  - clubs.total_market_value and highest_market_value_in_eur are never used.
Each builder returns the max source date it used, so tests can prove the cut-offs hold.
No target statistics are used anywhere, so nothing here needs fitting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

VALUE_GAP_DAYS = 365          # value history must be at least this old
FORM_WINDOW_DAYS = 365

# iteration-1 features kept (26 minus age_sq, red, has_recent_games: zero SHAP / exact duplicate of games == 0)
BASE_NUM = ["age", "height_in_cm", "international_caps", "international_goals", "intl_goals_per_cap",
            "contract_months_left", "games", "minutes", "goals", "assists", "yellow",
            "goals_per90", "assists_per90", "minutes_share"]
BASE_BIN = ["caps_missing", "no_league", "has_contract_info", "contract_expiring_12m"]
VALUE_NUM = ["prev_log_value", "prev_days_old", "prev_peak_log_value", "prev_n_valuations",
             "prev_log_value_1y_before", "prev_trend_1y"]
VALUE_BIN = ["has_prev_value"]
FORM_NUM = ["games_y2", "minutes_y2", "goals_y2", "assists_y2", "career_games", "career_minutes", "career_years"]
COMP_NUM = ["min12_domestic_league", "min12_domestic_cup", "min12_international_cup",
            "min12_national_team_competition", "min12_other"]
CLUB_NUM = ["club_ppg", "club_gd_pg", "club_last_pos", "teammates_mean_log_value_1y", "teammates_n_valued"]
CLUB_BIN = ["has_club_results"]
CAT_LOW = C.CAT_LOW
CAT_HIGH = C.CAT_HIGH

NUM_COLS = BASE_NUM + VALUE_NUM + FORM_NUM + COMP_NUM + CLUB_NUM
BIN_COLS = BASE_BIN + VALUE_BIN + CLUB_BIN
FEATURES = NUM_COLS + BIN_COLS + CAT_LOW + CAT_HIGH


@dataclass
class Audit:
    """Facts about one build: cut-offs, max dates actually used, cleaning counts."""
    ref: str
    value_cut: str
    max_valuation_date_used: str | None = None
    max_match_date_used: str | None = None
    max_club_game_date_used: str | None = None
    cleaning: dict = field(default_factory=dict)


# ------------------------------------------------------------------ loaders (read-only)
def load_valuations(path: Path = C.DATA / "player_valuations.csv") -> pd.DataFrame:
    return pd.read_csv(path, usecols=["player_id", "date", "market_value_in_eur"], parse_dates=["date"])


def load_appearances(path: Path = C.DATA / "appearances.csv") -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"],
                       usecols=["game_id", "player_id", "date", "goals", "assists", "minutes_played",
                                "yellow_cards", "red_cards"])


def load_games(path: Path = C.DATA / "games.csv") -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"],
                       usecols=["game_id", "date", "competition_type", "home_club_id", "away_club_id",
                                "home_club_goals", "away_club_goals", "home_club_position", "away_club_position"])


# ------------------------------------------------------------------ iteration-1 features at any ref date
def base_features(clean: pd.DataFrame, apps: pd.DataFrame, ref: pd.Timestamp) -> pd.DataFrame:
    """The iteration-1 profile + 12-month features (same formulas as src/features.py), at ``ref``."""
    feat = clean.copy()
    feat["age"] = (ref - feat["date_of_birth"]).dt.days / 365.25
    months = (feat["contract_expiration_date"] - ref).dt.days / 30.44
    feat["has_contract_info"] = months.notna().astype(int)
    feat["contract_months_left"] = months.clip(lower=0)
    feat["contract_expiring_12m"] = (months <= 12).astype(int)
    feat["intl_goals_per_cap"] = np.where(feat["international_caps"] > 0,
                                          feat["international_goals"] / feat["international_caps"].clip(lower=1), 0.0)
    w = apps[(apps["date"] > ref - pd.Timedelta(days=FORM_WINDOW_DAYS)) & (apps["date"] <= ref)]
    perf = w.groupby("player_id").agg(games=("date", "size"), minutes=("minutes_played", "sum"),
                                      goals=("goals", "sum"), assists=("assists", "sum"), yellow=("yellow_cards", "sum"))
    enough = perf["minutes"] >= C.MIN_MINUTES_FOR_RATES
    perf["goals_per90"] = np.where(enough, perf["goals"] / perf["minutes"] * 90, 0.0)
    perf["assists_per90"] = np.where(enough, perf["assists"] / perf["minutes"] * 90, 0.0)
    perf["minutes_share"] = (perf["minutes"] / (perf["games"] * 90)).clip(upper=1)
    feat = feat.merge(perf.reset_index(), on="player_id", how="left")
    feat[list(perf.columns)] = feat[list(perf.columns)].fillna(0)
    return feat.set_index("player_id")


# ------------------------------------------------------------------ new feature groups
def value_history(val: pd.DataFrame, ids: pd.Index, ref: pd.Timestamp, audit: Audit) -> pd.DataFrame:
    cut = ref - pd.Timedelta(days=VALUE_GAP_DAYS)
    v = val[val["player_id"].isin(ids)]
    n_zero = int((v["market_value_in_eur"] <= 0).sum())
    v = v[v["market_value_in_eur"] > 0]                                 # cleaning: a value of 0 is not a value
    old = v[v["date"] <= cut].sort_values(["player_id", "date"])
    audit.max_valuation_date_used = str(old["date"].max().date()) if len(old) else None
    audit.cleaning["valuations_zero_dropped"] = n_zero

    out = pd.DataFrame(index=ids)
    last = old.groupby("player_id").tail(1).set_index("player_id")
    out["prev_log_value"] = np.log1p(last["market_value_in_eur"])
    out["prev_days_old"] = (cut - last["date"]).dt.days
    out["prev_peak_log_value"] = np.log1p(old.groupby("player_id")["market_value_in_eur"].max())
    out["prev_n_valuations"] = old.groupby("player_id").size()
    before = old[old["date"] <= cut - pd.Timedelta(days=365)].groupby("player_id").tail(1).set_index("player_id")
    out["prev_log_value_1y_before"] = np.log1p(before["market_value_in_eur"])
    out["prev_trend_1y"] = out["prev_log_value"] - out["prev_log_value_1y_before"]
    out["has_prev_value"] = out["prev_log_value"].notna().astype(int)
    out["prev_n_valuations"] = out["prev_n_valuations"].fillna(0)
    return out


def form_history(apps: pd.DataFrame, ids: pd.Index, ref: pd.Timestamp, audit: Audit) -> pd.DataFrame:
    a = apps[apps["date"] <= ref]
    audit.max_match_date_used = str(a["date"].max().date()) if len(a) else None
    y1 = ref - pd.Timedelta(days=FORM_WINDOW_DAYS)
    y2 = ref - pd.Timedelta(days=2 * FORM_WINDOW_DAYS)
    w2 = a[(a["date"] > y2) & (a["date"] <= y1)]
    out = pd.DataFrame(index=ids)
    out = out.join(w2.groupby("player_id").agg(games_y2=("date", "size"), minutes_y2=("minutes_played", "sum"),
                                               goals_y2=("goals", "sum"), assists_y2=("assists", "sum")))
    car = a.groupby("player_id").agg(career_games=("date", "size"), career_minutes=("minutes_played", "sum"),
                                     first=("date", "min"))
    car["career_years"] = (ref - car.pop("first")).dt.days / 365.25
    out = out.join(car)
    return out.fillna(0)                                               # no appearance = 0 (a true count)


def competition_minutes(apps: pd.DataFrame, games: pd.DataFrame, ids: pd.Index, ref: pd.Timestamp) -> pd.DataFrame:
    w = apps[(apps["date"] > ref - pd.Timedelta(days=FORM_WINDOW_DAYS)) & (apps["date"] <= ref)]
    w = w.merge(games[["game_id", "competition_type"]], on="game_id", how="left")
    w["competition_type"] = w["competition_type"].fillna("other")
    pt = w.pivot_table(index="player_id", columns="competition_type", values="minutes_played", aggfunc="sum")
    pt = pt.rename(columns=lambda c: f"min12_{c}")
    out = pd.DataFrame(index=ids).join(pt)
    for c in COMP_NUM:
        if c not in out:
            out[c] = 0.0
    return out[COMP_NUM].fillna(0)


def club_strength(games: pd.DataFrame, players: pd.DataFrame, val: pd.DataFrame, ids: pd.Index,
                  ref: pd.Timestamp, audit: Audit) -> pd.DataFrame:
    """Current club (players.current_club_id on ref): league results in the last 12 months and
    teammates' mean value dated <= ref - 365 days, the player excluded."""
    g = games[(games["date"] > ref - pd.Timedelta(days=FORM_WINDOW_DAYS)) & (games["date"] <= ref)
              & (games["competition_type"] == "domestic_league")]
    audit.max_club_game_date_used = str(g["date"].max().date()) if len(g) else None
    home = pd.DataFrame({"club_id": g["home_club_id"], "gf": g["home_club_goals"], "ga": g["away_club_goals"],
                         "pos": g["home_club_position"], "date": g["date"]})
    away = pd.DataFrame({"club_id": g["away_club_id"], "gf": g["away_club_goals"], "ga": g["home_club_goals"],
                         "pos": g["away_club_position"], "date": g["date"]})
    m = pd.concat([home, away]).sort_values("date")
    m["pts"] = np.select([m["gf"] > m["ga"], m["gf"] == m["ga"]], [3, 1], 0)
    m["gd"] = m["gf"] - m["ga"]
    club = m.groupby("club_id").agg(club_ppg=("pts", "mean"), club_gd_pg=("gd", "mean"),
                                    club_last_pos=("pos", "last"))

    # teammates' past value: every player in players.csv at that club, values dated <= cut, self excluded
    cut = ref - pd.Timedelta(days=VALUE_GAP_DAYS)
    v = val[(val["date"] <= cut) & (val["market_value_in_eur"] > 0)].sort_values("date")
    last = v.groupby("player_id").tail(1).set_index("player_id")["market_value_in_eur"]
    pl = players[["player_id", "current_club_id"]].copy()
    pl["v"] = pl["player_id"].map(last)
    grp = pl.groupby("current_club_id")["v"]
    club_sum, club_n = grp.transform("sum"), grp.transform("count")
    own_has = pl["v"].notna().astype(int)
    pl["teammates_n_valued"] = club_n - own_has
    mean_others = (club_sum - pl["v"].fillna(0)) / pl["teammates_n_valued"].where(pl["teammates_n_valued"] > 0)
    pl["teammates_mean_log_value_1y"] = np.log1p(mean_others)          # NaN when no teammate has a past value

    out = pl.set_index("player_id").loc[lambda d: d.index.isin(ids)]
    out = out.merge(club, left_on="current_club_id", right_index=True, how="left")
    out["has_club_results"] = out["club_ppg"].notna().astype(int)
    audit.cleaning["teammates_value_missing"] = int(out["teammates_mean_log_value_1y"].isna().sum())
    audit.cleaning["club_results_missing"] = int(out["club_ppg"].isna().sum())
    return out[CLUB_NUM + CLUB_BIN].reindex(ids)


# ------------------------------------------------------------------ preprocessing (fitted inside each CV fold)
def make_preprocessor_v2():
    """Median impute + scale for numbers, one-hot for categories (rare countries grouped), as in iteration 1."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    low = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    high = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False)
    return ColumnTransformer([("num", numeric, NUM_COLS), ("bin", "passthrough", BIN_COLS),
                              ("cat", low, CAT_LOW), ("cat_high", high, CAT_HIGH)],
                             verbose_feature_names_out=False).set_output(transform="pandas")


# ------------------------------------------------------------------ one table
def build_table_v2(players_raw: pd.DataFrame, clean: pd.DataFrame, apps: pd.DataFrame, val: pd.DataFrame,
                   games: pd.DataFrame, ref: pd.Timestamp = C.REF_DATE) -> tuple[pd.DataFrame, Audit]:
    """One row per player in ``clean``: IDs + FEATURES + log_value (when the target column exists)."""
    audit = Audit(ref=str(ref.date()), value_cut=str((ref - pd.Timedelta(days=VALUE_GAP_DAYS)).date()))
    base = base_features(clean, apps, ref)
    ids = base.index
    t = (base.join(value_history(val, ids, ref, audit))
         .join(form_history(apps, ids, ref, audit))
         .join(competition_minutes(apps, games, ids, ref))
         .join(club_strength(games, players_raw, val, ids, ref, audit)))
    cols = ["name"] + FEATURES
    out = t[cols].copy()
    if C.TARGET_RAW in t:
        out[C.TARGET] = np.log1p(t[C.TARGET_RAW])
    out = out.reset_index()
    assert out["player_id"].is_unique, "one row per player"
    return out, audit
