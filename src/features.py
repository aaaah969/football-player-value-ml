"""Task 2 features (no target used) and the preprocessing that is fitted on training rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def profile_features(clean: pd.DataFrame) -> pd.DataFrame:
    feat = clean.copy()
    feat["age"] = (C.REF_DATE - feat["date_of_birth"]).dt.days / 365.25
    feat["age_sq"] = feat["age"] ** 2
    months = (feat["contract_expiration_date"] - C.REF_DATE).dt.days / 30.44
    feat["has_contract_info"] = months.notna().astype(int)
    feat["contract_months_left"] = months.clip(lower=0)              # missing stays NaN -> imputed in the pipeline
    feat["contract_expiring_12m"] = (months <= 12).astype(int)
    feat["intl_goals_per_cap"] = np.where(feat["international_caps"] > 0,
                                          feat["international_goals"] / feat["international_caps"].clip(lower=1), 0.0)
    return feat


def performance_features(apps: pd.DataFrame) -> pd.DataFrame:
    """Per-player counts in the 365 days up to REF_DATE (never later)."""
    start = C.REF_DATE - pd.Timedelta(days=365)
    window = apps[(apps["date"] > start) & (apps["date"] <= C.REF_DATE)]
    perf = window.groupby("player_id").agg(
        games=("date", "size"), minutes=("minutes_played", "sum"), goals=("goals", "sum"),
        assists=("assists", "sum"), yellow=("yellow_cards", "sum"), red=("red_cards", "sum"))
    enough = perf["minutes"] >= C.MIN_MINUTES_FOR_RATES
    perf["goals_per90"] = np.where(enough, perf["goals"] / perf["minutes"] * 90, 0.0)
    perf["assists_per90"] = np.where(enough, perf["assists"] / perf["minutes"] * 90, 0.0)
    perf["minutes_share"] = (perf["minutes"] / (perf["games"] * 90)).clip(upper=1)
    return perf


def build_table(clean: pd.DataFrame, apps: pd.DataFrame) -> pd.DataFrame:
    """One row per player: IDs + 26 features + log_value."""
    perf = performance_features(apps)
    feat = profile_features(clean).merge(perf.reset_index(), on="player_id", how="left")
    feat["has_recent_games"] = feat["games"].notna().astype(int)
    feat[list(perf.columns)] = feat[list(perf.columns)].fillna(0)    # no appearance = 0 games (true, not a guess)
    return pd.concat([feat[C.ID_COLS], feat[C.FEATURES], np.log1p(feat[C.TARGET_RAW]).rename(C.TARGET)], axis=1)


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    low = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    high = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False)
    return ColumnTransformer([("num", numeric, C.NUM_COLS), ("bin", "passthrough", C.BIN_COLS),
                              ("cat", low, C.CAT_LOW), ("cat_high", high, C.CAT_HIGH)],
                             verbose_feature_names_out=False).set_output(transform="pandas")
