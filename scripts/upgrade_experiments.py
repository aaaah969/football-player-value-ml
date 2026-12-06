"""Upgrade experiments: new feature groups and model settings, measured with 5-fold CV on the TRAINING split only.

    .venv\\Scripts\\python.exe scripts\\upgrade_experiments.py

Same folds as src/train.py (KFold 5, shuffle, seed 42, rows in task2_train.csv order).
The test split (data/processed/task2_test.csv) is NEVER read here.
Every new feature uses only data dated on or before a cut-off that is earlier than the target snapshot:
  - previous market value: valuations dated <= REF_DATE - 365 days (2025-06-12)
  - match form / club results: games dated <= REF_DATE (2026-06-12)
  - club total market value is NOT used (it contains the player's own value).
Output: models/upgrade_experiments.csv and models/upgrade_by_group.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

CV = KFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
TUNED = dict(l2_regularization=1.0, learning_rate=0.06877172495876586, max_iter=800,
             max_leaf_nodes=31, min_samples_leaf=40, random_state=C.RANDOM_STATE)
PREV_CUT = C.REF_DATE - pd.Timedelta(days=365)
PREV2_CUT = C.REF_DATE - pd.Timedelta(days=730)


# ---------------------------------------------------------------- new features (no target used)
def prev_value_features(ids: pd.Series, cut: pd.Timestamp, prefix: str = "prev") -> pd.DataFrame:
    v = pd.read_csv(C.DATA / "player_valuations.csv", usecols=["player_id", "date", "market_value_in_eur"],
                    parse_dates=["date"])
    v = v[v["player_id"].isin(ids)]
    old = v[v["date"] <= cut].sort_values("date")
    last = old.groupby("player_id").tail(1).set_index("player_id")
    out = pd.DataFrame(index=pd.Index(ids.unique(), name="player_id"))
    out[f"{prefix}_log_value"] = np.log1p(last["market_value_in_eur"])
    out[f"{prefix}_days_old"] = (cut - last["date"]).dt.days
    out[f"{prefix}_peak_log_value"] = np.log1p(old.groupby("player_id")["market_value_in_eur"].max())
    out[f"{prefix}_n_valuations"] = old.groupby("player_id").size()
    two = v[v["date"] <= cut - pd.Timedelta(days=365)].sort_values("date").groupby("player_id").tail(1)
    out[f"{prefix}_log_value_1y_before"] = np.log1p(two.set_index("player_id")["market_value_in_eur"])
    out[f"{prefix}_trend_1y"] = out[f"{prefix}_log_value"] - out[f"{prefix}_log_value_1y_before"]
    out[f"has_{prefix}_value"] = out[f"{prefix}_log_value"].notna().astype(int)
    out[f"{prefix}_n_valuations"] = out[f"{prefix}_n_valuations"].fillna(0)
    return out


def load_apps() -> pd.DataFrame:
    apps = pd.read_csv(C.DATA / "appearances.csv", parse_dates=["date"],
                       usecols=["game_id", "player_id", "player_club_id", "date", "competition_id",
                                "goals", "assists", "minutes_played"])
    apps = apps[apps["date"] <= C.REF_DATE]
    games = pd.read_csv(C.DATA / "games.csv", usecols=["game_id", "competition_type"])
    return apps.merge(games, on="game_id", how="left")


def form_features(apps: pd.DataFrame) -> pd.DataFrame:
    """Older form (year before the current 12 months), career totals and minutes by competition type."""
    out = pd.DataFrame()
    w2 = apps[(apps["date"] > PREV2_CUT) & (apps["date"] <= PREV_CUT)]
    g2 = w2.groupby("player_id").agg(games_y2=("date", "size"), minutes_y2=("minutes_played", "sum"),
                                     goals_y2=("goals", "sum"), assists_y2=("assists", "sum"))
    car = apps.groupby("player_id").agg(career_games=("date", "size"), career_minutes=("minutes_played", "sum"),
                                        first_app_date=("date", "min"))
    car["career_years"] = (C.REF_DATE - car.pop("first_app_date")).dt.days / 365.25
    w1 = apps[apps["date"] > PREV_CUT]
    typ = w1.pivot_table(index="player_id", columns="competition_type", values="minutes_played",
                         aggfunc="sum", fill_value=0)
    typ = typ.rename(columns=lambda c: f"min12_{c}")
    out = g2.join(car, how="outer").join(typ, how="outer")
    return out


def club_features(players: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
    """Strength of the player's current club: league results in the last 12 months, plus teammates' value one year ago."""
    g = pd.read_csv(C.DATA / "games.csv", parse_dates=["date"],
                    usecols=["date", "competition_type", "home_club_id", "away_club_id", "home_club_goals",
                             "away_club_goals", "home_club_position", "away_club_position"])
    g = g[(g["date"] > PREV_CUT) & (g["date"] <= C.REF_DATE) & (g["competition_type"] == "domestic_league")]
    home = pd.DataFrame({"club_id": g["home_club_id"], "gf": g["home_club_goals"], "ga": g["away_club_goals"],
                         "pos": g["home_club_position"], "date": g["date"]})
    away = pd.DataFrame({"club_id": g["away_club_id"], "gf": g["away_club_goals"], "ga": g["home_club_goals"],
                         "pos": g["away_club_position"], "date": g["date"]})
    m = pd.concat([home, away])
    m["pts"] = np.select([m["gf"] > m["ga"], m["gf"] == m["ga"]], [3, 1], 0)
    m = m.sort_values("date")
    club = m.groupby("club_id").agg(club_ppg=("pts", "mean"), club_gd_pg=("gf", "mean"), club_ga_pg=("ga", "mean"),
                                    club_last_pos=("pos", "last"))
    club["club_gd_pg"] = club["club_gd_pg"] - club.pop("club_ga_pg")

    # teammates' market value one year ago (self excluded) -> club wealth without the target
    pv = prev_value_features(players["player_id"], PREV_CUT, "tm")[["tm_log_value"]]
    pl = players[["player_id", "current_club_id"]].merge(pv, left_on="player_id", right_index=True, how="left")
    pl["v"] = np.expm1(pl["tm_log_value"])
    grp = pl.groupby("current_club_id")["v"]
    pl["club_sum"], pl["club_n"] = grp.transform("sum"), grp.transform("count")
    own = pl["v"].fillna(0)
    pl["teammates_mean_log_value_1y"] = np.log1p((pl["club_sum"] - own) / (pl["club_n"] - pl["v"].notna()).clip(lower=1))
    out = pl.set_index("player_id")[["current_club_id", "teammates_mean_log_value_1y"]]
    out = out.merge(club, left_on="current_club_id", right_index=True, how="left").drop(columns="current_club_id")
    return out.loc[out.index.isin(ids)]


# ---------------------------------------------------------------- model + CV
def make_pipe(num_cols: list[str], est=None, encoder: str = "onehot") -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=False)), ("scale", StandardScaler())])
    low = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    if encoder == "target":
        high = TargetEncoder(random_state=C.RANDOM_STATE)    # cross-fitted inside fit(): fold-safe
    else:
        high = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False)
    prep = ColumnTransformer([("num", numeric, num_cols), ("bin", "passthrough", C.BIN_COLS),
                              ("cat", low, C.CAT_LOW), ("cat_high", high, C.CAT_HIGH)],
                             verbose_feature_names_out=False)
    return Pipeline([("prep", prep), ("model", est if est is not None else HistGradientBoostingRegressor(**TUNED))])


def cv_oof(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> tuple[dict, np.ndarray]:
    oof = np.zeros(len(y))
    r2, ape, iters, t = [], [], [], []
    for tr, va in CV.split(X):
        m = clone(pipe)
        t0 = time.perf_counter()
        m.fit(X.iloc[tr], y.iloc[tr])
        t.append(time.perf_counter() - t0)
        p = m.predict(X.iloc[va])
        oof[va] = p
        r2.append(r2_score(y.iloc[va], p))
        te, pe = np.expm1(y.iloc[va]), np.expm1(p)
        ape.append(np.median(np.abs(pe - te) / te) * 100)
        iters.append(getattr(m.named_steps["model"], "n_iter_", np.nan))
    return {"CV R2 mean": np.mean(r2), "CV R2 std": np.std(r2, ddof=1), "median APE (%)": np.mean(ape),
            "trees used (mean)": np.mean(iters), "fit s/fold": np.mean(t)}, oof


def main() -> None:
    train = pd.read_csv(C.PROCESSED / "task2_train.csv")          # TRAIN ONLY
    y = train[C.TARGET]
    players = pd.read_csv(C.DATA / "players.csv", usecols=["player_id", "current_club_id"])
    print("building features ...")
    prev = prev_value_features(train["player_id"], PREV_CUT)
    apps = load_apps()
    form = form_features(apps)
    club = club_features(players, train["player_id"])
    leak = prev_value_features(train["player_id"], C.REF_DATE, "last")[["last_log_value"]]

    X = (train.set_index("player_id")
         .join(prev).join(form).join(club).join(leak).reset_index())
    for c in list(form.columns):
        X[c] = X[c].fillna(0)                                      # no appearance = 0 (true count)
    P = [c for c in prev.columns]
    F = list(form.columns)
    K = list(club.columns)
    NT = [c for c in F if c.startswith("min12_")]
    F_old = [c for c in F if c not in NT]

    nl = len(C.NUM_COLS)
    runs = [
        ("A. baseline (26 features)", C.NUM_COLS, {}, "onehot"),
        ("B. + previous value (<= ref-365d) + trend", C.NUM_COLS + P, {}, "onehot"),
        ("C. + older form (year 2) + career totals", C.NUM_COLS + F_old, {}, "onehot"),
        ("D. + minutes by competition type (cups, intl, nat. team)", C.NUM_COLS + NT, {}, "onehot"),
        ("E. + club strength (results, teammates' value 1y ago)", C.NUM_COLS + K, {}, "onehot"),
        ("F. all new features (B+C+D+E)", C.NUM_COLS + P + F + K, {}, "onehot"),
        ("G. F + target encoding (league, country) in-fold", C.NUM_COLS + P + F + K, {}, "target"),
        ("H. F + no early stopping, lr 0.03, 1500 trees", C.NUM_COLS + P + F + K,
         dict(early_stopping=False, learning_rate=0.03, max_iter=1500), "onehot"),
        ("I. A + no early stopping, lr 0.03, 1500 trees", C.NUM_COLS,
         dict(early_stopping=False, learning_rate=0.03, max_iter=1500), "onehot"),
        ("J. F + absolute error loss", C.NUM_COLS + P + F + K, dict(loss="absolute_error"), "onehot"),
        ("X. LEAK CHECK: last value <= ref date (forbidden)", C.NUM_COLS + ["last_log_value"], {}, "onehot"),
    ]
    rows, oofs = [], {}
    for name, num, params, enc in runs:
        est = HistGradientBoostingRegressor(**{**TUNED, **params})
        res, oof = cv_oof(make_pipe(num, est, enc), X, y)
        oofs[name[:1]] = oof
        rows.append({"experiment": name, "n numeric": len(num), "new numeric": len(num) - nl, **res})
        print(f"{name:62s} R2 {res['CV R2 mean']:.4f} ± {res['CV R2 std']:.4f}  APE {res['median APE (%)']:.1f}%  "
              f"trees {res['trees used (mean)']:.0f}")

    # separate model for players without match data vs the global model (same folds, OOF on that subset)
    nm = (X["has_recent_games"] == 0).to_numpy()
    sep_oof = np.full(len(y), np.nan)
    num = C.NUM_COLS + P + F + K
    for tr, va in CV.split(X):
        trs, vas = tr[nm[tr]], va[nm[va]]
        m = make_pipe(num).fit(X.iloc[trs], y.iloc[trs])
        sep_oof[vas] = m.predict(X.iloc[vas])
    oofs["S"] = np.where(nm, sep_oof, oofs["F"])

    def grp(mask, key):
        p, t = oofs[key][mask], y.to_numpy()[mask]
        return r2_score(t, p), np.median(np.abs(np.expm1(p) - np.expm1(t)) / np.expm1(t)) * 100

    by = []
    has_prev = X["has_prev_value"].to_numpy() == 1
    young = (X["age"] < 21).to_numpy()
    arg = (X["league_id"] == "ARG1").to_numpy()
    for key, label in [("A", "baseline"), ("F", "all new features"), ("S", "F + separate no-match model")]:
        for gname, mask in [("all", np.ones(len(y), bool)), ("no match data", nm), ("with match data", ~nm),
                            ("no previous value", ~has_prev), ("age < 21", young), ("ARG1", arg)]:
            r2, ape = grp(mask, key)
            by.append({"model": label, "group": gname, "players": int(mask.sum()), "OOF R2": r2, "median APE (%)": ape})
    pd.DataFrame(rows).round(4).to_csv(C.MODELS / "upgrade_experiments.csv", index=False)
    pd.DataFrame(by).round(4).to_csv(C.MODELS / "upgrade_by_group.csv", index=False)
    print(pd.DataFrame(by).round(3).to_string(index=False))
    print("saved models/upgrade_experiments.csv and models/upgrade_by_group.csv")


if __name__ == "__main__":
    main()
