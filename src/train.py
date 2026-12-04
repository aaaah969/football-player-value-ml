"""Task 3 as a script: 5-fold CV on the TRAINING split only, pick the winner, refit on all training rows.

    python -m src.train              # CV with the tuned settings recorded in models/task3_model_card.json
    python -m src.train --search     # rerun the Grid/Randomized searches first (slower, ~5 min)

The test split is never loaded here; src/evaluate.py is the only module that reads it.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from . import config as C
from .data import load_frozen_split
from .features import make_preprocessor

CV = KFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)

BASE = {
    "Dummy (median)": DummyRegressor(strategy="median"),
    "Ridge": Ridge(),
    "RandomForest": RandomForestRegressor(random_state=C.RANDOM_STATE, n_jobs=-1),
    "HistGB": HistGradientBoostingRegressor(random_state=C.RANDOM_STATE),
}
SEARCH = {
    "Ridge": (GridSearchCV, {"model__alpha": np.logspace(-3, 3, 13)}, {}),
    "RandomForest": (RandomizedSearchCV, {"model__n_estimators": [200, 400], "model__max_depth": [None, 15, 25],
                                          "model__min_samples_leaf": [1, 2, 4, 8],
                                          "model__max_features": ["sqrt", 0.3, 0.5]}, {"n_iter": 10}),
    "HistGB": (RandomizedSearchCV, {"model__learning_rate": loguniform(0.02, 0.3), "model__max_iter": [200, 400, 800],
                                    "model__max_leaf_nodes": [15, 31, 63], "model__min_samples_leaf": [10, 20, 40],
                                    "model__l2_regularization": [0.0, 0.1, 1.0]}, {"n_iter": 20}),
}
# Tuned settings found by the searches in notebooks/task3_model_comparison.ipynb (used unless --search).
TUNED = {
    "Ridge": {"alpha": 1.0},
    "RandomForest": {"n_estimators": 200, "min_samples_leaf": 2, "max_features": 0.5, "max_depth": None},
}


def make_pipe(estimator) -> Pipeline:
    return Pipeline([("prep", make_preprocessor()), ("model", estimator)])


def cv_score(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Manual 5-fold CV: preprocessing is re-fitted inside every fold (no leakage)."""
    r2, mae, ape, t = [], [], [], []
    for tr, va in CV.split(X):
        model = clone(pipe)
        t0 = time.perf_counter()
        model.fit(X.iloc[tr], y.iloc[tr])
        t.append(time.perf_counter() - t0)
        pred = model.predict(X.iloc[va])
        r2.append(r2_score(y.iloc[va], pred))
        mae.append(mean_absolute_error(y.iloc[va], pred))
        true_eur, pred_eur = np.expm1(y.iloc[va]), np.expm1(pred)
        ape.append(float(np.median(np.abs(pred_eur - true_eur) / true_eur) * 100))
    return {"CV R2 mean": np.mean(r2), "CV R2 std": np.std(r2, ddof=1), "CV MAE (log)": np.mean(mae),
            "median APE (%)": np.mean(ape), "fit time / fold (s)": np.mean(t)}


def search_settings(X: pd.DataFrame, y: pd.Series) -> dict:
    found = {}
    for name, (cls, space, extra) in SEARCH.items():
        kw = dict(cv=CV, scoring="r2", n_jobs=-1, refit=False, **extra)
        if cls is RandomizedSearchCV:
            kw["random_state"] = C.RANDOM_STATE
        base = clone(BASE[name]).set_params(n_jobs=1) if name == "RandomForest" else clone(BASE[name])
        s = cls(make_pipe(base), space, **kw).fit(X, y)
        found[name] = {k.replace("model__", ""): v for k, v in s.best_params_.items()}
        print(f"  search {name:12s} best CV R2 {s.best_score_:.3f}  {found[name]}")
    return found


def main(search: bool = False) -> pd.DataFrame:
    train, _ = load_frozen_split()                                   # the test half is discarded right here
    X, y = train[C.FEATURES], train[C.TARGET]
    card = json.loads((C.MODELS / "task3_model_card.json").read_text())
    tuned = search_settings(X, y) if search else {**TUNED, "HistGB": card["tuned_params"]}

    rows = []
    for name, est in BASE.items():
        stages = [("default", clone(est))]
        if name in tuned:
            stages.append(("tuned", clone(est).set_params(**tuned[name])))
        for stage, e in stages:
            res = cv_score(make_pipe(e), X, y)
            rows.append({"model": name, "stage": stage, **res})
            print(f"{name:15s} {stage:8s} CV R2 = {res['CV R2 mean']:.3f} ± {res['CV R2 std']:.3f}")
    table = pd.DataFrame(rows).sort_values("CV R2 mean", ascending=False).reset_index(drop=True)

    best = table[table["stage"] == "tuned"].iloc[0]
    est = clone(BASE[best["model"]]).set_params(**tuned[best["model"]])
    final = make_pipe(est).fit(X, y)                                 # refit on ALL training rows
    joblib.dump(final, C.MODELS / "src_best_pipeline.joblib")
    table.round(4).to_csv(C.MODELS / "src_cv_results.csv", index=False)
    print(f"\nWinner: {best['model']} (tuned), CV R2 {best['CV R2 mean']:.3f}. "
          "Saved models/src_best_pipeline.joblib and models/src_cv_results.csv")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", action="store_true", help="rerun the hyperparameter searches")
    main(**vars(ap.parse_args()))
