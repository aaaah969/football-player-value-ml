"""The ONLY module that reads the test split. It scores the final model at most once.

    python -m src.evaluate

guard.final_test checks the frame is the frozen test set and refuses a second evaluation unless
ml_pipeline/PIPELINE.md records a user-approved override. Our single evaluation already happened in
notebooks/task3_model_comparison.ipynb (test R2 0.7335), so this script now prints that frozen result
and recomputes the metrics from the predictions saved at that moment (no new look at the test set).
"""
from __future__ import annotations

import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from . import config as C
from .data import load_frozen_split

sys.path.insert(0, str(C.STATE))
import guard  # noqa: E402


def metrics(y_log: pd.Series, pred_log: np.ndarray) -> dict:
    true_eur, pred_eur = np.expm1(y_log), np.expm1(pred_log)
    return {"R2 (log)": r2_score(y_log, pred_log), "MAE (log)": mean_absolute_error(y_log, pred_log),
            "RMSE (log)": root_mean_squared_error(y_log, pred_log),
            "MAE (EUR)": mean_absolute_error(true_eur, pred_eur),
            "median APE (%)": float(np.median(np.abs(pred_eur - true_eur) / true_eur) * 100)}


def main(model_file: str = "task3_best_pipeline.joblib") -> dict:
    _, test = load_frozen_split()
    test = test[C.ID_COLS + C.FEATURES + [C.TARGET]]
    # joblib uses pickle: safe here because we load a model file this project created.
    model = joblib.load(C.MODELS / model_file)
    try:
        score = guard.final_test(lambda X: model.predict(X[C.FEATURES]), test, target=C.TARGET, metric_fn=r2_score,
                                 state_dir=C.STATE, pipeline_md=C.STATE / "PIPELINE.md")
        print(f"Test set scored once: R2 (log) = {score:.4f} (logged in ml_pipeline/PIPELINE.md)")
        pred = model.predict(test[C.FEATURES])
    except guard.TestSetAlreadyUsed:
        logged = [l for l in (C.STATE / "PIPELINE.md").read_text(encoding="utf-8").splitlines()
                  if "Step 14 final test" in l]
        print("The test set was already used once; it will not be scored again.", *logged, sep="\n  ")
        frozen = pd.read_csv(C.MODELS / "task3_test_predictions.csv")
        assert frozen["player_id"].tolist() == test["player_id"].tolist(), "frozen predictions do not match the test set"
        pred = frozen["pred_log"].to_numpy()
    result = metrics(test[C.TARGET], pred)
    for k, v in result.items():
        print(f"  {k:15s} {v:,.4f}")
    return result


if __name__ == "__main__":
    main()
