"""Tests for the src/ modules: they must reproduce the notebooks exactly and never re-use the test set.

Run from the repo root:  python -m pytest tests -q
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C, data, evaluate, features, train  # noqa: E402

HAS_APPS = (C.DATA / "appearances.csv").is_file()


@pytest.fixture(scope="module")
def clean():
    return data.clean(data.select_scope(data.load_players()))


@pytest.fixture(scope="module")
def frozen():
    return data.load_frozen_split()


def test_task1_cleaning_matches_saved_file(clean):
    saved = pd.read_csv(C.PROCESSED / "players_task1_clean.csv",
                        parse_dates=["date_of_birth", "contract_expiration_date"])
    assert list(clean.columns) == list(saved.columns)
    assert len(clean) == len(saved) == 18_404
    pd.testing.assert_frame_equal(clean.reset_index(drop=True), saved, check_dtype=False)


def test_leak_column_is_gone(clean):
    assert "highest_market_value_in_eur" not in clean.columns
    assert clean["height_in_cm"].min() >= C.MIN_HEIGHT_CM


@pytest.mark.skipif(not HAS_APPS, reason="data/appearances.csv is git-ignored; download it to run")
def test_features_and_split_reproduce_task2(clean, frozen):
    table = features.build_table(clean, data.load_appearances())
    tr, te = data.split(table)                        # raises if the test fingerprint differs
    for rebuilt, saved in zip((tr, te), frozen):
        assert list(rebuilt.columns) == list(saved.columns)
        num = rebuilt.select_dtypes("number").columns
        np.testing.assert_allclose(rebuilt[num].to_numpy(float), saved[num].to_numpy(float), equal_nan=True, atol=1e-9)
        txt = rebuilt.columns.difference(num)
        assert (rebuilt[txt].astype(str) == saved[txt].astype(str)).all().all()


def test_preprocessor_matches_saved(frozen):
    train_df, _ = frozen
    X = train_df[C.FEATURES]
    # joblib uses pickle: safe here because we load our own Task 2 file.
    saved = joblib.load(C.MODELS / "task2_preprocessor.joblib")
    ours = features.make_preprocessor().fit(X)
    assert list(ours.get_feature_names_out()) == list(saved.get_feature_names_out())
    np.testing.assert_allclose(ours.transform(X).to_numpy(), saved.transform(X).to_numpy())


def test_training_reproduces_saved_model(frozen):
    train_df, _ = frozen
    X, y = train_df[C.FEATURES], train_df[C.TARGET]
    params = json.loads((C.MODELS / "task3_model_card.json").read_text())["tuned_params"]
    ours = train.make_pipe(HistGradientBoostingRegressor(random_state=C.RANDOM_STATE, **params)).fit(X, y)
    # joblib uses pickle: safe here because we load our own Task 3 file.
    saved = joblib.load(C.MODELS / "task3_best_pipeline.joblib")
    np.testing.assert_allclose(ours.predict(X.head(500)), saved.predict(X.head(500)), atol=1e-9)


def test_cv_never_sees_test_rows(frozen):
    train_df, test_df = frozen
    assert set(train_df["player_id"]).isdisjoint(test_df["player_id"])
    folds = list(train.CV.split(train_df))
    assert sum(len(va) for _, va in folds) == len(train_df)          # folds cover train rows only


def test_evaluate_does_not_touch_test_again():
    state_file = C.STATE / ".guard_state.json"
    before = json.loads(state_file.read_text())["test_touches"]
    assert before >= 1                                               # the single evaluation already happened
    result = evaluate.main()
    assert json.loads(state_file.read_text())["test_touches"] == before
    assert result["R2 (log)"] == pytest.approx(0.7335, abs=1e-4)
