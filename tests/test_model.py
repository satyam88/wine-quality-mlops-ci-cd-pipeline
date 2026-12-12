# Tests for src/train.py: train on the small sample, so they finish in seconds
import time

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from data import TARGET, prepare
from train import MIN_AUC, PARAMS, evaluate, train

SAMPLE = "tests/data/sample.csv"


@pytest.fixture(scope="module")
def trained():
    df = prepare(pd.read_csv(SAMPLE))
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    return train(PARAMS[0], X_train, y_train), X_test, y_test


def test_quality_gate(trained):
    # The model must separate good from other wines: ROC AUC at least 0.80
    model, X_test, y_test = trained
    assert evaluate(model, X_test, y_test)["roc_auc"] >= MIN_AUC


def test_one_label_per_row(trained):
    # Smoke test: one prediction per wine, and every prediction is 0 or 1
    model, X_test, _ = trained
    predictions = model.predict(X_test.head(10))
    assert len(predictions) == 10
    assert set(predictions) <= {0, 1}


def test_more_alcohol_gives_better_wine(trained):
    # Behaviour test: the same wines with more alcohol must look better to the model
    model, X_test, _ = trained
    weak = X_test.head(50).copy()
    weak["alcohol"] = 9.0
    strong = weak.copy()
    strong["alcohol"] = 13.0
    assert model.predict_proba(strong)[:, 1].mean() > model.predict_proba(weak)[:, 1].mean()


def test_prediction_is_fast(trained):
    # Performance test: 100 predictions in under one second
    model, X_test, _ = trained
    start = time.perf_counter()
    model.predict(X_test.head(100))
    assert time.perf_counter() - start < 1.0
