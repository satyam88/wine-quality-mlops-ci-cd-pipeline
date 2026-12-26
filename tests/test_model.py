# Tests for the model code: train on the small sample, so they finish in seconds
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from common import RAW_FEATURES
from data import TARGET, prepare
from final_test import run_checks
from train import PARAMS, build_model

SAMPLE = "tests/data/sample.csv"


@pytest.fixture(scope="module")
def trained():
    df = prepare(pd.read_csv(SAMPLE))
    train, test = train_test_split(df, test_size=0.3, random_state=42, stratify=df[TARGET])
    return build_model(PARAMS[0]).fit(train[RAW_FEATURES], train[TARGET]), test


def test_model_needs_only_the_11_measurements(trained):
    # The new features are made inside the model
    model, test = trained
    assert len(model.predict(test[RAW_FEATURES].head(10))) == 10


def test_good_model_passes_every_check(trained):
    model, test = trained
    _, checks = run_checks(model, test[RAW_FEATURES], test[TARGET])
    assert [name for name, passed, _ in checks if not passed] == []


def test_wrong_answers_fail_the_quality_gate(trained):
    # The same model, judged against swapped answers, must be stopped
    model, test = trained
    _, checks = run_checks(model, test[RAW_FEATURES], 1 - test[TARGET])
    name, passed, _ = checks[0]
    assert name == "Quality gate" and not passed
