# Tests for src/features.py: training and live requests must get the same new columns
import pandas as pd
import pytest

from common import RAW_FEATURES
from data import prepare
from features import NEW_FEATURES, add_features

SAMPLE = "tests/data/sample.csv"


@pytest.fixture(scope="module")
def raw():
    return prepare(pd.read_csv(SAMPLE))[RAW_FEATURES]


def test_three_new_columns(raw):
    assert list(add_features(raw).columns) == RAW_FEATURES + NEW_FEATURES


def test_no_division_by_zero(raw):
    zero = raw.head(1).assign(total_sulfur_dioxide=0, volatile_acidity=0)
    assert add_features(zero).isna().sum().sum() == 0
    assert add_features(zero).abs().max().max() < 10_000


def test_measurements_do_not_change(raw):
    assert add_features(raw)[RAW_FEATURES].equals(raw)
