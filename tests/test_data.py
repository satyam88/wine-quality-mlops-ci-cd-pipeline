# Tests for src/data.py: the prepared data must look the way the model expects
import pandas as pd
import pytest

from data import TARGET, prepare

SAMPLE = "tests/data/sample.csv"


@pytest.fixture(scope="module")
def df():
    return prepare(pd.read_csv(SAMPLE))


def test_no_duplicates(df):
    assert not df.duplicated().any()


def test_no_missing_values(df):
    assert df.isna().sum().sum() == 0


def test_column_names_have_no_spaces(df):
    assert all(" " not in c for c in df.columns)


def test_target_is_0_or_1(df):
    assert set(df[TARGET].unique()) <= {0, 1}


def test_11_features_plus_target(df):
    assert df.shape[1] == 12
