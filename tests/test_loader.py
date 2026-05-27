import pytest
import pandas as pd
from src.data.loader import load_german_credit, FEATURE_NAMES, TARGET_COL

def test_load_returns_dataframe():
    df = load_german_credit()
    assert isinstance(df, pd.DataFrame)

def test_load_has_expected_columns():
    df = load_german_credit()
    assert TARGET_COL in df.columns
    assert len(df.columns) == len(FEATURE_NAMES) + 1

def test_load_no_missing_values():
    df = load_german_credit()
    assert df.isnull().sum().sum() == 0

def test_target_is_binary():
    df = load_german_credit()
    assert set(df[TARGET_COL].unique()).issubset({0, 1})

def test_correct_row_count():
    df = load_german_credit()
    assert len(df) == 1000
