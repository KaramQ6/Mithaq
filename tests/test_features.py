import pytest
import pandas as pd
import numpy as np
from src.data.loader import load_german_credit, TARGET_COL
from src.data.features import build_features, encode_categoricals

def test_build_features_returns_numeric_only():
    df = load_german_credit()
    X, y = build_features(df)
    assert X.select_dtypes(include='object').empty

def test_target_not_in_features():
    df = load_german_credit()
    X, y = build_features(df)
    assert TARGET_COL not in X.columns

def test_no_infinite_values():
    df = load_german_credit()
    X, y = build_features(df)
    assert not np.isinf(X.values).any()

def test_correct_shapes():
    df = load_german_credit()
    X, y = build_features(df)
    assert X.shape[0] == 1000
    assert len(y) == 1000

def test_jordanian_proxy_features_exist():
    """
    هذه الميزات هي نظيرات أردنية:
    duration_months  ← مدة القرض (مثل JOF: loan_duration)
    credit_amount    ← مبلغ الطلب (مثل JOF: requested_amount)
    age              ← عمر صاحب المشروع
    """
    df = load_german_credit()
    X, y = build_features(df)
    for col in ["duration_months", "credit_amount", "age"]:
        assert col in X.columns
