import numpy as np
from src.data.loader import load_mithaq_data, TARGET_COL, ANALYTICAL_COLS
from src.data.features import build_features, encode_categoricals, CATEGORICAL_COLS

FORBIDDEN_DEMOGRAPHIC = [
    "personal_status_sex", "foreign_worker", "age", "sex", "gender", "nationality",
]


def test_build_features_returns_numeric_only():
    df = load_mithaq_data()
    X, y = build_features(df)
    assert X.select_dtypes(include="object").empty


def test_target_not_in_features():
    df = load_mithaq_data()
    X, y = build_features(df)
    assert TARGET_COL not in X.columns


def test_governorate_excluded_from_features():
    """المحافظة حقل تحليلي فقط ويجب استبعاده من X."""
    df = load_mithaq_data()
    X, y = build_features(df)
    for col in ANALYTICAL_COLS:
        assert col not in X.columns


def test_no_demographic_features_in_X():
    df = load_mithaq_data()
    X, y = build_features(df)
    for col in FORBIDDEN_DEMOGRAPHIC:
        assert col not in X.columns


def test_only_sector_is_categorical():
    assert CATEGORICAL_COLS == ["sector"]


def test_no_infinite_values():
    df = load_mithaq_data()
    X, y = build_features(df)
    assert not np.isinf(X.values).any()


def test_correct_shapes():
    df = load_mithaq_data()
    X, y = build_features(df)
    assert X.shape[0] == 5000
    assert len(y) == 5000


def test_key_behavioral_features_exist():
    """الإشارات السلوكية الأردنية الأساسية يجب أن تكون ضمن الميزات."""
    df = load_mithaq_data()
    X, y = build_features(df)
    for col in ["bill_ontime_ratio", "inflow_volatility", "cliq_unique_counterparties", "sector"]:
        assert col in X.columns


def test_sector_encoding_is_stable():
    """ترميز القطاع ثابت ومستقل عن ترتيب الصفوف (نفس القيمة → نفس الرمز)."""
    import pandas as pd
    a = encode_categoricals(pd.DataFrame({"sector": ["agriculture"]}))["sector"].iloc[0]
    b = encode_categoricals(pd.DataFrame({"sector": ["tech", "agriculture"]}))["sector"].iloc[1]
    assert a == b
