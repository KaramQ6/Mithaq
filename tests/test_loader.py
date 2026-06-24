import pandas as pd
from src.data.loader import load_mithaq_data, FEATURE_NAMES, ANALYTICAL_COLS, TARGET_COL

# ميزات ديموغرافية محرّمة يجب ألا تظهر إطلاقاً
FORBIDDEN_DEMOGRAPHIC = [
    "personal_status_sex", "foreign_worker", "age", "sex", "gender", "nationality",
]


def test_load_returns_dataframe():
    df = load_mithaq_data()
    assert isinstance(df, pd.DataFrame)


def test_load_has_expected_columns():
    df = load_mithaq_data()
    assert TARGET_COL in df.columns
    for col in FEATURE_NAMES:
        assert col in df.columns, f"missing feature: {col}"
    for col in ANALYTICAL_COLS:
        assert col in df.columns, f"missing analytical col: {col}"


def test_load_no_missing_values():
    df = load_mithaq_data()
    assert df.isnull().sum().sum() == 0


def test_target_is_binary():
    df = load_mithaq_data()
    assert set(df[TARGET_COL].unique()).issubset({0, 1})


def test_correct_row_count():
    df = load_mithaq_data()
    assert len(df) == 5000


def test_no_demographic_features():
    """⚠️ فحص العدالة: لا يجوز وجود أي ميزة ديموغرافية في البيانات."""
    df = load_mithaq_data()
    for col in FORBIDDEN_DEMOGRAPHIC:
        assert col not in df.columns, f"forbidden demographic feature present: {col}"
