"""
فحص السلامة الإلزامي للبيانات الاصطناعية:
يجب أن يرتبط default_risk منطقياً مع الإشارات الرئيسية (سببية التوليد).
"""
import pandas as pd
from src.data.synthetic import generate_synthetic_portfolio, SECTORS, GOVERNORATES

FORBIDDEN_DEMOGRAPHIC = [
    "personal_status_sex", "foreign_worker", "age", "sex", "gender", "nationality",
]


def test_reproducible_with_seed():
    a = generate_synthetic_portfolio(n=1000, seed=42)
    b = generate_synthetic_portfolio(n=1000, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_class_balance_in_range():
    """نسبة الفئة الموجبة (تعثّر) يجب أن تكون ضمن 28–32% تقريباً."""
    df = generate_synthetic_portfolio(n=5000, seed=42)
    rate = df["default_risk"].mean()
    assert 0.25 <= rate <= 0.35, f"unexpected default rate: {rate:.3f}"


def test_ontime_ratio_signal_is_logical():
    """متوسط نسبة الدفع بالموعد للمتعثرين يجب أن يكون أقل من غير المتعثرين."""
    df = generate_synthetic_portfolio(n=5000, seed=42)
    good = df[df["default_risk"] == 0]["bill_ontime_ratio"].mean()
    bad = df[df["default_risk"] == 1]["bill_ontime_ratio"].mean()
    assert bad < good, f"defaulters ({bad:.3f}) should pay on-time less than non-defaulters ({good:.3f})"


def test_volatility_signal_is_logical():
    """متوسط تذبذب الدخل للمتعثرين يجب أن يكون أعلى من غير المتعثرين."""
    df = generate_synthetic_portfolio(n=5000, seed=42)
    good = df[df["default_risk"] == 0]["inflow_volatility"].mean()
    bad = df[df["default_risk"] == 1]["inflow_volatility"].mean()
    assert bad > good, f"defaulters volatility ({bad:.3f}) should exceed non-defaulters ({good:.3f})"


def test_cliq_network_signal_is_logical():
    """شبكة CliQ للمتعثرين أضيق من غير المتعثرين (اتساع الثقة)."""
    df = generate_synthetic_portfolio(n=5000, seed=42)
    good = df[df["default_risk"] == 0]["cliq_unique_counterparties"].mean()
    bad = df[df["default_risk"] == 1]["cliq_unique_counterparties"].mean()
    assert bad < good


def test_feature_ranges_respected():
    df = generate_synthetic_portfolio(n=5000, seed=42)
    assert df["bill_ontime_ratio"].between(0.0, 1.0).all()
    assert df["inflow_volatility"].between(0.0, 2.0).all()
    assert df["wallet_age_months"].between(1, 120).all()
    assert df["cliq_unique_counterparties"].between(0, 200).all()
    assert df["requested_tenor_months"].between(3, 60).all()
    assert df["monthly_revenue_jod"].between(200, 50000).all()


def test_categorical_values_valid():
    df = generate_synthetic_portfolio(n=2000, seed=7)
    assert set(df["sector"].unique()).issubset(set(SECTORS))
    assert set(df["governorate"].unique()).issubset(set(GOVERNORATES))


def test_no_demographic_columns():
    df = generate_synthetic_portfolio(n=500, seed=1)
    for col in FORBIDDEN_DEMOGRAPHIC:
        assert col not in df.columns
