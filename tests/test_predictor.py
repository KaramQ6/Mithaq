from pathlib import Path
from src.data.loader import load_mithaq_data
from src.data.features import build_features
from src.model.trainer import train_model, MODEL_PATH, load_trained_model
from src.model.predictor import predict_credit_score, CreditResult


def make_sample_input():
    """مدخل عينة يمثل تاجراً أردنياً صغيراً سليماً."""
    return {
        "wallet_age_months": 60,
        "avg_monthly_inflow_jod": 6500,
        "avg_monthly_outflow_jod": 5200,
        "inflow_volatility": 0.25,
        "avg_wallet_balance_jod": 3200,
        "bills_paid_12m": 28,
        "bill_ontime_ratio": 0.96,
        "avg_days_late": 2,
        "cliq_tx_count_3m": 180,
        "cliq_unique_counterparties": 45,
        "cliq_inflow_outflow_ratio": 1.3,
        "business_age_months": 96,
        "sector": "services",
        "monthly_revenue_jod": 7000,
        "requested_amount_jod": 9000,
        "requested_tenor_months": 18,
        "governorate": "Amman",
    }


def test_model_trains_without_error():
    df = load_mithaq_data()
    X, y = build_features(df)
    model = train_model(X, y)
    assert model is not None


def test_model_saved_to_disk():
    df = load_mithaq_data()
    X, y = build_features(df)
    train_model(X, y)
    assert Path(MODEL_PATH).exists()


def test_model_achieves_minimum_auc():
    """النموذج يجب أن يتجاوز 0.75 AUC على الأساس الأردني الاصطناعي."""
    from sklearn.model_selection import cross_val_score
    df = load_mithaq_data()
    X, y = build_features(df)
    model = load_trained_model()
    base_estimator = model.estimator if hasattr(model, "estimator") else model
    scores = cross_val_score(base_estimator, X, y, cv=5, scoring="roc_auc")
    assert scores.mean() > 0.75, f"AUC too low: {scores.mean():.3f}"


def test_predict_returns_credit_result():
    result = predict_credit_score(make_sample_input())
    assert isinstance(result, CreditResult)


def test_score_in_valid_range():
    result = predict_credit_score(make_sample_input())
    assert 0 <= result.credit_score <= 100


def test_risk_level_is_valid():
    result = predict_credit_score(make_sample_input())
    assert result.risk_level in ["Low Risk", "Medium Risk", "High Risk"]


def test_top_factors_not_empty():
    result = predict_credit_score(make_sample_input())
    assert len(result.top_factors) > 0


def test_top_factors_use_arabic_labels():
    """يجب أن تُعرض العوامل بأسماء عربية مقروءة لا بالأسماء البرمجية."""
    result = predict_credit_score(make_sample_input())
    programmatic = {"bill_ontime_ratio", "inflow_volatility", "wallet_age_months"}
    factor_names = {f["factor"] for f in result.top_factors}
    assert factor_names.isdisjoint(programmatic), f"raw feature names leaked: {factor_names}"


def test_healthy_merchant_is_low_risk():
    """تاجر سليم (دفع عالٍ، تذبذب منخفض، شبكة واسعة) يجب أن يحصل على درجة جيدة."""
    result = predict_credit_score(make_sample_input())
    assert result.credit_score >= 55


def test_recommendation_not_empty():
    result = predict_credit_score(make_sample_input())
    assert len(result.recommendation) > 0
