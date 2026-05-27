import pytest
from pathlib import Path
from src.data.loader import load_german_credit
from src.data.features import build_features
from src.model.trainer import train_model, MODEL_PATH, load_trained_model
from src.model.predictor import predict_credit_score, CreditResult

def test_model_trains_without_error():
    df = load_german_credit()
    X, y = build_features(df)
    model = train_model(X, y)
    assert model is not None

def test_model_saved_to_disk():
    df = load_german_credit()
    X, y = build_features(df)
    train_model(X, y)
    assert Path(MODEL_PATH).exists()

def test_model_achieves_minimum_auc():
    """النموذج يجب أن يتجاوز 0.70 AUC — أي أقل من هذا يعني خطأ في البيانات"""
    from sklearn.model_selection import cross_val_score
    df = load_german_credit()
    X, y = build_features(df)
    model = load_trained_model()
    # بما أننا نستخدم CalibratedClassifierCV بـ cv='prefit'، نقوم بتمرير النموذج الأساسي للـ cross-validation
    base_estimator = model.estimator if hasattr(model, "estimator") else model
    scores = cross_val_score(base_estimator, X, y, cv=5, scoring='roc_auc')
    assert scores.mean() > 0.70, f"AUC too low: {scores.mean():.3f}"

def make_sample_input():
    """مدخل عينة يمثل صاحب مشروع صغير أردني"""
    return {
        "checking_account_status": "A11",
        "duration_months": 24,
        "credit_history": "A34",
        "purpose": "A43",
        "credit_amount": 5000,
        "savings_account": "A61",
        "employment_since": "A73",
        "installment_rate": 3,
        "personal_status_sex": "A93",
        "other_debtors": "A101",
        "residence_since": 2,
        "property": "A121",
        "age": 32,
        "other_installment_plans": "A143",
        "housing": "A152",
        "existing_credits": 1,
        "job": "A173",
        "dependents": 1,
        "telephone": "A191",
        "foreign_worker": "A201",
    }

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

def test_recommendation_not_empty():
    result = predict_credit_score(make_sample_input())
    assert len(result.recommendation) > 0
