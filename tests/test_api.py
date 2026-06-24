import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

# حمولة سلوكية أردنية (تاجر صغير سليم) — بلا أي حقل ديموغرافي
VALID_PAYLOAD = {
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

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "operational"

def test_score_endpoint_returns_200():
    response = client.post("/api/v1/score", json=VALID_PAYLOAD)
    assert response.status_code == 200

def test_score_response_has_required_fields():
    response = client.post("/api/v1/score", json=VALID_PAYLOAD)
    data = response.json()
    for field in ["credit_score", "risk_level", "recommendation", "top_factors"]:
        assert field in data

def test_score_in_valid_range():
    response = client.post("/api/v1/score", json=VALID_PAYLOAD)
    assert 0 <= response.json()["credit_score"] <= 100

def test_invalid_payload_returns_422():
    response = client.post("/api/v1/score", json={"age": "invalid"})
    assert response.status_code == 422

def test_docs_accessible():
    response = client.get("/docs")
    assert response.status_code == 200

def test_fairness_endpoint_returns_rows():
    response = client.get("/api/v1/fairness")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list) and len(data) > 0
    assert {"governorate", "approval_rate", "avg_score"}.issubset(data[0].keys())
