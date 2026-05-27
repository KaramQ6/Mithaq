import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

VALID_PAYLOAD = {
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
