import pytest
from fastapi.testclient import TestClient

from app import app

VALID_INPUT = {
    "Age": 25,
    "SystolicBP": 120,
    "DiastolicBP": 80,
    "BS": 7.0,
    "BodyTemp": 98.0,
    "HeartRate": 70,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_homepage_serves_ui(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Maternal Health Risk" in response.text


def test_valid_prediction_and_probabilities(client):
    response = client.post("/predict", json=VALID_INPUT)

    assert response.status_code == 200
    result = response.json()
    assert result["risk_level"] in {"high risk", "low risk", "mid risk"}
    assert set(result["class_probabilities"]) == {
        "high risk",
        "low risk",
        "mid risk",
    }
    assert sum(result["class_probabilities"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Age", -1),
        ("Age", 100),
        ("BodyTemp", 0),
        ("HeartRate", 0),
    ],
)
def test_impossible_values_are_rejected(client, field, value):
    payload = {**VALID_INPUT, field: value}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_value_is_rejected(client):
    payload = {key: value for key, value in VALID_INPUT.items() if key != "BS"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
