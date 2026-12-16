
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_prediction():
    response = client.post(
        "/predict",
        json={"features": [0.0] * 30}
    )
    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]
    assert 0 <= response.json()["fraud_probability"] <= 1


def test_invalid_input():
    response = client.post(
        "/predict",
        json={"features": [0.0, 1.0]}
    )
    assert response.status_code == 422
