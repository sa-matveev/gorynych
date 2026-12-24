import json
from datetime import UTC, datetime
from pathlib import Path
from secrets import token_urlsafe

import pytest
from fastapi.testclient import TestClient
from pwdlib import PasswordHash
from sqlalchemy import URL
from sqlalchemy.orm import Session

from database import save_prediction
from main import create_app

FEATURES = {"features": {"return_lag1": 0.125, "return_lag5": 0.25}}
EXPECTED_PREDICTION = {"target": "target_return_1m", "prediction": 0.03125}


@pytest.fixture
def client(tmp_path: Path):
    model_path = tmp_path / "ridge_clean.json"
    model_path.write_text(
        json.dumps({
            "target": "target_return_1m",
            "training_rows": 20,
            "regularization": 1000.0,
            "feature_names": ["return_lag1", "return_lag5"],
            "weights": [0.5, -0.125],
            "intercept": 0.0,
        }),
        encoding="utf-8",
    )
    db_url = URL.create("sqlite", database=str(tmp_path / "test.sqlite3"))
    with TestClient(create_app(database_url=db_url, model_path=model_path)) as test_client:
        yield test_client


def test_info_reports_the_loaded_model(client: TestClient):
    response = client.get("/info")

    assert response.status_code == 200
    assert response.json()["model"] == "Ridge Clean"
    assert response.json()["target"] == "target_return_1m"


def test_forward_rejects_invalid_input(client: TestClient):
    response = client.post("/forward", json={"features": {"return_lag1": "invalid"}})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "features", "return_lag1"]
    assert client.get("/history").json() == []


def test_delete_requires_jwt(client: TestClient):
    assert client.post("/forward", json=FEATURES).status_code == 200
    record = client.get("/history").json()[0]

    response = client.delete(f"/history/{record['id']}")

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert client.get("/history").json() == [record]


def test_prediction_is_saved_and_admin_can_delete_it(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    password = token_urlsafe(16)
    monkeypatch.setenv("ADMIN_USERNAME", "test-admin")
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", PasswordHash.recommended().hash(password))
    monkeypatch.setenv("JWT_SECRET", token_urlsafe(32))
    assert client.get("/health").status_code == 200

    response = client.post("/forward", json=FEATURES)
    assert response.status_code == 200
    assert response.json() == EXPECTED_PREDICTION
    records = client.get("/history").json()
    assert len(records) == 1
    record = records[0]
    assert record["target"] == EXPECTED_PREDICTION["target"]
    assert record["prediction"] == EXPECTED_PREDICTION["prediction"]
    assert datetime.fromisoformat(record["created_at"]).tzinfo == UTC

    login = client.post("/token", json={"username": "test-admin", "password": password})
    assert login.status_code == 200
    assert login.json()["expires_in"] == 1800
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    deleted = client.delete(f"/history/{record['id']}", headers=headers)
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert client.get("/history").json() == []
    assert client.delete(f"/history/{record['id']}", headers=headers).status_code == 404


def test_history_filters_before_paginating(client: TestClient):
    with Session(client.app.state.database_engine) as session:
        save_prediction(session, "target_return_1m", 0.01)
        save_prediction(session, "target_return_1d", 0.02)
        save_prediction(session, "target_return_1m", 0.03)
        save_prediction(session, "target_return_1d", 0.04)

    assert [row["id"] for row in client.get("/history").json()] == [4, 3, 2, 1]
    first_page = client.get("/history", params={"target": "target_return_1m", "limit": 1})
    next_page = client.get("/history", params={"target": "target_return_1m", "limit": 1, "offset": 1})
    assert first_page.status_code == next_page.status_code == 200
    assert [row["id"] for row in first_page.json()] == [3]
    assert [row["id"] for row in next_page.json()] == [1]

    assert client.get("/history", params={"offset": -1}).status_code == 422
    assert client.get("/history", params={"target": "unknown"}).status_code == 422
    schema = client.get("/openapi.json").json()
    parameters = schema["paths"]["/history"]["get"]["parameters"]
    assert {param["name"] for param in parameters} == {"target", "limit", "offset"}
