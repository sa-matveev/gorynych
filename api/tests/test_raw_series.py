import json
from math import log, sqrt
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import URL

from main import create_app
from ridge_features import calculate_features
from schemas import RawSeries

EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "ridge_raw_request_example.json"
TARGET = "target_return_1m"


@pytest.fixture
def raw_payload():
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def raw_client(tmp_path: Path):
    model_path = tmp_path / "ridge_clean.json"
    model = {
        "target": TARGET,
        "regularization": 1000.0,
        "feature_names": ["log_return_1m", "daily_log_return", "return_std_120m",
                          "missing__return_std_120m", "session_main", "session_evening"],
        "weights": [0.2, -0.5, 0.25, -0.5, 1.0, 2.0],
        "intercept": 0.1,
        "preprocessing": {
            "numeric": [
                {"name": "log_return_1m", "fill": 0.0, "mean": 0.0001, "scale": 0.0005},
                {"name": "daily_log_return", "fill": 0.0, "mean": 0.0, "scale": 0.01},
                {"name": "return_std_120m", "fill": 0.0005, "mean": 0.0004, "scale": 0.0002},
            ],
            "indicators": ["return_std_120m"],
            "categorical": [
                {"name": "session", "values": ["main", "evening"], "feature_names": ["session_main", "session_evening"]},
            ],
        },
    }
    model_path.write_text(json.dumps(model), encoding="utf-8")
    db_url = URL.create("sqlite", database=str(tmp_path / "test.sqlite3"))
    with TestClient(create_app(database_url=db_url, model_path=model_path)) as client:
        yield client


def test_raw_prediction_matches_prepared_features_and_is_saved(raw_client, raw_payload):
    # Свечи текущего дня и будущих дат не должны попадать в дневную доходность.
    raw_payload["series"]["moex_candles"].extend([
        {"ts_msk": "2026-09-03T10:00:00+03:00", "close": 1000.0, "volume": 10},
        {"ts_msk": "2026-09-04T10:00:00+03:00", "close": 2000.0, "volume": 10},
    ])
    # Вход можно прислать в любом порядке.
    raw_payload["series"]["bars"].reverse()
    prepared = {"features": {
        "log_return_1m": float(np.float32((log(45.06) - log(45.05) - 0.0001) / 0.0005)),
        "daily_log_return": float(np.float32((log(45.03) - log(45.01)) / 0.01)),
        "return_std_120m": 0.5,
        "missing__return_std_120m": 1.0,
        "session_main": 1.0,
        "session_evening": 0.0,
    }}

    raw = raw_client.post("/forward", json=raw_payload)
    direct = raw_client.post("/forward", json=prepared)

    assert raw.status_code == direct.status_code == 200
    assert raw.json() == direct.json()
    history = raw_client.get("/history").json()
    assert len(history) == 2
    assert history[1]["prediction"] == raw.json()["prediction"]


def test_raw_features_respect_trading_boundary_and_expected_minutes(raw_payload):
    raw = raw_payload["series"]
    raw["trading_periods"][-1]["end"] = "2026-09-03T10:05:00+03:00"
    raw["trading_periods"].append({
        "start": "2026-09-03T10:05:00+03:00", "end": "2026-09-03T10:06:00+03:00",
        "session": "evening", "phase": "continuous", "day_type": "regular",
    })
    series = RawSeries.model_validate(raw)
    features, labels = calculate_features(series, [
        "log_return_1m", "log_return_1m_lag_2", "cumulative_return_5m", "minute_ewma_vol_halflife_1d",
    ])
    assert labels["session"] == "evening"
    assert all(np.isnan(features[name]) for name in ("log_return_1m", "log_return_1m_lag_2", "cumulative_return_5m"))
    closes = (45.00, 45.01, 45.03, 45.02, 45.03)
    variance = sum((log(after) - log(before)) ** 2 for before, after in zip(closes, closes[1:])) / 4
    assert features["minute_ewma_vol_halflife_1d"] == pytest.approx(sqrt(variance))

    raw["trading_periods"][0]["end"] = "2026-09-02T10:06:00+03:00"
    extended, _ = calculate_features(RawSeries.model_validate(raw), ["minute_ewma_vol_halflife_1d"])
    assert np.isnan(extended["minute_ewma_vol_halflife_1d"])


def test_raw_validation_does_not_write_history(raw_client, raw_payload):
    missing_timezone = raw_payload["series"]["bars"][0]
    missing_timezone["ts_msk"] = "2026-09-02T10:00:00"
    assert raw_client.post("/forward", json=raw_payload).status_code == 422
    missing_timezone["ts_msk"] += "+03:00"
    assert raw_client.post("/forward", json=raw_payload | {"features": {"any": 1.0}}).status_code == 422

    # Дубликат после приведения временных меток к одному часовому поясу.
    raw_payload["series"]["bars"].append({"ts_msk": "2026-09-02T07:00:00Z", "close": 45.0})
    assert raw_client.post("/forward", json=raw_payload).status_code == 400
    assert raw_client.get("/history").json() == []
