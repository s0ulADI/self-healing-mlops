"""Tests for the prediction API. The model loader is mocked; MLflow is never contacted."""

import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.main import LoadedModel, app
from src.api.schemas import TransactionRequest
from src.config import Settings
from src.data.preprocess import FEATURE_COLUMNS


class FakeModel:
    """Returns a fixed fraud probability and checks the feature order.

    The payload fixture sets each feature to its position. Amount, the last, may differ.
    """

    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        assert features.shape[1] == len(FEATURE_COLUMNS)
        assert (features[:, :-1] == np.arange(len(FEATURE_COLUMNS) - 1)).all()
        return np.tile([1 - self.probability, self.probability], (len(features), 1))


@pytest.fixture
def loader(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Mocked model loader, serving version 1 with a fraud probability of 0.9."""
    mock = MagicMock(return_value=LoadedModel(model=FakeModel(0.9), version="1"))
    monkeypatch.setattr(main, "load_model", mock)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    return mock


@pytest.fixture
def client(loader: MagicMock) -> Iterator[TestClient]:
    """Client with the application lifespan running."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def payload() -> dict[str, float]:
    """Valid transaction with a distinct value per feature."""
    return {column: float(index) for index, column in enumerate(FEATURE_COLUMNS)}


def test_request_fields_match_feature_columns() -> None:
    assert list(TransactionRequest.model_fields) == FEATURE_COLUMNS


def test_health_reports_loaded_model(client: TestClient, loader: MagicMock) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_name": "fraud-detector",
        "model_alias": "champion",
        "model_version": "1",
    }
    loader.assert_called_once()


def test_degraded_without_model_then_recovers_on_reload(
    loader: MagicMock, payload: dict[str, float], settings: Settings
) -> None:
    loaded = loader.return_value
    loader.side_effect = RuntimeError("registry unavailable")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_version"] is None
        assert client.post("/predict", json=payload).status_code == 503
        assert not settings.PREDICTIONS_LOG_PATH.exists()

        loader.side_effect = [loaded]
        assert client.post("/reload").json()["previous_version"] is None
        assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize(("probability", "is_fraud"), [(0.9, True), (0.5, False), (0.1, False)])
def test_predict(
    loader: MagicMock, payload: dict[str, float], probability: float, is_fraud: bool
) -> None:
    loader.return_value = LoadedModel(model=FakeModel(probability), version="1")
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"is_fraud", "fraud_probability", "model_version", "latency_ms"}
    assert body["is_fraud"] is is_fraud
    assert body["fraud_probability"] == pytest.approx(probability)
    assert body["model_version"] == "1"
    assert body["latency_ms"] >= 0


@pytest.mark.parametrize(
    "change",
    [{"V1": None}, {"V1": "abc"}, {"V1": "NaN"}, {"Amount": -1.0}, {"Class": 1}],
    ids=["null", "text", "nan", "negative-amount", "unknown-field"],
)
def test_invalid_payload_is_rejected(
    client: TestClient, payload: dict[str, float], settings: Settings, change: dict[str, object]
) -> None:
    assert client.post("/predict", json=payload | change).status_code == 422
    assert not settings.PREDICTIONS_LOG_PATH.exists()


def test_missing_feature_is_rejected(client: TestClient, payload: dict[str, float]) -> None:
    del payload["V1"]
    assert client.post("/predict", json=payload).status_code == 422


def test_predictions_are_appended_to_log(
    client: TestClient, payload: dict[str, float], settings: Settings
) -> None:
    client.post("/predict", json=payload)
    client.post("/predict", json=payload | {"Amount": 99.5})

    lines = settings.PREDICTIONS_LOG_PATH.read_text(encoding="utf-8").splitlines()
    first, second = (json.loads(line) for line in lines)
    assert first["features"] == payload
    assert second["features"]["Amount"] == 99.5
    assert first["is_fraud"] is True
    assert first["fraud_probability"] == pytest.approx(0.9)
    assert first["model_version"] == "1"
    assert datetime.fromisoformat(first["timestamp"]).utcoffset() == timedelta(0)


def test_batch_is_scored_and_logged_in_order(
    loader: MagicMock, payload: dict[str, float], settings: Settings
) -> None:
    class AmountModel(FakeModel):
        """Uses the amount as the fraud probability, to tell the rows apart."""

        def predict_proba(self, features: np.ndarray) -> np.ndarray:
            super().predict_proba(features)
            return np.column_stack([1 - features[:, -1], features[:, -1]])

    loader.return_value = LoadedModel(model=AmountModel(0), version="1")
    amounts = [0.9, 0.1, 0.5]
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch",
            json={"transactions": [payload | {"Amount": amount} for amount in amounts]},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "1"
    assert body["predictions"] == [
        {"is_fraud": True, "fraud_probability": 0.9},
        {"is_fraud": False, "fraud_probability": 0.1},
        {"is_fraud": False, "fraud_probability": 0.5},
    ]
    lines = settings.PREDICTIONS_LOG_PATH.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [record["features"]["Amount"] for record in records] == amounts
    assert [record["is_fraud"] for record in records] == [True, False, False]
    # Same fields as a single prediction, so that the drift check can read both.
    assert set(records[0]) == {
        "timestamp",
        "model_version",
        "is_fraud",
        "fraud_probability",
        "features",
    }


def test_batch_size_is_limited(
    client: TestClient, payload: dict[str, float], settings: Settings
) -> None:
    limit = settings.API_MAX_BATCH_ROWS
    accepted = client.post("/predict/batch", json={"transactions": [payload] * limit})
    assert len(accepted.json()["predictions"]) == limit == 5_000
    settings.PREDICTIONS_LOG_PATH.unlink()
    for size in (0, limit + 1):
        rejected = client.post("/predict/batch", json={"transactions": [payload] * size})
        assert rejected.status_code == 422
    assert not settings.PREDICTIONS_LOG_PATH.exists()


def test_batch_with_one_bad_row_is_rejected(
    client: TestClient, payload: dict[str, float], settings: Settings
) -> None:
    rows = [payload, payload | {"Amount": -1.0}]
    response = client.post("/predict/batch", json={"transactions": rows})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "transactions", 1, "Amount"]
    assert not settings.PREDICTIONS_LOG_PATH.exists()


def test_batch_without_model_is_unavailable(loader: MagicMock, payload: dict[str, float]) -> None:
    loader.side_effect = RuntimeError("registry unavailable")
    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"transactions": [payload]})
    assert response.status_code == 503


def test_reload_swaps_model(
    client: TestClient, loader: MagicMock, payload: dict[str, float]
) -> None:
    loader.return_value = LoadedModel(model=FakeModel(0.1), version="2")
    response = client.post("/reload")
    assert response.status_code == 200
    assert response.json() == {
        "model_name": "fraud-detector",
        "model_alias": "champion",
        "previous_version": "1",
        "model_version": "2",
    }
    assert client.get("/health").json()["model_version"] == "2"
    prediction = client.post("/predict", json=payload).json()
    assert prediction["model_version"] == "2"
    assert prediction["is_fraud"] is False


def test_failed_reload_keeps_current_model(
    client: TestClient, loader: MagicMock, payload: dict[str, float]
) -> None:
    loader.side_effect = RuntimeError("registry unavailable")
    assert client.post("/reload").status_code == 503
    assert client.get("/health").json()["model_version"] == "1"
    assert client.post("/predict", json=payload).json()["model_version"] == "1"


def test_load_model_pins_version_resolved_from_alias(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = MagicMock()
    registry.get_model_version_by_alias.return_value = SimpleNamespace(version=7)
    load = MagicMock()
    monkeypatch.setattr(main, "MlflowClient", lambda: registry)
    monkeypatch.setattr(main.mlflow, "set_tracking_uri", MagicMock())
    monkeypatch.setattr(main.mlflow.xgboost, "load_model", load)

    loaded = main.load_model(settings)

    registry.get_model_version_by_alias.assert_called_once_with("fraud-detector", "champion")
    load.assert_called_once_with("models:/fraud-detector/7")
    load.return_value.get_booster.return_value.set_param.assert_called_once_with({"nthread": 1})
    assert loaded == LoadedModel(model=load.return_value, version="7")
