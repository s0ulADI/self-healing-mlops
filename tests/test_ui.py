"""Tests for the dashboard. The page is rendered without a browser, API or MLflow server."""

import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests
import streamlit as st
from mlflow import MlflowClient
from streamlit.testing.v1 import AppTest

import src.config
from src.config import Settings
from src.data.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, generate_synthetic_data
from src.models import rollback
from src.models.rollback import RollbackError
from src.monitoring import simulator
from src.monitoring.simulator import SimulationError
from src.ui import client
from src.ui.client import BatchResult, ServiceError, UploadError, read_upload, validate_upload

APP = "src/ui/app.py"


@pytest.fixture
def rows(settings: Settings) -> pd.DataFrame:
    """Valid transactions with labels."""
    return generate_synthetic_data(settings).head(40)


# --- Uploaded files ---


def test_csv_and_parquet_uploads_are_read(settings: Settings, rows: pd.DataFrame) -> None:
    for name, content in (("a.csv", rows.to_csv(index=False)), ("a.PARQUET", rows.to_parquet())):
        content = content.encode() if isinstance(content, str) else content
        upload = read_upload(name, content, settings)
        pd.testing.assert_frame_equal(upload.features, rows[FEATURE_COLUMNS])
        assert upload.labels.tolist() == rows[TARGET_COLUMN].tolist()
        assert upload.notes == ()


@pytest.mark.parametrize("name", ["a.csv", "a.parquet"])
def test_unreadable_file_is_rejected(settings: Settings, name: str) -> None:
    with pytest.raises(UploadError, match="could not be read"):
        read_upload(name, b"", settings)


def test_missing_columns_are_named(settings: Settings, rows: pd.DataFrame) -> None:
    with pytest.raises(UploadError, match="Missing columns: Time, V3"):
        validate_upload(rows.drop(columns=["V3", "Time"]), settings)
    with pytest.raises(UploadError, match="and 25 more"):
        validate_upload(rows[["Amount", TARGET_COLUMN]].rename(columns={"Amount": "x"}), settings)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("V1", None, "V1, row 3: blank"),
        ("V1", "abc", "V1, row 3: not a number"),
        ("V1", float("inf"), "V1, row 3: infinite"),
        ("Amount", -1.0, "Amount, row 3: negative"),
    ],
)
def test_bad_values_are_located(
    settings: Settings, rows: pd.DataFrame, column: str, value: object, message: str
) -> None:
    broken = rows.astype({column: object})
    broken.loc[2, column] = value
    with pytest.raises(UploadError, match=message):
        validate_upload(broken, settings)


def test_empty_file_is_rejected(settings: Settings, rows: pd.DataFrame) -> None:
    with pytest.raises(UploadError, match="no rows"):
        validate_upload(rows.head(0), settings)


def test_extra_columns_and_rows_are_left_out(settings: Settings, rows: pd.DataFrame) -> None:
    small = settings.model_copy(update={"API_MAX_BATCH_ROWS": 10})
    upload = read_upload("a.csv", rows.assign(id=1, Class=7).to_csv(index=False).encode(), small)
    assert len(upload.features) == 10
    assert upload.features.columns.tolist() == FEATURE_COLUMNS
    assert upload.labels is None
    assert [note.split()[0] for note in upload.notes] == ["Only", "Ignored", "Ignored"]


def test_sample_contains_fraud(settings: Settings) -> None:
    sample = client.load_sample(settings)
    assert len(sample.features) == settings.UI_SAMPLE_ROWS
    assert sample.labels.sum() == settings.UI_SAMPLE_FRAUD_ROWS


# --- API and MLflow ---


def test_batch_is_scored_in_order(
    settings: Settings, rows: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def request(method: str, url: str, **kwargs: Any) -> Any:
        assert (method, url) == ("POST", "http://127.0.0.1:8000/predict/batch")
        predictions = [
            {"is_fraud": row["V1"] > 0, "fraud_probability": 0.5}
            for row in kwargs["json"]["transactions"]
        ]
        answer = {"predictions": predictions, "model_version": "3"}
        return SimpleNamespace(ok=True, json=lambda: answer)

    monkeypatch.setattr(
        client, "requests", SimpleNamespace(request=request, RequestException=OSError)
    )
    result = client.predict_batch(validate_upload(rows, settings), settings)
    assert result.model_version == "3"
    assert result.rows["is_fraud"].tolist() == (rows["V1"] > 0).tolist()
    assert result.rows[TARGET_COLUMN].tolist() == rows[TARGET_COLUMN].tolist()


def test_api_problems_are_reported(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(request=MagicMock(), RequestException=requests.RequestException)
    monkeypatch.setattr(client, "requests", fake)
    fake.request.side_effect = requests.ConnectionError("refused")
    with pytest.raises(ServiceError, match="not reachable"):
        client.get_health(settings)
    fake.request.side_effect = None
    fake.request.return_value = SimpleNamespace(ok=False, status_code=503, text="No model")
    with pytest.raises(ServiceError, match="503: No model"):
        client.get_health(settings)


def test_versions_show_status_and_comparison(trained: Settings) -> None:
    mlflow_client = MlflowClient()
    run_id = mlflow_client.get_model_version("fraud-detector", "1").run_id
    source = mlflow_client.get_model_version("fraud-detector", "1").source
    for _ in range(2):
        mlflow_client.create_model_version("fraud-detector", source, run_id)
    mlflow_client.set_registered_model_alias("fraud-detector", "previous-champion", "1")
    mlflow_client.set_registered_model_alias("fraud-detector", "champion", "3")
    mlflow_client.set_model_version_tag("fraud-detector", "2", "rolled_back", "true")

    versions = client.list_versions(trained)
    assert versions["version"].tolist() == [1, 2, 3]
    assert versions["status"].tolist() == ["Previous champion", "Rolled back", "Champion"]
    assert versions["f1"].between(0, 1).all()
    assert versions["compared_f1"].isna().all()

    latest = trained.model_copy(update={"UI_MAX_VERSIONS": 2})
    assert client.list_versions(latest)["version"].tolist() == [2, 3]


def test_empty_registry_is_reported(registry: Settings) -> None:
    with pytest.raises(ServiceError, match="model registry"):
        client.list_versions(registry)


# --- Page ---


@pytest.fixture
def page(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:
    """The page with a healthy API, three model versions and a drift summary."""
    versions = pd.DataFrame(
        {
            "version": [1, 2, 3],
            "status": ["Previous champion", "Rolled back", "Champion"],
            "f1": [0.83, 0.97, 0.90],
            "compared_f1": [None, 0.16, 0.57],
        }
    )
    summary = {
        "timestamp": "2026-12-27T10:00:00+00:00",
        "drift_detected": True,
        "drifted_columns_count": 1,
        "threshold": 0.3,
        "reference_rows": 20_000,
        "production_rows": 1_000,
        "p_value_threshold": 0.05,
        "column_p_values": {"V1": 0.01, "V2": 0.5},
    }
    settings.ensure_directories()
    settings.DRIFT_SUMMARY_JSON_PATH.write_text(json.dumps(summary), encoding="utf-8")
    settings.DRIFT_REPORT_HTML_PATH.write_text("<html>report</html>", encoding="utf-8")
    monkeypatch.setattr(src.config, "get_settings", lambda: settings)
    monkeypatch.setattr(
        client, "get_health", lambda settings: {"status": "ok", "model_version": "3"}
    )
    monkeypatch.setattr(client, "list_versions", lambda settings: versions)
    st.cache_data.clear()
    yield AppTest.from_file(f"../{APP}", default_timeout=30)
    st.cache_data.clear()


def press(page: AppTest, label: str) -> AppTest:
    """Press the button with this label."""
    return next(button for button in page.button if button.label == label).click().run()


def metrics(page: AppTest) -> dict[str, str]:
    """Return the values of all metric tiles by label."""
    return {metric.label: metric.value for metric in page.metric}


def test_page_shows_system_state(page: AppTest) -> None:
    page.run()
    assert not page.exception
    assert not page.error
    assert not page.warning
    assert [tab.label for tab in page.tabs] == [
        "Overview",
        "Upload & Predict",
        "Drift Report",
        "Demo Controls",
    ]
    shown = metrics(page)
    assert shown["API"] == "Healthy"
    assert (shown["Serving"], shown["Champion"], shown["Previous champion"]) == ("v3", "v3", "v1")
    assert shown["Result"] == "Drift detected"
    assert shown["Drifted columns"] == "1 of 2"


def test_page_survives_services_being_down(
    page: AppTest, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = MagicMock(side_effect=ServiceError("service is down"))
    monkeypatch.setattr(client, "get_health", down)
    monkeypatch.setattr(client, "list_versions", down)
    settings.DRIFT_SUMMARY_JSON_PATH.unlink()
    page.run()
    assert not page.exception
    assert [error.value for error in page.error] == ["service is down"] * 2
    assert metrics(page)["API"] == "Down"
    assert any("no drift report yet" in info.value for info in page.info)


def test_page_warns_if_api_serves_another_version(
    page: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        client, "get_health", lambda settings: {"status": "ok", "model_version": "2"}
    )
    page.run()
    assert "serves v2, but the champion is v3" in page.warning[0].value


def test_auto_refresh_and_full_report_can_be_switched_on(page: AppTest) -> None:
    page.run()
    for toggle in page.toggle:
        toggle.set_value(True)
    page.run()
    assert not page.exception


def test_sample_is_scored_and_stays_visible(
    page: AppTest, rows: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored = rows.assign(is_fraud=rows.index < 3, fraud_probability=0.9)
    predict = MagicMock(return_value=BatchResult(rows=scored, model_version="3"))
    monkeypatch.setattr(client, "predict_batch", predict)
    page.run()
    press(page, "Score sample data")
    assert not page.exception
    assert metrics(page)["Flagged as fraud"] == "3"
    assert "Actual frauds caught" in metrics(page)

    # Another interaction must keep the results without scoring, and logging, them again.
    page.toggle[0].set_value(True).run()
    assert metrics(page)["Flagged as fraud"] == "3"
    predict.assert_called_once()

    predict.side_effect = ServiceError("no model")
    press(page, "Score sample data")
    assert page.error[0].value == "no model"
    assert "Flagged as fraud" not in metrics(page)


def test_uploaded_file_is_validated(page: AppTest) -> None:
    page.run()
    page.file_uploader[0].upload("bad.csv", b"Time,V1\n1,2\n", "text/csv").run()
    press(page, "Score file")
    assert not page.exception
    assert "Missing columns" in page.error[0].value


@pytest.mark.parametrize(
    ("label", "mode", "swap_labels"),
    [
        ("Normal", "normal", False),
        ("Drifted", "drifted", False),
        ("Drifted, wrong labels", "drifted", True),
    ],
)
def test_simulation_buttons(
    page: AppTest,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    mode: str,
    swap_labels: bool,
) -> None:
    result = SimpleNamespace(accepted=2_000, fraud_caught=1, fraud_rows=200)
    simulate = MagicMock(return_value=result)
    monkeypatch.setattr(simulator, "simulate", simulate)
    page.run()
    press(page, label)
    simulate.assert_called_once_with(mode, 2_000, settings, swap_labels=swap_labels)
    assert "caught 1 of 200" in page.success[0].value

    simulate.side_effect = SimulationError("No healthy API")
    press(page, label)
    assert page.error[0].value == "No healthy API"


def test_rollback_needs_confirmation(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    request = MagicMock(return_value="3")
    monkeypatch.setattr(rollback, "request_rollback", request)
    page.run()
    button = next(button for button in page.button if button.label == "Request rollback")
    assert button.disabled
    page.checkbox[0].check().run()
    press(page, "Request rollback")
    request.assert_called_once()
    assert "rollback of v3" in page.success[0].value

    request.side_effect = RollbackError("nothing to return to")
    press(page, "Request rollback")
    assert "nothing to return to" in page.error[0].value
