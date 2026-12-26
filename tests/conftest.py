"""Shared fixtures."""

import os
import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.config import Settings

# MLflow and Evidently send usage data over HTTP. MLflow reads this when it is imported, so
# it is set here, before any test module is loaded, rather than in a fixture.
os.environ["DO_NOT_TRACK"] = "1"


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Default settings rooted in tmp_path, isolated from the environment and .env."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name, raising=False)
    return Settings(_env_file=None, PROJECT_ROOT=tmp_path)


@pytest.fixture(scope="session")
def fast_sqlite() -> Iterator[None]:
    """Skip disk syncs, which take most of the time of MLflow's many small commits."""
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    def disable_sync(connection: sqlite3.Connection, record: object) -> None:
        connection.execute("PRAGMA synchronous=OFF")

    event.listen(Engine, "connect", disable_sync)
    yield
    event.remove(Engine, "connect", disable_sync)


@pytest.fixture(scope="session")
def migrated_db(tmp_path_factory: pytest.TempPathFactory, fast_sqlite: None) -> Path:
    """Empty MLflow database. Its migrations take seconds, so tests copy this one."""
    from mlflow import MlflowClient

    path = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
    MlflowClient(tracking_uri=f"sqlite:///{path.as_posix()}").search_experiments()
    return path


@pytest.fixture(scope="session")
def fast_model_logging() -> Iterator[None]:
    """Log MLflow's default requirements instead of inferring them.

    Inference reloads each model in a new process, which takes longer than all other steps.
    """
    import mlflow.models

    def use_fallback(
        model_uri: str, flavor: str, fallback: list[str] | None = None, **kwargs: object
    ) -> list[str]:
        return fallback or []

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mlflow.models, "infer_pip_requirements", use_fallback)
        yield


@pytest.fixture
def registry(settings: Settings, migrated_db: Path, fast_model_logging: None) -> Iterator[Settings]:
    """Settings with an empty MLflow registry; restores the global tracking URI afterwards."""
    import mlflow

    previous_uri = mlflow.get_tracking_uri()
    shutil.copy(migrated_db, settings.PROJECT_ROOT / "mlflow.db")
    yield settings
    mlflow.set_tracking_uri(previous_uri)


# Settings for small data and a small model.
SMALL = {"SYNTHETIC_N_ROWS": 4_000, "SYNTHETIC_FRAUD_RATE": 0.05, "XGB_N_ESTIMATORS": 10}


@pytest.fixture(scope="session")
def baseline(
    tmp_path_factory: pytest.TempPathFactory, migrated_db: Path, fast_model_logging: None
) -> Path:
    """Project directory with version 1 trained and registered as champion, for copying."""
    import mlflow

    from src.models.train import train_and_register

    root = tmp_path_factory.mktemp("baseline")
    shutil.copy(migrated_db, root / "mlflow.db")
    previous_uri = mlflow.get_tracking_uri()
    with pytest.MonkeyPatch.context() as patch:
        for name in Settings.model_fields:
            patch.delenv(name, raising=False)
        train_and_register(Settings(_env_file=None, PROJECT_ROOT=root).model_copy(update=SMALL))
    mlflow.set_tracking_uri(previous_uri)
    return root


@pytest.fixture
def trained(settings: Settings, baseline: Path) -> Iterator[Settings]:
    """Settings for a private copy of the baseline database and data.

    New model files still go to the baseline's artifact directory, under unique names.
    """
    import mlflow

    previous_uri = mlflow.get_tracking_uri()
    shutil.copy(baseline / "mlflow.db", settings.PROJECT_ROOT / "mlflow.db")
    shutil.copytree(baseline / "data", settings.DATA_DIR)
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    yield settings.model_copy(update=SMALL)
    mlflow.set_tracking_uri(previous_uri)
