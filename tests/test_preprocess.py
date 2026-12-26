"""Tests for configuration loading and data preprocessing."""

from pathlib import Path

import pandas as pd
import pytest

from src.config import Settings
from src.data.preprocess import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    generate_synthetic_data,
    load_data,
    prepare_data,
    split_data,
    validate_schema,
)

# --- Config ---


def test_config_defaults(settings: Settings, tmp_path: Path) -> None:
    assert settings.RAW_DATA_PATH == tmp_path / "data" / "raw" / "creditcard.csv"
    assert settings.REFERENCE_DATA_PATH == tmp_path / "data" / "reference" / "reference.parquet"
    assert settings.RANDOM_SEED == 42
    assert settings.TEST_SIZE == 0.2
    assert settings.DRIFT_SHARE_THRESHOLD == 0.3
    assert settings.MLFLOW_EXPERIMENT_NAME == "fraud-detection"
    assert settings.MODEL_NAME == "fraud-detector"
    assert settings.MODEL_ALIAS == "champion"


def test_relative_sqlite_uri_is_anchored_to_project_root(
    settings: Settings, tmp_path: Path
) -> None:
    expected = (tmp_path / "mlflow.db").resolve().as_posix()
    assert settings.MLFLOW_TRACKING_URI == f"sqlite:///{expected}"


def test_server_tracking_uri_is_unchanged(tmp_path: Path) -> None:
    uri = "http://localhost:5000"
    settings = Settings(_env_file=None, PROJECT_ROOT=tmp_path, MLFLOW_TRACKING_URI=uri)
    assert settings.MLFLOW_TRACKING_URI == uri
    assert not settings.uses_local_mlflow


def test_environment_overrides_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRIFT_SHARE_THRESHOLD", "0.5")
    assert Settings(_env_file=None, PROJECT_ROOT=tmp_path).DRIFT_SHARE_THRESHOLD == 0.5


def test_ensure_directories_is_idempotent(settings: Settings) -> None:
    assert not settings.DATA_DIR.exists()
    settings.ensure_directories()
    settings.ensure_directories()
    assert settings.RAW_DATA_DIR.is_dir()
    assert settings.REFERENCE_DATA_DIR.is_dir()
    assert settings.PRODUCTION_DATA_DIR.is_dir()
    assert settings.REPORTS_DIR.is_dir()


# --- Schema and loading ---


def test_feature_list_is_exact() -> None:
    assert FEATURE_COLUMNS == ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    assert len(FEATURE_COLUMNS) == 30
    assert TARGET_COLUMN == "Class"


def test_synthetic_data_schema_and_fraud_rate(settings: Settings) -> None:
    df = generate_synthetic_data(settings)
    assert df.columns.tolist() == ALL_COLUMNS
    assert len(df) == 10_000
    assert df[TARGET_COLUMN].sum() == 150


def test_synthetic_data_is_reproducible(settings: Settings) -> None:
    pd.testing.assert_frame_equal(
        generate_synthetic_data(settings), generate_synthetic_data(settings)
    )


def test_load_data_falls_back_to_synthetic(settings: Settings) -> None:
    _, source = load_data(settings)
    assert source == "synthetic"


def test_load_data_prefers_csv_and_restores_column_order(settings: Settings) -> None:
    settings.ensure_directories()
    expected = generate_synthetic_data(settings).head(1000)
    expected[ALL_COLUMNS[::-1]].to_csv(settings.RAW_DATA_PATH, index=False)

    df, source = load_data(settings)

    assert source == "creditcard_csv"
    pd.testing.assert_frame_equal(df, expected)


def test_load_data_rejects_malformed_csv(settings: Settings) -> None:
    settings.ensure_directories()
    generate_synthetic_data(settings).drop(columns="V7").to_csv(settings.RAW_DATA_PATH, index=False)
    with pytest.raises(ValueError, match="V7"):
        load_data(settings)


def test_validate_schema_rejects_unexpected_column(settings: Settings) -> None:
    with pytest.raises(ValueError, match="extra"):
        validate_schema(generate_synthetic_data(settings).assign(extra=1))


def test_validate_schema_rejects_missing_values(settings: Settings) -> None:
    df = generate_synthetic_data(settings)
    df.loc[0, "Amount"] = None
    with pytest.raises(ValueError, match="Amount"):
        validate_schema(df)


def test_validate_schema_rejects_single_class_target(settings: Settings) -> None:
    with pytest.raises(ValueError, match=TARGET_COLUMN):
        validate_schema(generate_synthetic_data(settings).assign(Class=0))


# --- Split and reference data ---


def test_split_is_stratified(settings: Settings) -> None:
    df = generate_synthetic_data(settings)
    train, test = split_data(df, settings)

    assert len(train) == 8_000
    assert len(test) == 2_000
    assert train[TARGET_COLUMN].mean() == pytest.approx(df[TARGET_COLUMN].mean(), abs=1e-3)
    assert test[TARGET_COLUMN].mean() == pytest.approx(df[TARGET_COLUMN].mean(), abs=1e-3)


def test_prepare_data_saves_training_split_as_reference(settings: Settings) -> None:
    data = prepare_data(settings)

    reference = pd.read_parquet(settings.REFERENCE_DATA_PATH)
    assert reference.columns.tolist() == ALL_COLUMNS
    pd.testing.assert_frame_equal(reference, data.train)


def test_prepare_data_resets_training_history(settings: Settings) -> None:
    settings.ensure_directories()
    settings.TRAINING_HISTORY_PATH.touch()
    prepare_data(settings)
    assert not settings.TRAINING_HISTORY_PATH.exists()
