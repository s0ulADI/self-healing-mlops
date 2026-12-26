"""Single source of truth for paths, thresholds, seeds and MLflow settings.

Every field can be overridden by an environment variable of the same name or by a
``.env`` file in the repository root.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SQLITE_PREFIX = "sqlite:///"


def _under(parent: str, *parts: str) -> Any:
    """Build a field whose default is a path below another, already validated, path field."""
    return Field(default_factory=lambda data: data[parent].joinpath(*parts))


class Settings(BaseSettings):
    """Project configuration."""

    model_config = SettingsConfigDict(env_file=_REPO_ROOT / ".env", extra="ignore")

    # Paths. Order matters: each default is derived from a field declared above it.
    PROJECT_ROOT: Path = _REPO_ROOT
    DATA_DIR: Path = _under("PROJECT_ROOT", "data")
    RAW_DATA_DIR: Path = _under("DATA_DIR", "raw")
    REFERENCE_DATA_DIR: Path = _under("DATA_DIR", "reference")
    PRODUCTION_DATA_DIR: Path = _under("DATA_DIR", "production")
    REPORTS_DIR: Path = _under("PROJECT_ROOT", "reports")
    RAW_DATA_PATH: Path = _under("RAW_DATA_DIR", "creditcard.csv")
    REFERENCE_DATA_PATH: Path = _under("REFERENCE_DATA_DIR", "reference.parquet")
    # The other splits of the baseline, and where its rows came from.
    TEST_DATA_PATH: Path = _under("REFERENCE_DATA_DIR", "test.parquet")
    REPLAY_DATA_PATH: Path = _under("REFERENCE_DATA_DIR", "replay.parquet")
    BASELINE_SOURCE_PATH: Path = _under("REFERENCE_DATA_DIR", "source.txt")
    # Rows the champion was trained on. Absent until the first promotion by retraining;
    # until then they are the reference data.
    TRAINING_HISTORY_PATH: Path = _under("REFERENCE_DATA_DIR", "training_history.parquet")
    # Copies of the reference and training history from before the last promotion.
    PREVIOUS_REFERENCE_DATA_PATH: Path = _under(
        "REFERENCE_DATA_DIR", "previous", "reference.parquet"
    )
    PREVIOUS_TRAINING_HISTORY_PATH: Path = _under(
        "REFERENCE_DATA_DIR", "previous", "training_history.parquet"
    )
    PREDICTIONS_LOG_PATH: Path = _under("PRODUCTION_DATA_DIR", "predictions.jsonl")
    LABELED_BATCH_PATH: Path = _under("PRODUCTION_DATA_DIR", "labeled_batch.parquet")
    DRIFT_REPORT_HTML_PATH: Path = _under("REPORTS_DIR", "drift_report.html")
    DRIFT_SUMMARY_JSON_PATH: Path = _under("REPORTS_DIR", "drift_summary.json")

    # Data split and monitoring
    RANDOM_SEED: int = 42
    TEST_SIZE: float = Field(default=0.2, gt=0, lt=0.5)
    # Share of the rows kept out of training and testing, for the simulator to send.
    REPLAY_SIZE: float = Field(default=0.2, gt=0, lt=0.5)
    DRIFT_SHARE_THRESHOLD: float = Field(default=0.3, ge=0, le=1)
    # Per-column Kolmogorov-Smirnov p-value at or below which a column counts as drifted.
    DRIFT_P_VALUE_THRESHOLD: float = Field(default=0.05, gt=0, lt=1)
    DRIFT_MIN_ROWS: int = Field(default=50, gt=0)
    # Only the latest logged predictions are checked, so that older ones cannot hide new drift.
    DRIFT_WINDOW_ROWS: int = Field(default=1_000, gt=0)
    # Larger references are sampled. More rows make the check slower, not more accurate.
    DRIFT_REFERENCE_ROWS: int = Field(default=20_000, gt=0)
    HEAL_INTERVAL_SECONDS: float = Field(default=300.0, gt=0)
    # How often the healer looks for a requested rollback between two checks.
    HEAL_POLL_SECONDS: float = Field(default=5.0, gt=0)

    # Synthetic fallback dataset, used when RAW_DATA_PATH does not exist
    SYNTHETIC_N_ROWS: int = Field(default=20_000, gt=0)
    SYNTHETIC_FRAUD_RATE: float = Field(default=0.015, gt=0, lt=1)
    SYNTHETIC_TIME_WINDOW_SECONDS: float = Field(default=172_800.0, gt=0)
    SYNTHETIC_AMOUNT_LOG_MEAN: float = 3.0
    SYNTHETIC_AMOUNT_LOG_SIGMA: float = Field(default=1.2, gt=0)
    # Mean shift, in standard deviations, applied to fraud rows. Kept small enough that
    # the classes overlap.
    SYNTHETIC_FRAUD_SHIFTS: dict[str, float] = {
        "V4": 1.2,
        "V10": -1.3,
        "V12": -1.4,
        "V14": -1.8,
        "V17": -1.2,
    }

    # Traffic simulator
    API_URL: str = "http://127.0.0.1:8000"
    API_TIMEOUT_SECONDS: float = Field(default=10.0, gt=0)
    SIMULATOR_N_SAMPLES: int = Field(default=300, gt=0)

    # Dashboard
    UI_REFRESH_SECONDS: float = Field(default=10.0, gt=0)
    UI_MAX_VERSIONS: int = Field(default=15, gt=0)
    UI_SAMPLE_ROWS: int = Field(default=500, gt=0)
    UI_SAMPLE_FRAUD_ROWS: int = Field(default=25, gt=0)
    UI_SIMULATION_ROWS: int = Field(default=2_000, gt=0)

    # Simulated drift. Shifts are in standard deviations of the reference column.
    SIMULATOR_DRIFT_COLUMNS: list[str] = [
        "Amount",
        *("V1", "V2", "V5", "V6", "V8", "V9", "V13", "V15", "V19", "V20", "V21", "V22"),
    ]
    SIMULATOR_DRIFT_SHIFT: float = 1.0
    SIMULATOR_DRIFT_SCALE: float = Field(default=1.5, gt=0)
    # Drifted fraud looks legitimate except in the V columns that say least about known fraud:
    # how many of them it shifts, and by how many standard deviations.
    SIMULATOR_DRIFT_FRAUD_COLUMNS: int = Field(default=5, gt=0)
    SIMULATOR_DRIFT_FRAUD_SHIFT: float = 2.5
    # Higher than the normal rate, so that a small labeled batch has fraud to learn from.
    SIMULATOR_DRIFT_FRAUD_RATE: float = Field(default=0.1, gt=0, lt=1)

    # XGBoost hyperparameters
    XGB_N_ESTIMATORS: int = Field(default=300, gt=0)
    XGB_MAX_DEPTH: int = Field(default=4, gt=0)
    XGB_LEARNING_RATE: float = Field(default=0.1, gt=0)
    XGB_SUBSAMPLE: float = Field(default=0.9, gt=0, le=1)
    XGB_COLSAMPLE_BYTREE: float = Field(default=0.9, gt=0, le=1)

    # Retraining
    # Share of the labeled batch held out to compare champion and challenger.
    RETRAIN_BATCH_HOLDOUT_SIZE: float = Field(default=0.4, gt=0, lt=1)
    # The challenger must reach the champion's F1 plus this; at 0, a tie promotes it.
    PROMOTION_MIN_F1_DELTA: float = Field(default=0.0, ge=0, le=1)
    # Roll back if the champion's F1 on fresh labels is lower than its predecessor's by more
    # than this. A model that healed well can be slightly worse on the original transactions.
    ROLLBACK_MIN_F1_DROP: float = Field(default=0.05, ge=0, le=1)

    # Serving. 0.5 matches the cutoff XGBClassifier.predict uses for the training metrics.
    FRAUD_THRESHOLD: float = Field(default=0.5, ge=0, le=1)
    # XGBoost threads per request. For a single row, starting more costs more than it saves.
    SERVING_N_THREADS: int = Field(default=1, gt=0)
    API_MAX_BATCH_ROWS: int = Field(default=5_000, gt=0)

    # MLflow
    MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"
    MLFLOW_ARTIFACT_DIR: Path = _under("PROJECT_ROOT", "mlruns")
    MLFLOW_EXPERIMENT_NAME: str = "fraud-detection"
    MODEL_NAME: str = "fraud-detector"
    MODEL_ALIAS: str = "champion"
    PREVIOUS_CHAMPION_ALIAS: str = "previous-champion"

    @model_validator(mode="after")
    def _anchor_sqlite_uri(self) -> Self:
        """Resolve a relative SQLite path against PROJECT_ROOT, not the working directory."""
        uri = self.MLFLOW_TRACKING_URI
        if uri.startswith(_SQLITE_PREFIX):
            db_path = uri.removeprefix(_SQLITE_PREFIX)
            if db_path and db_path != ":memory:" and not Path(db_path).is_absolute():
                absolute = (self.PROJECT_ROOT / db_path).resolve()
                self.MLFLOW_TRACKING_URI = f"{_SQLITE_PREFIX}{absolute.as_posix()}"
        return self

    @property
    def uses_local_mlflow(self) -> bool:
        """Whether MLflow runs against a local SQLite store rather than a server."""
        return self.MLFLOW_TRACKING_URI.startswith(_SQLITE_PREFIX)

    def ensure_directories(self) -> None:
        """Create the data and report directories if they do not exist."""
        for directory in (
            self.RAW_DATA_DIR,
            self.REFERENCE_DATA_DIR,
            self.PRODUCTION_DATA_DIR,
            self.REPORTS_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
