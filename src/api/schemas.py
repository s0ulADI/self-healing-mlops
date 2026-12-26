"""Request and response models of the prediction API."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import get_settings
from src.data.preprocess import FEATURE_COLUMNS

NON_NEGATIVE_FEATURES: frozenset[str] = frozenset({"Time", "Amount"})


def _feature_field(column: str) -> Any:
    """Return the (type, field) definition of a required, finite feature."""
    minimum = 0 if column in NON_NEGATIVE_FEATURES else None
    return float, Field(ge=minimum, allow_inf_nan=False)


# Generated from FEATURE_COLUMNS so that the API cannot diverge from the training schema.
TransactionRequest: type[BaseModel] = create_model(
    "TransactionRequest",
    __config__=ConfigDict(
        extra="forbid",
        json_schema_extra={"example": dict.fromkeys(FEATURE_COLUMNS, 0.0)},
    ),
    __doc__="Features of a single transaction.",
    **{column: _feature_field(column) for column in FEATURE_COLUMNS},
)


class PredictionResponse(BaseModel):
    """Fraud prediction for a single transaction."""

    is_fraud: bool
    fraud_probability: float = Field(ge=0, le=1)
    model_version: str
    latency_ms: float = Field(ge=0)


class BatchRequest(BaseModel):
    """Transactions to score in one request."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[TransactionRequest] = Field(  # type: ignore[valid-type]
        min_length=1, max_length=get_settings().API_MAX_BATCH_ROWS
    )


class BatchPrediction(BaseModel):
    """Fraud prediction for one transaction of a batch."""

    is_fraud: bool
    fraud_probability: float = Field(ge=0, le=1)


class BatchPredictionResponse(BaseModel):
    """Predictions in the order of the request, all made by the same model version."""

    predictions: list[BatchPrediction]
    model_version: str
    latency_ms: float = Field(ge=0)


class HealthResponse(BaseModel):
    """Service status and the model being served."""

    status: Literal["ok", "degraded"]
    model_name: str
    model_alias: str
    model_version: str | None


class ReloadResponse(BaseModel):
    """Model versions before and after a reload."""

    model_name: str
    model_alias: str
    previous_version: str | None
    model_version: str
