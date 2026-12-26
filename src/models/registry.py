"""Look up aliases in the MLflow Model Registry."""

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import Settings

# MLflow's error codes for an unknown model and for an unknown alias of a known model.
_NOT_FOUND_CODES = frozenset({"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"})


def find_alias_version(settings: Settings, alias: str) -> str | None:
    """Return the version an alias points to, or None if the alias is not set.

    Other registry errors are raised, so that an outage is not mistaken for a missing alias.
    """
    client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
    try:
        return str(client.get_model_version_by_alias(settings.MODEL_NAME, alias).version)
    except MlflowException as error:
        if error.error_code in _NOT_FOUND_CODES:
            return None
        raise
