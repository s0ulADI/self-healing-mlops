"""Return to the previous champion if fresh labels show that the current one is worse.

Run with ``python -m src.models.rollback [--force] [--notify-api]``. Exit status: 0 if the
check completed, whether or not it rolled back, 1 if it could not run.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import mlflow
import mlflow.xgboost
import pandas as pd
from mlflow import MlflowClient
from xgboost import XGBClassifier

from src.config import Settings, get_settings
from src.data.preprocess import ALL_COLUMNS, copy_file, remove_backups
from src.models.registry import find_alias_version
from src.models.retrain import TRAINED_BATCH_TAG, fingerprint, notify_reload
from src.models.train import evaluate_model

logger = logging.getLogger(__name__)

# Model version tags. The first holds the last labeled batch the champion was compared on.
# It is separate from the tags retraining uses, so the batch that causes a rollback can still
# be trained on right after it.
CHECKED_BATCH_TAG = "rollback_checked_batch"
ROLLED_BACK_TAG = "rolled_back"
# Set on the champion to ask the healer for a rollback.
REQUESTED_TAG = "rollback_requested"


class RollbackError(RuntimeError):
    """A forced or requested rollback is not possible."""


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of a rollback check. F1 scores are None if the models were not compared."""

    rolled_back: bool
    reason: str
    champion_f1: float | None = None
    previous_f1: float | None = None
    # None if no reload was requested or nothing was rolled back.
    api_reloaded: bool | None = None


def load_version(version: str, settings: Settings) -> XGBClassifier:
    """Load a registered model version."""
    return mlflow.xgboost.load_model(f"models:/{settings.MODEL_NAME}/{version}")


def drop_seen_rows(batch: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Return the rows of a batch that the champion was not trained on."""
    if not settings.TRAINING_HISTORY_PATH.exists():
        return batch
    history = pd.read_parquet(settings.TRAINING_HISTORY_PATH, columns=ALL_COLUMNS)
    seen = pd.util.hash_pandas_object(history, index=False)
    return batch[~pd.util.hash_pandas_object(batch, index=False).isin(seen)]


def restore_data(settings: Settings) -> None:
    """Restore the reference and training history from before the promotion.

    The backups are copied, not moved, so an interrupted restore can be repeated.
    """
    if not settings.PREVIOUS_REFERENCE_DATA_PATH.exists():
        return
    if settings.PREVIOUS_TRAINING_HISTORY_PATH.exists():
        copy_file(settings.PREVIOUS_TRAINING_HISTORY_PATH, settings.TRAINING_HISTORY_PATH)
    else:
        # The previous champion was a fresh baseline, trained on the reference itself.
        settings.TRAINING_HISTORY_PATH.unlink(missing_ok=True)
    copy_file(settings.PREVIOUS_REFERENCE_DATA_PATH, settings.REFERENCE_DATA_PATH)


def roll_back(champion: str, previous: str, settings: Settings, notify_api: bool) -> bool | None:
    """Return to the previous champion, or finish doing so after an interruption.

    The bad version is tagged first: from then on, a repeated run resumes here without
    comparing the models again. The previous-champion alias is removed only when the data and
    the champion are restored, and the backups only after that. Returns whether the API
    reloaded, or None if that was not requested.
    """
    client = MlflowClient()
    name = settings.MODEL_NAME
    if champion != previous:
        client.set_model_version_tag(name, champion, ROLLED_BACK_TAG, "true")
    restore_data(settings)
    if champion != previous:
        client.set_registered_model_alias(name, settings.MODEL_ALIAS, previous)
    # Before the cleanup, so that the API stops serving the bad model as early as possible.
    api_reloaded = notify_reload(settings) if notify_api else None
    client.delete_registered_model_alias(name, settings.PREVIOUS_CHAMPION_ALIAS)
    remove_backups(settings)
    return api_reloaded


def compare(
    champion: str, previous: str, batch: pd.DataFrame, settings: Settings
) -> tuple[float, float]:
    """Return the F1 scores of the champion and the previous champion on the same rows.

    Like the promotion gate, this includes the test split. On a drifted batch alone, a model
    that misses all fraud and one that also raises many false alarms both score near zero.
    """
    test = pd.read_parquet(settings.TEST_DATA_PATH, columns=ALL_COLUMNS)
    rows = pd.concat([test, batch], ignore_index=True)
    champion_f1, previous_f1 = (
        evaluate_model(load_version(version, settings), rows)["f1_score"]
        for version in (champion, previous)
    )
    return champion_f1, previous_f1


def request_rollback(settings: Settings) -> str:
    """Ask the healer to roll back the current champion, and return its version.

    The healer does the work, because two processes changing the aliases and data at the same
    time could mix them up. The request is void if another model is promoted first.

    Raises:
        RollbackError: If there is nothing to roll back to.
    """
    champion = find_alias_version(settings, settings.MODEL_ALIAS)
    if champion is None or not find_alias_version(settings, settings.PREVIOUS_CHAMPION_ALIAS):
        raise RollbackError("There is no previous champion to return to")
    if not settings.PREVIOUS_REFERENCE_DATA_PATH.exists():
        raise RollbackError("The data of the previous champion was not backed up")
    MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI).set_model_version_tag(
        settings.MODEL_NAME, champion, REQUESTED_TAG, "true"
    )
    return champion


def rollback_requested(settings: Settings) -> bool:
    """Return whether a rollback of the current champion was requested and is possible."""
    champion = find_alias_version(settings, settings.MODEL_ALIAS)
    if champion is None or not find_alias_version(settings, settings.PREVIOUS_CHAMPION_ALIAS):
        return False
    client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
    tags = client.get_model_version(settings.MODEL_NAME, champion).tags
    return REQUESTED_TAG in tags and settings.PREVIOUS_REFERENCE_DATA_PATH.exists()


def check_rollback(
    settings: Settings | None = None, force: bool = False, notify_api: bool = False
) -> RollbackResult:
    """Compare the champion with its predecessor on fresh labels, and roll back if it is worse.

    Each labeled batch is compared once. ``force`` or a request rolls back without a
    comparison. An interrupted rollback is finished first.

    Raises:
        RollbackError: If ``force`` is set and there is nothing to roll back to.
    """
    settings = settings or get_settings()
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    client = MlflowClient()

    def skip(reason: str) -> RollbackResult:
        return RollbackResult(rolled_back=False, reason=reason)

    champion = find_alias_version(settings, settings.MODEL_ALIAS)
    previous = find_alias_version(settings, settings.PREVIOUS_CHAMPION_ALIAS)
    if champion is None or previous is None:
        if force:
            raise RollbackError("There is no previous champion to return to")
        # Left over if an earlier rollback stopped between its last two steps.
        remove_backups(settings)
        return skip("no previous champion")

    tags = client.get_model_version(settings.MODEL_NAME, champion).tags
    if champion == previous or ROLLED_BACK_TAG in tags:
        api_reloaded = roll_back(champion, previous, settings, notify_api)
        logger.warning("Finished an interrupted change; version %s is the champion", previous)
        return RollbackResult(
            rolled_back=True, reason="finished an interrupted change", api_reloaded=api_reloaded
        )
    if not settings.PREVIOUS_REFERENCE_DATA_PATH.exists():
        if force:
            raise RollbackError("The data of the previous champion was not backed up")
        return skip("the data of the previous champion was not backed up")

    champion_f1: float | None = None
    previous_f1: float | None = None
    requested = REQUESTED_TAG in tags
    if not force and not requested:
        if not settings.LABELED_BATCH_PATH.exists():
            return skip("no labeled batch")
        batch = pd.read_parquet(settings.LABELED_BATCH_PATH, columns=ALL_COLUMNS)
        batch_id = fingerprint(batch)
        if tags.get(TRAINED_BATCH_TAG) == batch_id:
            return skip("no labels since the champion was trained")
        if tags.get(CHECKED_BATCH_TAG) == batch_id:
            return skip("this labeled batch was already checked")

        champion_f1, previous_f1 = compare(
            champion, previous, drop_seen_rows(batch, settings), settings
        )
        logger.info(
            "F1 on fresh labels: champion %.3f (version %s), previous %.3f (version %s)",
            champion_f1,
            champion,
            previous_f1,
            previous,
        )
        if champion_f1 >= previous_f1 - settings.ROLLBACK_MIN_F1_DROP:
            client.set_model_version_tag(settings.MODEL_NAME, champion, CHECKED_BATCH_TAG, batch_id)
            return RollbackResult(
                rolled_back=False,
                reason="the champion holds up on fresh labels",
                champion_f1=champion_f1,
                previous_f1=previous_f1,
            )

    api_reloaded = roll_back(champion, previous, settings, notify_api)
    logger.warning("Rolled back from version %s to version %s", champion, previous)
    return RollbackResult(
        rolled_back=True,
        reason="forced" if force else "requested" if requested else "worse on fresh labels",
        champion_f1=champion_f1,
        previous_f1=previous_f1,
        api_reloaded=api_reloaded,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface and return the exit status."""
    parser = argparse.ArgumentParser(description="Return to the previous champion if needed.")
    parser.add_argument("--force", action="store_true", help="roll back without comparing")
    parser.add_argument(
        "--notify-api", action="store_true", help="reload the running API after a rollback"
    )
    args = parser.parse_args(argv)
    try:
        result = check_rollback(force=args.force, notify_api=args.notify_api)
    except RollbackError as error:
        logger.error("Rollback failed: %s", error)
        return 1
    logger.info("%s", result)
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    sys.exit(main())
