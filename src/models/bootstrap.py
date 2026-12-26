"""Train a first champion if needed, so that a new deployment can start serving.

Run with ``python -m src.models.bootstrap``. Safe to run on every start.
"""

import logging

from src.config import Settings, get_settings
from src.data.preprocess import baseline_is_current
from src.models.registry import find_alias_version
from src.models.train import train_and_register

logger = logging.getLogger(__name__)


def bootstrap(settings: Settings | None = None) -> bool:
    """Train a baseline if there is no champion or the baseline data is not current.

    Baseline data is not current if files are missing, or if it is synthetic and
    creditcard.csv has been added since. Returns whether a model was trained.
    """
    settings = settings or get_settings()
    has_champion = find_alias_version(settings, settings.MODEL_ALIAS) is not None
    is_current = baseline_is_current(settings)
    if has_champion and is_current:
        logger.info("Champion and current baseline data found; nothing to do")
        return False
    logger.info(
        "Training a baseline (champion found: %s, baseline data current: %s)",
        has_champion,
        is_current,
    )
    train_and_register(settings)
    return True


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    bootstrap()
