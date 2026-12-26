"""Check the model at a fixed interval, and roll back, retrain and reload when needed.

Run with ``python -m src.monitoring.healer [--once]``. Do not retrain by hand while it runs:
two retraining runs at the same time could overwrite each other's aliases and files.
"""

import argparse
import logging
import signal
import sys
import time
from collections.abc import Sequence
from threading import Event

import requests

from src.config import Settings, get_settings
from src.models.retrain import RetrainError, get_champion_version, notify_reload, retrain
from src.models.rollback import check_rollback, rollback_requested
from src.monitoring.drift import DriftCheckError

logger = logging.getLogger(__name__)


def get_served_version(settings: Settings) -> str | None:
    """Return the model version the API is serving, or None if it has no model."""
    url = f"{settings.API_URL.rstrip('/')}/health"
    response = requests.get(url, timeout=settings.API_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()["model_version"]


def sync_api(settings: Settings) -> None:
    """Reload the API if it is not serving the champion.

    This repeats a reload that failed after a promotion or rollback, which nothing else would
    trigger. Errors are logged.
    """
    try:
        served, champion = get_served_version(settings), get_champion_version(settings)
        if served != champion:
            logger.warning("The API serves version %s, the champion is %s", served, champion)
            notify_reload(settings)
    except Exception as error:
        logger.warning("Could not compare the API with the registry: %s", error)


def run_cycle(settings: Settings) -> None:
    """Run one check. Errors are logged, so that the next cycle can try again.

    The rollback check comes first, because it restores the drift reference. The API is
    synced before retraining, which can take minutes.
    """
    try:
        logger.info("Rollback check: %s", check_rollback(settings, notify_api=True).reason)
    except Exception:
        # The aliases and data may not match until the rollback is finished.
        logger.exception("The rollback check failed; not retraining in this cycle")
        sync_api(settings)
        return
    sync_api(settings)

    try:
        result = retrain(settings, notify_api=True)
        if result.skip_reason:
            logger.info("Nothing to do: %s", result.skip_reason)
        else:
            logger.info("%s", result)
    except (DriftCheckError, RetrainError) as error:
        logger.warning("Cannot check or retrain yet: %s", error)
    except Exception:
        logger.exception("The cycle failed")
    sync_api(settings)


def wait_for_next_cycle(settings: Settings, stop: Event) -> None:
    """Wait for the check interval, or until a rollback is requested or ``stop`` is set."""
    deadline = time.monotonic() + settings.HEAL_INTERVAL_SECONDS
    while (remaining := deadline - time.monotonic()) > 0:
        if stop.wait(min(remaining, settings.HEAL_POLL_SECONDS)):
            return
        try:
            if rollback_requested(settings):
                logger.info("A rollback was requested")
                return
        except Exception as error:
            logger.warning("Could not look for rollback requests: %s", error)


def run_forever(settings: Settings, stop: Event) -> None:
    """Run cycles until ``stop`` is set."""
    logger.info("Checking for drift every %g seconds", settings.HEAL_INTERVAL_SECONDS)
    while not stop.is_set():
        run_cycle(settings)
        wait_for_next_cycle(settings, stop)
    logger.info("Stopped")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface and return the exit status."""
    parser = argparse.ArgumentParser(description="Detect drift and heal the model automatically.")
    parser.add_argument("--once", action="store_true", help="run a single check and exit")
    args = parser.parse_args(argv)
    settings = get_settings()
    if args.once:
        run_cycle(settings)
        return 0

    stop = Event()
    # Docker stops containers with SIGTERM; the current cycle is finished first.
    for signal_number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signal_number, lambda *_: stop.set())
    run_forever(settings, stop)
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    sys.exit(main())
