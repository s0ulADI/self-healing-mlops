"""Compare logged production traffic with the reference data using Evidently.

Run with ``python -m src.monitoring.drift``. Exit status: 0 healthy, 2 drift detected,
1 if the check could not run.
"""

import json
import logging
import sys
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset

from src.config import Settings, get_settings
from src.data.preprocess import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

EXIT_HEALTHY = 0
EXIT_ERROR = 1
EXIT_DRIFT = 2


class DriftCheckError(RuntimeError):
    """The drift check could not run."""


@dataclass(frozen=True)
class DriftResult:
    """Outcome of a drift check and where its reports were saved."""

    drift_detected: bool
    drifted_columns_count: int
    drifted_columns_share: float
    threshold: float
    report_html_path: Path
    report_json_path: Path


def load_reference(settings: Settings) -> pd.DataFrame:
    """Load the feature columns of the reference data, or of a fixed sample if it is large."""
    path = settings.REFERENCE_DATA_PATH
    if not path.exists():
        raise DriftCheckError(f"{path} not found; run python -m src.models.train first")
    reference = pd.read_parquet(path, columns=FEATURE_COLUMNS)
    if len(reference) <= settings.DRIFT_REFERENCE_ROWS:
        return reference
    return reference.sample(settings.DRIFT_REFERENCE_ROWS, random_state=settings.RANDOM_SEED)


def load_production(settings: Settings) -> pd.DataFrame:
    """Load the features of the latest logged predictions, up to DRIFT_WINDOW_ROWS.

    Malformed lines, such as a partial last write, are skipped.
    """
    path = settings.PREDICTIONS_LOG_PATH
    if not path.exists():
        raise DriftCheckError(f"{path} not found; no predictions have been logged")

    rows: list[list[float]] = []
    skipped = 0
    with path.open(encoding="utf-8") as file:
        for line in deque(file, maxlen=settings.DRIFT_WINDOW_ROWS):
            try:
                features = json.loads(line)["features"]
                rows.append([float(features[column]) for column in FEATURE_COLUMNS])
            except (ValueError, KeyError, TypeError):
                skipped += 1
    if skipped:
        logger.warning("Skipped %d malformed lines in %s", skipped, path)
    if len(rows) < settings.DRIFT_MIN_ROWS:
        raise DriftCheckError(
            f"Only {len(rows)} logged predictions; at least {settings.DRIFT_MIN_ROWS} are needed"
        )
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def parse_snapshot(snapshot: dict[str, Any]) -> tuple[int, float, dict[str, float]]:
    """Extract the drifted column count, their share and the p-value of each column."""
    summary: dict[str, float] | None = None
    p_values: dict[str, float] = {}
    for metric in snapshot["metrics"]:
        metric_type = metric["config"]["type"].rsplit(":", 1)[-1]
        if metric_type == "DriftedColumnsCount":
            summary = metric["value"]
        elif metric_type == "ValueDrift":
            p_values[metric["config"]["column"]] = float(metric["value"])
    if summary is None:
        raise DriftCheckError("The Evidently snapshot has no DriftedColumnsCount metric")
    return int(summary["count"]), float(summary["share"]), p_values


def run_report(reference: pd.DataFrame, current: pd.DataFrame, settings: Settings) -> Snapshot:
    """Compare two sets of rows with Evidently.

    The Kolmogorov-Smirnov test is set explicitly: for large references, Evidently
    defaults to a distance that flags most columns of a small batch even without drift.
    """
    report = Report(
        [
            DataDriftPreset(
                drift_share=settings.DRIFT_SHARE_THRESHOLD,
                num_method="ks",
                num_threshold=settings.DRIFT_P_VALUE_THRESHOLD,
            )
        ]
    )
    return report.run(current_data=current, reference_data=reference)


def is_drifted(rows: pd.DataFrame, settings: Settings) -> bool:
    """Return whether the given rows drifted from the reference. No reports are saved."""
    snapshot = run_report(load_reference(settings), rows[FEATURE_COLUMNS], settings)
    _, share, _ = parse_snapshot(snapshot.dict())
    return share >= settings.DRIFT_SHARE_THRESHOLD


def detect_drift(settings: Settings | None = None) -> DriftResult:
    """Run the drift check on the logged predictions and save the HTML and JSON reports."""
    settings = settings or get_settings()
    reference, production = load_reference(settings), load_production(settings)
    threshold = settings.DRIFT_SHARE_THRESHOLD
    snapshot = run_report(reference, production, settings)
    count, share, p_values = parse_snapshot(snapshot.dict())

    result = DriftResult(
        drift_detected=share >= threshold,
        drifted_columns_count=count,
        drifted_columns_share=share,
        threshold=threshold,
        report_html_path=settings.DRIFT_REPORT_HTML_PATH,
        report_json_path=settings.DRIFT_SUMMARY_JSON_PATH,
    )
    for path in (result.report_html_path, result.report_json_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    # Saved under a temporary name first, so that the dashboard never reads a partial report.
    temporary_html = result.report_html_path.with_suffix(".tmp.html")
    snapshot.save_html(str(temporary_html))
    temporary_html.replace(result.report_html_path)
    summary = {
        "timestamp": datetime.now(UTC).isoformat(),
        "drift_detected": result.drift_detected,
        "drifted_columns_count": count,
        "drifted_columns_share": share,
        "threshold": threshold,
        "reference_rows": len(reference),
        "production_rows": len(production),
        "p_value_threshold": settings.DRIFT_P_VALUE_THRESHOLD,
        "column_p_values": p_values,
    }
    temporary_json = result.report_json_path.with_suffix(".tmp.json")
    temporary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary_json.replace(result.report_json_path)
    return result


def main() -> int:
    """Run the drift check and return the exit status."""
    try:
        result = detect_drift()
    except DriftCheckError as error:
        logger.error("Drift check failed: %s", error)
        return EXIT_ERROR

    details = (
        f"{result.drifted_columns_count} of {len(FEATURE_COLUMNS)} columns drifted "
        f"({result.drifted_columns_share:.0%}, threshold {result.threshold:.0%}); "
        f"report: {result.report_html_path}"
    )
    if result.drift_detected:
        logger.warning("DRIFT DETECTED: %s", details)
        return EXIT_DRIFT
    logger.info("No drift: %s", details)
    return EXIT_HEALTHY


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    sys.exit(main())
