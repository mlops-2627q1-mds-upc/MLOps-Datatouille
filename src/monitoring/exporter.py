"""
Monitoring job: checks the recent traffic of the API and exposes the results to Prometheus.

Every ``REFRESH_SECONDS`` it reads the latest predictions and feedback from the database of
the API, runs the drift detectors and the performance metrics, and publishes the results as
Prometheus gauges on ``/metrics``. With ``--once`` it runs a single check, writes the JSON
report and exits with status 1 if drift was detected, so it can also be used in a script.

Run (from the root of the repo, with ``DATABASE_URL`` set and the reference built):
    python -m src.monitoring.exporter          # serve metrics
    python -m src.monitoring.exporter --once   # one check, JSON report
"""

import argparse
import logging
from pathlib import Path
import sys
import time

from prometheus_client import start_http_server
from sqlalchemy.engine import Engine

from src.database.connection import create_database_engine
from src.monitoring.metrics import RUN_ERRORS, publish_report
from src.monitoring.reference import Reference, load_reference
from src.monitoring.report import MonitoringReport, build_report, write_report
from src.monitoring.settings import (
    DRIFT_P_VALUE,
    EXPORTER_PORT,
    FEEDBACK_WINDOW_SIZE,
    MIN_DRIFT_SAMPLES,
    MIN_FEEDBACK_SAMPLES,
    REFERENCE_PATH,
    REFRESH_SECONDS,
    REPORT_PATH,
    WINDOW_SIZE,
)
from src.monitoring.store import read_recent_feedback, read_recent_predictions

logger = logging.getLogger(__name__)


def run_check(engine: Engine, reference: Reference) -> MonitoringReport:
    """
    Read the recent traffic and run all the checks.

    Args:
        engine: Connection to the database of the API.
        reference: Reference statistics.

    Returns:
        The report of the run.
    """
    return build_report(
        read_recent_predictions(engine, WINDOW_SIZE),
        read_recent_feedback(engine, FEEDBACK_WINDOW_SIZE),
        reference,
        DRIFT_P_VALUE,
        MIN_DRIFT_SAMPLES,
        MIN_FEEDBACK_SAMPLES,
    )


def serve(engine: Engine, reference: Reference) -> None:
    """
    Run a check every ``REFRESH_SECONDS`` and publish it, until the process is stopped.

    A failed check (for example, the database is unreachable) is logged and counted, and the
    next one is attempted, so a temporary outage does not stop the exporter.

    Args:
        engine: Connection to the database of the API.
        reference: Reference statistics.
    """
    start_http_server(EXPORTER_PORT)
    logger.info("Serving monitoring metrics on port %d", EXPORTER_PORT)
    while True:
        try:
            publish_report(run_check(engine, reference), time.time())
        except Exception:
            RUN_ERRORS.inc()
            logger.exception("Monitoring check failed")
        time.sleep(REFRESH_SECONDS)


def main() -> None:
    """Run the monitoring job."""
    parser = argparse.ArgumentParser(description="Monitor the spam classifier in production.")
    parser.add_argument("--once", action="store_true", help="Run one check and write the report.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--report-out", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    reference = load_reference(args.reference)
    engine = create_database_engine()
    if not args.once:
        serve(engine, reference)
        return

    report = run_check(engine, reference)
    write_report(report, args.report_out)
    logger.info(
        "Report written to %s (drift detected: %s)", args.report_out, report.drift_detected
    )
    sys.exit(1 if report.drift_detected else 0)


if __name__ == "__main__":
    main()
