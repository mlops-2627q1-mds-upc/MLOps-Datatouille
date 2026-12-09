"""
Settings of the monitoring: reference data, observation window, thresholds and exporter.

They are kept apart from ``src.config`` on purpose: the training stages of the DVC pipeline
depend on that file, so changing it would mark the trained models as outdated. Values that may
differ between environments are read from ``.env``. Empty values are treated as unset.
"""

import os
from pathlib import Path

from src.config import DATA_DIR, REPORTS_DIR


def _int_from_env(name: str, default: int) -> int:
    """
    Read a positive integer from the environment.

    Args:
        name: Name of the environment variable.
        default: Value used when the variable is unset or empty.

    Returns:
        The integer in the variable, or ``default``.
    """
    return int(os.getenv(name) or default)


# Reference: the test split of the dataset (versioned with DVC) and the statistics extracted
# from it. The statistics are rebuilt from the split, so they are not versioned.
REFERENCE_SOURCE_PATH = Path(
    os.getenv("MONITORING_REFERENCE_SOURCE") or DATA_DIR / "dataset" / "test.csv"
)
REFERENCE_PATH = Path(
    os.getenv("MONITORING_REFERENCE_PATH") or DATA_DIR / "monitoring" / "reference.npz"
)
REFERENCE_TEXT_COL = "text"
REFERENCE_LABEL_COL = "label"

# Report written by ``python -m src.monitoring.exporter --once``
REPORT_PATH = Path(
    os.getenv("MONITORING_REPORT_PATH") or REPORTS_DIR / "monitoring" / "report.json"
)

# Predictions observed in each check (the most recent ones) and feedback entries evaluated
WINDOW_SIZE = _int_from_env("MONITORING_WINDOW_SIZE", 500)
FEEDBACK_WINDOW_SIZE = _int_from_env("MONITORING_FEEDBACK_WINDOW_SIZE", 1000)

# Below these sizes a check reports ``insufficient_data`` instead of a verdict: a statistical
# test on a handful of messages only produces false alarms.
MIN_DRIFT_SAMPLES = _int_from_env("MONITORING_MIN_DRIFT_SAMPLES", 30)
MIN_FEEDBACK_SAMPLES = _int_from_env("MONITORING_MIN_FEEDBACK_SAMPLES", 30)

# Significance level of the drift tests (after the Bonferroni correction across features)
DRIFT_P_VALUE = 0.05

# Exporter: seconds between checks and port where Prometheus scrapes ``/metrics``
REFRESH_SECONDS = _int_from_env("MONITORING_REFRESH_SECONDS", 60)
EXPORTER_PORT = _int_from_env("MONITORING_EXPORTER_PORT", 8001)
