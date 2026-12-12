"""
Prometheus metrics of the model monitoring.

Every metric is a gauge that holds the result of the last check, so Grafana plots how it
evolves. A check without enough data publishes ``NaN`` (shown as "no data") instead of a
misleading zero.
"""

import math

from prometheus_client import Counter, Gauge

from src.monitoring.drift import DriftResult
from src.monitoring.report import MonitoringReport

NAN = math.nan

LAST_RUN = Gauge(
    "imap_monitor_last_run_timestamp_seconds", "Unix time of the last successful check."
)
RUN_ERRORS = Counter("imap_monitor_run_errors_total", "Checks that failed with an error.")
PREDICTIONS_IN_WINDOW = Gauge(
    "imap_monitor_predictions_in_window", "Predictions in the observation window."
)
SPAM_RATIO = Gauge("imap_monitor_spam_ratio", "Share of predictions labelled as spam.")
MEAN_SPAM_PROBABILITY = Gauge(
    "imap_monitor_mean_spam_probability", "Mean spam probability of the predictions."
)
DRIFT_DETECTED = Gauge(
    "imap_monitor_drift_detected",
    "1 if the detector reports drift, 0 if not, NaN if there is not enough data.",
    ["check"],
)
DRIFT_P_VALUE = Gauge(
    "imap_monitor_drift_p_value", "p-value of the drift test, by feature.", ["check", "feature"]
)
FEEDBACK_SAMPLES = Gauge("imap_monitor_feedback_samples", "Feedback entries evaluated.")
PERFORMANCE = Gauge(
    "imap_monitor_performance", "Metric of the model on the user feedback.", ["metric"]
)


def _or_nan(value: float | None) -> float:
    """Return ``value``, or ``NaN`` if it is ``None``."""
    return NAN if value is None else value


def _publish_drift(check: str, result: DriftResult) -> None:
    """
    Publish the verdict and the p-values of a drift detector.

    Args:
        check: Name of the detector, used as the ``check`` label.
        result: Outcome of the detector.
    """
    flags = {"ok": 0.0, "drift": 1.0, "insufficient_data": NAN}
    DRIFT_DETECTED.labels(check).set(flags[result.status])
    for feature, p_value in result.p_values.items():
        DRIFT_P_VALUE.labels(check, feature).set(p_value)


def publish_report(report: MonitoringReport, timestamp: float) -> None:
    """
    Publish the results of a monitoring run.

    Args:
        report: Report of the run.
        timestamp: Unix time of the run.
    """
    LAST_RUN.set(timestamp)
    PREDICTIONS_IN_WINDOW.set(report.n_predictions)
    SPAM_RATIO.set(_or_nan(report.spam_ratio))
    MEAN_SPAM_PROBABILITY.set(_or_nan(report.mean_spam_probability))
    _publish_drift("input", report.input_drift)
    _publish_drift("label", report.label_drift)

    performance = report.performance
    FEEDBACK_SAMPLES.set(performance.n_samples)
    for metric in ("accuracy", "precision", "recall", "f1"):
        PERFORMANCE.labels(metric).set(_or_nan(getattr(performance, metric)))
