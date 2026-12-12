"""
Monitoring report: the result of every check on the recent traffic.

``build_report`` is a pure function of the data it receives. Reading the database and writing
the report are done by the callers.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from src.monitoring.drift import DriftResult, detect_input_drift, detect_label_drift
from src.monitoring.performance import SPAM, PerformanceResult, compute_performance
from src.monitoring.reference import Reference
from src.monitoring.stats import text_statistics
from src.monitoring.store import LabelPair, LoggedPrediction


@dataclass(frozen=True)
class MonitoringReport:
    """
    Result of one monitoring run.

    Attributes:
        generated_at: UTC time of the run, ISO 8601.
        n_predictions: Predictions in the observation window.
        spam_ratio: Share of predictions labelled as spam. ``None`` without predictions.
        mean_spam_probability: Mean spam probability. ``None`` without predictions.
        input_drift: Drift of the message descriptors.
        label_drift: Drift of the predicted labels.
        performance: Metrics on the user feedback.
    """

    generated_at: str
    n_predictions: int
    spam_ratio: float | None
    mean_spam_probability: float | None
    input_drift: DriftResult
    label_drift: DriftResult
    performance: PerformanceResult

    @property
    def drift_detected(self) -> bool:
        """Whether any of the drift detectors raised an alert."""
        return "drift" in (self.input_drift.status, self.label_drift.status)


def build_report(
    predictions: Sequence[LoggedPrediction],
    feedback: Sequence[LabelPair],
    reference: Reference,
    p_value: float,
    min_drift_samples: int,
    min_feedback_samples: int,
) -> MonitoringReport:
    """
    Run all the checks on the recent traffic.

    Args:
        predictions: Recent predictions served by the API.
        feedback: Recent user feedback with the predicted label.
        reference: Reference statistics.
        p_value: Significance level of the drift tests.
        min_drift_samples: Minimum predictions for the drift tests.
        min_feedback_samples: Minimum feedback entries for the performance metrics.

    Returns:
        The report of the run.
    """
    is_spam = np.array([p.predicted_label == SPAM for p in predictions], dtype=int)
    statistics = text_statistics([p.text for p in predictions])
    return MonitoringReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        n_predictions=len(predictions),
        spam_ratio=float(is_spam.mean()) if len(predictions) else None,
        mean_spam_probability=(
            float(np.mean([p.spam_probability for p in predictions])) if predictions else None
        ),
        input_drift=detect_input_drift(reference, statistics, p_value, min_drift_samples),
        label_drift=detect_label_drift(reference, is_spam, p_value, min_drift_samples),
        performance=compute_performance(feedback, min_feedback_samples),
    )


def write_report(report: MonitoringReport, path: Path) -> None:
    """
    Save the report as JSON.

    Args:
        report: Report to save.
        path: Destination file. Its parent directories are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
