"""
Performance of the model measured with the feedback of the users.

The feedback gives the correct label of some predictions, so the usual classification metrics
can be computed on them. Spam is the positive class. Users tend to report mistakes more often
than successes, so these metrics are a signal of degradation to track over time, not an
unbiased estimate of the accuracy.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from src.monitoring.store import LabelPair

SPAM = "spam"


@dataclass(frozen=True)
class PerformanceResult:
    """
    Metrics of the model on the feedback.

    Attributes:
        status: ``ok``, or ``insufficient_data`` when there is too little feedback.
        n_samples: Feedback entries evaluated.
        accuracy: Share of predictions that the users confirmed. ``None`` without data.
        precision: Share of predicted spam that really is spam. ``None`` if undefined.
        recall: Share of real spam that was detected. ``None`` if undefined.
        f1: Harmonic mean of precision and recall. ``None`` if undefined.
    """

    status: Literal["ok", "insufficient_data"]
    n_samples: int
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None


def _ratio(numerator: int, denominator: int) -> float | None:
    """Return ``numerator / denominator``, or ``None`` when the denominator is zero."""
    return numerator / denominator if denominator else None


def compute_performance(pairs: Sequence[LabelPair], min_samples: int) -> PerformanceResult:
    """
    Compute accuracy, precision, recall and F1 of the spam class.

    Args:
        pairs: Predicted and corrected labels.
        min_samples: Minimum number of pairs for the metrics to be reported.

    Returns:
        The metrics, or a result without metrics if there are fewer than ``min_samples`` pairs.
    """
    n_samples = len(pairs)
    if n_samples < min_samples or n_samples == 0:
        return PerformanceResult("insufficient_data", n_samples, None, None, None, None)

    true_positive = sum(p.predicted_label == SPAM and p.corrected_label == SPAM for p in pairs)
    false_positive = sum(p.predicted_label == SPAM and p.corrected_label != SPAM for p in pairs)
    false_negative = sum(p.predicted_label != SPAM and p.corrected_label == SPAM for p in pairs)
    correct = sum(p.predicted_label == p.corrected_label for p in pairs)

    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    return PerformanceResult("ok", n_samples, correct / n_samples, precision, recall, f1)
