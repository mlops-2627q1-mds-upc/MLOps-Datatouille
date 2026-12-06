"""
Drift detection with Alibi Detect.

Two detectors compare the recent traffic with the reference:

- **Input drift** (``KSDrift``): two-sample Kolmogorov-Smirnov test per message descriptor
  (characters, words, URLs), with Bonferroni correction for the number of features. It flags
  that the messages received differ from those the model was validated on.
- **Label drift** (``ChiSquareDrift``): chi-square test of the predicted labels against the
  label distribution of the reference. It flags a change in the share of spam, which can come
  from a change in the traffic or from a model that no longer separates the classes.

Alibi Detect is imported when a detector runs, so the rest of the package can be used (and
tested) in environments where it is not installed.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.monitoring.reference import Reference
from src.monitoring.stats import FEATURE_NAMES

DriftStatus = Literal["ok", "drift", "insufficient_data"]


@dataclass(frozen=True)
class DriftResult:
    """
    Outcome of a drift detector.

    Attributes:
        status: ``drift`` if the test rejects equal distributions, ``ok`` if not, and
            ``insufficient_data`` if the window is too small to test.
        n_samples: Observations in the window.
        p_values: p-value by feature (``label`` for label drift). Empty if not tested.
    """

    status: DriftStatus
    n_samples: int
    p_values: dict[str, float]


def _not_tested(n_samples: int) -> DriftResult:
    """Build the result of a check that was skipped for lack of data."""
    return DriftResult("insufficient_data", n_samples, {})


def detect_input_drift(
    reference: Reference, window_statistics: np.ndarray, p_value: float, min_samples: int
) -> DriftResult:
    """
    Test whether the descriptors of the recent messages differ from the reference.

    Args:
        reference: Reference statistics.
        window_statistics: Descriptors of the recent messages, shape ``(n, 3)``.
        p_value: Significance level of the test.
        min_samples: Minimum messages needed to run the test.

    Returns:
        The drift verdict with the p-value of each descriptor.
    """
    n_samples = len(window_statistics)
    if n_samples < min_samples:
        return _not_tested(n_samples)

    from alibi_detect.cd import KSDrift

    detector = KSDrift(reference.statistics, p_val=p_value, correction="bonferroni")
    data = detector.predict(window_statistics)["data"]
    p_values = {
        name: float(value) for name, value in zip(FEATURE_NAMES, data["p_val"], strict=True)
    }
    return DriftResult("drift" if data["is_drift"] else "ok", n_samples, p_values)


def detect_label_drift(
    reference: Reference, window_is_spam: np.ndarray, p_value: float, min_samples: int
) -> DriftResult:
    """
    Test whether the share of predicted spam differs from the reference.

    Args:
        reference: Reference statistics.
        window_is_spam: Predicted label of the recent messages, ``1`` for spam and ``0`` if not.
        p_value: Significance level of the test.
        min_samples: Minimum messages needed to run the test.

    Returns:
        The drift verdict with the p-value of the label distribution.
    """
    n_samples = len(window_is_spam)
    if n_samples < min_samples:
        return _not_tested(n_samples)

    from alibi_detect.cd import ChiSquareDrift

    detector = ChiSquareDrift(
        reference.is_spam.reshape(-1, 1), p_val=p_value, categories_per_feature={0: [0, 1]}
    )
    data = detector.predict(window_is_spam.reshape(-1, 1))["data"]
    return DriftResult(
        "drift" if data["is_drift"] else "ok", n_samples, {"label": float(data["p_val"][0])}
    )
