"""
Unit tests of the drift detectors. They need Alibi Detect, which is installed only in the
monitoring environment (``requirements-monitoring.txt``), so they are skipped without it.
"""

import numpy as np
import pytest

from src.monitoring.drift import detect_input_drift, detect_label_drift
from src.monitoring.reference import Reference
from src.monitoring.stats import FEATURE_NAMES

pytest.importorskip("alibi_detect")

N_REFERENCE = 500
N_WINDOW = 100


@pytest.fixture
def reference() -> Reference:
    """Reference of messages with Poisson-distributed descriptors and a balanced label."""
    rng = np.random.default_rng(0)
    statistics = rng.poisson(lam=[200, 35, 1], size=(N_REFERENCE, 3)).astype(float)
    return Reference(statistics=statistics, is_spam=np.arange(N_REFERENCE) % 2)


def test_input_drift_not_detected_on_same_distribution(reference: Reference) -> None:
    """A window drawn from the reference distribution is not flagged."""
    rng = np.random.default_rng(1)
    window = rng.poisson(lam=[200, 35, 1], size=(N_WINDOW, 3)).astype(float)
    result = detect_input_drift(reference, window, p_value=0.01, min_samples=30)
    assert result.status == "ok"
    assert set(result.p_values) == set(FEATURE_NAMES)


def test_input_drift_detected_on_shifted_distribution(reference: Reference) -> None:
    """A window with much longer messages is flagged."""
    rng = np.random.default_rng(2)
    window = rng.poisson(lam=[900, 160, 1], size=(N_WINDOW, 3)).astype(float)
    result = detect_input_drift(reference, window, p_value=0.05, min_samples=30)
    assert result.status == "drift"
    assert result.p_values["n_characters"] < 0.05


def test_label_drift_detected_when_everything_is_spam(reference: Reference) -> None:
    """A window with only spam, against a balanced reference, is flagged."""
    result = detect_label_drift(reference, np.ones(N_WINDOW, dtype=int), 0.05, min_samples=30)
    assert result.status == "drift"
    assert result.p_values["label"] < 0.05


def test_label_drift_not_detected_on_balanced_window(reference: Reference) -> None:
    """A balanced window is not flagged."""
    window = np.arange(N_WINDOW) % 2
    assert detect_label_drift(reference, window, 0.05, min_samples=30).status == "ok"


def test_detectors_skip_small_windows(reference: Reference) -> None:
    """Below the minimum size no test is run and no verdict is given."""
    window = np.ones((5, 3))
    assert (
        detect_input_drift(reference, window, 0.05, min_samples=30).status == "insufficient_data"
    )
    assert (
        detect_label_drift(reference, np.ones(5, dtype=int), 0.05, min_samples=30).status
        == "insufficient_data"
    )
