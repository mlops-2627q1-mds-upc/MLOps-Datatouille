"""
Unit tests of the monitoring that do not need Alibi Detect (see ``test_monitoring_drift.py``).

The database is an in-memory SQLite, with the same tables as the PostgreSQL of the API.
"""

from collections.abc import Iterator
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from prometheus_client import REGISTRY
import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from src.database.base import Base
from src.database.models import FeedbackRecord, PredictionRecord
from src.monitoring.exporter import run_check
from src.monitoring.metrics import publish_report
from src.monitoring.performance import compute_performance
from src.monitoring.reference import (
    Reference,
    build_reference,
    load_reference,
    save_reference,
)
from src.monitoring.report import build_report, write_report
from src.monitoring.stats import FEATURE_NAMES, text_statistics
from src.monitoring.store import (
    LabelPair,
    LoggedPrediction,
    read_recent_feedback,
    read_recent_predictions,
)

LONG_MIN_SAMPLES = 10_000  # Larger than any test window, so drift detectors are skipped


@pytest.fixture
def engine() -> Iterator[Engine]:
    """In-memory database with the tables of the API and three predictions, two with feedback."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    rows = [
        ("free prize http://a.example now", "spam", 0.9),
        ("see you at the meeting", "not_spam", 0.1),
        ("win cash www.b.example", "spam", 0.8),
    ]
    with Session(engine) as session:
        for text, label, probability in rows:
            session.add(
                PredictionRecord(
                    text=text,
                    predicted_label=label,
                    spam_probability=probability,
                    threshold=0.5,
                    model_name="spam-classifier",
                    model_version="1",
                )
            )
        session.flush()
        session.add(FeedbackRecord(prediction_id=1, corrected_label="spam"))
        session.add(FeedbackRecord(prediction_id=3, corrected_label="not_spam"))
        session.commit()
    yield engine
    engine.dispose()


@pytest.fixture
def reference() -> Reference:
    """Reference of six messages, half of them spam."""
    texts = pd.Series(["hi", "hello there", "ok", "win http://x.example", "free", "prize now"])
    labels = pd.Series(["not_spam"] * 3 + ["spam"] * 3)
    return build_reference(texts, labels)


def test_text_statistics_counts_characters_words_and_urls() -> None:
    """Test of the descriptors of a message with two URLs."""
    stats = text_statistics(["go to http://a.example or www.b.example"])
    assert stats.shape == (1, len(FEATURE_NAMES))
    assert stats[0].tolist() == [39, 5, 2]


def test_text_statistics_of_no_messages_keeps_the_columns() -> None:
    """Test of the empty input, which must still have one column per feature."""
    assert text_statistics([]).shape == (0, len(FEATURE_NAMES))


def test_compute_performance_of_spam_class() -> None:
    """Test of the metrics with 2 TP, 1 FP, 1 FN and 1 TN."""
    pairs = (
        [LabelPair("spam", "spam")] * 2
        + [LabelPair("spam", "not_spam")]
        + [LabelPair("not_spam", "spam")]
        + [LabelPair("not_spam", "not_spam")]
    )
    result = compute_performance(pairs, min_samples=1)
    assert result.status == "ok"
    assert result.n_samples == 5
    assert result.accuracy == pytest.approx(0.6)
    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == pytest.approx(2 / 3)
    assert result.f1 == pytest.approx(2 / 3)


def test_compute_performance_without_enough_feedback() -> None:
    """Test of the guard: too little feedback gives no metrics."""
    result = compute_performance([LabelPair("spam", "spam")], min_samples=2)
    assert result.status == "insufficient_data"
    assert result.n_samples == 1
    assert result.f1 is None and result.accuracy is None


def test_compute_performance_undefined_metrics_are_none() -> None:
    """Without any spam, precision, recall and F1 are undefined, not zero."""
    result = compute_performance([LabelPair("not_spam", "not_spam")] * 3, min_samples=1)
    assert result.accuracy == 1.0
    assert result.precision is None and result.recall is None and result.f1 is None


def test_reference_roundtrip(reference: Reference, tmp_path: Path) -> None:
    """Test of saving and loading the reference statistics."""
    path = tmp_path / "nested" / "reference.npz"
    save_reference(reference, path)
    loaded = load_reference(path)
    np.testing.assert_array_equal(loaded.statistics, reference.statistics)
    np.testing.assert_array_equal(loaded.is_spam, [0, 0, 0, 1, 1, 1])


def test_load_reference_explains_how_to_build_it(tmp_path: Path) -> None:
    """Test of the error for a missing reference."""
    with pytest.raises(FileNotFoundError, match="src.monitoring.reference"):
        load_reference(tmp_path / "missing.npz")


def test_build_reference_rejects_mismatched_input() -> None:
    """Test of the error when texts and labels differ in length."""
    with pytest.raises(ValueError, match="same, non-zero"):
        build_reference(pd.Series(["a", "b"]), pd.Series(["spam"]))


def test_read_recent_predictions_newest_first_and_limited(engine: Engine) -> None:
    """Test of the order and the limit of the predictions read."""
    predictions = read_recent_predictions(engine, limit=2)
    assert [p.predicted_label for p in predictions] == ["spam", "not_spam"]
    assert predictions[0].text == "win cash www.b.example"


def test_read_recent_feedback_pairs_predicted_and_corrected(engine: Engine) -> None:
    """Test of the feedback joined with the label that the model predicted."""
    assert read_recent_feedback(engine, limit=10) == [
        LabelPair("spam", "not_spam"),
        LabelPair("spam", "spam"),
    ]


def test_build_report_without_enough_data_skips_drift(reference: Reference) -> None:
    """Test of the report of a window below the minimum: no drift verdict, no alert."""
    predictions = [LoggedPrediction("hi", "spam", 0.7), LoggedPrediction("yo", "not_spam", 0.3)]
    report = build_report(predictions, [], reference, 0.05, LONG_MIN_SAMPLES, LONG_MIN_SAMPLES)
    assert report.n_predictions == 2
    assert report.spam_ratio == pytest.approx(0.5)
    assert report.mean_spam_probability == pytest.approx(0.5)
    assert report.input_drift.status == "insufficient_data"
    assert report.label_drift.status == "insufficient_data"
    assert not report.drift_detected


def test_build_report_of_empty_traffic(reference: Reference) -> None:
    """Test of the report before the API has served any prediction."""
    report = build_report([], [], reference, 0.05, LONG_MIN_SAMPLES, LONG_MIN_SAMPLES)
    assert report.n_predictions == 0
    assert report.spam_ratio is None and report.mean_spam_probability is None


def test_run_check_and_write_report(engine: Engine, reference: Reference, tmp_path: Path) -> None:
    """Test of a full check on the database and of the JSON report."""
    report = run_check(engine, reference)
    assert report.n_predictions == 3
    assert report.performance.n_samples == 2
    path = tmp_path / "monitoring" / "report.json"
    write_report(report, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["n_predictions"] == 3
    assert saved["input_drift"]["status"] == "insufficient_data"


def test_publish_report_sets_gauges(reference: Reference) -> None:
    """Test of the Prometheus gauges: values when known, NaN when there is no data."""
    predictions = [LoggedPrediction("hi", "spam", 0.8)] * 4
    feedback = [LabelPair("spam", "spam")] * 4
    report = build_report(predictions, feedback, reference, 0.05, LONG_MIN_SAMPLES, 1)
    publish_report(report, timestamp=1234.0)

    def sample(name: str, **labels: str) -> float | None:
        return REGISTRY.get_sample_value(name, labels)

    assert sample("imap_monitor_last_run_timestamp_seconds") == 1234.0
    assert sample("imap_monitor_predictions_in_window") == 4
    assert sample("imap_monitor_spam_ratio") == 1.0
    assert sample("imap_monitor_performance", metric="f1") == 1.0
    assert sample("imap_monitor_feedback_samples") == 4
    drift = sample("imap_monitor_drift_detected", check="input")
    assert drift is not None and math.isnan(drift)
