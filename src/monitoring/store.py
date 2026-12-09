"""
Read-only access to the predictions and the feedback stored by the API.

The monitoring only reads. It never writes to the tables of the API, and it does not import
the API or the inference code, so it can run in its own environment.
"""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from src.database.models import FeedbackRecord, PredictionRecord


@dataclass(frozen=True)
class LoggedPrediction:
    """
    Prediction served by the API.

    Attributes:
        text: Anonymized message.
        predicted_label: ``spam`` or ``not_spam``.
        spam_probability: Probability of spam returned by the model.
    """

    text: str
    predicted_label: str
    spam_probability: float


@dataclass(frozen=True)
class LabelPair:
    """
    Predicted label and the label that a user considers correct.

    Attributes:
        predicted_label: Label returned by the model.
        corrected_label: Label given by the user in the feedback.
    """

    predicted_label: str
    corrected_label: str


def read_recent_predictions(engine: Engine, limit: int) -> list[LoggedPrediction]:
    """
    Read the most recent predictions.

    Args:
        engine: Connection to the database of the API.
        limit: Maximum number of predictions to read.

    Returns:
        Predictions, newest first.
    """
    statement = (
        select(
            PredictionRecord.text,
            PredictionRecord.predicted_label,
            PredictionRecord.spam_probability,
        )
        .order_by(PredictionRecord.id.desc())
        .limit(limit)
    )
    with Session(engine) as session:
        return [LoggedPrediction(*row) for row in session.execute(statement)]


def read_recent_feedback(engine: Engine, limit: int) -> list[LabelPair]:
    """
    Read the most recent feedback entries with the label that the model predicted.

    Args:
        engine: Connection to the database of the API.
        limit: Maximum number of feedback entries to read.

    Returns:
        Label pairs, newest feedback first.
    """
    statement = (
        select(PredictionRecord.predicted_label, FeedbackRecord.corrected_label)
        .join(FeedbackRecord, FeedbackRecord.prediction_id == PredictionRecord.id)
        .order_by(FeedbackRecord.id.desc())
        .limit(limit)
    )
    with Session(engine) as session:
        return [LabelPair(*row) for row in session.execute(statement)]
