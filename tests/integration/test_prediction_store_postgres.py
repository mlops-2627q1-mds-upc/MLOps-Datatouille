"""
Integration tests of the prediction store against a real PostgreSQL database.

The tests need ``TEST_DATABASE_URL`` to point to a throwaway PostgreSQL database, since its
tables are dropped before and after each test. Without it, the tests are skipped.
"""

from collections.abc import Iterator
import os

import pytest

from src.database.base import Base
from src.database.connection import create_database_engine
from src.database.prediction_store import PostgresPredictionStore

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(not TEST_DATABASE_URL, reason="TEST_DATABASE_URL is not set")

PREDICTION_FIELDS = {
    "text": "Write to ana@example.com",
    "predicted_label": "not_spam",
    "spam_probability": 0.1,
    "threshold": 0.5,
    "model_name": "manual",
    "model_version": "1",
}


@pytest.fixture
def store() -> Iterator[PostgresPredictionStore]:
    """Prediction store on a clean PostgreSQL database."""
    engine = create_database_engine(TEST_DATABASE_URL)
    Base.metadata.drop_all(engine)
    prediction_store = PostgresPredictionStore(engine)
    prediction_store.initialize()
    yield prediction_store
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_prediction_round_trip(store: PostgresPredictionStore) -> None:
    """Test of a prediction stored in PostgreSQL and read back unchanged."""
    created = store.create_prediction(**PREDICTION_FIELDS)
    fetched = store.get_prediction(created.id)
    assert fetched.text == created.text
    assert fetched.predicted_label == "not_spam"


def test_deleting_prediction_deletes_feedback(store: PostgresPredictionStore) -> None:
    """Test of the cascade in PostgreSQL from a deleted prediction to its feedback."""
    prediction = store.create_prediction(**PREDICTION_FIELDS)
    feedback = store.add_feedback(prediction.id, "spam")
    store.delete_prediction(prediction.id)
    with pytest.raises(LookupError):
        store.get_feedback(feedback.id)
