"""
Reference data against which the production traffic is compared.

The reference is the test split of the dataset: messages the model never trained on, with the
distribution that the model was validated on. It is reduced to the statistics that the checks
need (message descriptors and labels) and saved in a small ``.npz`` file, which the monitoring
job loads at startup.

Build it with (from the root of the repo, after ``dvc pull``):
    python -m src.monitoring.reference
"""

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring.settings import (
    REFERENCE_LABEL_COL,
    REFERENCE_PATH,
    REFERENCE_SOURCE_PATH,
    REFERENCE_TEXT_COL,
)
from src.monitoring.stats import text_statistics

logger = logging.getLogger(__name__)

SPAM_LABEL = "spam"


@dataclass(frozen=True)
class Reference:
    """
    Statistics of the reference messages.

    Attributes:
        statistics: Message descriptors, shape ``(n, 3)`` (see ``src.monitoring.stats``).
        is_spam: Label of each message, ``1`` for spam and ``0`` otherwise. Shape ``(n,)``.
    """

    statistics: np.ndarray
    is_spam: np.ndarray


def build_reference(texts: pd.Series, labels: pd.Series) -> Reference:
    """
    Reduce labelled messages to the reference statistics.

    Args:
        texts: Messages of the reference dataset.
        labels: Label of each message, ``spam`` or ``not_spam``.

    Returns:
        The reference statistics.

    Raises:
        ValueError: If there are no messages, or texts and labels differ in length.
    """
    if len(texts) == 0 or len(texts) != len(labels):
        raise ValueError("The reference needs the same, non-zero number of texts and labels")
    return Reference(
        statistics=text_statistics(texts.astype(str).tolist()),
        is_spam=(labels == SPAM_LABEL).to_numpy(dtype=int),
    )


def save_reference(reference: Reference, path: Path) -> None:
    """
    Save the reference statistics.

    Args:
        reference: Statistics to save.
        path: Destination ``.npz`` file. Its parent directories are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, statistics=reference.statistics, is_spam=reference.is_spam)


def load_reference(path: Path) -> Reference:
    """
    Load the reference statistics.

    Args:
        path: ``.npz`` file written by ``save_reference``.

    Returns:
        The reference statistics.

    Raises:
        FileNotFoundError: If the file does not exist. Build it with this module.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Reference not found at {path}. Build it with: python -m src.monitoring.reference"
        )
    with np.load(path) as data:
        return Reference(statistics=data["statistics"], is_spam=data["is_spam"])


def main() -> None:
    """Build the reference from the test split and save it."""
    parser = argparse.ArgumentParser(description="Build the monitoring reference statistics.")
    parser.add_argument("--input", type=Path, default=REFERENCE_SOURCE_PATH)
    parser.add_argument("--output", type=Path, default=REFERENCE_PATH)
    args = parser.parse_args()

    frame = pd.read_csv(args.input, usecols=[REFERENCE_TEXT_COL, REFERENCE_LABEL_COL])
    reference = build_reference(frame[REFERENCE_TEXT_COL], frame[REFERENCE_LABEL_COL])
    save_reference(reference, args.output)
    logger.info("Saved the reference of %d messages to %s", len(frame), args.output)


if __name__ == "__main__":
    main()
