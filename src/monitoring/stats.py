"""
Numeric descriptors of the messages, the features on which the input drift is measured.

The model receives raw text, so the drift of its input is measured on three simple statistics
that change when the kind of messages changes (a new language, newsletters, long threads or
link-heavy spam). The same function describes the reference and the production messages, so
both are comparable by construction.
"""

from collections.abc import Sequence
import re

import numpy as np

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
FEATURE_NAMES = ("n_characters", "n_words", "n_urls")


def text_statistics(texts: Sequence[str]) -> np.ndarray:
    """
    Describe each message with its number of characters, words and URLs.

    Args:
        texts: Messages, anonymized as stored by the API.

    Returns:
        Array of shape ``(len(texts), 3)`` with the columns of ``FEATURE_NAMES``.
    """
    rows = [(len(text), len(text.split()), len(URL_PATTERN.findall(text))) for text in texts]
    return np.array(rows, dtype=float).reshape(len(rows), len(FEATURE_NAMES))
