"""
SenticNet Scorer - Neurosymbolic concept-level sentiment scoring.

Uses SenticNet (if installed) to map text concepts to explicit polarity
scores (-1 to +1).  Falls back gracefully to None if the package is
not available, so the sentiment agent continues working via LLM-only path.

Install:  pip install senticnet
SenticNet 8 data: https://sentic.net/downloads/
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Module-level singleton so the knowledge base loads once per process
_sn_instance = None
_sn_available: Optional[bool] = None  # None = not yet checked


def _get_senticnet():
    """Return a SenticNet instance, or None if unavailable."""
    global _sn_instance, _sn_available

    if _sn_available is False:
        return None
    if _sn_instance is not None:
        return _sn_instance

    try:
        from senticnet.senticnet import SenticNet  # type: ignore
        _sn_instance = SenticNet()
        _sn_available = True
        logger.info("SenticNet loaded successfully")
        return _sn_instance
    except ImportError:
        _sn_available = False
        logger.debug("SenticNet not installed — using LLM-only sentiment path")
        return None
    except Exception as e:
        _sn_available = False
        logger.warning(f"SenticNet failed to load: {e}")
        return None


def _tokenize(text: str) -> list[str]:
    """Simple tokenizer: lowercase, strip punctuation, split on whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 2]


def score_text(text: str) -> Optional[float]:
    """
    Score text polarity using SenticNet concept graph.

    Returns:
        Float in [-1, 1] where negative = bearish/negative sentiment,
        positive = bullish/positive sentiment.
        None if SenticNet is unavailable or no concepts matched.
    """
    if not text or not text.strip():
        return None

    sn = _get_senticnet()
    if sn is None:
        return None

    tokens = _tokenize(text)
    scores: list[float] = []

    for token in tokens:
        try:
            polarity = float(sn.polarity_value(token))
            scores.append(polarity)
        except Exception:
            # Token not in SenticNet knowledge base — skip silently
            continue

    if not scores:
        return None

    return float(np.mean(scores))


def score_texts(texts: list[str]) -> list[Optional[float]]:
    """Batch score multiple texts."""
    return [score_text(t) for t in texts]


def is_available() -> bool:
    """Check whether SenticNet is installed and functional."""
    return _get_senticnet() is not None
