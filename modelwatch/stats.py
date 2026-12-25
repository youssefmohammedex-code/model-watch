"""The arithmetic behind the alerts and the model comparison. No database, no models."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from math import comb, log

import numpy as np

CERTAINTY = 20  # evidence of 20 to 1: an equally good model is ever called better in at most 1 trial of 20


def distribution_gap(reference: np.ndarray, window: np.ndarray) -> float:
    """How differently two samples of a number are spread (the Kolmogorov-Smirnov distance, scaled for sample size).

    The scaling makes one limit work for any sample size and any model.
    """
    reference, window = np.sort(reference), np.sort(window)
    points = np.concatenate([reference, window])
    gap = np.abs(np.searchsorted(reference, points, side="right") / len(reference)
                 - np.searchsorted(window, points, side="right") / len(window)).max()
    return float(gap * np.sqrt(len(reference) * len(window) / (len(reference) + len(window))))


def topic_gap(reference: np.ndarray, window: np.ndarray) -> float:
    """How differently two samples are divided between topics (the two-sample chi-square statistic). Takes counts."""
    reference, window = np.asarray(reference, float), np.asarray(window, float)
    both = reference + window
    seen = both > 0
    n, m = reference.sum(), window.sum()
    return float((((np.sqrt(m / n) * reference - np.sqrt(n / m) * window) ** 2)[seen] / both[seen]).sum())


@lru_cache(maxsize=100_000)
def log_evidence(wins: int, losses: int) -> float:
    """Log of the evidence that wins are more likely than losses, against "both are equally likely".

    Only articles where exactly one of the two models is right count. The evidence is the average, over every win rate
    from 1/2 to 1, of how much better that rate explains the results than a coin does. For equal models it passes 20
    in at most 5% of trials, however often someone looks (Ville's inequality). An ordinary significance test loses
    that promise as soon as it is checked more than once.
    """
    n = wins + losses
    # Integral of p^wins (1-p)^losses from 1/2 to 1 = Beta(wins+1, losses+1) * P(at most `wins` heads in n+1 tosses)
    beta = -log(n + 1) - log(comb(n, wins))
    upper = term = 1
    for k in range(wins):  # the sum of comb(n + 1, k) for k up to `wins`, each made from the one before
        term = term * (n + 1 - k) // (k + 1)
        upper += term
    return log(2) + n * log(2) + beta + log(upper) - (n + 1) * log(2)


def verdict(wins: int, losses: int) -> str:
    """'better', 'worse' or 'unclear', for the model with this many wins."""
    limit = log(CERTAINTY)
    if log_evidence(wins, losses) >= limit:
        return "better"
    if log_evidence(losses, wins) >= limit:
        return "worse"
    return "unclear"


def share_right(right: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """The 95% range for a share, from a sample (Wilson interval)."""
    if not total:
        return None
    p, z2 = right / total, z * z
    middle = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = z * (p * (1 - p) / total + z2 / (4 * total * total)) ** 0.5 / (1 + z2 / total)
    return max(0.0, middle - half), min(1.0, middle + half)


def counts(labels: Sequence[str], names: Sequence[str]) -> np.ndarray:
    return np.array([sum(label == name for label in labels) for name in names])
