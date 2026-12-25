import random
from math import exp, log

import numpy as np
import pytest

from modelwatch.stats import distribution_gap, log_evidence, share_right, topic_gap, verdict


def test_distribution_gap_known_values():
    a = np.array([1.0, 2, 3, 4])
    assert distribution_gap(a, a) == 0
    assert distribution_gap(a, a + 10) == pytest.approx(np.sqrt(4 * 4 / 8))  # nothing in common: a distance of 1
    assert distribution_gap(a, np.array([3.0, 4, 5, 6])) == pytest.approx(0.5 * np.sqrt(2))


def test_distribution_gap_ignores_order():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=300), rng.normal(0.3, size=200)
    assert distribution_gap(a, b) == distribution_gap(rng.permutation(a), rng.permutation(b))


def test_topic_gap():
    assert topic_gap([500, 500, 500, 500], [50, 50, 50, 50]) == pytest.approx(0)
    assert topic_gap([10, 20], [20, 10]) == pytest.approx(20 / 3)  # the textbook chi-square of this 2x2 table
    assert topic_gap([10, 0, 10], [5, 0, 5]) == pytest.approx(0)  # a topic nobody saw is no evidence


@pytest.mark.parametrize("wins, losses", [(0, 0), (3, 1), (10, 2), (40, 41), (2, 9)])
def test_evidence_matches_the_integral(wins, losses):
    p = np.linspace(0.5, 1, 200_001)
    y = p**wins * (1 - p) ** losses
    integral = ((y[1:] + y[:-1]) / 2 * np.diff(p)).sum()
    assert exp(log_evidence(wins, losses)) == pytest.approx(2 * integral * 2 ** (wins + losses), rel=1e-6)


def test_evidence_survives_large_counts():
    assert log_evidence(6_000, 5_000) > log(20) > log_evidence(5_000, 6_000)


def test_verdict():
    assert verdict(0, 0) == verdict(5, 4) == "unclear"
    assert verdict(20, 3) == "better"
    assert verdict(3, 20) == "worse"


def test_equal_models_rarely_get_a_winner_even_if_checked_every_time():
    rng = random.Random(0)
    fooled = 0
    for _ in range(400):
        wins = losses = 0
        for _ in range(300):
            if rng.random() < 0.5:
                wins += 1
            else:
                losses += 1
            if log_evidence(wins, losses) >= log(20):
                fooled += 1
                break
    assert fooled / 400 <= 0.05


def test_share_right():
    assert share_right(0, 0) is None
    low, high = share_right(90, 100)
    assert low == pytest.approx(0.8256, abs=1e-3) and high == pytest.approx(0.9448, abs=1e-3)
    assert share_right(10, 10)[1] == 1.0
