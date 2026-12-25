"""When to raise an alert. The settings were chosen on tuning articles (python -m eval.alerts --tune)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from modelwatch.stats import distribution_gap, topic_gap

WINDOW = 200  # each check looks at this many of the latest articles
EVERY = 25  # and runs once per this many new ones
NEWS_LIMIT = 1.96  # 1 in 40 streams of 2,000 ordinary articles goes over it
TOPICS_LIMIT = 16.93  # the same


@dataclass(frozen=True)
class Reading:
    kind: str  # "news": the articles read differently. "topics": the mix of topics changed
    value: float
    limit: float

    @property
    def over(self) -> bool:
        return self.value >= self.limit


def read(reference: np.ndarray, reference_topics: np.ndarray, window: np.ndarray, window_topics: np.ndarray
         ) -> list[Reading]:
    """Compare the latest articles with the ones the model was checked on."""
    return [Reading("news", round(distribution_gap(reference, window), 3), NEWS_LIMIT),
            Reading("topics", round(topic_gap(reference_topics, window_topics), 3), TOPICS_LIMIT)]
