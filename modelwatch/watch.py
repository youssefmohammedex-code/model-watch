"""When to raise an alert. The settings were chosen on tuning articles (python -m eval.alerts --tune)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from modelwatch.stats import distribution_gap, drop, places, topic_gap

WINDOW = 200  # each check looks at this many of the latest articles
LONG_WINDOW = 2_000  # and, for changes too small to show in those, at up to this many
EVERY = 25  # it runs once per this many new ones
NEWS_LIMIT = 2.14  # together with NEWS_LONG_LIMIT: 1 in 40 streams of 2,000 ordinary articles goes over one of them
NEWS_LONG_LIMIT = 3.03
TOPICS_LIMIT = 16.93  # 1 in 40 again


@dataclass(frozen=True)
class Reading:
    kind: str  # "news": the latest articles read differently. "news_long": so do many of them, if only slightly.
    #            "topics": the mix of topics changed
    value: float
    limit: float

    @property
    def over(self) -> bool:
        return self.value >= self.limit


def read(reference: np.ndarray, reference_topics: np.ndarray, latest: np.ndarray, latest_topics: np.ndarray,
         comparable: int | None = None) -> list[Reading]:
    """Compare the latest articles, oldest first, with the ones the model was checked on.

    Topics are numbers. Each article is compared with ordinary ones of the topic it was given: sports news is always
    more familiar than business news, so a busy week for one topic would otherwise look like a change of news.
    `comparable`: only this many of the latest came after the reference, so the long look stops there.
    """
    size = max(reference_topics.max(), latest_topics.max()) + 1
    ordinary = places(reference, reference_topics, reference, reference_topics)
    placed = places(reference, reference_topics, latest, latest_topics)
    long = placed[0 if comparable is None else len(placed) - comparable:][-LONG_WINDOW:]
    return [Reading("news", round(distribution_gap(ordinary, placed[-WINDOW:]), 3), NEWS_LIMIT),
            Reading("news_long", round(drop(long, len(reference)), 3) if len(long) >= WINDOW else 0.0,
                    NEWS_LONG_LIMIT),
            Reading("topics", round(topic_gap(np.bincount(reference_topics, minlength=size),
                                              np.bincount(latest_topics[-WINDOW:], minlength=size)), 3), TOPICS_LIMIT)]
