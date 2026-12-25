"""How soon does the alert notice newer news, and how often is it wrong? Replays saved answers of the classic model.

    python -m eval.alerts --tune      # picks the signal, the window and the limits, on tuning articles only
    python -m eval.alerts             # the settings in modelwatch/watch.py on held-out articles

Every number comes from many simulated streams: articles arrive in random order and the watch checks as they come.

    reference   2,000 spare AG News articles
    tuning      the other 8,000 spare ones, and every second Wikinews article
    held out    AG News' test set (7,600), and the other Wikinews articles (2,433)

Wikinews has World articles only from 2011 on, so newer articles are drawn with the four topics equally likely.
Otherwise a change of topics would pass for a change of news.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modelwatch import watch

HERE = Path(__file__).parent
STREAM = 2_000
FALSE_ALARMS = 0.025  # tuned: the share of 2,000-article streams of ordinary old news that may set off one alert


def load(name: str) -> dict[str, np.ndarray]:
    with np.load(HERE / "scores" / f"{name}.npz") as f:
        return dict(f)


def part(d: dict, rows) -> dict:
    return {k: v[rows] for k, v in d.items()}


def data() -> dict[str, dict]:
    spare, wiki = load("spare-classic"), load("wikinews-classic")
    return {"reference": part(spare, slice(0, 2000)), "old_tuning": part(spare, slice(2000, None)),
            "new_tuning": part(wiki, slice(0, None, 2)), "old_test": load("test-classic"),
            "new_test": part(wiki, slice(1, None, 2))}


def balanced(rng: np.random.Generator, true: np.ndarray, n: int, weights=(1, 1, 1, 1)) -> np.ndarray:
    """n rows, drawn with replacement, with the topics as likely as `weights`."""
    topics = rng.choice(4, n, p=np.array(weights) / sum(weights))
    out = np.empty(n, dtype=int)
    for t in range(4):
        out[topics == t] = rng.choice(np.flatnonzero(true == t), (topics == t).sum())
    return out


def familiarity_gaps(reference: np.ndarray, stream: np.ndarray, window: int, every: int) -> np.ndarray:
    """watch.distribution_gap at every check of a stream. The same numbers, much faster than one at a time."""
    grid = np.unique(np.concatenate([reference, stream]))
    ref = np.searchsorted(np.sort(reference), grid, side="right") / len(reference)
    place = np.searchsorted(grid, stream)
    scale = np.sqrt(len(reference) * window / (len(reference) + window))
    out = []
    for end in range(window, len(stream) + 1, every):
        cdf = np.bincount(place[end - window:end], minlength=len(grid)).cumsum() / window
        out.append(np.abs(cdf - ref).max() * scale)
    return np.array(out)


def topic_gaps(reference: np.ndarray, stream: np.ndarray, window: int, every: int) -> np.ndarray:
    ref = np.bincount(reference, minlength=4)
    return np.array([watch.topic_gap(ref, np.bincount(stream[end - window:end], minlength=4))
                     for end in range(window, len(stream) + 1, every)])


def first_alert(gaps: np.ndarray, limit: float, window: int, every: int) -> float:
    """How many articles had arrived when the alert went off (infinity: never)."""
    over = np.flatnonzero(gaps >= limit)
    return window + every * over[0] if len(over) else np.inf


def tune(streams: int) -> None:
    d, rng = data(), np.random.default_rng(1)
    every = watch.EVERY
    print(f"{streams} streams each. Limit: {FALSE_ALARMS:.1%} of {STREAM:,}-article streams of old news go over it.\n")
    print("Articles until the alert, median (90% of streams), when this share is newer news:")
    print("signal       window  limit   100%            50%             25%")
    for signal in ("familiarity", "confidence"):
        for window in (100, 200, 400):
            ref = d["reference"][signal]
            old = [familiarity_gaps(ref, mixed(rng, d, "tuning", signal, 0), window, every).max()
                   for _ in range(streams)]
            limit = float(np.quantile(old, 1 - FALSE_ALARMS))
            cells = []
            for share in (1, .5, .25):
                delays = [first_alert(familiarity_gaps(ref, mixed(rng, d, "tuning", signal, share), window, every),
                                      limit, window, every) for _ in range(streams // 2)]
                cells.append(f"{np.median(delays):6.0f} ({np.quantile(delays, .9, method='higher'):.0f})")
            print(f"{signal:12} {window:5}  {limit:5.2f}   " + "   ".join(f"{c:13}" for c in cells), flush=True)
    for window in (100, 200, 400):
        old = [topic_gaps(d["reference"]["predicted"], mixed(rng, d, "tuning", "predicted", 0), window, every).max()
               for _ in range(streams)]
        print(f"topics       {window:5}  {np.quantile(old, 1 - FALSE_ALARMS):5.2f}")


def mixed(rng: np.random.Generator, d: dict, split: str, field: str, share: float, n: int = STREAM) -> np.ndarray:
    old, new = d[f"old_{split}"], d[f"new_{split}"]
    is_new = rng.random(n) < share
    return np.where(is_new, new[field][balanced(rng, new["true"], n)], old[field][balanced(rng, old["true"], n)])


def held_out(streams: int) -> dict:
    d, rng = data(), np.random.default_rng(2)
    ref, w, every = d["reference"], watch.WINDOW, watch.EVERY

    def run(make) -> dict:
        """make() gives the rows of one stream: (familiarity, predicted topic)."""
        delays = {"news": [], "topics": []}
        for _ in range(streams):
            familiarity, predicted = make()
            delays["news"].append(first_alert(familiarity_gaps(ref["familiarity"], familiarity, w, every),
                                              watch.NEWS_LIMIT, w, every))
            delays["topics"].append(first_alert(topic_gaps(ref["predicted"], predicted, w, every),
                                                watch.TOPICS_LIMIT, w, every))
        out = {}
        for kind, values in delays.items():
            a = np.array(values)
            out[kind] = {"streams_with_alert": round(float(np.isfinite(a).mean()), 3),
                         "median_articles": None if np.isinf(np.median(a)) else int(np.median(a)),
                         "p90_articles": None if np.isinf(q := np.quantile(a, .9, method="higher")) else int(q)}
        return out

    def draw(share: float, weights=(1, 1, 1, 1)):
        def make():
            old, new = d["old_test"], d["new_test"]
            i, j = balanced(rng, old["true"], STREAM, weights), balanced(rng, new["true"], STREAM, weights)
            is_new = rng.random(STREAM) < share
            return tuple(np.where(is_new, new[f][j], old[f][i]) for f in ("familiarity", "predicted"))
        return make

    results = {"streams": streams, "articles_per_stream": STREAM, "window": w, "check_every": every,
               "limits": {"news": watch.NEWS_LIMIT, "topics": watch.TOPICS_LIMIT},
               "accuracy": {k: round(float(np.mean([(v["predicted"] == v["true"])[v["true"] == t].mean()
                                                    for t in range(4)])), 4)
                            for k, v in d.items() if k.endswith("test")}}
    cases = {"old news": draw(0), "10% newer": draw(.1), "25% newer": draw(.25), "50% newer": draw(.5),
             "all newer": draw(1), "old news, sports doubled": draw(0, (1, 2, 1, 1))}
    for name, make in cases.items():
        results[name] = run(make)
        print(f"{name:26} {results[name]}", flush=True)
    # The news changes partway: 600 old articles, then only newer ones. How many newer ones until the alert?
    delays, early = [], 0
    for _ in range(streams):
        old, new = d["old_test"], d["new_test"]
        stream = np.concatenate([old["familiarity"][balanced(rng, old["true"], 600)],
                                 new["familiarity"][balanced(rng, new["true"], 1000)]])
        at = first_alert(familiarity_gaps(ref["familiarity"], stream, w, every), watch.NEWS_LIMIT, w, every)
        if at <= 600:
            early += 1
        else:
            delays.append(at - 600)
    results["change after 600"] = {"alert_before_the_change": early / streams, "median_newer": int(np.median(delays)),
                                   "p90_newer": int(np.quantile(delays, .9, method="higher")),
                                   "max_newer": None if np.isinf(max(delays)) else int(max(delays))}
    print("change after 600", results["change after 600"])
    print(results["accuracy"])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--streams", type=int, default=1000)
    args = parser.parse_args()
    if args.tune:
        return tune(args.streams)
    path = HERE.parent / "results" / "alerts.json"
    path.write_text(json.dumps(held_out(args.streams), indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
