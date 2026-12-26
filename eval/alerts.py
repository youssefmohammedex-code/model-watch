"""How soon does the alert notice newer news, and how often is it wrong? Replays saved answers of the classic model.

    python -m eval.alerts --tune      # compares ways to watch and picks the limits, on tuning articles only
    python -m eval.alerts             # the settings in modelwatch/watch.py on held-out articles

Every number comes from many simulated streams: articles arrive in random order and the watch checks as they come.

    reference   50,000 AG News articles, thinned to 10,000 numbers: the file the service uses
    tuning      the same ones, and every second Wikinews article
    held out    47,842 other AG News articles, and the other Wikinews articles (2,433)

While tuning, every stream gets a reference of its own, drawn from 30,000 random ones of the 50,000, and articles from
the other 20,000. With a single reference, the limits would fit the luck of that sample.

"Before" is how the service watched until December 2026: only the last 200 articles, all topics together, against a
reference of 2,000. It is replayed on the same streams.

Wikinews has World articles only from 2011 on, so newer articles are drawn with the four topics equally likely.
Otherwise a change of topics would pass for a change of news.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from modelwatch import watch
from modelwatch.stats import places

HERE = Path(__file__).parent
STREAM = 2_000
REFERENCE = 10_000
BEFORE_LIMIT, BEFORE_REFERENCE = 1.96, 2_000
FALSE_ALARMS = 0.025  # tuned: the share of 2,000-article streams of ordinary old news that may set off an alert
FIELDS = ("familiarity", "predicted")
LIMITS = {"news": watch.NEWS_LIMIT, "news_long": watch.NEWS_LONG_LIMIT, "topics": watch.TOPICS_LIMIT}


def load(name: str) -> dict[str, np.ndarray]:
    with np.load(HERE / "scores" / f"{name}.npz") as f:
        return dict(f)


def part(d: dict, rows) -> dict:
    return {k: v[rows] for k, v in d.items()}


def thin(familiarity: np.ndarray, topics: np.ndarray, keep_one_in: int = 5) -> np.ndarray:
    """The rows of a smaller sample that is spread like the whole one: every fifth article, in order of familiarity,
    within each topic."""
    return np.lexsort((familiarity, topics))[keep_one_in // 2::keep_one_in]


def data() -> dict[str, dict]:
    spare, more, wiki = (load(f"{n}-classic") for n in ("spare", "more", "wikinews"))
    old = {k: np.concatenate([spare[k], more[k]]) for k in spare}
    file = json.loads((HERE.parent / "models" / "classic" / "reference.json").read_text(encoding="utf-8"))
    shipped = {"familiarity": np.array(file["familiarity"]), "predicted": np.array(file["labels"])}
    return {"old_tuning": old, "reference": shipped,
            "reference_before": part(spare, slice(0, BEFORE_REFERENCE)),
            "new_tuning": part(wiki, slice(0, None, 2)), "old_test": load("fresh-classic"),
            "new_test": part(wiki, slice(1, None, 2)), "ag_test": load("test-classic")}


def balanced(rng: np.random.Generator, true: np.ndarray, n: int, weights=(1, 1, 1, 1)) -> np.ndarray:
    """n rows, drawn with replacement, with the topics as likely as `weights`."""
    topics = rng.choice(4, n, p=np.array(weights) / sum(weights))
    out = np.empty(n, dtype=int)
    for t in range(4):
        out[topics == t] = rng.choice(np.flatnonzero(true == t), (topics == t).sum())
    return out


def stream(rng: np.random.Generator, old: dict, new: dict, share: float, n: int = STREAM, weights=(1, 1, 1, 1),
           change_at: int = 0) -> dict:
    """n articles, of which `share` are newer from `change_at` on."""
    i, j = balanced(rng, old["true"], n, weights), balanced(rng, new["true"], n, weights)
    is_new = (rng.random(n) < share) & (np.arange(n) >= change_at)
    return {f: np.where(is_new, new[f][j], old[f][i]) for f in FIELDS}


# --- watch.read at every check of a stream. The same numbers (tests/test_stats.py), much faster than one at a time.

def spread_gaps(reference: np.ndarray, values: np.ndarray, window: int = watch.WINDOW) -> np.ndarray:
    """stats.distribution_gap at every check."""
    grid = np.unique(np.concatenate([reference, values]))
    ref = np.searchsorted(np.sort(reference), grid, side="right") / len(reference)
    place = np.searchsorted(grid, values)
    scale = np.sqrt(len(reference) * window / (len(reference) + window))
    return np.array([np.abs(np.bincount(place[end - window:end], minlength=len(grid)).cumsum() / window - ref).max()
                     for end in range(window, len(values) + 1, watch.EVERY)]) * scale


def drops(placed: np.ndarray, reference_size: int, window: int = watch.LONG_WINDOW) -> np.ndarray:
    """stats.drop at every check."""
    total = np.concatenate([[0], np.cumsum(0.5 - placed)])
    end = np.arange(watch.WINDOW, len(placed) + 1, watch.EVERY)
    n = np.minimum(end, window)
    return np.maximum(0, (total[end] - total[end - n]) / n * np.sqrt(12 * n * reference_size / (n + reference_size)))


def topic_gaps(reference: np.ndarray, topics: np.ndarray, window: int = watch.WINDOW) -> np.ndarray:
    ref = np.bincount(reference, minlength=4)
    return np.array([watch.topic_gap(ref, np.bincount(topics[end - window:end], minlength=4))
                     for end in range(window, len(topics) + 1, watch.EVERY)])


def readings(ref: dict, s: dict) -> dict[str, np.ndarray]:
    known = ref["familiarity"], ref["predicted"]
    placed = places(*known, s["familiarity"], s["predicted"])
    return {"news": spread_gaps(places(*known, *known), placed), "news_long": drops(placed, len(ref["predicted"])),
            "topics": topic_gaps(ref["predicted"], s["predicted"])}


def before(ref: dict, s: dict) -> np.ndarray:
    return spread_gaps(ref["familiarity"], s["familiarity"])


def first_alert(over: np.ndarray) -> float:
    """How many articles had arrived when the alert went off (infinity: never)."""
    at = np.flatnonzero(over)
    return watch.WINDOW + watch.EVERY * at[0] if len(at) else np.inf


def summary(delays: list[float]) -> dict:
    a = np.array(delays)
    median, p90 = np.median(a), np.quantile(a, .9, method="higher")
    return {"streams_with_alert": round(float(np.isfinite(a).mean()), 3),
            "median_articles": None if np.isinf(median) else int(median),
            "p90_articles": None if np.isinf(p90) else int(p90)}


# --- tuning

def limits_for(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Limits for two checks that ordinary streams go over equally often, and FALSE_ALARMS of the time together.
    Takes the highest value of every ordinary stream."""
    for q in np.linspace(1 - FALSE_ALARMS / 2, 1 - FALSE_ALARMS, 100):
        limits = np.quantile(a, q), np.quantile(b, q)
        if ((a >= limits[0]) | (b >= limits[1])).mean() >= FALSE_ALARMS:
            break
    return limits


def tune(streams: int) -> None:
    d, rng = data(), np.random.default_rng(1)
    spare, new = d["old_tuning"], d["new_tuning"]

    def draw(n: int, share: float, reference_size: int = REFERENCE, **how) -> dict[str, np.ndarray]:
        out = {}
        for _ in range(n):
            rows = rng.permutation(len(spare["true"]))
            ref = part(spare, rows[:3 * reference_size if reference_size == REFERENCE else reference_size])
            earlier = part(ref, slice(0, BEFORE_REFERENCE))
            if reference_size == REFERENCE:
                ref = part(ref, thin(ref["familiarity"], ref["predicted"], 3))
            s = stream(rng, part(spare, rows[3 * REFERENCE:]), new, share, **how)
            values = {"before": before(earlier, s), **readings(ref, s)}
            placed = places(ref["familiarity"], ref["predicted"], s["familiarity"], s["predicted"])
            values |= {f"long {w}": drops(placed, reference_size, w) for w in (500, 1000)}
            for k, v in values.items():
                out.setdefault(k, []).append(v)
        return {k: np.array(v) for k, v in out.items()}

    cases = {"10% newer": draw(streams // 2, .1), "25% newer": draw(streams // 4, .25),
             "50% newer": draw(streams // 4, .5), "sports doubled": draw(streams // 4, 0, weights=(1, 2, 1, 1))}
    old = draw(streams, 0)
    top = {k: v.max(axis=1) for k, v in old.items()}
    print(f"{streams} ordinary streams of {STREAM:,} articles. {FALSE_ALARMS:.1%} of them set off a false alarm in "
          "each row.\nStreams with an alert (median articles until then):\n")
    print(f"{'':42}{'limits':14}" + "".join(f"{c:>16}" for c in cases))
    ways = {"the last 200, all topics together": ("before", None), "the last 200, within topics": ("news", None),
            **{f"the same, and the last {w:,}": ("news", k)
               for w, k in ((500, "long 500"), (1000, "long 1000"), (watch.LONG_WINDOW, "news_long"))}}
    for name, (a, b) in ways.items():
        la, lb = limits_for(top[a], top[b]) if b else (np.quantile(top[a], 1 - FALSE_ALARMS), np.inf)
        cells = []
        for case in cases.values():
            s = summary([first_alert(over) for over in (case[a] >= la) | (case[b or a] >= lb)])
            cells.append(f"{s['streams_with_alert']:.0%} ({s['median_articles'] or 'never'})")
        print(f"{name:42}{la:.2f}  {'' if b is None else f'{lb:.2f}':8}" + "".join(f"{c:>16}" for c in cells))
    print(f"\ntopics limit {np.quantile(top['topics'], 1 - FALSE_ALARMS):.2f}")
    print("\nFalse alarms with the limits in watch.py, by the size of the reference:")
    for size in (200, 2000, REFERENCE):
        v = old if size == REFERENCE else draw(streams // 2, 0, size)
        over = {"news": v["news"] >= watch.NEWS_LIMIT, "news_long": v["news_long"] >= watch.NEWS_LONG_LIMIT}
        print(f"{size:6}  " + "  ".join(f"{k} {o.any(axis=1).mean():.1%}" for k, o in over.items())
              + f"  either {(over['news'] | over['news_long']).any(axis=1).mean():.1%}")


# --- the held-out run

CASES = {"old news": (0, {}), "10% newer": (.1, {}), "25% newer": (.25, {}), "50% newer": (.5, {}),
         "all newer": (1, {}), "old news, sports doubled": (0, {"weights": (1, 2, 1, 1)}),
         "old news, AG's test set": (0, {}), "old news, 6,000 articles": (0, {"n": 6000}),
         "10% newer, 6,000 articles": (.1, {"n": 6000}),
         "change after 600": (1, {"n": 1600, "change_at": 600})}  # how many newer ones until the alert?


def run_case(name: str, streams: int) -> dict:
    d, rng = data(), np.random.default_rng([2, list(CASES).index(name)])
    share, how = CASES[name]
    old = d["ag_test" if "AG" in name else "old_test"]
    delays = {"before": [], "either": [], "news": [], "news_long": [], "topics": []}
    for _ in range(streams):
        s = stream(rng, old, d["new_test"], share, **how)
        v = readings(d["reference"], s)
        delays["before"].append(first_alert(before(d["reference_before"], s) >= BEFORE_LIMIT))
        over = {k: v[k] >= limit for k, limit in LIMITS.items()}
        for k, o in {"either": over["news"] | over["news_long"], **over}.items():
            delays[k].append(first_alert(o))
    if "change_at" not in how:
        return {k: summary(v) for k, v in delays.items()}
    out = {}
    for k in ("before", "either"):
        after = np.array([at - how["change_at"] for at in delays[k] if at > how["change_at"]])
        out[k] = {"alert_before_the_change": round(1 - len(after) / streams, 3), "median_newer": int(np.median(after)),
                  "p90_newer": int(np.quantile(after, .9, method="higher")),
                  "max_newer": None if np.isinf(after.max()) else int(after.max())}
    return out


def held_out(streams: int) -> dict:
    results = {"streams": streams, "articles_per_stream": STREAM, "window": watch.WINDOW,
               "long_window": watch.LONG_WINDOW, "check_every": watch.EVERY, "reference": REFERENCE,
               "limits": LIMITS,
               "accuracy": {k: round(float(np.mean([(v["predicted"] == v["true"])[v["true"] == t].mean()
                                                    for t in range(4)])), 4)
                            for k, v in data().items() if k.endswith("test")}}
    with ProcessPoolExecutor(4) as pool:
        for name, result in zip(CASES, pool.map(run_case, CASES, [streams] * len(CASES)), strict=True):
            results[name] = result
            print(f"{name:26} {result}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--streams", type=int)
    args = parser.parse_args()
    if args.tune:
        return tune(args.streams or 2000)
    path = HERE.parent / "results" / "alerts.json"
    path.write_text(json.dumps(held_out(args.streams or 1000), indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
