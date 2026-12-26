"""Can the service tell how many answers are right before anyone has reviewed one? Replays saved answers.

    python -m eval.right --tune      # compares ways to estimate it, on tuning articles only
    python -m eval.right             # the estimate the service uses, on held-out articles

Every way learns from articles from 2004 alone. Whoever runs a model can't know beforehand how the news will change.
The articles are split as in eval/alerts.py. The 660 "unseen" articles are Wikinews ones that neither live model was
trained on, so they can test the newer model too.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.alerts import balanced, data, load, part
from modelwatch import watch
from modelwatch.stats import chance_right, log_odds, places

ROOT = Path(__file__).resolve().parent.parent


def learn(confidence: np.ndarray, placed: np.ndarray | None, right: np.ndarray) -> list[float]:
    """Logistic regression: the weights that turn a confidence and a place into the chance that an answer is right."""
    x = np.column_stack([np.ones(len(right)), log_odds(confidence)] + ([] if placed is None else [log_odds(placed)]))
    weights = np.zeros(x.shape[1])
    for _ in range(25):  # Newton's method
        p = 1 / (1 + np.exp(-x @ weights))
        weights += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (right - p))
    return [round(float(w), 4) for w in weights]


def is_right(s: dict) -> np.ndarray:
    return (s["predicted"] == s["true"]).astype(float)


def tune() -> None:
    d, rng = data(), np.random.default_rng(3)
    rows = rng.permutation(len(d["old_tuning"]["true"]))
    known, old, new = part(d["old_tuning"], rows[:30_000]), part(d["old_tuning"], rows[30_000:]), d["new_tuning"]

    def placed(s: dict) -> np.ndarray:
        return places(known["familiarity"], known["predicted"], s["familiarity"], s["predicted"])

    alone = learn(known["confidence"], None, is_right(known))
    both = learn(known["confidence"], placed(known), is_right(known))
    sure = np.quantile(known["confidence"], 1 - is_right(known).mean())
    middle = np.full(len(d["old_tuning"]["true"]), .5)
    ways = {"really right": is_right, "the model's confidence": lambda s: s["confidence"],
            "how many are above a fixed confidence": lambda s: s["confidence"] >= sure,
            "learned from confidence": lambda s: chance_right([*alone, 0], s["confidence"], middle[:len(s["true"])]),
            "learned from confidence and familiarity": lambda s: chance_right(both, s["confidence"], placed(s))}
    i, j = balanced(rng, old["true"], 200_000), balanced(rng, new["true"], 200_000)
    for name, way in ways.items():
        print(f"{name:42} from 2004 {way(old)[i].mean():.1%}   newer {way(new)[j].mean():.1%}")


def held_out(streams: int = 2000) -> dict:
    d, rng, results = data(), np.random.default_rng(4), {}
    unseen = {m: load(f"unseen-{m}") for m in ("classic", "recent")}
    references = {m: json.loads((ROOT / "models" / m / "reference.json").read_text(encoding="utf-8")) for m in unseen}

    def estimate(model: str, s: dict) -> np.ndarray:
        r = references[model]
        placed = places(np.array(r["familiarity"]), np.array(r["labels"]), s["familiarity"], s["predicted"])
        return chance_right(r["right"], s["confidence"], placed)

    sets = {"classic, articles from 2004": ("classic", d["old_test"]), "classic, newer": ("classic", d["new_test"]),
            "classic, unseen newer": ("classic", unseen["classic"]),
            "recent, unseen newer": ("recent", unseen["recent"])}
    for name, (model, s) in sets.items():
        rows = balanced(rng, s["true"], 200_000)
        results[name] = {"really_right": round(float(is_right(s)[rows].mean()), 4),
                         "estimate": round(float(estimate(model, s)[rows].mean()), 4),
                         "confidence": round(float(s["confidence"][rows].mean()), 4)}
        print(f"{name:30} {results[name]}")
    # What the service shows: the estimate for the last 200 articles. The other way is to review one in ten of them.
    e = {k: estimate("classic", d[k]) for k in ("old_test", "new_test")}
    r = {k: is_right(d[k]) for k in e}
    for share in (0, .5, 1):
        off = {"estimate": [], "reviewing_20": []}
        for _ in range(streams):
            k = np.where(rng.random(watch.WINDOW) < share, "new_test", "old_test")
            rows = {name: balanced(rng, d[name]["true"], watch.WINDOW) for name in e}
            shown, true = (np.where(k == "new_test", v["new_test"][rows["new_test"]], v["old_test"][rows["old_test"]])
                           for v in (e, r))
            off["estimate"].append(shown.mean() - true.mean())
            off["reviewing_20"].append(rng.choice(true, 20, replace=False).mean() - true.mean())
        results[f"last 200, {share:.0%} newer"] = {
            f"{k}_typically_off_by": round(float(np.sqrt(np.mean(np.square(v)))), 4) for k, v in off.items()}
        print(f"last 200, {share:.0%} newer", results[f"last 200, {share:.0%} newer"])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true")
    if parser.parse_args().tune:
        return tune()
    path = ROOT / "results" / "right.json"
    path.write_text(json.dumps(held_out(), indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
