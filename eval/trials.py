"""How many reviewed articles does it take to pick the better model, and how often is the pick wrong?

    python -m eval.trials --tune      # the 160 headlines set aside for tuning
    python -m eval.trials             # the other 500 articles, held out

No model was trained on these articles. Each simulated trial draws them in random order, with replacement, and a
reviewer gives the right topic of each. Three ways to decide are compared:

    this service        evidence that stays valid however often it is checked (modelwatch/stats.py)
    checking a p-value  McNemar's test after every review, stopping at p < 0.05: the usual shortcut
    counting volunteers the service's rule, but fed with corrections that users send in when an answer is wrong
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modelwatch.stats import CERTAINTY, log_evidence

HERE = Path(__file__).parent
REVIEWS = 2_000
CANDIDATES = {"recent": "trained on newer news too", "more-old-news": "trained on 6x more old news",
              "short-copies": "trained on shortened copies too"}


def right_answers(tuning: bool) -> dict[str, np.ndarray]:
    out = {}
    for name in ("classic", *CANDIDATES):
        with np.load(HERE / "scores" / f"unseen-{name}.npz") as f:
            right = f["predicted"] == f["true"]
        out[name] = right[SPLIT == "tuning"] if tuning else right[SPLIT != "tuning"]
    return out


SPLIT = np.array(json.loads((HERE / "scores" / "unseen-split.json").read_text()))
LIMITS = {}


def winner(wins: int, losses: int) -> int:
    """1: the candidate is better, -1: worse, 0: unclear. Remembered, since the simulations ask the same thing often."""
    if (wins, losses) not in LIMITS:
        limit = np.log(CERTAINTY)
        LIMITS[wins, losses] = (1 if log_evidence(wins, losses) >= limit else
                                -1 if log_evidence(losses, wins) >= limit else 0)
    return LIMITS[wins, losses]


def p_value_winner(wins: int, losses: int) -> int:
    n = wins + losses
    if n < 10 or (abs(wins - losses) - 1) ** 2 / n < 3.841:  # McNemar with continuity correction, p < 0.05
        return 0
    return 1 if wins > losses else -1


def trial(rng: np.random.Generator, old: np.ndarray, new: np.ndarray, rule, volunteers: bool = False
          ) -> tuple[int, int]:
    """(decision, reviews used). With volunteers, only articles the live model got wrong are ever reported."""
    pool = np.flatnonzero(~old) if volunteers else np.arange(len(old))
    rows = rng.choice(pool, REVIEWS)
    step = new[rows].astype(int) - old[rows].astype(int)
    changed = np.flatnonzero(step)
    wins = np.cumsum(step[changed] > 0)
    losses = np.cumsum(step[changed] < 0)
    for at, won, lost in zip(changed, wins.tolist(), losses.tolist(), strict=True):
        if decision := rule(won, lost):
            return decision, int(at) + 1
    return 0, REVIEWS


def equal_pair(rng: np.random.Generator, old: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two equally good models that disagree as often as this pair: on every article, a coin decides who is who."""
    swap = rng.random(REVIEWS * 5) < .5
    rows = rng.integers(0, len(old), REVIEWS * 5)
    return np.where(swap, new[rows], old[rows]), np.where(swap, old[rows], new[rows])


def summary(results: list[tuple[int, int]]) -> dict:
    decisions, used = np.array(results).T
    decided = used[decisions != 0]
    return {"better": round(float((decisions == 1).mean()), 3), "worse": round(float((decisions == -1).mean()), 3),
            "unclear": round(float((decisions == 0).mean()), 3),
            "median_reviews": int(np.median(decided)) if len(decided) else None,
            "p90_reviews": int(np.quantile(decided, .9)) if len(decided) else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--trials", type=int, default=2000)
    args = parser.parse_args()
    right, rng = right_answers(args.tune), np.random.default_rng(3)
    old = right["classic"]
    out: dict = {"articles": len(old), "trials": args.trials, "max_reviews": REVIEWS,
                 "accuracy": {k: round(float(v.mean()), 4) for k, v in right.items()}}
    print(out)
    for name in CANDIDATES:
        new = right[name]
        out[name] = {"wins": int((new & ~old).sum()), "losses": int((old & ~new).sum()),
                     "this service": summary([trial(rng, old, new, winner) for _ in range(args.trials)])}
        print(name, out[name], flush=True)
    new, equal = right["recent"], {}
    for rule_name, rule, volunteers in (("this service", winner, False), ("checking a p-value", p_value_winner, False),
                                        ("counting volunteers", winner, True)):
        equal[rule_name] = summary([trial(rng, *equal_pair(rng, old, new), rule, volunteers)
                                    for _ in range(args.trials)])
        print("equal models,", rule_name, equal[rule_name], flush=True)
    out["equal models"] = equal
    if not args.tune:
        path = HERE.parent / "results" / "trials.json"
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
