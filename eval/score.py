"""Run the models over the articles once and save their answers, so every experiment replays saved answers.

    python -m eval.score --classifier ../cpu-text-classifier

Needs the data and trained models of my cpu-text-classifier project. The saved answers (eval/scores/) are committed, so
the experiments run without either. Sets:

    spare      10,000 AG News articles (2004) that no live model was trained on: for their reference
    more       40,000 others: also for the reference, and for tuning
    fresh      the 47,842 that are left: held out
    test       AG News' own test set, 7,600 articles
    wikinews   4,865 Wikinews articles, 2006 to 2023. The recent model was TRAINED on them, so only the classic model
               is ever scored here
    unseen     660 other Wikinews articles, 2011 to 2026, that no model was trained on: these compare models
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from modelwatch.classifier import Classifier

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
OUT = Path(__file__).parent / "scores"
MODELS = {"classic": "minilm-onnx", "recent": "minilm-wikinews-onnx", "more-old-news": "minilm-full-onnx",
          "short-copies": "minilm-short-onnx"}


def articles(path: Path) -> tuple[list[str], list[int], list[str]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return ([" ".join(f"{r['title']} {r['lead']}".split()) for r in rows], [LABELS.index(r["label"]) for r in rows],
            [r["date"] for r in rows])


def unused(train: pd.DataFrame, full: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The articles from 2004 that weren't used for training, in three parts."""
    rest = full[~full.text.isin(set(train.text))]
    spare = rest.sample(10_000, random_state=0)
    more = rest.drop(spare.index).sample(40_000, random_state=1)
    return {"spare": spare, "more": more, "fresh": rest.drop(spare.index).drop(more.index)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--sets", nargs="*", help="only these sets")
    args = parser.parse_args()
    root = args.classifier
    train, full, test = (pd.read_parquet(root / "data" / f"{n}.parquet") for n in ("train", "train_full", "test"))
    wiki, recent, headlines = (articles(root / p) for p in ("data/wikinews.jsonl", "eval/recent_news.jsonl",
                                                            "eval/headlines.jsonl"))
    sets = {**{k: (v.text.tolist(), v.label.tolist(), None) for k, v in unused(train, full).items()},
            "test": (test.text.tolist(), test.label.tolist(), None), "wikinews": wiki,
            "unseen": tuple(a + b for a, b in zip(recent, headlines, strict=True))}
    sets = {k: v for k, v in sets.items() if not args.sets or k in args.sets}
    OUT.mkdir(exist_ok=True)
    for name, folder in MODELS.items():
        if name != "classic" and "unseen" not in sets:
            continue
        model = Classifier(root / "models" / folder)
        for which, (texts, labels, dates) in sets.items():
            if name != "classic" and which != "unseen":
                continue
            answers = model.classify(texts)
            predicted = np.array([LABELS.index(a.label) for a in answers], dtype=np.int8)
            np.savez_compressed(OUT / f"{which}-{name}.npz", predicted=predicted, true=np.array(labels, dtype=np.int8),
                                confidence=np.array([a.confidence for a in answers], dtype=np.float32),
                                familiarity=np.array([a.familiarity for a in answers], dtype=np.float32),
                                **({"date": np.array(dates)} if dates else {}))
            print(f"{which:9} {name:14} {len(texts):6,} articles, {np.mean(predicted == labels):.1%} right", flush=True)


if __name__ == "__main__":
    main()
