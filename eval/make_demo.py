"""Make the files the service needs from the classifier project's data: once per model, and for the demo.

    python -m eval.make_demo --classifier ../cpu-text-classifier

    models/<name>/reference.json   what ordinary articles look like to the model: its answers on 50,000 AG News articles
                                   from 2004 that neither model was trained on, thinned to 10,000
    web/demo.json                  the articles of the demo with both models' answers: 600 from AG News' test set, and
                                   the 660 Wikinews articles that neither model was trained on
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval.alerts import thin
from eval.right import learn
from eval.score import LABELS, articles, unused
from modelwatch.classifier import Classifier
from modelwatch.stats import places

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classifier", type=Path, required=True)
    source = parser.parse_args().classifier
    train, full, test = (pd.read_parquet(source / "data" / f"{n}.parquet") for n in ("train", "train_full", "test"))
    parts = unused(train, full)
    ordinary = parts["spare"].text.tolist() + parts["more"].text.tolist()
    topics = np.array(parts["spare"].label.tolist() + parts["more"].label.tolist())
    old = test.drop_duplicates("text").sample(600, random_state=0)
    demo = {"old": [{"text": t, "topic": LABELS[y]} for t, y in zip(old.text, old.label, strict=True)], "new": []}
    for name in ("eval/recent_news.jsonl", "eval/headlines.jsonl"):
        lines = [json.loads(line) for line in (source / name).read_text(encoding="utf-8").splitlines()]
        demo["new"] += [{"text": text, "title": line["title"], "topic": LABELS[y], "date": date, "url": line["url"]}
                        for text, y, date, line in zip(*articles(source / name), lines, strict=True)]
    demo["references"] = {}
    for name in ("classic", "recent"):
        model = Classifier(ROOT / "models" / name)
        answers = model.classify(ordinary)
        labels = np.array([LABELS.index(a.label) for a in answers])
        familiarity, right = np.array([a.familiarity for a in answers]), labels == topics
        keep = np.sort(thin(familiarity, labels))
        weights = learn(np.array([a.confidence for a in answers]),
                        places(familiarity[keep], labels[keep], familiarity, labels), right)
        answers, labels = [answers[i] for i in keep], labels[keep].tolist()
        reference = {"familiarity": [round(a.familiarity, 4) for a in answers],
                     "topics": np.bincount(labels, minlength=4).tolist(), "source": "50,000 articles from 2004",
                     "labels": labels, "right": weights, "usually_right": round(float(right.mean()), 4)}
        path = ROOT / "models" / name / "reference.json"
        path.write_text(json.dumps(reference) + "\n", encoding="utf-8", newline="\n")
        demo["references"][name] = reference
        for kind in ("old", "new"):
            rows = demo[kind]
            answers = model.classify([r["text"] for r in rows])
            for r, a in zip(rows, answers, strict=True):
                r[name] = [a.label, a.confidence, round(a.familiarity, 4)]
            print(name, kind, f"{np.mean([r[name][0] == r['topic'] for r in rows]):.1%} right of {len(rows)}")
    (ROOT / "web" / "demo.json").write_text(json.dumps(demo, ensure_ascii=False, separators=(",", ":")) + "\n",
                                            encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
