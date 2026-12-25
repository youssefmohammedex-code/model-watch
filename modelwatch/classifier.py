"""Runs one exported model with ONNX Runtime. Adapted from my cpu-text-classifier project, which trained
the models.

A model folder holds model.int8.onnx, tokenizer.json, labels.json and newscheck.npz. The last one has a confidence
correction and 256 typical "average hidden states" of the articles the model was trained on. How close a text comes to
the nearest of them is its `familiarity`: the number the alerts watch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_TOKENS = 128
BATCH = 32


@dataclass(frozen=True)
class Answer:
    label: str
    confidence: float
    familiarity: float
    unusual: bool  # less familiar than 98% of the articles the model was checked on


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Classifier:
    def __init__(self, folder: str | Path, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder)
        self.labels: list[str] = json.loads((folder / "labels.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.no_padding()
        self.pad_id = self.tokenizer.token_to_id("[PAD]") or 0
        with np.load(folder / "newscheck.npz") as f:
            self.centers = f["centers"].astype(np.float32)
            self.unusual_below = float(f["threshold"])
            self.temperature = float(f["temperature"])
            self.hidden_output = str(f["output"])
            patch = f["graph_patch"].tobytes()  # appended to the model, it makes the last hidden layer an output
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession((folder / "model.int8.onnx").read_bytes() + patch, options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def _run(self, encodings: list) -> tuple[np.ndarray, np.ndarray]:
        width = max(len(e.ids) for e in encodings)
        feed = {name: np.full((len(encodings), width), self.pad_id if name == "input_ids" else 0, dtype=np.int64)
                for name in ("input_ids", "attention_mask", "token_type_ids")}
        for row, e in enumerate(encodings):
            feed["input_ids"][row, :len(e.ids)] = e.ids
            feed["attention_mask"][row, :len(e.ids)] = e.attention_mask
            feed["token_type_ids"][row, :len(e.ids)] = e.type_ids
        logits, hidden = self.session.run(["logits", self.hidden_output],
                                          {k: v for k, v in feed.items() if k in self.inputs})
        mask = feed["attention_mask"][..., None]
        mean = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
        return softmax(logits / self.temperature), (mean @ self.centers.T).max(axis=1)

    def classify(self, texts: list[str]) -> list[Answer]:
        """Answers in the order of `texts`. Texts run in batches of similar length, which wastes less on padding."""
        encodings = self.tokenizer.encode_batch(texts)
        order = sorted(range(len(texts)), key=lambda i: len(encodings[i].ids))
        answers: list[Answer | None] = [None] * len(texts)
        for start in range(0, len(order), BATCH):
            rows = order[start:start + BATCH]
            probs, familiarity = self._run([encodings[i] for i in rows])
            for i, p, f in zip(rows, probs, familiarity, strict=True):
                answers[i] = Answer(self.labels[int(p.argmax())], round(float(p.max()), 4), round(float(f), 5),
                                    bool(f < self.unusual_below))
        return answers
