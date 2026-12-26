"""The models that can go live: one folder each under MODELS_DIR, loaded when first needed."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from modelwatch.classifier import Answer, Classifier


@dataclass(frozen=True)
class Reference:
    """What normal articles look like to a model: their familiarity, and how many it put in each topic."""

    familiarity: list[float]
    topics: list[int]
    source: str
    labels: list[int] | None = None  # the topic of each article, as a number. None: from before these were kept
    right: list[float] | None = None  # the weights of stats.chance_right for this model
    usually_right: float | None = None  # the share of right answers on these articles


class Model(Protocol):
    labels: list[str]

    def classify(self, texts: list[str]) -> list[Answer]: ...


class Models(Protocol):
    def names(self) -> list[str]: ...
    def get(self, name: str) -> Model: ...
    def reference(self, name: str) -> Reference: ...


class ModelFolder:
    def __init__(self, folder: Path, threads: int | None = None):
        self.folder, self.threads = folder, threads
        self.loaded: dict[str, Classifier] = {}
        self.references: dict[str, Reference] = {}
        self.lock = threading.Lock()

    def names(self) -> list[str]:
        return sorted(p.parent.name for p in self.folder.glob("*/model.int8.onnx"))

    def get(self, name: str) -> Classifier:
        if name not in self.loaded:
            with self.lock:  # two requests at once must not load it twice
                if name not in self.loaded:
                    self.loaded[name] = Classifier(self.folder / name, self.threads)
        return self.loaded[name]

    def reference(self, name: str) -> Reference:
        if name not in self.references:
            text = (self.folder / name / "reference.json").read_text(encoding="utf-8")
            self.references[name] = Reference(**json.loads(text))
        return self.references[name]
