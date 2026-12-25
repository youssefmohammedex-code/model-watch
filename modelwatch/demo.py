"""The demo on the front page: every visitor gets a private copy of the service to play with.

A copy is the real service on its own in-memory database: the same saving, checks, alerts, trials and switches. Two
things are stand-ins. The models' answers were computed beforehand (eval/make_demo.py), so visitors don't have to
download the models, and a pretend reviewer gives the right topic of every article, where the real service asks people
about a sample.

The copy runs on the server (demo_api.py) or, on the public page, in the visitor's browser (web/in-browser.js). So
nothing here may import a package that the browser's Python doesn't have, such as FastAPI or ONNX Runtime.
"""

from __future__ import annotations

import json
import random
import threading
from functools import lru_cache

from sqlalchemy.pool import StaticPool

from modelwatch import worker
from modelwatch.classifier import Answer
from modelwatch.db import Base, connect
from modelwatch.models import Reference
from modelwatch.service import Problem, Service
from modelwatch.settings import ROOT

STEP = 20
WARM_UP = 260  # old articles already in the copy when a visitor arrives, so the chart isn't empty
SEED = None  # a number puts the articles in the same order every time, as the tests do
FIRST_SEED = 1  # the public page's first copy uses this, so its opening scene can be drawn before the copy exists
TOPICS = ["World", "Sports", "Business", "Sci/Tech"]


@lru_cache(maxsize=1)
def recording() -> dict:
    return json.loads((ROOT / "web" / "demo.json").read_text(encoding="utf-8"))


class RecordedModel:
    labels = TOPICS

    def __init__(self, name: str):
        self.answers = {a["text"]: Answer(*a[name], unusual=False)
                        for kind in ("old", "new") for a in recording()[kind]}

    def classify(self, texts: list[str]) -> list[Answer]:
        return [self.answers[t] for t in texts]


class RecordedModels:
    def names(self) -> list[str]:
        return ["classic", "recent"]

    @lru_cache(maxsize=2)  # noqa: B019 - there is one of these for the life of the process
    def get(self, name: str) -> RecordedModel:
        return RecordedModel(name)

    def reference(self, name: str) -> Reference:
        return Reference(**recording()["references"][name])


MODELS = RecordedModels()


class Copy:
    def __init__(self, seed: int | None = None):
        self.lock = threading.Lock()
        engine = connect("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine)
        self.service = Service(engine, MODELS, review_share=1.0)
        self.service.set_up("classic")
        rng = random.Random(SEED if seed is None else seed)
        self.waiting = {kind: rng.sample(recording()[kind], len(recording()[kind])) for kind in ("old", "new")}
        self.latest: list[dict] = []
        self.play("old", WARM_UP)

    def play(self, news: str, n: int = STEP) -> None:
        batch, self.waiting[news] = self.waiting[news][:n], self.waiting[news][n:]
        if not batch:
            raise Problem(409, "You have played all of these articles. Start again to get them back.")
        model, rows, _ = self.service.classify([a["text"] for a in batch])
        for row, a in zip(rows, batch, strict=True):
            self.service.correct(row.id, a["topic"], "review")
        self.work()
        self.latest = [{"text": a.get("title") or a["text"], "url": a.get("url"), "year": a.get("date", "2004")[:4],
                        "right": a["topic"], "answer": r.label, "model": model}
                       for r, a in zip(rows, batch, strict=True)][-STEP:]

    def work(self) -> None:
        while worker.work_once(self.service):
            pass

    def view(self) -> dict:
        return {**self.service.status(), "latest": self.latest, "left": {k: len(v) for k, v in self.waiting.items()}}

    def do(self, action: str, news: str | None = None) -> dict:
        """What the buttons on the page do. Returns what the page should show next."""
        with self.lock:
            now = self.service.status()
            if action == "play":
                self.play(news)
            elif action == "trial":
                self.service.start_trial("recent" if now["live"]["model"] == "classic" else "classic", look_back=200)
                self.work()
            elif action == "switch":
                self.service.switch(now["trial"]["model"] if now["trial"] else "recent", "won its trial")
            elif action == "rollback":
                self.service.roll_back("rolled back by hand")
            else:
                raise Problem(404, "Not found")
            return self.view()
