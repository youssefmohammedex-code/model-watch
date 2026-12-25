"""The demo on the front page: every visitor gets a private copy of the service to play with.

A copy is the real service on its own in-memory database: the same saving, checks, alerts, trials and switches. Two
things are stand-ins. The models' answers were computed beforehand (eval/make_demo.py), so a small free server can keep
up, and a pretend reviewer gives the right topic of every article, where the real service asks people about a sample.
"""

from __future__ import annotations

import json
import random
import secrets
import threading
from collections import OrderedDict
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy.pool import StaticPool

from modelwatch import worker
from modelwatch.classifier import Answer
from modelwatch.db import Base, connect
from modelwatch.models import Reference
from modelwatch.service import Problem, Service
from modelwatch.settings import ROOT

STEP = 20
WARM_UP = 260  # old articles already in the copy when a visitor arrives, so the chart isn't empty
MAX_COPIES = 40
SEED = None  # a number gives every visitor the articles in the same order; the tests do that
TOPICS = ["World", "Sports", "Business", "Sci/Tech"]

router = APIRouter(prefix="/demo", tags=["demo"])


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
    def __init__(self):
        self.lock = threading.Lock()
        engine = connect("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine)
        self.service = Service(engine, MODELS, review_share=1.0)
        self.service.set_up("classic")
        rng = random.Random(SEED)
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

    def close(self) -> None:
        self.service.engine.dispose()


copies: OrderedDict[str, Copy] = OrderedDict()
copies_lock = threading.Lock()


def find(copy_id: str) -> Copy:
    with copies_lock:
        if copy_id not in copies:
            raise Problem(404, "This demo was cleared to make room for others. Start again.")
        copies.move_to_end(copy_id)
        return copies[copy_id]


class Play(BaseModel):
    news: Literal["old", "new"]


@router.post("", status_code=201)
def start() -> dict:
    """Make a private copy of the service, already running on old news."""
    copy, copy_id = Copy(), secrets.token_urlsafe(12)
    with copies_lock:
        copies[copy_id] = copy
        while len(copies) > MAX_COPIES:
            copies.popitem(last=False)  # the one unused the longest; its memory is freed once nobody is in it
    return {"id": copy_id, **copy.view()}


@router.post("/{copy_id}/play")
def play(copy_id: str, body: Play) -> dict:
    """Send the next 20 articles: old ones (2004) or newer ones (2011 to 2026)."""
    copy = find(copy_id)
    with copy.lock:
        copy.play(body.news)
        return copy.view()


@router.post("/{copy_id}/trial")
def trial(copy_id: str) -> dict:
    """Try the other model on the last 200 articles and every later one."""
    copy = find(copy_id)
    with copy.lock:
        live = copy.service.status()["live"]["model"]
        copy.service.start_trial("recent" if live == "classic" else "classic", look_back=200)
        copy.work()
        return copy.view()


@router.post("/{copy_id}/switch")
def switch(copy_id: str) -> dict:
    """Make the model on trial live. Refused until the trial shows it is better."""
    copy = find(copy_id)
    with copy.lock:
        on_trial = copy.service.status()["trial"]
        copy.service.switch(on_trial["model"] if on_trial else "recent", "won its trial")
        return copy.view()


@router.post("/{copy_id}/rollback")
def rollback(copy_id: str) -> dict:
    copy = find(copy_id)
    with copy.lock:
        copy.service.roll_back("rolled back by hand")
        return copy.view()
