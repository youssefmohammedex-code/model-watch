"""Tests use small stand-in models, so they are fast and their answers are known.

They run on SQLite. Set TEST_DATABASE_URL to a PostgreSQL database to run them there as well (GitHub Actions does).
"""

from __future__ import annotations

import os
import random

import pytest
from fastapi.testclient import TestClient

from modelwatch import api
from modelwatch.__main__ import migrate
from modelwatch.classifier import Answer
from modelwatch.db import Base, connect
from modelwatch.models import Reference
from modelwatch.service import Service
from modelwatch.settings import Settings

TOPICS = ["World", "Sports", "Business", "Sci/Tech"]


class FakeModel:
    """Reads its answer from the text: "Sports 0.9 ..." is Sports with a familiarity of 0.9."""

    labels = TOPICS

    def __init__(self, always_wrong: bool = False):
        self.always_wrong = always_wrong

    def classify(self, texts):
        out = []
        for text in texts:
            words = text.split()
            topic = words[0] if words[0] in TOPICS else "World"
            if self.always_wrong and "tricky" in text:
                topic = TOPICS[(TOPICS.index(topic) + 1) % 4]
            familiarity = float(words[1]) if len(words) > 1 and words[1].replace(".", "").isdigit() else 0.9
            out.append(Answer(topic, 0.9, familiarity, familiarity < 0.5))
        return out


class FakeModels:
    def __init__(self):
        self.all = {"classic": FakeModel(always_wrong=True), "recent": FakeModel()}  # wrong on "tricky" articles only

    def names(self):
        return sorted(self.all) + ["broken"]

    def get(self, name):
        if name == "broken":
            raise OSError("the file is damaged")
        return self.all[name]

    def reference(self, name):
        rng = random.Random(0)
        return Reference([rng.gauss(0.9, 0.02) for _ in range(2000)], [500] * 4, "its test articles",
                         [i % 4 for i in range(2000)], right=[1.0, 0.5, 0.8], usually_right=0.92)


@pytest.fixture
def service(tmp_path):
    url = os.environ.get("TEST_DATABASE_URL")
    if url:
        url = Settings(database_url=url).url
        engine = connect(url)
        Base.metadata.drop_all(engine)
        with engine.begin() as c:
            c.exec_driver_sql("DROP TABLE IF EXISTS alembic_version")
    else:
        url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
        engine = connect(url)
    migrate(Settings(database_url=url))  # the real migrations, not create_all: this tests them too
    service = Service(engine, FakeModels(), review_share=1.0, rng=random.Random(0))
    service.set_up("classic")
    yield service
    engine.dispose()


@pytest.fixture
def client(service):
    api.app.dependency_overrides[api.get_service] = lambda: service
    with TestClient(api.app, raise_server_exceptions=False) as c:
        yield c
    api.app.dependency_overrides.clear()


def header(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def user(service):
    return header(service.add_key("shop"))


@pytest.fixture
def admin(service):
    return header(service.add_key("boss", admin=True, per_minute=100_000))


def articles(n: int, familiarity: float = 0.9, spread: float = 0.02, tricky: bool = False, seed: int = 1) -> list[str]:
    rng = random.Random(seed)
    return [f"{TOPICS[i % 4]} {rng.gauss(familiarity, spread):.5f} {'tricky ' if tricky else ''}article {i}"
            for i in range(n)]
