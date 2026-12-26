"""The demo as a visitor would play it, and the real models."""

import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from modelwatch import api, demo, demo_api, watch
from modelwatch.__main__ import main
from modelwatch.models import ModelFolder
from modelwatch.settings import ROOT, Settings


@pytest.fixture
def web(monkeypatch):
    monkeypatch.setattr(demo, "SEED", 4)
    with TestClient(api.app, raise_server_exceptions=False) as c:
        yield c
    demo_api.copies.clear()


def test_a_visit_from_start_to_finish(web):
    s = web.post("/demo").json()
    url = f"/demo/{s['id']}"
    assert s["live"]["model"] == "classic" and s["alerts"] == [] and len(s["checks"]) == 3
    assert web.post(f"{url}/switch").status_code == 409  # nothing has been tried yet

    sent = 0
    while not s["alerts"]:
        s = web.post(f"{url}/play", json={"news": "new"}).json()
        sent += demo.STEP
        assert sent <= 300, "no alert"
    assert s["alerts"][0]["kind"] == "news"

    s = web.post(f"{url}/trial").json()
    assert s["trial"]["answered"] == 200
    while s["trial"]["verdict"] == "unclear":
        s = web.post(f"{url}/play", json={"news": "new"}).json()
    assert s["trial"]["verdict"] == "better"

    s = web.post(f"{url}/switch").json()
    assert s["live"]["model"] == "recent" and s["trial"] is None and s["alerts"][0]["closed_at"]
    s = web.post(f"{url}/rollback").json()
    assert s["live"]["model"] == "classic"


def test_visitors_do_not_share_a_copy(web):
    a, b = web.post("/demo").json()["id"], web.post("/demo").json()["id"]
    web.post(f"/demo/{a}/play", json={"news": "new"})
    assert web.post(f"/demo/{b}/play", json={"news": "old"}).json()["left"] == {"old": 320, "new": 660}


def test_articles_run_out(web):
    url = f"/demo/{web.post('/demo').json()['id']}/play"
    for _ in range(17):
        assert web.post(url, json={"news": "old"}).status_code == 200
    r = web.post(url, json={"news": "old"})
    assert r.status_code == 409 and "Start again" in r.json()["detail"]


def test_oldest_copy_makes_room(web, monkeypatch):
    monkeypatch.setattr(demo_api, "MAX_COPIES", 2)
    first = web.post("/demo").json()["id"]
    web.post("/demo"), web.post("/demo")
    assert len(demo_api.copies) == 2
    assert web.post(f"/demo/{first}/play", json={"news": "old"}).status_code == 404


def test_demo_needs_only_what_the_browser_has():
    missing = ["fastapi", "pydantic", "onnxruntime", "tokenizers", "alembic", "prometheus_client", "psycopg"]
    code = (f"import sys; sys.modules.update(dict.fromkeys({missing}))\n"
            "from modelwatch.demo import Copy; Copy().do('trial')")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


# --- the real models

@pytest.fixture(scope="module")
def models():
    return ModelFolder(ROOT / "models", threads=2)


@pytest.mark.parametrize("name", ["classic", "recent"])
def test_real_models(models, name):
    texts = ["The striker scored twice as United beat City 3-1 in the derby.",
             "Shares fell 4% after the bank reported a quarterly loss.",
             "NASA's new telescope sent back its first pictures of a distant galaxy.",
             "The president met foreign ministers for peace talks after the ceasefire."]
    model = models.get(name)
    answers = model.classify(texts)
    assert [a.label for a in answers] == ["Sports", "Business", "Sci/Tech", "World"]
    for text, together in zip(texts, answers, strict=True):  # sorting into batches must not mix up the answers
        alone = model.classify([text])[0]
        assert alone.label == together.label and alone.familiarity == pytest.approx(together.familiarity, abs=0.05)
    assert model.classify(["asdkj qwe zxmn poiu " * 5])[0].familiarity < min(a.familiarity for a in answers)
    assert len(model.classify(["word " * 2000])) == 1


def test_references_fit_the_limits(models):
    for name in models.names():
        reference = models.reference(name)
        assert len(reference.familiarity) == sum(reference.topics) == 2000 > watch.WINDOW
        assert np.bincount(reference.labels, minlength=4).tolist() == reference.topics


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'cli.db').as_posix()}")
    assert main(["setup"]) == 0 and "classic is live" in capsys.readouterr().out
    assert main(["setup"]) == 0 and "left as it is" in capsys.readouterr().out
    assert main(["key", "add", "me"]) == 0 and capsys.readouterr().out.startswith("mw_")
    assert main(["key", "add", "me"]) == 1
    assert main(["key", "revoke", "me"]) == 0
    assert main(["key", "revoke", "me"]) == 1


@pytest.mark.parametrize("given", ["postgres://u:p@h/d", "postgresql://u:p@h/d", "postgresql+psycopg://u:p@h/d"])
def test_database_addresses(given):
    assert Settings(database_url=given).url == "postgresql+psycopg://u:p@h/d"
