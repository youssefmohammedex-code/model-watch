from datetime import timedelta

import pytest
from conftest import articles, header
from sqlalchemy import update

from modelwatch import api
from modelwatch.db import ApiKey, Prediction, connect, now
from modelwatch.service import Service


def classify(client, key, texts):
    return client.post("/v1/classify", json={"texts": texts}, headers=key)


def test_classify_answers_in_order_and_saves(client, user, service):
    r = classify(client, user, ["Sports 0.9 a", "Business 0.3 b"])
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "classic"
    assert [a["topic"] for a in body["answers"]] == ["Sports", "Business"]
    assert [a["unusual"] for a in body["answers"]] == [False, True]
    with service.session() as db:
        assert db.get(Prediction, body["answers"][1]["id"]).text == "Business 0.3 b"


@pytest.mark.parametrize("texts", [[], [""], ["   "], ["x" * 5001], ["ok"] * 65, "not a list", [None]])
def test_bad_input_is_refused(client, user, texts):
    assert classify(client, user, texts).status_code == 422


@pytest.mark.parametrize("headers", [{}, header("wrong"), {"Authorization": "Basic abc"}])
def test_a_key_is_needed(client, headers):
    r = classify(client, headers, ["a"])
    assert r.status_code == 401 and r.headers["WWW-Authenticate"] == "Bearer"


def test_revoked_key_stops_working(client, user, service):
    service.revoke_key("shop")
    assert classify(client, user, ["a"]).status_code == 401


def test_keys_are_not_stored(service):
    key = service.add_key("x")
    with service.session() as db:
        row = db.query(ApiKey).filter_by(name="x").one()
        assert key not in (row.hash, row.name) and len(row.hash) == 64


ADMIN_CALLS = [("get", "/v1/status"), ("get", "/v1/review"), ("post", "/v1/review/1"), ("post", "/v1/trial"),
               ("delete", "/v1/trial"), ("post", "/v1/live"), ("post", "/v1/live/rollback"),
               ("post", "/v1/alerts/1/close"), ("get", "/metrics")]


@pytest.mark.parametrize("method, path", ADMIN_CALLS)
def test_admin_calls_need_an_admin_key(client, user, method, path):
    assert client.request(method, path, headers=user).status_code == 403
    assert client.request(method, path).status_code == 401


def test_every_v1_route_needs_a_key(client):
    """A new route without a key check must not slip through."""
    for path, methods in client.get("/openapi.json").json()["paths"].items():
        for method in methods:
            if path.startswith("/v1"):
                assert client.request(method, path.replace("{prediction_id}", "1").replace("{alert_id}", "1")
                                      ).status_code == 401, (method, path)


def test_rate_limit(client, service):
    key = header(service.add_key("slow", per_minute=5))
    assert classify(client, key, ["a"] * 3).status_code == 200
    r = classify(client, key, ["a"] * 3)
    assert r.status_code == 429 and "Retry-After" in r.headers
    assert classify(client, key, ["a"] * 2).status_code == 200  # a refused request doesn't count
    with service.session() as db:
        db.execute(update(Prediction).values(created_at=now() - timedelta(minutes=2)))
        db.commit()
    assert classify(client, key, ["a"] * 5).status_code == 200


def test_corrections(client, user, admin, service):
    other = header(service.add_key("other"))
    id_ = classify(client, user, ["Sports 0.9 a"]).json()["answers"][0]["id"]
    url = f"/v1/predictions/{id_}/correction"
    assert client.post(url, json={"topic": "World"}, headers=user).status_code == 204
    assert client.post(url, json={"topic": "Cooking"}, headers=user).status_code == 422
    assert client.post(url, json={"topic": "World"}, headers=other).status_code == 404  # not theirs
    assert client.post(url, json={"topic": "World"}, headers=admin).status_code == 204
    assert client.post("/v1/predictions/999/correction", json={"topic": "World"}, headers=user).status_code == 404
    live = client.get("/v1/status", headers=admin).json()["live"]
    assert live["reported_wrong"] == 1 and live["reviewed"] == 0


def test_review_queue_hides_the_answer_and_empties(client, user, admin):
    classify(client, user, ["Sports 0.9 a", "Sports 0.9 b", "Sports 0.9 c"])
    queue = client.get("/v1/review", headers=admin).json()["articles"]
    assert [set(a) for a in queue] == [{"id", "text"}] * 3
    for a, topic in zip(queue, ["Sports", "World", None], strict=True):
        assert client.post(f"/v1/review/{a['id']}", json={"topic": topic}, headers=admin).status_code == 204
    assert client.get("/v1/review", headers=admin).json()["articles"] == []
    live = client.get("/v1/status", headers=admin).json()["live"]
    assert (live["reviewed"], live["right"]) == (2, 1)  # "can't tell" isn't counted


def test_only_the_random_sample_can_be_reviewed(client, user, admin, service):
    service.review_share = 0.0
    id_ = classify(client, user, ["Sports 0.9 a"]).json()["answers"][0]["id"]
    assert client.post(f"/v1/review/{id_}", json={"topic": "World"}, headers=admin).status_code == 409


def test_database_failure_gives_503(client, user, tmp_path):
    broken = Service(connect(f"sqlite:///{(tmp_path / 'no' / 'such' / 'folder.db').as_posix()}"), None)
    api.app.dependency_overrides[api.get_service] = lambda: broken
    for r in (classify(client, user, ["a"]), client.get("/health")):
        assert r.status_code == 503 and "Retry-After" in r.headers and "sqlite" not in r.text


def test_nothing_is_set_up_yet(client, tmp_path):
    empty = Service(connect(f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"), None)
    api.app.dependency_overrides[api.get_service] = lambda: empty
    assert client.get("/health").status_code == 503


def test_health_metrics_and_page(client, user, admin):
    classify(client, user, ["a"])
    assert client.get("/health").json() == {"status": "ok", "model": "classic"}
    metrics = client.get("/metrics", headers=admin).text
    assert 'modelwatch_requests_total{path="/v1/classify",status="200"}' in metrics
    assert "text/html" in client.get("/").headers["content-type"]
    assert client.get("/web/page.js").status_code == 200
    assert client.get("/web/..%2Fpyproject.toml").status_code == 404


def test_overview_works_with_articles_from_every_state(client, admin):
    classify(client, admin, articles(64))
    body = client.get("/v1/status", headers=admin).json()
    assert body["live"]["articles"] == 64 and body["trial"] is None
    assert body["models"] == ["classic", "recent", "broken"]
