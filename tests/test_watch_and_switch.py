import threading
from dataclasses import replace
from datetime import timedelta

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from conftest import articles
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from modelwatch import watch, worker
from modelwatch.db import Base, Check, Prediction, Trial, TrialAnswer, now
from modelwatch.service import Problem


def send(service, texts):
    return [row for start in range(0, len(texts), 64) for row in service.classify(texts[start:start + 64])[1]]


def work(service):
    while worker.work_once(service):
        pass


def review(service, rows):
    """A reviewer who is always right: the first word of a stand-in article is its topic."""
    for row in rows:
        service.correct(row.id, row.text.split()[0], "review")


def open_alerts(service):
    return [a["kind"] for a in service.status()["alerts"] if a["closed_at"] is None]


# --- alerts

def test_ordinary_articles_raise_no_alert(service):
    send(service, articles(600))
    work(service)
    status = service.status()
    assert len(status["checks"]) == 1 + (600 - watch.WINDOW) // watch.EVERY
    assert status["alerts"] == []


def test_changed_news_raises_one_alert(service):
    send(service, articles(300) + articles(300, familiarity=0.85, seed=2))
    work(service)
    assert open_alerts(service) == ["news"]
    assert service.status()["alerts"][0]["article"] > 300


def test_changed_topics_raise_their_own_alert(service):
    send(service, articles(200) + [t.replace("World", "Sports") for t in articles(200, seed=3)])
    work(service)
    assert "topics" in open_alerts(service)


def test_a_small_change_raises_an_alert_in_the_long_run(service):
    """Every article is a little less familiar: too little for the short look, plain in the long one."""
    send(service, articles(1000, familiarity=0.8975))
    work(service)
    assert open_alerts(service) == ["news"]
    assert max(c["news"] for c in service.status()["checks"]) < watch.NEWS_LIMIT


def test_a_busy_week_for_a_familiar_topic_is_not_a_change_of_news(service):
    """Sports always reads as more familiar here. More of it changes the mix, not the news."""
    with service.session() as db:
        live = service.live(db)
        live.reference = [f + 0.05 * (t == 1) for f, t in zip(live.reference, live.reference_labels, strict=True)]
        db.commit()
    send(service, [f"Sports {float(t.split()[1]) + 0.05:.5f} x" if i % 2 else t for i, t in enumerate(articles(400))])
    work(service)
    assert open_alerts(service) == ["topics"]


def test_the_long_look_starts_after_a_new_normal(service):
    send(service, articles(1000, familiarity=0.8975))
    work(service)
    service.close_alert(service.status()["alerts"][0]["id"], new_normal=True)
    send(service, articles(100, familiarity=0.8975, seed=5))
    work(service)
    assert service.status()["checks"][-1]["news_long"] == 0  # too few articles since then
    send(service, articles(400, familiarity=0.8975, seed=6))
    work(service)
    assert open_alerts(service) == [] and service.status()["checks"][-1]["news_long"] < watch.NEWS_LONG_LIMIT


def test_a_model_from_before_the_long_look_is_still_watched(service):
    with service.session() as db:
        service.live(db).reference_labels = None
        db.commit()
    send(service, articles(300) + ["Sports 0.85 x"] * 200)
    work(service)
    assert sorted(open_alerts(service)) == ["news", "topics"]


def test_the_share_of_right_answers_is_estimated_without_reviews(service, monkeypatch):
    send(service, articles(199))
    assert service.status()["live"]["probably_right"] is None  # too few
    send(service, articles(1))
    ordinary = service.status()["live"]["probably_right"]
    send(service, articles(200, familiarity=0.85))
    status = service.status()["live"]
    assert status["probably_right"] < ordinary - 0.2 and status["reviewed"] == 0 and status["usually_right"] == 0.92
    without = replace(service.models.reference("classic"), right=None, usually_right=None)
    monkeypatch.setattr(service.models, "reference", lambda name: without)
    assert service.status()["live"]["probably_right"] is None


def test_too_few_articles_to_check(service):
    send(service, articles(watch.WINDOW - 1, familiarity=0.5))
    work(service)
    assert service.status()["checks"] == []


def test_a_closed_alert_stays_closed_while_the_news_stays_changed(service):
    send(service, articles(250, familiarity=0.85))
    work(service)
    service.close_alert(service.status()["alerts"][0]["id"], new_normal=False)
    send(service, articles(200, familiarity=0.85, seed=5))
    work(service)
    assert open_alerts(service) == []


def test_new_normal_is_what_later_articles_are_compared_with(service):
    send(service, articles(250, familiarity=0.85))
    work(service)
    service.close_alert(service.status()["alerts"][0]["id"], new_normal=True)
    send(service, articles(200, familiarity=0.85, seed=5))
    work(service)
    assert service.status()["checks"][-1]["news"] < watch.NEWS_LIMIT
    with pytest.raises(Problem):
        service.close_alert(1, new_normal=True)  # already closed


def test_two_workers_cannot_repeat_a_check(service):
    send(service, articles(watch.WINDOW))
    work(service)
    with service.session() as db:
        done = db.scalar(select(Check))
        db.add(Check(deployment_id=done.deployment_id, prediction_id=done.prediction_id, news=0, topics=0))
        with pytest.raises(IntegrityError):
            db.commit()


# --- trials

def test_trial_answers_in_the_background_and_users_dont_see_it(service):
    send(service, articles(10))
    service.start_trial("recent")
    rows = send(service, articles(40, tricky=True))
    assert [r.label for r in rows] != [r.text.split()[0] for r in rows]  # still the live model's wrong answers
    work(service)
    assert service.status()["trial"]["answered"] == 40  # not the 10 from before the trial


def test_look_back_covers_earlier_articles(service):
    send(service, articles(50))
    service.start_trial("recent", look_back=30)
    work(service)
    assert service.status()["trial"]["answered"] == 30


def test_the_worker_carries_on_after_a_stop(service):
    service.start_trial("recent")
    send(service, articles(80))
    worker.work_once(service)
    assert service.status()["trial"]["answered"] == worker.BATCH
    work(service)
    assert service.status()["trial"]["answered"] == 80


def test_better_model_wins_and_goes_live(service):
    service.start_trial("recent")
    rows = send(service, articles(40, tricky=True))
    work(service)
    with pytest.raises(Problem, match="so far: unclear"):
        service.switch("recent", "too early")
    review(service, rows)
    trial = service.status()["trial"]
    assert (trial["wins"], trial["losses"], trial["verdict"]) == (40, 0, "better")
    service.switch("recent", "won")
    assert service.status()["live"]["model"] == "recent" and service.status()["trial"] is None
    assert send(service, ["Sports 0.9 tricky"])[0].label == "Sports"


def test_automatic_switch(service):
    service.start_trial("recent", auto_switch=True)
    rows = send(service, articles(40, tricky=True))
    work(service)
    assert service.status()["live"]["model"] == "classic"
    review(service, rows)
    work(service)
    assert service.status()["live"]["model"] == "recent"


def test_reported_mistakes_dont_decide_a_trial(service):
    service.start_trial("recent")
    for row in send(service, articles(40, tricky=True)):
        service.correct(row.id, row.text.split()[0], "reported")
    work(service)
    trial = service.status()["trial"]
    assert trial["reviewed"] == 0 and trial["verdict"] == "unclear"


def test_only_one_trial_at_a_time(service):
    service.start_trial("recent")
    with pytest.raises(Problem, match="Another trial"):
        service.start_trial("recent")
    service.stop_trial()
    service.start_trial("recent")
    with service.session() as db:
        assert db.scalar(select(func.count()).select_from(Trial)) == 2


@pytest.mark.parametrize("model, status", [("classic", 409), ("nothing", 404), ("broken", 422)])
def test_bad_candidates(service, model, status):
    for call in (lambda: service.start_trial(model), lambda: service.switch(model, "x", force=True)):
        with pytest.raises(Problem) as e:
            call()
        assert e.value.status == status
    assert service.status()["live"]["model"] == "classic"


# --- switching

def test_switch_needs_a_trial_unless_forced(service):
    with pytest.raises(Problem, match="hasn't been tried"):
        service.switch("recent", "x")
    service.switch("recent", "emergency", force=True)
    assert service.status()["live"]["model"] == "recent"


def test_roll_back(service):
    with pytest.raises(Problem, match="no earlier model"):
        service.roll_back("x")
    service.switch("recent", "x", force=True)
    service.roll_back("worse than hoped")
    assert [h["model"] for h in service.status()["history"]] == ["classic", "recent", "classic"]


def test_a_winner_is_watched_against_the_articles_it_won_on(service):
    send(service, articles(300, familiarity=0.85))
    work(service)
    assert open_alerts(service) == ["news"]
    service.start_trial("recent", look_back=300)
    work(service)
    service.switch("recent", "x", force=True)
    assert "of its trial" in service.status()["live"]["compared_with"] and open_alerts(service) == []
    send(service, articles(250, familiarity=0.85, seed=9))
    work(service)
    assert open_alerts(service) == []


def test_switching_during_traffic_loses_nothing(service):
    """Four clients keep sending while the live model changes back and forth."""
    failures, sent = [], []

    def client():
        for _ in range(15):
            try:
                sent.extend(service.classify(["Sports 0.9 a"] * 4)[1])
            except Exception as error:  # noqa: BLE001 - any failure is a failure
                failures.append(error)

    threads = [threading.Thread(target=client) for _ in range(4)]
    for t in threads:
        t.start()
    service.switch("recent", "x", force=True)
    for _ in range(4):
        service.roll_back("x")
    for t in threads:
        t.join()
    assert failures == [] and len(sent) == 240
    with service.session() as db:
        assert db.scalar(select(func.count()).select_from(Prediction)) == 240
    assert service.status()["live"]["model"] == "recent"


# --- housekeeping

def test_old_texts_are_removed_and_skipped(service):
    rows = send(service, articles(5))
    with service.session() as db:
        db.execute(update(Prediction).where(Prediction.id == rows[0].id).values(created_at=now() - timedelta(days=31)))
        db.commit()
    assert worker.forget_texts(service, 30) == 1
    assert len(service.to_review()) == 4
    service.start_trial("recent", look_back=5)
    work(service)
    with service.session() as db:
        assert db.scalar(select(func.count()).select_from(TrialAnswer)) == 4


def test_migrations_match_the_tables(service):
    with service.engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
