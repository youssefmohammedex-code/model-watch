"""The background work: candidate answers, checks, automatic switches, and removing old texts.

    python -m modelwatch worker

It keeps no list of jobs. Each round looks in the database for what is missing, so nothing is lost when the worker is
stopped, and it catches up when it starts again. Running two by mistake does no harm: the database refuses duplicates.
"""

from __future__ import annotations

import logging
import time
from datetime import timedelta

import numpy as np
from sqlalchemy import exists, select, update
from sqlalchemy.exc import DBAPIError, IntegrityError

from modelwatch import watch
from modelwatch.db import Alert, Check, Deployment, Prediction, TrialAnswer, now
from modelwatch.service import Problem, Service

log = logging.getLogger("modelwatch.worker")
BATCH = 32
CLEAN_EVERY = 3600  # seconds
ALERTS = {"news": ("news", "news_long"), "topics": ("topics",)}  # each kind of alert, and the readings that raise it


def answer_for_trial(service: Service) -> int:
    """Let the candidate answer up to one batch of articles it hasn't seen. Returns how many."""
    with service.session() as db:
        trial = service.running_trial(db)
        if trial is None:
            return 0
        done = exists().where(TrialAnswer.trial_id == trial.id, TrialAnswer.prediction_id == Prediction.id)
        rows = db.execute(select(Prediction.id, Prediction.text).where(
            Prediction.id >= trial.first_prediction_id, Prediction.deployment_id == trial.deployment_id,
            Prediction.text.is_not(None), ~done).order_by(Prediction.id).limit(BATCH)).all()
    if not rows:
        return 0
    answers = service.models.get(trial.model).classify([r.text for r in rows])
    with service.session() as db:
        db.add_all([TrialAnswer(trial_id=trial.id, prediction_id=r.id, label=a.label, confidence=a.confidence,
                                familiarity=a.familiarity) for r, a in zip(rows, answers, strict=True)])
        db.commit()
    return len(rows)


def read(live: Deployment, latest: list, labels: list[str]) -> list[watch.Reading]:
    """The readings for a model's latest articles, oldest first."""
    reference = np.array(live.reference)
    familiarity = np.array([r.familiarity for r in latest])
    topics = np.array([labels.index(r.label) for r in latest])
    comparable = sum(r.id > (live.reference_until or 0) for r in latest)
    if live.reference_labels is not None:
        return watch.read(reference, np.array(live.reference_labels), familiarity, topics, comparable)
    # Live since before the reference kept the topic of each article: compare all of them together.
    news, news_long, _ = watch.read(reference, np.zeros(len(reference), int), familiarity, np.zeros(len(latest), int),
                                    comparable)
    counted = np.repeat(np.arange(len(labels)), live.reference_topics)
    return [news, news_long, watch.read(reference, counted, familiarity, topics)[2]]


def check_articles(service: Service) -> bool:
    """Do the next check of the live model's articles, if enough new ones came in. Returns whether it did."""
    with service.session() as db:
        live = service.live(db)
        last = db.scalar(select(Check).where(Check.deployment_id == live.id).order_by(Check.id.desc()).limit(1))
        of_live = select(Prediction.id, Prediction.familiarity, Prediction.label).where(
            Prediction.deployment_id == live.id)
        needed = watch.EVERY if last else watch.WINDOW
        fresh = db.execute(of_live.where(Prediction.id > (last.prediction_id if last else 0))
                           .order_by(Prediction.id).limit(needed)).all()
        if len(fresh) < needed:
            return False
        end = fresh[-1].id
        latest = db.execute(of_live.where(Prediction.id <= end)
                            .order_by(Prediction.id.desc()).limit(watch.LONG_WINDOW)).all()[::-1]
        readings = read(live, latest, service.models.get(live.model).labels)
        db.add(Check(deployment_id=live.id, prediction_id=end, **{r.kind: r.value for r in readings}))
        open_kinds = set(db.scalars(select(Alert.kind).where(
            Alert.deployment_id == live.id, Alert.closed_at.is_(None))))
        for kind, raised_by in ALERTS.items():
            group = [r for r in readings if r.kind in raised_by]
            # Only when a limit is crossed: an alert someone closed must not come back at the very next check.
            was_over = last is not None and any((getattr(last, r.kind) or 0) >= r.limit for r in group)
            r = max(group, key=lambda r: r.value / r.limit)
            if r.over and not was_over and kind not in open_kinds:
                db.add(Alert(deployment_id=live.id, prediction_id=end, kind=kind, value=r.value, limit=r.limit))
                log.warning("Alert on %s: the %s changed (%.2f, limit %.2f)", live.model, kind, r.value, r.limit)
        db.commit()
    return True


def switch_if_won(service: Service) -> bool:
    with service.session() as db:
        trial = service.running_trial(db)
        if trial is None or not trial.auto_switch or service.compare(db, trial)["verdict"] != "better":
            return False
    service.switch(trial.model, "won its trial (automatic)")
    log.warning("%s won its trial and is now live", trial.model)
    return True


def forget_texts(service: Service, days: int) -> int:
    """Remove the text of old articles. Their answers stay, for the counts."""
    with service.session() as db:
        old = Prediction.created_at < now() - timedelta(days=days)
        removed = db.execute(update(Prediction).where(old, Prediction.text.is_not(None)).values(text=None)).rowcount
        db.commit()
    return removed


def work_once(service: Service) -> bool:
    """One round. Returns whether there was anything to do."""
    busy = False
    for job in (answer_for_trial, check_articles, switch_if_won):
        try:
            busy |= bool(job(service))
        except IntegrityError:
            log.info("%s: another worker got there first", job.__name__)
        except Problem as problem:
            log.warning("%s: %s", job.__name__, problem.message)
    return busy


def run(service: Service, keep_text_days: int, pause: float = 1.0) -> None:
    log.info("Worker started")
    cleaned = 0.0
    while True:
        busy = False
        try:
            busy = work_once(service)
            if time.monotonic() - cleaned > CLEAN_EVERY or not cleaned:
                cleaned = time.monotonic()
                if removed := forget_texts(service, keep_text_days):
                    log.info("Removed the text of %d articles older than %d days", removed, keep_text_days)
        except DBAPIError as error:
            log.error("Database problem, trying again: %s", error.orig)
        if not busy:
            time.sleep(pause)
