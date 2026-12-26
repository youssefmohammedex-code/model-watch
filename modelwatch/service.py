"""What the service does, apart from HTTP: answer, save, review, compare, switch.

The database is the only shared state. Every request looks up which model is live, so several API processes switch
together, and the background worker (worker.py) finds its work by looking for what is missing.
"""

from __future__ import annotations

import hashlib
import random
import secrets
from datetime import timedelta

import numpy as np
from sqlalchemy import Engine, exists, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from modelwatch import watch
from modelwatch.db import Alert, ApiKey, Check, Correction, Deployment, Prediction, Trial, TrialAnswer, now
from modelwatch.models import Models, Reference
from modelwatch.stats import CERTAINTY, chance_right, counts, log_evidence, places, share_right, verdict

REFERENCE_SIZE = 2_000
CHART_POINTS = 200


class Problem(Exception):
    """Something the caller can fix. `status` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status, self.message, self.headers = status, message, headers


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Service:
    def __init__(self, engine: Engine, models: Models, review_share: float = 0.1, rng: random.Random | None = None):
        self.engine, self.models, self.review_share = engine, models, review_share
        self.rng = rng or random.Random()

    def session(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    # --- keys

    def add_key(self, name: str, admin: bool = False, per_minute: int = 600) -> str:
        """Make a key. This is the only moment it can be read: the database keeps a fingerprint of it."""
        key = "mw_" + secrets.token_urlsafe(24)
        with self.session() as db:
            db.add(ApiKey(name=name, hash=hash_key(key), admin=admin, per_minute=per_minute))
            try:
                db.commit()
            except IntegrityError:
                raise Problem(409, f"There is already a key called {name!r}.") from None
        return key

    def revoke_key(self, name: str) -> None:
        with self.session() as db:
            if not db.execute(update(ApiKey).where(ApiKey.name == name, ApiKey.revoked_at.is_(None))
                              .values(revoked_at=now())).rowcount:
                raise Problem(404, f"There is no working key called {name!r}.")
            db.commit()

    def find_key(self, key: str) -> ApiKey | None:
        with self.session() as db:
            return db.scalar(select(ApiKey).where(ApiKey.hash == hash_key(key), ApiKey.revoked_at.is_(None)))

    def check_rate(self, db: Session, key: ApiKey, texts: int) -> None:
        """Articles in the last minute, counted in the database so that every API process sees the same number.

        Requests that arrive at the same instant can't see each other yet, so a burst can go slightly over.
        """
        used = db.scalar(select(func.count()).select_from(Prediction).where(
            Prediction.key_id == key.id, Prediction.created_at > now() - timedelta(minutes=1)))
        if used + texts > key.per_minute:
            raise Problem(429, f"This key may send {key.per_minute} articles a minute, and has sent {used}.",
                          {"Retry-After": "60"})

    # --- answering

    @staticmethod
    def live(db: Session) -> Deployment:
        deployment = db.scalar(select(Deployment).order_by(Deployment.id.desc()).limit(1))
        if deployment is None:
            raise Problem(503, "No model is live yet. Run: python -m modelwatch setup")
        return deployment

    def classify(self, texts: list[str], key: ApiKey | None = None) -> tuple[str, list[Prediction], list[bool]]:
        """Answer with the live model and save the answers. Returns the model, the rows, and which are unusual."""
        with self.session() as db:
            if key:
                self.check_rate(db, key, len(texts))
            deployment = self.live(db)
        answers = self.models.get(deployment.model).classify(texts)
        rows = [Prediction(key_id=key.id if key else None, deployment_id=deployment.id, text=text, label=a.label,
                           confidence=a.confidence, familiarity=a.familiarity,
                           for_review=self.rng.random() < self.review_share)
                for text, a in zip(texts, answers, strict=True)]
        with self.session() as db:
            db.add_all(rows)
            db.commit()
        return deployment.model, rows, [a.unusual for a in answers]

    # --- corrections and reviews

    def topics(self, db: Session) -> list[str]:
        return self.models.get(self.live(db).model).labels

    def correct(self, prediction_id: int, label: str | None, source: str, key: ApiKey | None = None) -> None:
        """Save the right topic. An ordinary key can only correct the answers it was given itself."""
        with self.session() as db:
            row = db.get(Prediction, prediction_id)
            if row is None or (key and not key.admin and row.key_id != key.id):
                raise Problem(404, f"There is no prediction {prediction_id}.")
            topics = self.topics(db)
            if label is not None and label not in topics:
                raise Problem(422, f"The topic must be one of: {', '.join(topics)}.")
            if source == "review" and not row.for_review:
                raise Problem(409, "This article isn't in the review sample. Reviewing articles of your own choice "
                                   "would tilt the comparison; report a wrong answer as a correction instead.")
            db.merge(Correction(prediction_id=prediction_id, source=source, label=label, created_at=now()))
            db.commit()

    def to_review(self, limit: int = 10) -> list[Prediction]:
        """The oldest articles of the random sample that nobody has reviewed yet, for the live model."""
        with self.session() as db:
            deployment, trial = self.live(db), self.running_trial(db)
            done = exists().where(Correction.prediction_id == Prediction.id, Correction.source == "review")
            return list(db.scalars(select(Prediction).where(
                Prediction.deployment_id == deployment.id, Prediction.for_review, Prediction.text.is_not(None), ~done,
                Prediction.id >= (trial.first_prediction_id if trial else 0)).order_by(Prediction.id).limit(limit)))

    # --- trials

    @staticmethod
    def running_trial(db: Session) -> Trial | None:
        return db.scalar(select(Trial).where(Trial.running))

    def load(self, name: str) -> None:
        """Make sure a model works before it is given any traffic."""
        if name not in self.models.names():
            raise Problem(404, f"There is no model {name!r}. There is: {', '.join(self.models.names())}.")
        try:
            self.models.get(name).labels  # noqa: B018 - loading it is the test
        except Exception as error:
            raise Problem(422, f"Model {name!r} can't be loaded: {error}") from error

    def start_trial(self, model: str, look_back: int = 0, auto_switch: bool = False) -> Trial:
        self.load(model)
        with self.session() as db:
            deployment = self.live(db)
            if model == deployment.model:
                raise Problem(409, f"{model!r} is already the live model.")
            newest = db.scalar(select(func.max(Prediction.id))) or 0
            first = newest + 1
            if look_back:
                earlier = select(Prediction.id).where(Prediction.deployment_id == deployment.id).order_by(
                    Prediction.id.desc()).limit(look_back).subquery()
                first = db.scalar(select(func.min(earlier.c.id))) or first
            trial = Trial(model=model, deployment_id=deployment.id, first_prediction_id=first, auto_switch=auto_switch,
                          running=True)
            db.add(trial)
            try:
                db.commit()
            except IntegrityError:
                raise Problem(409, "Another trial is running. Stop it first.") from None
            return trial

    def stop_trial(self, outcome: str = "stopped") -> None:
        with self.session() as db:
            if not self._end_trial(db, outcome):
                raise Problem(404, "No trial is running.")
            db.commit()

    @staticmethod
    def _end_trial(db: Session, outcome: str) -> int:
        return db.execute(update(Trial).where(Trial.running).values(
            running=None, ended_at=now(), outcome=outcome)).rowcount

    @staticmethod
    def compare(db: Session, trial: Trial) -> dict:
        """The two models on the reviewed random sample. Volunteered corrections are left out: people mostly send
        them when the live model is wrong, so by them any other model would look better."""
        rows = db.execute(select(Prediction.label, TrialAnswer.label, Correction.label)
                          .join(TrialAnswer, TrialAnswer.prediction_id == Prediction.id)
                          .join(Correction, Correction.prediction_id == Prediction.id)
                          .where(TrialAnswer.trial_id == trial.id, Correction.source == "review",
                                 Correction.label.is_not(None), Prediction.for_review)).all()
        wins = sum(new == true != old for old, new, true in rows)
        losses = sum(old == true != new for old, new, true in rows)
        evidence = max(log_evidence(wins, losses), log_evidence(losses, wins))
        return {"reviewed": len(rows), "live_right": sum(old == true for old, _, true in rows),
                "candidate_right": sum(new == true for _, new, true in rows), "wins": wins, "losses": losses,
                "evidence": round(min(2.718281828459045 ** min(evidence, 20), 9_999), 2), "evidence_needed": CERTAINTY,
                "verdict": verdict(wins, losses)}

    # --- switching

    def switch(self, model: str, reason: str, force: bool = False) -> Deployment:
        """Make a model live. Unless forced, only the winner of the running trial can be."""
        self.load(model)
        with self.session() as db:
            deployment, trial = self.live(db), self.running_trial(db)
            if model == deployment.model:
                raise Problem(409, f"{model!r} is already the live model.")
            if not force:
                if trial is None or trial.model != model:
                    raise Problem(409, f"{model!r} hasn't been tried on live traffic. Start a trial, or send force.")
                result = self.compare(db, trial)["verdict"]
                if result != "better":
                    raise Problem(409, f"The trial doesn't show that {model!r} is better (so far: {result}). "
                                       "Review more articles, or send force.")
            new = self._go_live(db, model, reason, trial if trial and trial.model == model else None)
            db.commit()
            return new

    def roll_back(self, reason: str) -> Deployment:
        """Return to the model that was live before this one."""
        with self.session() as db:
            deployment = self.live(db)
            before = db.scalar(select(Deployment).where(
                Deployment.id < deployment.id, Deployment.model != deployment.model)
                .order_by(Deployment.id.desc()).limit(1))
        if before is None:
            raise Problem(409, "There is no earlier model to go back to.")
        self.load(before.model)
        with self.session() as db:
            new = self._go_live(db, before.model, reason, None)
            db.commit()
            return new

    def _go_live(self, db: Session, model: str, reason: str, trial: Trial | None) -> Deployment:
        reference = self._trial_reference(db, trial) if trial else None
        if reference is None:
            earlier = db.scalar(select(Deployment).where(Deployment.model == model)
                                .order_by(Deployment.id.desc()).limit(1))
            reference = (Reference(earlier.reference, earlier.reference_topics, earlier.reference_from,
                                   earlier.reference_labels) if earlier else self.models.reference(model))
        self._end_trial(db, "went live" if trial else "stopped: the live model changed")
        db.execute(update(Alert).where(Alert.closed_at.is_(None)).values(
            closed_at=now(), closed_because=f"{model} went live"))
        new = Deployment(model=model, reason=reason, reference=reference.familiarity,
                         reference_topics=reference.topics, reference_from=reference.source,
                         reference_labels=reference.labels)
        db.add(new)
        db.flush()
        return new

    def _trial_reference(self, db: Session, trial: Trial) -> Reference | None:
        """A model that won on today's articles should be watched against today's articles, not its training data.
        Otherwise the alert it was meant to answer would go straight off again."""
        rows = db.execute(select(TrialAnswer.familiarity, TrialAnswer.label).where(TrialAnswer.trial_id == trial.id)
                          .order_by(TrialAnswer.prediction_id.desc()).limit(REFERENCE_SIZE)).all()
        if len(rows) < watch.WINDOW:
            return None
        labels = self.models.get(trial.model).labels
        return Reference([r[0] for r in rows], counts([r[1] for r in rows], labels).tolist(),
                         f"the last {len(rows):,} articles of its trial", [labels.index(r[1]) for r in rows])

    # --- alerts

    def close_alert(self, alert_id: int, new_normal: bool) -> None:
        """Close an alert. With new_normal, the latest articles become what later ones are compared with."""
        with self.session() as db:
            alert = db.get(Alert, alert_id)
            if alert is None or alert.closed_at:
                raise Problem(404, f"There is no open alert {alert_id}.")
            alert.closed_at, alert.closed_because = now(), "accepted as the new normal" if new_normal else "closed"
            if new_normal:
                deployment = db.get(Deployment, alert.deployment_id)
                rows = db.execute(select(Prediction.familiarity, Prediction.label, Prediction.id)
                                  .where(Prediction.deployment_id == deployment.id)
                                  .order_by(Prediction.id.desc()).limit(watch.WINDOW)).all()
                deployment.reference = [r[0] for r in rows]
                labels = self.models.get(deployment.model).labels
                deployment.reference_topics = counts([r[1] for r in rows], labels).tolist()
                deployment.reference_labels = [labels.index(r[1]) for r in rows]
                deployment.reference_until = rows[0][2]  # the long look starts after these
                deployment.reference_from = f"{len(rows)} articles accepted as the new normal"
            db.commit()

    # --- the overview

    def probably_right(self, db: Session, live: Deployment) -> float | None:
        """The share of the latest answers that are probably right, before anyone has reviewed them. None for a model
        without the weights for it, or with too few articles."""
        known = self.models.reference(live.model)
        rows = db.execute(select(Prediction.confidence, Prediction.familiarity, Prediction.label)
                          .where(Prediction.deployment_id == live.id)
                          .order_by(Prediction.id.desc()).limit(watch.WINDOW)).all()
        if known.right is None or len(rows) < watch.WINDOW:
            return None
        labels = self.models.get(live.model).labels
        placed = places(np.array(known.familiarity), np.array(known.labels), np.array([r[1] for r in rows]),
                        np.array([labels.index(r[2]) for r in rows]))
        return round(float(chance_right(known.right, np.array([r[0] for r in rows]), placed).mean()), 3)

    def status(self) -> dict:
        with self.session() as db:
            live, trial = self.live(db), self.running_trial(db)
            total = db.scalar(select(func.count()).select_from(Prediction).where(Prediction.deployment_id == live.id))
            reviewed, right = db.execute(select(
                func.count(), func.count().filter(Prediction.label == Correction.label))
                .select_from(Correction).join(Prediction, Prediction.id == Correction.prediction_id)
                .where(Prediction.deployment_id == live.id, Correction.source == "review",
                       Correction.label.is_not(None))).one()
            reported = db.scalar(select(func.count()).select_from(Correction).join(
                Prediction, Prediction.id == Correction.prediction_id).where(
                Prediction.deployment_id == live.id, Correction.source == "reported"))
            checks = db.scalars(select(Check).order_by(Check.id.desc()).limit(CHART_POINTS)).all()[::-1]
            alerts = db.scalars(select(Alert).order_by(Alert.id.desc()).limit(20)).all()
            history = db.scalars(select(Deployment).order_by(Deployment.id.desc()).limit(20)).all()
            models = {d.id: d.model for d in history}
            range_ = share_right(right, reviewed)
            return {
                "live": {"model": live.model, "since": live.started_at, "articles": total, "reviewed": reviewed,
                         "right": right, "right_range": [round(x, 3) for x in range_] if range_ else None,
                         "probably_right": self.probably_right(db, live),
                         "usually_right": self.models.reference(live.model).usually_right,
                         "reported_wrong": reported, "compared_with": live.reference_from},
                "alerts": [{"id": a.id, "kind": a.kind, "model": models.get(a.deployment_id), "value": a.value,
                            "limit": a.limit, "article": a.prediction_id, "opened_at": a.opened_at,
                            "closed_at": a.closed_at, "closed_because": a.closed_because} for a in alerts],
                "checks": [{"article": c.prediction_id, "deployment": c.deployment_id, "news": c.news,
                            "news_long": c.news_long, "topics": c.topics} for c in checks],
                "limits": {"news": watch.NEWS_LIMIT, "news_long": watch.NEWS_LONG_LIMIT,
                           "topics": watch.TOPICS_LIMIT, "window": watch.WINDOW,
                           "long_window": watch.LONG_WINDOW, "every": watch.EVERY},
                "trial": {"model": trial.model, "since": trial.started_at, "auto_switch": trial.auto_switch,
                          "answered": db.scalar(select(func.count()).select_from(TrialAnswer).where(
                              TrialAnswer.trial_id == trial.id)), **self.compare(db, trial)} if trial else None,
                "history": [{"id": d.id, "model": d.model, "since": d.started_at, "reason": d.reason} for d in history],
                "models": self.models.names(),
            }

    def set_up(self, model: str) -> bool:
        """Make the first model live. Does nothing if one already is."""
        with self.session() as db:
            if db.scalar(select(Deployment.id).limit(1)):
                return False
            self.load(model)
            self._go_live(db, model, "first model", None)
            db.commit()
            return True
