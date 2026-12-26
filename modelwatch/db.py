"""The database tables. SQLite on a laptop, PostgreSQL in Docker; the same code runs on both."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def now() -> datetime:
    return datetime.now(UTC)


class UtcTime(TypeDecorator):
    """A time in UTC. SQLite forgets time zones, so it is put back when reading."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value, dialect):
        return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value


class Base(DeclarativeBase):
    pass


class ApiKey(Base):
    __tablename__ = "api_keys"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    hash: Mapped[str] = mapped_column(String(64), unique=True)  # the key itself is never stored
    admin: Mapped[bool] = mapped_column(Boolean)
    per_minute: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(UtcTime, default=now)
    revoked_at: Mapped[datetime | None] = mapped_column(UtcTime)


class Deployment(Base):
    """A stretch of time in which one model gives the answers. The newest one is live."""

    __tablename__ = "deployments"
    id: Mapped[int] = mapped_column(primary_key=True)
    model: Mapped[str] = mapped_column(String(100))
    reason: Mapped[str] = mapped_column(String(300))
    started_at: Mapped[datetime] = mapped_column(UtcTime, default=now)
    # What normal traffic looks like for this model: the alerts compare the latest articles with this. Up to 2,000
    # numbers, so they are only fetched when used: every request reads this table to see which model is live.
    reference: Mapped[list[float]] = mapped_column(JSON, deferred=True)
    reference_topics: Mapped[list[int]] = mapped_column(JSON, deferred=True)
    reference_from: Mapped[str] = mapped_column(String(200))
    # The topic of each article in the reference, as a number. None: from before these were kept.
    reference_labels: Mapped[list[int] | None] = mapped_column(JSON(none_as_null=True), deferred=True)
    reference_until: Mapped[int | None] = mapped_column(Integer)  # its last article, if these were accepted as normal


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (Index("ix_predictions_key_time", "key_id", "created_at"),
                      Index("ix_predictions_deployment", "deployment_id", "id"))
    id: Mapped[int] = mapped_column(primary_key=True)
    key_id: Mapped[int | None] = mapped_column(ForeignKey("api_keys.id"))
    deployment_id: Mapped[int] = mapped_column(ForeignKey("deployments.id"))
    text: Mapped[str | None] = mapped_column(Text)  # removed after KEEP_TEXT_DAYS
    label: Mapped[str] = mapped_column(String(50))
    confidence: Mapped[float] = mapped_column(Float)
    familiarity: Mapped[float] = mapped_column(Float)
    for_review: Mapped[bool] = mapped_column(Boolean)  # picked at random, whatever the answer was
    created_at: Mapped[datetime] = mapped_column(UtcTime, default=now)
    deployment: Mapped[Deployment] = relationship()


class Correction(Base):
    """The right topic of an article. `review`: asked for, on a random sample. `reported`: a user volunteered it."""

    __tablename__ = "corrections"
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), primary_key=True)
    source: Mapped[str] = mapped_column(String(10), primary_key=True)
    label: Mapped[str | None] = mapped_column(String(50))  # None: the reviewer couldn't tell
    created_at: Mapped[datetime] = mapped_column(UtcTime, default=now)


class Trial(Base):
    """A candidate model answers the same articles in the background. Users never see its answers."""

    __tablename__ = "trials"
    id: Mapped[int] = mapped_column(primary_key=True)
    model: Mapped[str] = mapped_column(String(100))
    deployment_id: Mapped[int] = mapped_column(ForeignKey("deployments.id"))
    first_prediction_id: Mapped[int] = mapped_column(Integer)
    auto_switch: Mapped[bool] = mapped_column(Boolean)
    running: Mapped[bool | None] = mapped_column(Boolean, unique=True)  # True or None, so only one can be running
    started_at: Mapped[datetime] = mapped_column(UtcTime, default=now)
    ended_at: Mapped[datetime | None] = mapped_column(UtcTime)
    outcome: Mapped[str | None] = mapped_column(String(300))


class TrialAnswer(Base):
    __tablename__ = "trial_answers"
    trial_id: Mapped[int] = mapped_column(ForeignKey("trials.id"), primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), primary_key=True)
    label: Mapped[str] = mapped_column(String(50))
    confidence: Mapped[float] = mapped_column(Float)
    familiarity: Mapped[float] = mapped_column(Float)


class Check(Base):
    """One look at the latest articles, up to and including prediction_id."""

    __tablename__ = "checks"
    __table_args__ = (UniqueConstraint("deployment_id", "prediction_id"),)  # two workers can't repeat a check
    id: Mapped[int] = mapped_column(primary_key=True)
    deployment_id: Mapped[int] = mapped_column(ForeignKey("deployments.id"))
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"))
    news: Mapped[float] = mapped_column(Float)
    topics: Mapped[float] = mapped_column(Float)
    news_long: Mapped[float | None] = mapped_column(Float)  # None: from before there was a long look
    created_at: Mapped[datetime] = mapped_column(UtcTime, default=now)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(primary_key=True)
    deployment_id: Mapped[int] = mapped_column(ForeignKey("deployments.id"))
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"))
    kind: Mapped[str] = mapped_column(String(10))
    value: Mapped[float] = mapped_column(Float)
    limit: Mapped[float] = mapped_column(Float)
    opened_at: Mapped[datetime] = mapped_column(UtcTime, default=now)
    closed_at: Mapped[datetime | None] = mapped_column(UtcTime)
    closed_because: Mapped[str | None] = mapped_column(String(300))


def connect(url: str, **options) -> Engine:
    """Open a database. For SQLite, readers don't block the writer, and a second writer waits its turn."""
    engine = create_engine(url, pool_pre_ping=True, **options)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def set_up(connection, _):
            cursor = connection.cursor()
            for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "busy_timeout=5000", "foreign_keys=ON"):
                cursor.execute(f"PRAGMA {pragma}")
            cursor.close()
    return engine
