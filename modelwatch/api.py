"""The HTTP API.

    uvicorn modelwatch.api:app --port 8000

Keys go in the header "Authorization: Bearer <key>". An ordinary key can classify and report wrong answers; an admin
key can also review, run trials and switch models.
"""

from __future__ import annotations

import time
from datetime import datetime
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, Path, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import text as sql
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from modelwatch import demo_api
from modelwatch.__main__ import make_service
from modelwatch.db import ApiKey
from modelwatch.service import Problem, Service
from modelwatch.settings import ROOT, Settings

app = FastAPI(title="Model watch", version="1.0.0",
              description="Sorts news into topics, notices when the news has changed since the model was trained, and "
                          "tries out a replacement before it goes live.")
app.include_router(demo_api.router)

REQUESTS = Counter("modelwatch_requests_total", "Requests answered", ["path", "status"])
SECONDS = Histogram("modelwatch_request_seconds", "Time to answer a request", ["path"])
ARTICLES = Counter("modelwatch_articles_total", "Articles classified", ["model"])


@lru_cache(maxsize=1)
def get_service() -> Service:
    return make_service(Settings())


ServiceDep = Annotated[Service, Depends(get_service)]
bearer = HTTPBearer(auto_error=False, description="A key made with: python -m modelwatch key add NAME")


def any_key(service: ServiceDep, sent: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> ApiKey:
    key = service.find_key(sent.credentials) if sent else None
    if key is None:
        raise Problem(401, "Send a valid key in the header: Authorization: Bearer <key>",
                      {"WWW-Authenticate": "Bearer"})
    return key


def admin_key(key: Annotated[ApiKey, Depends(any_key)]) -> ApiKey:
    if not key.admin:
        raise Problem(403, "This needs an admin key.")
    return key


AnyKey = Annotated[ApiKey, Depends(any_key)]
ADMIN = [Depends(admin_key)]


@app.exception_handler(Problem)
def on_problem(_: Request, problem: Problem) -> JSONResponse:
    return JSONResponse({"detail": problem.message}, problem.status, problem.headers)


@app.exception_handler(OperationalError)
@app.exception_handler(ProgrammingError)
@app.exception_handler(PoolTimeout)
def on_database_problem(_: Request, __: Exception) -> JSONResponse:
    """Refuse to answer rather than answer without a record: an article that isn't saved can't be watched."""
    return JSONResponse({"detail": "The database isn't available. Try again shortly."}, 503, {"Retry-After": "5"})


@app.middleware("http")
async def measure(request: Request, call_next) -> Response:
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    path = getattr(route, "path", "other")  # the pattern, not the address: /v1/predictions/{id}/correction
    REQUESTS.labels(path, response.status_code).inc()
    SECONDS.labels(path).observe(time.perf_counter() - start)
    return response


# --- shapes of requests and answers

ArticleText = Annotated[str, Field(min_length=1, max_length=5_000, pattern=r"\S")]
RowId = Annotated[int, Path(ge=1, le=2**31 - 1)]


class ClassifyRequest(BaseModel):
    texts: list[ArticleText] = Field(min_length=1, max_length=64, examples=[
        ["Apple shares rose 4% after the company reported record iPhone sales."]])


class ArticleAnswer(BaseModel):
    id: int = Field(description="Use it to report a wrong answer")
    topic: str
    confidence: float
    unusual: bool = Field(description="Unlike the articles the model was checked on, so trust the answer less")


class ClassifyResponse(BaseModel):
    model: str
    answers: list[ArticleAnswer]


class Topic(BaseModel):
    topic: str = Field(examples=["Business"])


class Review(BaseModel):
    topic: str | None = Field(examples=["Business"], description="null if you can't tell")


class ReviewArticle(BaseModel):
    id: int
    text: str


class ReviewQueue(BaseModel):
    topics: list[str]
    articles: list[ReviewArticle]


class StartTrial(BaseModel):
    model: str = Field(examples=["recent"])
    look_back: int = Field(0, ge=0, le=5_000, description="Also try it on this many articles already received")
    auto_switch: bool = Field(False, description="Make it live as soon as the trial shows it is better")


class Switch(BaseModel):
    model: str = Field(examples=["recent"])
    reason: str = Field("by hand", min_length=1, max_length=300)
    force: bool = Field(False, description="Switch without a trial that shows it is better")


class RollBack(BaseModel):
    reason: str = Field("by hand", min_length=1, max_length=300)


class CloseAlert(BaseModel):
    new_normal: bool = Field(False, description="Compare later articles with the latest ones from now on")


class Live(BaseModel):
    model: str
    since: datetime


# --- for anyone with a key

@app.post("/v1/classify", tags=["classify"])
def classify(request: ClassifyRequest, key: AnyKey, service: ServiceDep) -> ClassifyResponse:
    """Sort up to 64 articles into topics. Each answer is saved."""
    model, rows, unusual = service.classify(request.texts, key)
    ARTICLES.labels(model).inc(len(rows))
    return ClassifyResponse(model=model, answers=[
        ArticleAnswer(id=r.id, topic=r.label, confidence=r.confidence, unusual=u)
        for r, u in zip(rows, unusual, strict=True)])


@app.post("/v1/predictions/{prediction_id}/correction", status_code=204, tags=["classify"])
def correct(prediction_id: RowId, body: Topic, key: AnyKey, service: ServiceDep) -> None:
    """Report a wrong answer. These are counted, but don't decide which model is better."""
    service.correct(prediction_id, body.topic, "reported", key)


# --- for admins

@app.get("/v1/status", dependencies=ADMIN, tags=["watch"])
def status(service: ServiceDep) -> dict:
    """Everything the dashboard shows: the live model, alerts, checks, the trial and past switches."""
    return service.status()


@app.post("/v1/alerts/{alert_id}/close", status_code=204, dependencies=ADMIN, tags=["watch"])
def close_alert(alert_id: RowId, body: CloseAlert, service: ServiceDep) -> None:
    service.close_alert(alert_id, body.new_normal)


@app.get("/v1/review", dependencies=ADMIN, tags=["review"])
def review_queue(service: ServiceDep) -> ReviewQueue:
    """The next articles of the random sample. The models' answers are left out, so they can't sway the reviewer."""
    rows = service.to_review()
    with service.session() as db:
        return ReviewQueue(topics=service.topics(db), articles=[ReviewArticle(id=r.id, text=r.text) for r in rows])


@app.post("/v1/review/{prediction_id}", status_code=204, dependencies=ADMIN, tags=["review"])
def review(prediction_id: RowId, body: Review, service: ServiceDep) -> None:
    """Give the right topic of an article from the sample. Sending it again replaces it."""
    service.correct(prediction_id, body.topic, "review")


@app.post("/v1/trial", status_code=201, dependencies=ADMIN, tags=["replace the model"])
def start_trial(body: StartTrial, service: ServiceDep) -> Live:
    """Let another model answer the same articles in the background. Users keep getting the live model's answers."""
    trial = service.start_trial(body.model, body.look_back, body.auto_switch)
    return Live(model=trial.model, since=trial.started_at)


@app.delete("/v1/trial", status_code=204, dependencies=ADMIN, tags=["replace the model"])
def stop_trial(service: ServiceDep) -> None:
    service.stop_trial()


@app.post("/v1/live", dependencies=ADMIN, tags=["replace the model"])
def switch(body: Switch, service: ServiceDep) -> Live:
    """Make a model live. Refused unless a trial shows it is better, or force is sent."""
    new = service.switch(body.model, body.reason, body.force)
    return Live(model=new.model, since=new.started_at)


@app.post("/v1/live/rollback", dependencies=ADMIN, tags=["replace the model"])
def roll_back(body: RollBack, service: ServiceDep) -> Live:
    """Return to the model before this one."""
    new = service.roll_back(body.reason)
    return Live(model=new.model, since=new.started_at)


# --- for machines and browsers

@app.get("/health", tags=["service"])
def health(service: ServiceDep) -> dict:
    """Is the service able to answer? Checks the database too."""
    with service.session() as db:
        db.execute(sql("SELECT 1"))
        return {"status": "ok", "model": service.live(db).model}


@app.get("/metrics", dependencies=ADMIN, tags=["service"])
def metrics() -> Response:
    """Counts and timings of this process, for Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/web/{name}", include_in_schema=False)
def web_file(name: str) -> FileResponse:
    if name not in ("page.js", "style.css", "archivo.woff2"):
        raise Problem(404, "Not found")
    return FileResponse(ROOT / "web" / name)
