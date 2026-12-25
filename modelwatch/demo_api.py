"""The demo when a server runs it: one copy of the service for each visitor, kept in memory."""

from __future__ import annotations

import secrets
import threading
from collections import OrderedDict
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from modelwatch.demo import Copy
from modelwatch.service import Problem

MAX_COPIES = 40

router = APIRouter(prefix="/demo", tags=["demo"])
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
    return find(copy_id).do("play", body.news)


@router.post("/{copy_id}/trial")
def trial(copy_id: str) -> dict:
    """Try the other model on the last 200 articles and every later one."""
    return find(copy_id).do("trial")


@router.post("/{copy_id}/switch")
def switch(copy_id: str) -> dict:
    """Make the model on trial live. Refused until the trial shows it is better."""
    return find(copy_id).do("switch")


@router.post("/{copy_id}/rollback")
def rollback(copy_id: str) -> dict:
    return find(copy_id).do("rollback")
