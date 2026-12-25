"""Settings, from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str):
    return field(default_factory=lambda: os.environ.get(name) or default)


@dataclass(frozen=True)
class Settings:
    database_url: str = _env("DATABASE_URL", f"sqlite:///{(ROOT / 'modelwatch.db').as_posix()}")
    models_dir: str = _env("MODELS_DIR", str(ROOT / "models"))
    first_model: str = _env("FIRST_MODEL", "classic")
    review_share: str = _env("REVIEW_SHARE", "0.1")  # the part of all articles picked at random for review
    keep_text_days: str = _env("KEEP_TEXT_DAYS", "30")
    threads: str = _env("THREADS", "0")  # 0: ONNX Runtime decides

    @property
    def url(self) -> str:
        """Hosts hand out postgres:// addresses; SQLAlchemy wants the driver named."""
        for start in ("postgres://", "postgresql://"):
            if self.database_url.startswith(start):
                return "postgresql+psycopg://" + self.database_url[len(start):]
        return self.database_url
