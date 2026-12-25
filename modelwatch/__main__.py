"""python -m modelwatch setup | worker | key add NAME [--admin] [--per-minute N] | key revoke NAME"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from alembic import command
from alembic.config import Config

from modelwatch import worker
from modelwatch.db import connect
from modelwatch.models import ModelFolder
from modelwatch.service import Problem, Service
from modelwatch.settings import ROOT, Settings

WORKER_THREADS = 2


def make_service(settings: Settings, threads: int | None = None) -> Service:
    models = ModelFolder(Path(settings.models_dir), threads or int(settings.threads) or None)
    return Service(connect(settings.url), models, float(settings.review_share))


def migrate(settings: Settings) -> None:
    """Create the tables, or bring them up to date."""
    config = Config()
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.attributes["url"] = settings.url
    command.upgrade(config, "head")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m modelwatch")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="create or update the database and make the first model live")
    commands.add_parser("worker", help="run the background work")
    key = commands.add_parser("key", help="add or revoke an API key").add_subparsers(dest="action", required=True)
    add = key.add_parser("add")
    add.add_argument("name")
    add.add_argument("--admin", action="store_true", help="may also review, run trials and switch models")
    add.add_argument("--per-minute", type=int, default=600, help="articles it may send in a minute")
    key.add_parser("revoke").add_argument("name")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = Settings()
    # The candidate model isn't in a hurry, so it leaves most of the processor to the answers users are waiting for.
    service = make_service(settings, WORKER_THREADS if args.command == "worker" else None)
    try:
        if args.command == "setup":
            migrate(settings)
            print(f"{settings.first_model} is live." if service.set_up(settings.first_model) else
                  "The database is up to date. The live model was left as it is.")
        elif args.command == "worker":
            worker.run(service, int(settings.keep_text_days))
        elif args.action == "add":
            print(service.add_key(args.name, args.admin, args.per_minute))
            print("Save this key now: it can't be shown again.")
        else:
            service.revoke_key(args.name)
            print(f"{args.name} no longer works.")
    except Problem as problem:
        print(problem.message)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
