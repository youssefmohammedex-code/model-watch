"""What do saving, watching and trying out a model cost each request? About two minutes.

    python -m eval.speed

Starts the API and the worker on a temporary SQLite database and sends one article per request, with the real models:

    model alone     the classifier called directly in Python, no HTTP and no database
    watched         through the API, saved and checked
    with a trial    the same, while the worker lets the other model answer every article too

The conditions take turns, in 15 rounds, so a slow moment of the laptop hits all of them.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from modelwatch.models import ModelFolder

ROOT = Path(__file__).resolve().parent.parent
PORT = 8123
ROUNDS, REQUESTS = 15, 60


def times(call, texts: list[str], at_once: int = 1) -> tuple[list[float], float]:
    def one(text: str) -> float:
        start = time.perf_counter()
        call(text)
        return (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    with ThreadPoolExecutor(at_once) as pool:
        out = list(pool.map(one, texts))
    return out, len(texts) / (time.perf_counter() - start)


def main() -> None:
    demo = json.loads((ROOT / "web" / "demo.json").read_text(encoding="utf-8"))
    texts = [a["text"] for a in demo["old"]][:REQUESTS]
    results: dict[str, list[float]] = {}
    rates: dict[str, list[float]] = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        env = {**os.environ, "DATABASE_URL": f"sqlite:///{Path(folder, 'speed.db').as_posix()}"}

        def run(*args: str) -> str:
            return subprocess.run([sys.executable, "-m", "modelwatch", *args], cwd=ROOT, env=env, check=True,
                                  capture_output=True, text=True).stdout

        run("setup")
        key = run("key", "add", "speed", "--admin", "--per-minute", "1000000").split()[0]
        quiet = {"cwd": ROOT, "env": env, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        programs = [subprocess.Popen([sys.executable, "-m", *args], **quiet) for args in (
            ("uvicorn", "modelwatch.api:app", "--port", str(PORT)), ("modelwatch", "worker"))]
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{PORT}", headers={"Authorization": f"Bearer {key}"},
                              timeout=30) as http:
                for _ in range(60):
                    try:
                        http.get("/health").raise_for_status()
                        break
                    except httpx.HTTPError:
                        time.sleep(0.5)

                def classify(text: str) -> None:
                    http.post("/v1/classify", json={"texts": [text]}).raise_for_status()

                def caught_up() -> None:
                    """Wait for the candidate, so its work doesn't spill into the next turn."""
                    while (t := http.get("/v1/status").json()["trial"]) and t["answered"] < sent:
                        time.sleep(0.1)

                model = ModelFolder(ROOT / "models").get("classic")
                times(lambda t: model.classify([t]), texts[:20])
                times(classify, texts[:20])
                for _ in range(ROUNDS):
                    for name, call, at_once in (("model alone", lambda t: model.classify([t]), 1),
                                                ("watched", classify, 1), ("watched, 4 at once", classify, 4)):
                        ms, rate = times(call, texts, at_once)
                        results.setdefault(name, []).extend(ms)
                        rates.setdefault(name, []).append(rate)
                    http.post("/v1/trial", json={"model": "recent"}).raise_for_status()
                    sent = 0
                    for name, at_once in (("with a trial", 1), ("with a trial, 4 at once", 4)):
                        ms, rate = times(classify, texts, at_once)
                        sent += len(texts)
                        results.setdefault(name, []).extend(ms)
                        rates.setdefault(name, []).append(rate)
                        caught_up()
                    http.delete("/v1/trial").raise_for_status()
        finally:
            for p in programs:
                p.terminate()
                p.wait()
    out = {name: {"p50_ms": round(statistics.median(ms), 1), "p95_ms": round(statistics.quantiles(ms, n=20)[-1], 1),
                  "articles_per_s": round(statistics.median(rates[name]), 1), "requests": len(ms)}
           for name, ms in results.items()}
    for name, row in out.items():
        print(f"{name:26} {row}")
    (ROOT / "results" / "speed.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
