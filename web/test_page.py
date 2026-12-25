"""The public demo page, used like a visitor in the engines of Chrome, Firefox and Safari.

    pip install playwright && playwright install chromium firefox webkit
    python web/build.py && python -m pytest web
"""

import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parents[1] / "site"


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@pytest.fixture(scope="module")
def address():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=SITE))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(params=["chromium", "firefox", "webkit"])
def page(request):
    with sync_playwright() as p:
        browser = getattr(p, request.param).launch()
        page = browser.new_page()
        page.set_default_timeout(90_000)
        page.problems = []
        page.on("pageerror", lambda e: page.problems.append(str(e)))
        page.on("console", lambda m: page.problems.append(m.text) if m.type == "error" else None)
        yield page
        browser.close()


def test_a_visit_from_start_to_finish(page, address):
    page.goto(address)
    page.click("[data-id=new]")  # at once, while Python is still starting
    page.wait_for_selector("body[data-mood=alarm]")
    assert "The alert went off after" in page.inner_text("#detail")
    page.click("[data-id=trial]")
    page.wait_for_selector("body[data-mood=trial]")
    page.click("[data-id=new]")
    page.click("[data-id=switch]")
    page.wait_for_selector("body[data-mood=renewed]")
    page.click("[data-id=rollback]")
    page.wait_for_selector("body:not([data-mood=renewed])")
    page.click("text=Start over")
    page.wait_for_function("document.querySelector('h1').textContent.includes('trained in 2004')")
    assert not page.is_visible("a[href=docs]")  # there is no server behind this page
    assert page.problems == []


def test_opening_scene_is_the_real_one(page, address):
    page.goto(address)
    page.wait_for_selector("#numbers tr", state="attached")
    drawn = page.evaluate("fetch('web/start.json').then((r) => r.json())")
    page.wait_for_selector("#note", state="hidden")
    real = page.evaluate("""() => new Promise((done) => {
        const thread = new Worker("web/in-browser.js", { type: "module" });
        thread.onmessage = ({ data }) => done(data.reply);
        thread.postMessage({ id: 1, action: "start" });
    })""")
    for part in ("latest", "left", "limits"):
        assert drawn[part] == real[part]
    assert [(c["article"], round(c["news"], 6)) for c in drawn["checks"]] == [
        (c["article"], round(c["news"], 6)) for c in real["checks"]]


def test_says_so_when_it_cannot_start(page, address):
    page.route("**/modelwatch.zip", lambda route: route.abort())
    page.goto(address)
    page.wait_for_selector("text=Try again")
    assert "couldn't start" in page.inner_text("#problem")
    page.unroute("**/modelwatch.zip")
    page.click("text=Try again")
    page.wait_for_selector("[data-id=new]")
    assert not page.is_visible("#problem")
