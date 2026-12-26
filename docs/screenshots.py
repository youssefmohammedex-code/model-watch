"""Take the README's pictures by playing the demo in Microsoft Edge. Needs Playwright (pip install playwright).

    uvicorn modelwatch.api:app --port 8000       # in another terminal, after: python -m modelwatch setup
    python docs/screenshots.py http://127.0.0.1:8000
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent

with sync_playwright() as p:
    page = p.chromium.launch(channel="msedge").new_page(viewport={"width": 1200, "height": 740})
    page.emulate_media(reduced_motion="reduce")
    page.goto(sys.argv[1])
    page.click("[data-id=new]")
    page.wait_for_selector("body[data-mood=alarm]")
    page.wait_for_timeout(500)
    page.screenshot(path=HERE / "alert.png")
    page.click("[data-id=trial]")
    page.wait_for_selector("body[data-mood=trial]")
    if not page.is_visible("[data-id=switch]"):  # sometimes the earlier articles are proof enough
        page.click("[data-id=new]")
    page.wait_for_selector("[data-id=switch]", timeout=60_000)
    page.click("[data-id=switch]")
    page.wait_for_selector("body[data-mood=renewed]")
    page.click("[data-id=new]")
    page.wait_for_function("document.querySelector('[data-id=new]').disabled", timeout=60_000)
    page.wait_for_timeout(500)
    page.screenshot(path=HERE / "live.png")
