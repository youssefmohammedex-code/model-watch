"""Make the public demo page, which needs no server: python web/build.py

Writes site/: the page, its opening scene, and a zip with the service's code and the recorded answers for the browser to
run.
"""

import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modelwatch.demo import FIRST_SEED, Copy  # noqa: E402

SITE = ROOT / "site"

shutil.rmtree(SITE, ignore_errors=True)
(SITE / "web").mkdir(parents=True)
for name in ("page.js", "in-browser.js", "style.css", "archivo.woff2", "archivo-LICENSE.txt"):
    shutil.copy(ROOT / "web" / name, SITE / "web" / name)

page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
here, there = '<body data-mood="calm">', '<body data-mood="calm" data-runs="browser">'
assert here in page
page = page.replace(here, there)
(SITE / "index.html").write_text(page, encoding="utf-8", newline="\n")

(SITE / "web" / "start.json").write_text(json.dumps(Copy(FIRST_SEED).view(), default=str), encoding="utf-8")

with zipfile.ZipFile(SITE / "modelwatch.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for file in [*sorted((ROOT / "modelwatch").glob("*.py")), ROOT / "web" / "demo.json"]:
        z.write(file, file.relative_to(ROOT).as_posix())
print(f"{SITE}: {sum(f.stat().st_size for f in SITE.rglob('*') if f.is_file()) / 1024:.0f} KB")
