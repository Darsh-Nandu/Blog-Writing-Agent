"""Build the online demo: the app's own page, switched to playing recorded runs.

uv run scripts/build_site.py site
"""

from __future__ import annotations

import sys
from pathlib import Path

PAGE = Path(__file__).parents[1] / "src" / "blog_agent" / "web" / "app.html"
SLOT = '<script id="boot" type="application/json">{}</script>'


def main(out: Path) -> None:
    page = PAGE.read_text(encoding="utf-8")
    if page.count(SLOT.format("null")) != 1:
        raise SystemExit("The boot slot is missing from the page.")
    out.mkdir(parents=True, exist_ok=True)
    demo = page.replace(SLOT.format("null"), SLOT.format('{"mode":"demo"}'))
    (out / "index.html").write_text(demo, encoding="utf-8")
    print(f"Built {out / 'index.html'}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "site"))
