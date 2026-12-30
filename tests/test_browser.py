"""The app in a real browser. Skipped where Playwright has none.

Set BLOG_AGENT_TEST_CHROME to use a Chrome that Playwright did not install itself."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI

from blog_agent import public, server
from blog_agent.llm import ProviderStatus
from blog_agent.runs import Runs
from blog_agent.settings import Settings
from fakes import FakeModel, FakeSearch

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect

# One browser for the file, so keep these on one worker.
pytestmark = pytest.mark.xdist_group("browser")
ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def browser() -> Iterator[playwright.Browser]:
    with playwright.sync_playwright() as p:
        try:
            made = p.chromium.launch(executable_path=os.environ.get("BLOG_AGENT_TEST_CHROME"))
        except playwright.Error as error:
            if os.environ.get("CI"):
                raise
            pytest.skip(f"no browser: {str(error).splitlines()[0]}")
        yield made
        made.close()


@pytest.fixture
def page(browser: playwright.Browser) -> Iterator[playwright.Page]:
    context = browser.new_context(accept_downloads=True)
    page = context.new_page()
    page.set_default_timeout(10_000)
    problems: list[str] = []
    page.on("pageerror", lambda e: problems.append(str(e)))
    yield page
    context.close()
    assert problems == []


@pytest.fixture
def ready() -> list[str]:
    """Models the pretend Ollama has. Empty means it is not set up."""
    return ["fake:4b"]


@pytest.fixture
def url(runs: Runs, ready: list[str], monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr(
        server,
        "providers",
        lambda _: [
            ProviderStatus(id="groq", ready=False, problem="No key yet."),
            ProviderStatus(id="ollama", ready=bool(ready), models=list(ready)),
        ],
    )
    with serving(server.create_app(Settings(), runs)) as address:
        yield address


@contextmanager
def serving(app: FastAPI) -> Iterator[str]:
    running = uvicorn.Server(
        uvicorn.Config(app, port=0, log_level="error", timeout_graceful_shutdown=1)
    )
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    while not running.started:
        threading.Event().wait(0.02)
    yield f"http://localhost:{running.servers[0].sockets[0].getsockname()[1]}"
    running.should_exit = True
    thread.join(5)


def plan(page: playwright.Page, url: str) -> None:
    page.goto(url)
    page.get_by_label("Topic").fill("How a Bloom filter works")
    page.get_by_label("Short").check()
    page.get_by_role("button", name="Plan the post").click()
    page.get_by_role("heading", name="Check the research plan").wait_for()


def test_writing_a_post(page: playwright.Page, url: str, model: FakeModel) -> None:
    plan(page, url)
    assert page.title() == "Your turn · How a Bloom filter works"
    page.get_by_label("Search the last year").check()
    page.get_by_label("Search 1", exact=True).fill("bloom filter in practice")
    page.get_by_label("Anything the writer should know?").fill("For beginners")
    page.get_by_role("button", name="Search, then draft an outline").click()

    page.get_by_role("heading", name="Edit the outline, then have it written").wait_for()
    expect(page.get_by_role("link", name="Page 1")).to_be_visible()
    page.get_by_label("Title of section 1", exact=True).fill("My own idea")
    page.get_by_role("button", name="Move “The cost” down").click()
    page.get_by_role("button", name="Remove “The catch”").click()
    page.get_by_role("button", name="Write the post").click()

    page.get_by_role("button", name="Copy Markdown").wait_for()
    expect(page.locator(".prose h2")).to_have_text(["My own idea", "The cost"])
    assert "For beginners" in model.prompts("write")[0]
    with page.expect_download() as download:
        page.get_by_role("button", name="Download .md").click()
    text = Path(download.value.path()).read_text(encoding="utf-8")
    assert text.startswith("# Bloom filters in practice\n\n## My own idea")
    assert download.value.suggested_filename == "bloom-filters-in-practice.md"


def test_a_topic_in_the_wrong_field(page: playwright.Page, url: str, model: FakeModel) -> None:
    page.goto(url)
    page.get_by_label("Who will read it?").fill("The effect of AI on jobs")
    page.get_by_role("button", name="Plan the post").click()
    expect(page.get_by_role("alert")).to_contain_text("“The effect of AI on jobs” is in the box")
    expect(page.get_by_label("Topic")).to_be_focused()
    assert model.prompts("strategy") == []


def test_the_step_bar_follows_the_run(page: playwright.Page, url: str) -> None:
    now = page.get_by_role("list", name="Progress").locator("[aria-current=step]")
    plan(page, url)
    expect(now).to_have_text("ResearchYour turn")
    page.get_by_role("button", name="Draft an outline").click()
    expect(now).to_have_text("OutlineYour turn")
    page.get_by_role("button", name="Write the post").click()
    expect(now).to_have_text("Post")
    page.mouse.wheel(0, 2000)
    expect(now).to_be_in_viewport()


def test_nothing_moves_when_the_system_says_so(browser: playwright.Browser, url: str) -> None:
    page = browser.new_page(reduced_motion="reduce")
    moving = "document.getAnimations().length"
    plan(page, url)
    assert page.evaluate(moving) == 0
    page.get_by_role("button", name="Draft an outline").click()
    page.get_by_role("button", name="Write the post").click()
    page.get_by_role("button", name="Copy Markdown").wait_for()
    assert page.evaluate(moving) == 0
    assert page.locator(".unseen").count() == 0
    page.close()


def test_a_post_is_still_there_after_a_reload(page: playwright.Page, url: str) -> None:
    plan(page, url)
    page.reload()
    page.get_by_role("heading", name="Check the research plan").wait_for()
    page.goto(url)
    page.get_by_role("button", name="Your posts").click()
    page.get_by_role("link", name="How a Bloom filter works").click()
    page.get_by_role("heading", name="Check the research plan").wait_for()
    page.get_by_role("button", name="Your posts").click()
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name="Delete “How a Bloom filter works”").click()
    page.get_by_role("heading", name="What should the post be about?").wait_for()


def test_a_section_that_fails(page: playwright.Page, url: str, model: FakeModel) -> None:
    whole, model.writes = model.writes, lambda t: "" if t == "The cost" else f"## {t}\n\nText here."
    plan(page, url)
    page.get_by_role("button", name="Draft an outline").click()
    page.get_by_role("button", name="Write the post").click()
    page.get_by_text("One section could not be written.").wait_for()
    model.writes = whole
    page.get_by_role("button", name="Try again").click()
    page.get_by_role("button", name="Copy Markdown").wait_for()


def test_text_from_the_model_is_never_run(
    page: playwright.Page, url: str, model: FakeModel, search: FakeSearch
) -> None:
    bad = "<img src=x onerror=\"document.title='owned'\"> [click](javascript:alert(1))"
    model.writes = lambda t: f"## {t}\n\n{bad} {'word ' * 30}"
    plan(page, url)
    page.get_by_role("button", name="Draft an outline").click()
    page.get_by_role("button", name="Write the post").click()
    page.get_by_role("button", name="Copy Markdown").wait_for()
    assert page.locator(".prose img, .prose a").count() == 0
    assert "owned" not in page.title()


@pytest.mark.parametrize("ready", [[]])
def test_a_first_visit_without_a_model(page: playwright.Page, url: str, ready: list[str]) -> None:
    page.goto(url)
    page.get_by_role("heading", name="It needs a model to write with").wait_for()
    page.get_by_label("Topic").fill("How a Bloom filter works")
    expect(page.get_by_role("button", name="Plan the post")).to_be_disabled()
    ready.append("fake:4b")
    page.get_by_role("button", name="Check again").click()
    expect(page.get_by_role("button", name="Plan the post")).to_be_enabled()


@pytest.mark.parametrize("width", [360, 1280])
def test_a_long_title_fits_in_the_menu(page: playwright.Page, url: str, width: int) -> None:
    page.set_viewport_size({"width": width, "height": 800})
    page.goto(url)
    title = "Upgrade to Python 3.15: faster startups, new built-ins and UTF-8 defaults, " + "x" * 90
    page.get_by_label("Topic").fill(title)
    page.get_by_role("button", name="Plan the post").click()
    page.get_by_role("heading", name="Check the research plan").wait_for()
    page.get_by_role("button", name="Your posts").click()
    assert page.locator(".past ul").evaluate("e => e.scrollWidth - e.clientWidth") == 0
    expect(page.get_by_role("button", name="Delete “Upgrade")).to_be_in_viewport(ratio=1)


def test_the_online_demo_plays_a_recording(page: playwright.Page, tmp_path: Path) -> None:
    script = ROOT / "scripts" / "build_site.py"
    subprocess.run([sys.executable, str(script), str(tmp_path / "site")], check=True)
    requests: list[str] = []
    page.on("request", lambda r: requests.append(r.url))
    page.goto((tmp_path / "site" / "index.html").as_uri())
    page.locator(".recordings a").first.click()
    page.get_by_role("button", name="Search, then draft an outline").click()
    page.get_by_role("button", name="Write the post").click()
    page.get_by_role("button", name="Skip to the finished post").click()
    page.get_by_role("button", name="Copy Markdown").wait_for()
    assert not [r for r in requests if not r.startswith(("file:", "data:", "blob:"))]


@pytest.mark.parametrize("width", [360, 640, 801, 1280])
def test_nothing_runs_off_the_side(page: playwright.Page, url: str, width: int) -> None:
    page.set_viewport_size({"width": width, "height": 800})
    over = "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    plan(page, url)
    assert page.evaluate(over) == 0
    page.get_by_role("button", name="Your posts").click()
    menu = page.locator(".past ul").bounding_box()
    assert menu and menu["x"] >= 0 and menu["x"] + menu["width"] <= width
    page.keyboard.press("Escape")
    # What is in the yellow part of the step bar fits in it.
    ends = "e => [...e.querySelectorAll('.now > *')].map((c) => c.getBoundingClientRect().right)"
    thumb = page.locator(".track .thumb").bounding_box()
    right = max(page.locator(".track").evaluate(ends))
    assert thumb and right <= thumb["x"] + thumb["width"]
    page.get_by_role("button", name="Draft an outline").click()
    page.get_by_role("button", name="Write the post").wait_for()
    assert page.evaluate(over) == 0
    page.get_by_role("button", name="Write the post").click()
    page.get_by_role("button", name="Copy Markdown").wait_for()
    assert page.evaluate(over) == 0


def test_a_visitor_to_the_public_site(
    browser: playwright.Browser,
    page: playwright.Page,
    runs: Runs,
    model: FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = ProviderStatus(id="gateway", ready=True, models=["shared"])
    own = ProviderStatus(id="groq", ready=True, models=["big"])
    monkeypatch.setattr(public, "gateway_status", lambda _: shared)
    monkeypatch.setattr(public, "groq_status", lambda *_: own)
    app = server.create_app(Settings(public=True, public_posts=1), runs)
    runs.model_for = lambda owner: model
    with serving(app) as url:
        page.goto(url)
        page.get_by_text("You have 1 of 1 free posts left today.").wait_for()
        expect(page.get_by_label("Which model writes it?")).to_have_count(0)
        expect(page.get_by_label("Long")).to_have_count(0)
        plan(page, url)
        page.get_by_role("button", name="Draft an outline").click()
        page.get_by_role("button", name="Write the post").click()
        page.get_by_text("written with shared or a backup model").wait_for()
        post = page.url

        stranger = browser.new_context().new_page()
        stranger.goto(post)
        stranger.get_by_text("There is no such post").wait_for()
        expect(stranger.get_by_role("button", name="Your posts")).to_have_count(0)
        stranger.context.close()

        page.get_by_role("link", name="New post").click()
        page.get_by_role("heading", name="No free posts left today").wait_for()
        page.get_by_label("Topic").fill("Another one")
        expect(page.get_by_role("button", name="Plan the post")).to_be_disabled()
        page.locator(".connect").get_by_label("Groq key").fill("mine")
        page.locator(".connect").get_by_role("button", name="Use it").click()
        page.get_by_label("Which model writes it?").select_option("groq:big")
        page.get_by_label("Long").check()
        expect(page.get_by_role("button", name="Plan the post")).to_be_enabled()
        page.get_by_role("button", name="Forget it").click()
        page.get_by_role("heading", name="No free posts left today").wait_for()
