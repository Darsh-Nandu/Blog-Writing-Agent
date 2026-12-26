from __future__ import annotations

from datetime import date

import httpx
import pytest
from ddgs.exceptions import DDGSException, RatelimitException

from blog_agent import search
from blog_agent.search import LiveSearch, SearchError, parse_date, same_page
from blog_agent.settings import Settings


@pytest.fixture
def tavily(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Answers for Tavily, and what it was sent."""
    talk: dict = {"status": 200, "results": []}

    def post(url: str, **sent: object) -> httpx.Response:
        talk["sent"] = sent
        return httpx.Response(talk["status"], json={"results": talk["results"]})

    monkeypatch.setattr(search.httpx, "post", post)
    return talk


def test_tavily_news_is_dated(tavily: dict) -> None:
    tavily["results"] = [
        {
            "title": " A  release ",
            "url": "https://a.com",
            "content": "Out\nnow",
            "published_date": "Tue, 09 Jun 2026 08:00:00 GMT",
        },
        {"title": "Bad", "url": "javascript:alert(1)", "content": ""},
        {"title": "", "url": "https://b.com", "content": ""},
    ]
    hits = LiveSearch(Settings(TAVILY_API_KEY="k")).find("release", 7)
    assert [(h.title, h.snippet, h.published) for h in hits] == [
        ("A release", "Out now", date(2026, 6, 9))
    ]
    sent = tavily["sent"]
    assert sent["headers"] == {"Authorization": "Bearer k"}
    assert sent["json"]["topic"] == "news" and sent["json"]["time_range"] == "week"


@pytest.mark.parametrize(("status", "says"), [(401, "did not accept"), (500, "an error")])
def test_tavily_errors(tavily: dict, status: int, says: str) -> None:
    tavily["status"] = status
    with pytest.raises(SearchError, match=says):
        LiveSearch(Settings(TAVILY_API_KEY="k")).find("x", 365)


class FakeDuck:
    asked: tuple = ()
    fails: Exception | None = None

    def __init__(self, timeout: int) -> None: ...
    def __enter__(self) -> FakeDuck:
        return self

    def __exit__(self, *_: object) -> None: ...

    def news(self, query: str, timelimit: str, max_results: int) -> list[dict]:
        FakeDuck.asked = ("news", timelimit)
        if FakeDuck.fails:
            raise FakeDuck.fails
        return [{"title": "N", "url": "https://n.com", "body": "b", "date": "2026-06-10T01:02:03"}]

    def extract(self, url: str, fmt: str) -> dict:
        if FakeDuck.fails:
            raise FakeDuck.fails
        return {"url": url, "content": "The page"}

    def text(self, query: str, timelimit: str, max_results: int) -> list[dict]:
        FakeDuck.asked = ("text", timelimit)
        return [{"title": "T", "href": "https://t.com", "body": "b"}]


def test_duckduckgo_is_used_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search, "DDGS", FakeDuck)
    find = LiveSearch(Settings()).find
    assert find("x", 7)[0].published == date(2026, 6, 10) and FakeDuck.asked == ("news", "w")
    assert find("x", 365)[0].url == "https://t.com" and FakeDuck.asked == ("text", "y")
    monkeypatch.setattr(FakeDuck, "fails", DDGSException("No results found."))
    assert find("x", 31) == []
    for error in (RatelimitException("slow down"), DDGSException("broken")):
        monkeypatch.setattr(FakeDuck, "fails", error)
        with pytest.raises(SearchError):
            find("x", 7)


def test_reading_a_page(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search, "DDGS", FakeDuck)
    monkeypatch.setattr(FakeDuck, "fails", None)
    assert LiveSearch(Settings()).read("https://a.com") == "The page"
    monkeypatch.setattr(FakeDuck, "fails", OSError("no route"))
    assert LiveSearch(Settings()).read("https://a.com") == ""


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("2026-06-10", date(2026, 6, 10)),
        ("2026-06-10T10:00:00Z", date(2026, 6, 10)),
        ("Wed, 10 Jun 2026 10:00:00 GMT", date(2026, 6, 10)),
        ("last week", None),
        ("", None),
        (None, None),
    ],
)
def test_dates(given: object, expected: date | None) -> None:
    assert parse_date(given) == expected


def test_same_page() -> None:
    assert same_page("https://www.a.com/x/?utm_source=b") == same_page("http://a.com/x")
    assert same_page("https://a.com/x?id=1") != same_page("https://a.com/x?id=2")
