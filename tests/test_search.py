from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import httpx
import pytest
from ddgs.exceptions import DDGSException, RatelimitException

from blog_agent import search
from blog_agent.search import LiveSearch, SearchError, is_public, parse_date, same_page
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
    pages = {
        "https://1.1.1.1/a": SimpleNamespace(status_code=200, text_plain="The page"),
        "https://1.1.1.1/moved": SimpleNamespace(status_code=301, headers={"location": "/a"}),
        "https://1.1.1.1/trap": SimpleNamespace(
            status_code=302, headers={"location": "http://169.254.169.254/keys"}
        ),
        "http://169.254.169.254/keys": SimpleNamespace(status_code=200, text_plain="secret"),
        "https://1.1.1.1/round": SimpleNamespace(status_code=302, headers={"location": "/round"}),
        "https://1.1.1.1/gone": SimpleNamespace(status_code=404, text_plain="Not here"),
    }
    # An address that is not listed raises, as a broken connection does.
    client = SimpleNamespace(get=pages.__getitem__)
    monkeypatch.setattr(search.primp, "Client", lambda **_: client)
    read = LiveSearch(Settings()).read
    assert read("https://1.1.1.1/a") == read("https://1.1.1.1/moved") == "The page"
    for bad in ("trap", "round", "gone", "unlisted"):
        assert read(f"https://1.1.1.1/{bad}") == ""


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:3001/v1",
        "http://localhost/",
        "http://10.0.0.1",
        "http://172.17.0.2:3001",
        "http://[::1]/",
        "http://169.254.169.254/opc/v2/",
        "http://[::ffff:127.0.0.1]/",
        "file:///etc/passwd",
        "http://",
        "http://no-such-name.invalid/",
    ],
)
def test_private_addresses_are_not_read(url: str) -> None:
    assert not is_public(url)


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
