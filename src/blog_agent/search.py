"""Web search: Tavily with a key, DuckDuckGo without one."""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol
from urllib.parse import urljoin, urlsplit

import httpx
import primp
from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from blog_agent.settings import Settings

RESULTS_PER_QUERY = 6
MAX_PAGE = 300_000
MAX_REDIRECTS = 5


class SearchError(RuntimeError):
    """The search could not be made. The message says why."""


@dataclass(frozen=True)
class Hit:
    title: str
    url: str
    snippet: str
    published: date | None


class Search(Protocol):
    """What the graph needs from the web."""

    def find(self, query: str, window_days: int) -> list[Hit]:
        """Pages about ``query``, ideally from the last ``window_days`` days."""

    def read(self, url: str) -> str:
        """The text of a page, or nothing if it cannot be read."""


class LiveSearch:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def find(self, query: str, window_days: int) -> list[Hit]:
        rows = (
            self._tavily(query, window_days)
            if self.settings.tavily_api_key
            else self._duckduckgo(query, window_days)
        )
        hits = [
            Hit(
                title=" ".join(str(row.get("title") or "").split()),
                url=row["url"],
                snippet=" ".join(str(row.get("text") or "").split()),
                published=parse_date(row.get("date")),
            )
            for row in rows
            if urlsplit(str(row.get("url") or "")).scheme in ("http", "https")
        ]
        return [h for h in hits if h.title]

    def read(self, url: str) -> str:
        try:
            page = _fetch(url)
        except Exception:
            # Sites fail in every possible way. The search result itself is still usable.
            return ""
        return page[:MAX_PAGE]

    def _tavily(self, query: str, window_days: int) -> list[dict[str, Any]]:
        key = self.settings.tavily_api_key
        assert key is not None
        try:
            reply = httpx.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                json={
                    "query": query[:400],
                    # Only news results are always dated.
                    "topic": "news" if window_days <= 31 else "general",
                    "time_range": _range(window_days),
                    "max_results": RESULTS_PER_QUERY,
                    "include_published_date": True,
                },
                timeout=30,
            )
        except httpx.HTTPError as error:
            raise SearchError("Tavily could not be reached.") from error
        if reply.status_code == 401:
            raise SearchError("Tavily did not accept the key.")
        if reply.is_error:
            raise SearchError(f"Tavily answered with an error ({reply.status_code}).")
        return [
            {**r, "text": r.get("content"), "date": r.get("published_date")}
            for r in reply.json().get("results", [])
        ]

    def _duckduckgo(self, query: str, window_days: int) -> list[dict[str, Any]]:
        limit = _range(window_days)[0]
        try:
            with DDGS(timeout=15) as client:
                if window_days <= 31:
                    found = client.news(query, timelimit=limit, max_results=RESULTS_PER_QUERY)
                    return [{**r, "text": r.get("body")} for r in found]
                found = client.text(query, timelimit=limit, max_results=RESULTS_PER_QUERY)
                return [{**r, "text": r.get("body"), "url": r.get("href")} for r in found]
        except (RatelimitException, TimeoutException) as error:
            raise SearchError("DuckDuckGo is not answering right now.") from error
        except DDGSException as error:
            if "no results" in str(error).lower():
                return []
            raise SearchError("DuckDuckGo could not be searched.") from error


def _fetch(url: str) -> str:
    """The text of a page. Follows redirects itself, so that each address can be checked."""
    client = primp.Client(
        impersonate="random", impersonate_os="random", timeout=8, follow_redirects=False
    )
    for _ in range(MAX_REDIRECTS):
        if not is_public(url):
            return ""
        reply = client.get(url)
        if reply.status_code in (301, 302, 303, 307, 308):
            url = urljoin(url, reply.headers.get("location") or "")
            continue
        return str(reply.text_plain) if reply.status_code == 200 else ""
    return ""


def is_public(url: str) -> bool:
    """Whether an address is on the open web, not on this computer or the network around it."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        found = socket.getaddrinfo(parts.hostname, parts.port or 443, type=socket.SOCK_STREAM)
    except (OSError, ValueError):
        return False
    return all(ipaddress.ip_address(str(a[4][0]).split("%")[0]).is_global for a in found)


def _range(days: int) -> str:
    return "week" if days <= 7 else "month" if days <= 31 else "year"


def parse_date(value: object) -> date | None:
    """Read the date formats the search services use."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip()).date()
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(value).date()
    except (TypeError, ValueError):
        return None


def same_page(url: str) -> str:
    """A key that is equal for two addresses of the same page."""
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").removeprefix("www.")
    query = "&".join(q for q in parts.query.split("&") if q and not q.startswith("utm_"))
    return f"{host}{parts.path.rstrip('/')}" + (f"?{query}" if query else "")
