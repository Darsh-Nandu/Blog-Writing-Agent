"""A model and a search that answer from a script, so tests need no network."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from datetime import date, timedelta
from typing import Any

from blog_agent.schemas import (
    Brief,
    OutlineDraft,
    SectionDraft,
    SourcePick,
    StrategyDraft,
)
from blog_agent.search import Hit

TODAY = date(2026, 6, 15)


def brief(**changes: Any) -> Brief:
    given = {
        "topic": "How a Bloom filter works",
        "length": "short",
        "provider": "ollama",
        "model": "fake",
        "today": TODAY,
    }
    return Brief.model_validate(given | changes)


def outline_draft(*titles: str) -> OutlineDraft:
    return OutlineDraft(
        title="Bloom filters in practice",
        audience="Developers",
        tone="Plain",
        kind="explainer",
        sections=[
            SectionDraft(title=t, goal=f"Know {t}", points=["one", "two"], words=100, code=False)
            for t in titles or ("The idea", "The cost", "The catch")
        ],
    )


class FakeModel:
    """Answers by schema. ``writes`` gives a section's text from the prompt it was sent."""

    def __init__(self, mode: str = "closed_book") -> None:
        self.strategy = StrategyDraft(
            mode=mode, reason="It is settled.", queries=["bloom filter", "bloom filter cost"]
        )
        self.outline = outline_draft()
        self.pick = SourcePick(keep=[1, 2, 3])
        self.writes: Callable[[str], str] = lambda title: f"## {title}\n\n{'word ' * 40}[S1]"
        self.edits: Callable[[str], str] = lambda text: text
        self.thinks: Callable[[str], object] = lambda schema: None
        self.tokens: int | None = None
        self.asked: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    def ask(
        self, brief: Brief, system: str, user: str, schema: type, check: Callable[[], None]
    ) -> Any:
        with self.lock:
            self.asked.append((schema.__name__, user))
        self.thinks(schema.__name__)
        check()
        return {
            "StrategyDraft": self.strategy,
            "OutlineDraft": self.outline,
            "SourcePick": self.pick,
        }[schema.__name__]

    def stream(self, brief: Brief, system: str, user: str) -> Iterator[str]:
        editing = system.startswith("You are a copy editor")
        with self.lock:
            self.asked.append(("edit" if editing else "write", user))
        if editing:
            text = self.edits(user)
        else:
            text = self.writes(user.split("Your section: ")[1].split("\n")[0])
        for i in range(0, len(text), 40):
            yield text[i : i + 40]

    def room(self, brief: Brief) -> int | None:
        return self.tokens

    def prompts(self, kind: str) -> list[str]:
        return [user for name, user in self.asked if name == kind]


class FakeSearch:
    def __init__(self, hits: list[Hit] | None = None) -> None:
        self.hits = [hit(1), hit(2), hit(3), hit(4)] if hits is None else hits
        self.windows: list[int] = []
        self.pages: dict[str, str] = {}

    def read(self, url: str) -> str:
        return self.pages.get(url, "")

    def find(self, query: str, window_days: int) -> list[Hit]:
        self.windows.append(window_days)
        return self.hits


def hit(n: int, age: int | None = 1) -> Hit:
    published = None if age is None else TODAY - timedelta(days=age)
    return Hit(f"Page {n}", f"https://example.com/{n}", f"What page {n} says", published)
