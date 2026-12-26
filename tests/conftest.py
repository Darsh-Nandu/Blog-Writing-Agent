from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from blog_agent.runs import Runs, RunView
from fakes import FakeModel, FakeSearch


@pytest.fixture(autouse=True)
def no_real_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the tests away from the keys and runs of whoever runs them."""
    for name in ("GROQ_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BLOG_AGENT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BLOG_AGENT_OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def search() -> FakeSearch:
    return FakeSearch()


@pytest.fixture
def runs(model: FakeModel, search: FakeSearch, tmp_path: Path) -> Iterator[Runs]:
    made = Runs(model, search, tmp_path / "runs.db")
    yield made
    made.close()


@pytest.fixture
def settle(runs: Runs) -> Callable[[str], RunView]:
    """Wait until a run needs something or ends, and return it."""

    def wait(run_id: str) -> RunView:
        runs.wait(run_id, 10)
        view = runs.view(run_id)
        assert view.status != "working", "the run did not settle"
        return view

    return wait
