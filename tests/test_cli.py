from __future__ import annotations

import socket
from pathlib import Path

import pytest
from typer.testing import CliRunner

from blog_agent import __version__, cli
from blog_agent.llm import ProviderStatus
from blog_agent.runs import Runs
from fakes import FakeModel, FakeSearch


@pytest.fixture
def ready(monkeypatch: pytest.MonkeyPatch, model: FakeModel, search: FakeSearch) -> None:
    monkeypatch.setattr(
        cli,
        "providers",
        lambda _: [
            ProviderStatus(id="groq", ready=False, problem="No key yet."),
            ProviderStatus(id="ollama", ready=True, models=["fake"]),
        ],
    )
    monkeypatch.setattr(cli, "open_runs", lambda _: Runs(model, search))


def test_writing_without_stops(ready: None) -> None:
    result = CliRunner().invoke(cli.app, ["write", "Bloom filters", "--length", "short", "-y"])
    assert result.exit_code == 0, result.output
    text = Path("bloom-filters-in-practice.md").read_text(encoding="utf-8")
    assert text.startswith("# Bloom filters in practice")


def test_answering_in_the_terminal(ready: None, model: FakeModel) -> None:
    result = CliRunner().invoke(
        cli.app, ["write", "Bloom filters", "-o", "post.md"], input="\nMention Redis\n\n"
    )
    assert result.exit_code == 0, result.output
    assert "Mention Redis" in model.prompts("OutlineDraft")[1]
    assert Path("post.md").exists()


def test_a_section_that_keeps_failing(ready: None, model: FakeModel) -> None:
    model.writes = lambda t: "" if t == "The cost" else f"## {t}\n\n{'word ' * 40}"
    result = CliRunner().invoke(cli.app, ["write", "Bloom filters", "-y", "-o", "post.md"])
    assert result.exit_code == 0 and "“The cost” is missing" in " ".join(result.output.split())
    model.writes = lambda t: ""
    assert CliRunner().invoke(cli.app, ["write", "Bloom filters", "-y"]).exit_code == 1


def test_no_model_says_what_to_do() -> None:
    result = CliRunner().invoke(cli.app, ["write", "Bloom filters"])
    assert result.exit_code == 1
    assert "No key yet" in result.output and "Ollama is not running" in result.output


def test_version_and_models(ready: None) -> None:
    assert CliRunner().invoke(cli.app, ["--version"]).output.strip() == __version__
    assert "fake" in CliRunner().invoke(cli.app, ["models"]).output


def test_file_names() -> None:
    assert cli.slug("What\u2019s new in C++?") == "what-s-new-in-c"
    assert cli.slug("日本") == "post"


def test_a_port_in_use_is_said_plainly() -> None:
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        result = CliRunner().invoke(cli.app, ["serve", "--no-open", "--port", str(port)])
    assert result.exit_code == 1 and f"Port {port} is in use" in result.output
