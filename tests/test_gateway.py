"""The gateway client against a small stand-in for an OpenAI-style server."""

from __future__ import annotations

import pytest

from blog_agent import gateway
from blog_agent.llm import CutOff, LiveModel, ModelError, providers
from blog_agent.schemas import SourcePick
from blog_agent.settings import Settings
from fakes import brief
from test_llm import Server, groq_says, groq_streams, server

__all__ = ["server"]


@pytest.fixture
def model(server: Server, monkeypatch: pytest.MonkeyPatch) -> LiveModel:
    monkeypatch.setattr(gateway, "PAUSE", 0)
    monkeypatch.setattr(gateway, "_resting", {})
    monkeypatch.setenv("BLOG_AGENT_GATEWAY_URL", f"{server.url}/v1/")
    monkeypatch.setenv("BLOG_AGENT_GATEWAY_KEY", "secret")
    monkeypatch.setenv("BLOG_AGENT_GATEWAY_MODELS", "first, second")
    return LiveModel(Settings())


BRIEF = brief(provider="gateway", model="first")


def asked(server: Server) -> list[str]:
    return [body["model"] for _, body in server.requests]


def test_an_answer_in_shape(server: Server, model: LiveModel) -> None:
    server.reply = lambda path, body: (200, groq_says('{"keep": [2]}'))
    assert model.ask(BRIEF, "s", "u", SourcePick).keep == [2]
    path, body = server.requests[0]
    assert path == "/v1/chat/completions"
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["keep"]
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_a_busy_model_is_replaced(server: Server, model: LiveModel) -> None:
    def reply(path: str, body: dict) -> tuple[int, object]:
        if body["model"] == "first":
            return 429, {"error": {"message": "key1 is limited"}}
        return 200, groq_streams("a", "b") if body.get("stream") else groq_says('{"keep": []}')

    server.reply = reply
    assert model.ask(BRIEF, "s", "u", SourcePick).keep == []
    assert list(model.stream(BRIEF, "s", "u")) == ["a", "b"]
    # The second time it starts with the one that answered.
    assert asked(server) == ["first", "second", "second"]


def test_a_model_without_schemas_gets_plain_json(server: Server, model: LiveModel) -> None:
    def reply(path: str, body: dict) -> tuple[int, object]:
        plain = body["response_format"]["type"] == "json_object"
        return (200, groq_says('{"keep": [1]}')) if plain else (400, {})

    server.reply = reply
    assert model.ask(BRIEF, "s", "u", SourcePick).keep == [1]
    assert asked(server) == ["first", "first"]


@pytest.mark.parametrize("answer", [(429, {"error": "key1 of someone@example.com"}), (200, {})])
def test_when_nothing_answers(server: Server, model: LiveModel, answer: tuple) -> None:
    server.reply = lambda path, body: answer
    with pytest.raises(ModelError, match="all busy") as error:
        model.ask(BRIEF, "s", "u", SourcePick)
    assert "key1" not in str(error.value)
    assert asked(server) == ["first", "second"] * 2
    server.reply = lambda path, body: (200, "data: [DONE]\n\n")
    with pytest.raises(ModelError, match="all busy"):
        list(model.stream(BRIEF, "s", "u"))


def test_a_reply_that_breaks_off(server: Server, model: LiveModel) -> None:
    broken = groq_streams("half").replace("data: [DONE]", 'data: {"error": {"message": "gone"}}')
    assert "gone" in broken
    server.reply = lambda path, body: (200, broken)
    with pytest.raises(ModelError, match="in the middle"):
        list(model.stream(BRIEF, "s", "u"))
    assert asked(server) == ["first"]
    server.reply = lambda path, body: (200, groq_streams("half", end="length"))
    with pytest.raises(CutOff):
        list(model.stream(BRIEF, "s", "u"))


def test_which_models_it_offers(server: Server, model: LiveModel) -> None:
    listed = {"data": [{"id": "second"}, {"id": "first", "available": False}, {"id": "other"}]}
    server.reply = lambda path, body: (200, listed)
    assert providers(model.settings)[0].models == ["second"]
    server.reply = lambda path, body: (401, {})
    assert "refused" in providers(model.settings)[0].problem
    model.settings.gateway_url = None
    assert [p.id for p in providers(model.settings)] == ["groq", "ollama"]
