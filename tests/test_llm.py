"""The model layer against a small stand-in for the Groq and Ollama servers."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pydantic import SecretStr

from blog_agent.llm import CutOff, LiveModel, ModelError, providers, without_thinking
from blog_agent.schemas import OutlineDraft, SourcePick
from blog_agent.settings import Settings
from fakes import brief

Reply = Callable[[str, dict], tuple[int, object]]


class Server:
    """Records requests and answers them with ``reply``."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.reply: Reply = lambda path, body: (404, {})
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self) -> None:
                size = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(size) or "{}")
                outer.requests.append((self.path, body))
                status, payload = outer.reply(self.path, body)
                text = payload if isinstance(payload, str) else json.dumps(payload)
                kind = "text/event-stream" if isinstance(payload, str) else "application/json"
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(text.encode())))
                self.end_headers()
                self.wfile.write(text.encode())

            do_GET = do_POST = handle_any  # noqa: N815

            def log_message(self, *_: object) -> None: ...

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def server() -> Iterator[Server]:
    made = Server()
    yield made
    made.http.shutdown()
    made.http.server_close()


@pytest.fixture
def settings(server: Server) -> Settings:
    return Settings(groq_url=server.url, ollama_url=server.url, GROQ_API_KEY="test-key")


def groq_says(text: str) -> dict:
    message = {"role": "assistant", "content": text}
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }


def groq_streams(*texts: str, end: str = "stop") -> str:
    def chunk(delta: dict, finish: str | None = None) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        body = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m"}
        return f"data: {json.dumps(body | {'choices': [choice]})}\n\n"

    return "".join(chunk({"content": t}) for t in texts) + chunk({}, end) + "data: [DONE]\n\n"


def test_groq_gets_a_strict_schema(server: Server, settings: Settings) -> None:
    server.reply = lambda path, body: (200, groq_says('{"keep": [2, 1]}'))
    pick = LiveModel(settings).ask(brief(provider="groq"), "s", "u", SourcePick)
    assert pick.keep == [2, 1]
    form = server.requests[0][1]["response_format"]["json_schema"]
    assert form["strict"] is True and form["schema"]["additionalProperties"] is False


def test_every_object_in_a_schema_is_closed(server: Server, settings: Settings) -> None:
    server.reply = lambda path, body: (200, groq_says("{}"))
    with pytest.raises(ModelError):
        LiveModel(settings).ask(brief(provider="groq"), "s", "u", OutlineDraft)
    shape = server.requests[0][1]["response_format"]["json_schema"]["schema"]
    section = shape["$defs"]["SectionDraft"]
    assert section["required"] == ["title", "goal", "points", "words", "code"]
    assert section["properties"]["title"] == {"type": "string"}
    assert section["additionalProperties"] is False and shape["additionalProperties"] is False


def test_a_groq_model_without_schemas_falls_back_to_json(
    server: Server, settings: Settings
) -> None:
    def reply(path: str, body: dict) -> tuple[int, object]:
        if body["response_format"]["type"] == "json_schema":
            return 400, {"error": {"message": "This model does not support json_schema"}}
        return 200, groq_says('Sure!\n```json\n{"keep": [1]}\n```')

    server.reply = reply
    assert LiveModel(settings).ask(brief(provider="groq"), "s", "u", SourcePick).keep == [1]


def test_a_reply_that_does_not_fit_is_asked_for_again(server: Server, settings: Settings) -> None:
    replies = iter(['{"keep": "all"}', '{"keep": [3]}'])
    server.reply = lambda path, body: (200, groq_says(next(replies)))
    assert LiveModel(settings).ask(brief(provider="groq"), "s", "u", SourcePick).keep == [3]
    assert "did not fit" in server.requests[1][1]["messages"][-1]["content"]


def test_ollama_gets_the_schema_and_a_large_enough_context(
    server: Server, settings: Settings
) -> None:
    message = {"role": "assistant", "content": '{"keep": [1]}'}
    done = {"model": "m", "message": message, "done": True, "done_reason": "stop"}
    server.reply = lambda path, body: (200, done)
    assert LiveModel(settings).ask(brief(), "s", "u", SourcePick).keep == [1]
    sent = server.requests[0][1]
    assert sent["format"]["required"] == ["keep"]
    assert sent["options"]["num_ctx"] == 8192 and sent["think"] is False


def test_a_local_model_can_be_stopped_partway(server: Server, settings: Settings) -> None:
    parts = [{"message": {"role": "assistant", "content": c}, "done": False} for c in "{}{}"]
    server.reply = lambda path, body: (200, "\n".join(map(json.dumps, parts)))
    checks = iter([None, None])

    def check() -> None:
        if next(checks, "stop"):
            raise InterruptedError

    with pytest.raises(InterruptedError):
        LiveModel(settings).ask(brief(), "s", "u", SourcePick, check)
    assert len(server.requests) == 1


def test_streaming_and_running_out_of_room(server: Server, settings: Settings) -> None:
    model = LiveModel(settings)
    server.reply = lambda path, body: (200, groq_streams("<think>hm", "</think>", "One ", "two"))
    assert "".join(model.stream(brief(provider="groq"), "s", "u")) == "One two"
    server.reply = lambda path, body: (200, groq_streams("One", end="length"))
    reply = model.stream(brief(provider="groq"), "s", "u")
    assert next(reply) == "One"
    with pytest.raises(CutOff):
        next(reply)


@pytest.mark.parametrize(
    ("status", "says"), [(401, "did not accept the key"), (404, "does not offer fake")]
)
def test_groq_errors_say_what_to_do(
    server: Server, settings: Settings, status: int, says: str
) -> None:
    server.reply = lambda path, body: (status, {"error": {"message": "no"}})
    with pytest.raises(ModelError, match=says):
        list(LiveModel(settings).stream(brief(provider="groq"), "s", "u"))


def test_ollama_errors_say_what_to_do(server: Server, settings: Settings) -> None:
    server.reply = lambda path, body: (404, {"error": "model not found"})
    with pytest.raises(ModelError, match="ollama pull fake"):
        list(LiveModel(settings).stream(brief(), "s", "u"))
    settings.ollama_url = "http://127.0.0.1:9"
    with pytest.raises(ModelError, match="Ollama could not be reached"):
        list(LiveModel(settings).stream(brief(), "s", "u"))


def test_no_key_says_so() -> None:
    with pytest.raises(ModelError, match="no Groq key"):
        list(LiveModel(Settings()).stream(brief(provider="groq"), "s", "u"))


def test_models_come_from_the_provider(server: Server, settings: Settings) -> None:
    names = ["zeta-writer", "whisper-large-v3", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]

    def reply(path: str, body: dict) -> tuple[int, object]:
        if path == "/api/tags":
            return 200, {"models": [{"name": "qwen3.5:4b"}, {"name": "nomic-embed-text"}]}
        off = {"id": "gone", "active": False}
        return 200, {"data": [{"id": n, "active": True} for n in names] + [off]}

    server.reply = reply
    groq, ollama = providers(settings)
    assert groq.models == ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "zeta-writer"]
    assert ollama.models == ["qwen3.5:4b"]
    server.reply = lambda path, body: (401, {})
    groq, ollama = providers(settings)
    assert groq.problem == "Groq did not accept this key." and not ollama.ready
    settings.groq_api_key = None
    assert providers(settings)[0].problem == "No key yet."


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["<thi", "nk>a", "b</thi", "nk>\n\nc", "d"], "cd"),
        (["a <think>", "b"], "a <think>b"),
        (["<", "b>x"], "<b>x"),
        (["<think>never ends"], ""),
        (["<"], "<"),
    ],
)
def test_thinking_is_left_out(chunks: list[str], expected: str) -> None:
    assert "".join(without_thinking(chunks)) == expected


def test_a_key_is_never_printed() -> None:
    assert "secret" not in repr(Settings(GROQ_API_KEY=SecretStr("secret")))
