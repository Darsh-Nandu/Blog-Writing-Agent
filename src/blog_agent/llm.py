"""Language models: which ones can be used, and how to ask them something."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Protocol, TypeVar

import groq
import httpx
import ollama
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from pydantic import BaseModel, SecretStr, ValidationError

from blog_agent.gateway import Gateway, GatewayError
from blog_agent.schemas import Brief, Provider
from blog_agent.settings import Settings

T = TypeVar("T", bound=BaseModel)

# Offered first when available. The list itself always comes from the provider.
_PREFERRED = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
_NOT_WRITERS = re.compile(r"whisper|tts|orpheus|guard|safeguard|embed|compound|vision-ocr", re.I)


class ModelError(RuntimeError):
    """The model could not be used. The message says why and what to do."""


class CutOff(Exception):
    """The model ran out of room before it finished."""


class Model(Protocol):
    """What the graph needs from a language model."""

    def ask(
        self, brief: Brief, system: str, user: str, schema: type[T], check: Callable[[], None]
    ) -> T:
        """Get an answer in the shape of ``schema``. ``check`` may raise to give up early."""

    def stream(self, brief: Brief, system: str, user: str) -> Iterator[str]: ...

    def room(self, brief: Brief) -> int | None:
        """How many tokens fit in one request, reply included. None when it is plenty."""


class ProviderStatus(BaseModel):
    id: Provider
    ready: bool
    problem: str = ""
    models: list[str] = []


class LiveModel:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def ask(
        self,
        brief: Brief,
        system: str,
        user: str,
        schema: type[T],
        check: Callable[[], None] = lambda: None,
    ) -> T:
        """Get an answer in the shape of ``schema``, with one more try if it does not fit."""
        shape = _strict(schema.model_json_schema())
        messages: list[BaseMessage] = [
            SystemMessage(
                f"{system}\n\nReply with JSON that fits this schema:\n{json.dumps(shape)}"
            ),
            HumanMessage(user),
        ]
        problem = ""
        for _ in range(2):
            reply = self._structured(brief, messages, shape, check)
            try:
                return schema.model_validate_json(_only_json(reply))
            except ValidationError as error:
                problem = "; ".join(
                    f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}" for e in error.errors()
                )
                messages = [
                    *messages,
                    HumanMessage(f"That reply did not fit the schema ({problem}). Send it again."),
                ]
        raise ModelError(
            f"{brief.model} did not answer in the expected form ({problem[:200]}). "
            "Try again, or pick a larger model."
        )

    def stream(self, brief: Brief, system: str, user: str) -> Iterator[str]:
        """Yield the reply as it is written. Raises ``CutOff`` if the model ran out of room."""
        reason = ""

        def chunks() -> Iterator[str]:
            nonlocal reason
            if brief.provider == "gateway":
                messages = _plain([SystemMessage(system), HumanMessage(user)])
                for text, why in Gateway(self.settings).stream(brief.model, messages, 0.5):
                    reason = why or reason
                    yield text
                return
            for chunk in self._chat(brief, 0.5).stream([SystemMessage(system), HumanMessage(user)]):
                about = chunk.response_metadata
                reason = about.get("done_reason") or about.get("finish_reason") or reason
                yield str(chunk.text)

        try:
            yield from without_thinking(chunks())
        except Exception as error:
            raise explain(error, brief) from error
        if reason == "length":
            raise CutOff

    def room(self, brief: Brief) -> int | None:
        return self.settings.ollama_context if brief.provider == "ollama" else None

    def _structured(
        self,
        brief: Brief,
        messages: list[BaseMessage],
        shape: dict[str, Any],
        check: Callable[[], None],
    ) -> str:
        try:
            if brief.provider == "gateway":
                gateway = Gateway(self.settings)
                return gateway.ask(brief.model, _plain(messages), shape, 0.2, check)
            chat = self._chat(brief, 0.2)
            if brief.provider == "ollama":
                # A local model can take minutes, so read as it writes and allow giving up.
                parts = []
                for chunk in chat.bind(format=shape).stream(messages):
                    check()
                    parts.append(str(chunk.text))
                return "".join(parts)
            try:
                form = {"name": "reply", "strict": True, "schema": shape}
                as_schema = chat.bind(response_format={"type": "json_schema", "json_schema": form})
                return str(as_schema.invoke(messages).text)
            except groq.BadRequestError:
                # Some models only promise valid JSON, or sometimes miss the schema.
                as_json = chat.bind(response_format={"type": "json_object"})
                return str(as_json.invoke(messages).text)
        except Exception as error:
            raise explain(error, brief) from error

    def _chat(self, brief: Brief, temperature: float) -> BaseChatModel:
        if brief.provider == "ollama":
            return ChatOllama(
                model=brief.model,
                base_url=self.settings.ollama_url,
                temperature=temperature,
                num_ctx=self.settings.ollama_context,
                reasoning=False,
            )
        key = self.settings.groq_api_key
        if key is None:
            raise ModelError("There is no Groq key. Add one, or use a local model.")
        return ChatGroq(
            model_name=brief.model,
            api_key=key,
            base_url=self.settings.groq_url,
            temperature=temperature,
            max_retries=4,
        )


def providers(settings: Settings) -> list[ProviderStatus]:
    """Ask each provider what it can run right now."""
    found = [groq_status(settings.groq_api_key, settings.groq_url), _ollama_status(settings)]
    return [gateway_status(settings), *found] if settings.gateway_url else found


def gateway_status(settings: Settings) -> ProviderStatus:
    if not settings.gateway_url:
        return ProviderStatus(id="gateway", ready=False, problem="No gateway is set.")
    try:
        names = Gateway(settings).available()
    except (httpx.HTTPError, ValueError, LookupError):
        return ProviderStatus(
            id="gateway", ready=False, problem="The gateway did not answer, or refused the key."
        )
    problem = "" if names else "The gateway has none of the chosen models."
    return ProviderStatus(id="gateway", ready=bool(names), problem=problem, models=names)


def groq_status(key: SecretStr | None, url: str) -> ProviderStatus:
    if key is None:
        return ProviderStatus(id="groq", ready=False, problem="No key yet.")
    try:
        reply = httpx.get(
            f"{url}/openai/v1/models",
            headers={"Authorization": f"Bearer {key.get_secret_value()}"},
            timeout=8,
        )
    except httpx.HTTPError:
        return ProviderStatus(id="groq", ready=False, problem="Groq could not be reached.")
    if reply.status_code == 401:
        return ProviderStatus(id="groq", ready=False, problem="Groq did not accept this key.")
    if reply.is_error:
        return ProviderStatus(
            id="groq", ready=False, problem=f"Groq answered with an error ({reply.status_code})."
        )
    names = [
        m["id"]
        for m in reply.json().get("data", [])
        if m.get("active", True) and not _NOT_WRITERS.search(m["id"])
    ]
    names.sort(key=lambda n: (_PREFERRED.index(n) if n in _PREFERRED else len(_PREFERRED), n))
    return ProviderStatus(id="groq", ready=bool(names), models=names)


def _ollama_status(settings: Settings) -> ProviderStatus:
    try:
        reply = httpx.get(f"{settings.ollama_url}/api/tags", timeout=3).raise_for_status()
    except httpx.HTTPError:
        return ProviderStatus(id="ollama", ready=False, problem="Ollama is not running.")
    names = [
        m["name"] for m in reply.json().get("models", []) if not _NOT_WRITERS.search(m["name"])
    ]
    problem = "" if names else "Ollama is running but has no models yet."
    return ProviderStatus(id="ollama", ready=bool(names), problem=problem, models=names)


def explain(error: Exception, brief: Brief) -> Exception:
    """Turn a library error into one that says what to do about it."""
    where = "Groq" if brief.provider == "groq" else "Ollama"
    match error:
        case ModelError() | CutOff():
            return error
        case GatewayError():
            text = str(error)
        case groq.AuthenticationError():
            text = "Groq did not accept the key. Check it and try again."
        case groq.RateLimitError():
            text = "Groq's rate limit was reached. Wait a minute, then try again."
        case groq.NotFoundError():
            text = f"Groq does not offer {brief.model}. Pick another model."
        case ollama.ResponseError(status_code=404):
            text = f"{brief.model} is not installed. Run: ollama pull {brief.model}"
        case ConnectionError() | httpx.ConnectError() | groq.APIConnectionError():
            text = f"{where} could not be reached. Check that it is running, then try again."
        case groq.APIStatusError() | ollama.ResponseError():
            text = f"{where} answered with an error: {str(error)[:300]}"
        case _:
            return error
    return ModelError(text)


def without_thinking(chunks: Iterable[str]) -> Iterator[str]:
    """Drop a leading <think>…</think> block, which some models put in front of their answer."""
    held, started = "", False
    for chunk in chunks:
        if started:
            if chunk:
                yield chunk
            continue
        held += chunk
        text = held.lstrip()
        if text.startswith("<think>"):
            _, closed, text = text.partition("</think>")
            if not closed:
                continue
            text = text.lstrip()
        elif "<think>".startswith(text):
            continue
        if text:
            started = True
            yield text
    if not started and not held.lstrip().startswith("<think>") and held.strip():
        yield held


def _plain(messages: list[BaseMessage]) -> list[dict[str, str]]:
    return [
        {"role": "system" if isinstance(m, SystemMessage) else "user", "content": str(m.text)}
        for m in messages
    ]


def _only_json(text: str) -> str:
    text = "".join(without_thinking([text]))
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


def _strict(node: Any) -> Any:
    """Close every object and require every field, as strict schemas ask."""
    if isinstance(node, list):
        return [_strict(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in ("properties", "$defs"):
            out[key] = {name: _strict(part) for name, part in value.items()}
        elif key not in ("title", "description"):
            out[key] = _strict(value)
    if "properties" in out:
        out |= {"additionalProperties": False, "required": list(out["properties"])}
    return out
