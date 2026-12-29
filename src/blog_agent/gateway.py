"""Any server that speaks the OpenAI chat API, with other models to fall back on."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import httpx

from blog_agent.settings import Settings

log = logging.getLogger(__name__)

PASSES = 2
PAUSE = 12.0
REST = 300.0
TIMEOUT = httpx.Timeout(30, connect=5)

# Models that lately kept someone waiting for nothing, and until when to ask others first.
_resting: dict[str, float] = {}


class GatewayError(RuntimeError):
    """No model on the gateway could answer. The message is safe to show."""


class Gateway:
    def __init__(self, settings: Settings) -> None:
        self._url = (settings.gateway_url or "").rstrip("/")
        self._models = settings.gateway_models
        key = settings.gateway_key
        self._headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}

    def available(self) -> list[str]:
        """The configured models that the gateway offers right now, or all it has."""
        reply = httpx.get(f"{self._url}/models", headers=self._headers, timeout=8)
        reply.raise_for_status()
        offered = [m["id"] for m in reply.json()["data"] if m.get("available", True)]
        return [m for m in self._models if m in offered] if self._models else offered

    def ask(
        self,
        model: str,
        messages: list[dict[str, str]],
        shape: dict[str, Any],
        temperature: float,
        check: Callable[[], None],
    ) -> str:
        """One whole reply, as JSON in the given shape where the model supports that."""
        form = {"type": "json_schema", "json_schema": {"name": "reply", "strict": True}}
        form["json_schema"]["schema"] = shape  # type: ignore[index]
        body = {"messages": messages, "temperature": temperature}
        for name in self._order(model, check):
            for response_format in (form, {"type": "json_object"}):
                asked = body | {"model": name, "response_format": response_format}
                try:
                    reply = httpx.post(
                        f"{self._url}/chat/completions",
                        json=asked,
                        headers=self._each(),
                        timeout=TIMEOUT,
                    )
                    if reply.status_code == 400 and response_format is form:
                        continue  # This model only promises valid JSON.
                    text = reply.raise_for_status().json()["choices"][0]["message"]["content"]
                except (httpx.HTTPError, ValueError, LookupError, TypeError) as error:
                    _note(name, error)
                    break
                if text:
                    return str(text)
                break
        raise GatewayError("The models are all busy right now. Wait a minute, then try again.")

    def stream(
        self, model: str, messages: list[dict[str, str]], temperature: float
    ) -> Iterator[tuple[str, str]]:
        """Yield (text, finish reason). Changes model only while nothing has been written yet."""
        body = {"messages": messages, "temperature": temperature, "stream": True}
        for name in self._order(model, lambda: None):
            started = False
            try:
                with httpx.stream(
                    "POST",
                    f"{self._url}/chat/completions",
                    json=body | {"model": name},
                    headers=self._each(),
                    timeout=TIMEOUT,
                ) as reply:
                    reply.raise_for_status()
                    for text, reason in _events(reply.iter_lines()):
                        started = started or bool(text)
                        yield text, reason
                if started:
                    return
            except (httpx.HTTPError, ValueError) as error:
                _note(name, error)
                if started:
                    raise GatewayError(
                        "The model stopped in the middle of its reply. Try again."
                    ) from error
        raise GatewayError("The models are all busy right now. Wait a minute, then try again.")

    def _order(self, model: str, check: Callable[[], None]) -> Iterator[str]:
        """The wanted model, then the others, then all of them once more after a pause."""
        now = time.monotonic()
        names = [model, *(m for m in self._models if m != model)]
        names.sort(key=lambda name: _resting.get(name, 0) > now)
        for turn in range(PASSES):
            if turn:
                until = time.monotonic() + PAUSE
                while time.monotonic() < until:
                    check()
                    time.sleep(min(0.5, PAUSE))
            for name in names:
                check()
                yield name

    def _each(self) -> dict[str, str]:
        # Some gateways tie a conversation to one provider. Every call here stands alone.
        return self._headers | {"X-Session-Id": uuid.uuid4().hex}


def _events(lines: Iterator[str]) -> Iterator[tuple[str, str]]:
    for line in lines:
        data = line.removeprefix("data:").strip()
        if not line.startswith("data:") or data == "[DONE]":
            continue
        event = json.loads(data)
        if "error" in event:
            raise ValueError("the stream ended in an error")
        for choice in event.get("choices") or []:
            text = (choice.get("delta") or {}).get("content") or ""
            yield text, choice.get("finish_reason") or ""


def _note(model: str, error: Exception) -> None:
    """Let the model rest, and log what happened. Not the reply, which can name keys."""
    _resting[model] = time.monotonic() + REST
    status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else ""
    log.warning("%s could not answer: %s %s", model, type(error).__name__, status)
