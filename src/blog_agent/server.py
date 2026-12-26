"""The web app: one page and a small JSON API."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, SecretStr, ValidationError

from blog_agent import __version__
from blog_agent.llm import LiveModel, ProviderStatus, providers
from blog_agent.runs import ANSWERS, Message, NoSuchRun, RunError, Runs, RunSummary, RunView
from blog_agent.schemas import Brief, Provider
from blog_agent.search import LiveSearch
from blog_agent.settings import Settings

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class Setup(BaseModel):
    """What can be used right now. Says whether a key is set, never what it is."""

    version: str
    providers: list[ProviderStatus]
    default: Provider | None
    search: str


class Keys(BaseModel):
    groq: SecretStr | None = None
    tavily: SecretStr | None = None


def create_app(
    settings: Settings | None = None,
    runs: Runs | None = None,
    allowed_hosts: frozenset[str] = frozenset(),
) -> FastAPI:
    """Build the app. ``allowed_hosts`` adds names a browser may use to reach it."""
    settings = settings or Settings()
    runs = runs or open_runs(settings)
    hosts = LOCAL_HOSTS | allowed_hosts

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await asyncio.to_thread(runs.close)

    app = FastAPI(title="Blog Writing Agent", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def same_site_only(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Stop other websites from using this server, and its keys, through the browser."""
        host = request.headers.get("host", "")
        if _hostname(host) not in hosts:
            return JSONResponse({"detail": "Unknown host."}, status_code=403)
        origin = request.headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != host:
            return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(RunError)
    async def refused(_: Request, error: RunError) -> JSONResponse:
        status = 404 if isinstance(error, NoSuchRun) else 409
        return JSONResponse({"detail": str(error)}, status_code=status)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return files("blog_agent").joinpath("web/app.html").read_text(encoding="utf-8")

    @app.get("/api/setup")
    def setup() -> Setup:
        found = providers(settings)
        return Setup(
            version=__version__,
            providers=found,
            default=next((p.id for p in found if p.ready), None),
            search="tavily" if settings.tavily_api_key else "duckduckgo",
        )

    @app.put("/api/keys")
    def set_keys(keys: Keys) -> Setup:
        """Use a key until the app closes. It is not written to disk."""
        for name in keys.model_fields_set:
            value: SecretStr | None = getattr(keys, name)
            text = value.get_secret_value().strip() if value else ""
            setattr(settings, f"{name}_api_key", SecretStr(text) if text else None)
        return setup()

    @app.get("/api/runs")
    def list_runs() -> list[RunSummary]:
        return runs.list()

    @app.post("/api/runs", status_code=201)
    def start(brief: Brief) -> RunView:
        return runs.view(runs.start(brief))

    @app.get("/api/runs/{run_id}")
    def show(run_id: str) -> RunView:
        return runs.view(run_id)

    @app.delete("/api/runs/{run_id}", status_code=204)
    def delete(run_id: str) -> None:
        runs.delete(run_id)

    @app.post("/api/runs/{run_id}/answer", status_code=202)
    def answer(run_id: str, given: Annotated[dict[str, Any], Body()]) -> None:
        review = runs.view(run_id).review
        if review is None:
            raise RunError("This run is not waiting for an answer.")
        try:
            runs.answer(run_id, ANSWERS[review].model_validate(given))
        except ValidationError as error:
            raise HTTPException(
                422, error.errors(include_url=False, include_context=False)
            ) from error

    @app.post("/api/runs/{run_id}/retry", status_code=202)
    def retry(run_id: str) -> None:
        runs.retry(run_id)

    @app.post("/api/runs/{run_id}/stop", status_code=202)
    def stop(run_id: str) -> None:
        runs.stop(run_id)

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str) -> StreamingResponse:
        queue: asyncio.Queue[Message] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        leave = await asyncio.to_thread(runs.watch, run_id, lambda m: _hand_over(loop, queue, m))

        async def stream() -> AsyncIterator[str]:
            try:
                while True:
                    try:
                        message = await asyncio.wait_for(queue.get(), 15)
                    except TimeoutError:
                        yield ": still here\n\n"
                        continue
                    yield f"data: {json.dumps(message)}\n\n"
            finally:
                leave()

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    return app


def open_runs(settings: Settings) -> Runs:
    return Runs(
        LiveModel(settings),
        LiveSearch(settings),
        settings.home.expanduser() / "runs.db",
        settings.max_parallel,
    )


def _hand_over(
    loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[Message], message: Message
) -> None:
    if not loop.is_closed():
        loop.call_soon_threadsafe(queue.put_nowait, message)


def _hostname(host: str) -> str | None:
    try:
        return urlsplit(f"//{host}").hostname
    except ValueError:
        return None
