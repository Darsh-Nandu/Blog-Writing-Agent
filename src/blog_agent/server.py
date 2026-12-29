"""The web app: one page and a small JSON API."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import Body, Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, SecretStr, ValidationError

from blog_agent import __version__
from blog_agent.llm import LiveModel, ProviderStatus, providers
from blog_agent.public import Allowance, LimitReached, Public
from blog_agent.runs import ANSWERS, Message, NoSuchRun, RunError, Runs, RunSummary, RunView
from blog_agent.schemas import Brief, OutlineAnswer, Provider
from blog_agent.search import LiveSearch
from blog_agent.settings import Settings

log = logging.getLogger(__name__)

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
COOKIE = "visitor"
HEADERS = {
    # The page is one file that only talks to its own server.
    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; font-src data:; img-src data:; connect-src 'self'; "
    "form-action 'none'; base-uri 'none'; frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


class Setup(BaseModel):
    """What can be used right now. Says whether a key is set, never what it is."""

    version: str
    providers: list[ProviderStatus]
    default: Provider | None
    search: str
    public: Allowance | None = None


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
    public = Public(settings, _store(settings, "limits.db")) if settings.public else None
    if public:
        runs.model_for = lambda owner: LiveModel(public.settings_for(owner))
    hosts = LOCAL_HOSTS | allowed_hosts

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        cleaner = asyncio.create_task(tidy()) if public else None
        yield
        if cleaner:
            cleaner.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cleaner
        await asyncio.to_thread(runs.close)

    async def tidy() -> None:
        """Every hour, delete what visitors were told would be deleted."""
        assert public
        while True:
            before = datetime.now(UTC) - timedelta(days=settings.public_keep_days)
            try:
                await asyncio.to_thread(runs.tidy, before)
                await asyncio.to_thread(public.tidy)
            except Exception:
                log.exception("old posts could not be deleted")
            await asyncio.sleep(3600)

    app = FastAPI(
        title="Blog Writing Agent",
        version=__version__,
        lifespan=lifespan,
        openapi_url=None if public else "/openapi.json",
    )

    def owner(request: Request) -> str:
        """Who is asking. Without public mode there is one person, and no name is needed."""
        return public.owner(request.cookies.get(COOKIE, "")) if public else ""

    def mine(run_id: str, request: Request) -> None:
        """Let only the owner of a run reach it."""
        if runs.owner(run_id) != owner(request):
            raise NoSuchRun("There is no such run.")

    only_mine = [Depends(mine)]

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
        response = await call_next(request)
        response.headers.update(HEADERS)
        if public and COOKIE not in request.cookies and request.url.path == "/":
            response.set_cookie(
                COOKIE,
                secrets.token_urlsafe(32),
                max_age=180 * 24 * 3600,
                httponly=True,
                secure=request.url.scheme == "https",
                samesite="lax",
            )
        return response

    @app.exception_handler(RunError)
    async def refused(_: Request, error: RunError) -> JSONResponse:
        status = {NoSuchRun: 404, LimitReached: 429}.get(type(error), 409)
        return JSONResponse({"detail": str(error)}, status_code=status)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return files("blog_agent").joinpath("web/app.html").read_text(encoding="utf-8")

    @app.get("/api/setup")
    def setup(request: Request) -> Setup:
        who = owner(request)
        found = public.providers(who) if public else providers(settings)
        return Setup(
            version=__version__,
            providers=found,
            default=next((p.id for p in found if p.ready), None),
            search="tavily" if settings.tavily_api_key else "duckduckgo",
            public=public.allowance(who, _address(request)) if public else None,
        )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        runs.list("health")
        return {"status": "ok", "version": __version__}

    @app.put("/api/keys")
    def set_keys(keys: Keys, request: Request) -> Setup:
        """Use a key until the app closes. It is not written to disk."""
        if public:
            _needs_cookie(request)
            public.use_key(owner(request), keys.groq)
            return setup(request)
        for name in keys.model_fields_set:
            value: SecretStr | None = getattr(keys, name)
            text = value.get_secret_value().strip() if value else ""
            setattr(settings, f"{name}_api_key", SecretStr(text) if text else None)
        return setup(request)

    @app.get("/api/runs")
    def list_runs(request: Request) -> list[RunSummary]:
        return runs.list(owner(request))

    @app.post("/api/runs", status_code=201)
    def start(brief: Brief, request: Request) -> RunView:
        who = owner(request)
        if public:
            _needs_cookie(request)
            busy = any(r.status == "working" for r in runs.list(who))
            brief = public.admit(brief, who, _address(request), busy, runs.waiting)
        return runs.view(runs.start(brief, who))

    @app.get("/api/runs/{run_id}", dependencies=only_mine)
    def show(run_id: str) -> RunView:
        return runs.view(run_id)

    @app.delete("/api/runs/{run_id}", status_code=204, dependencies=only_mine)
    def delete(run_id: str) -> None:
        runs.delete(run_id)

    @app.post("/api/runs/{run_id}/answer", status_code=202, dependencies=only_mine)
    def answer(run_id: str, given: Annotated[dict[str, Any], Body()], request: Request) -> None:
        view = runs.view(run_id)
        review = view.review
        if review is None:
            raise RunError("This run is not waiting for an answer.")
        try:
            reply = ANSWERS[review].model_validate(given)
        except ValidationError as error:
            raise HTTPException(
                422, error.errors(include_url=False, include_context=False)
            ) from error
        if public:
            if isinstance(reply, OutlineAnswer):
                public.check_outline(view.brief, reply)
            if reply.action not in ("approve", "skip"):
                public.change(run_id, owner(request))
        runs.answer(run_id, reply)

    @app.post("/api/runs/{run_id}/retry", status_code=202, dependencies=only_mine)
    def retry(run_id: str, request: Request) -> None:
        if public:
            public.change(run_id, owner(request))
        runs.retry(run_id)

    @app.post("/api/runs/{run_id}/stop", status_code=202, dependencies=only_mine)
    def stop(run_id: str) -> None:
        runs.stop(run_id)

    @app.get("/api/runs/{run_id}/events", dependencies=only_mine)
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
        _store(settings, "runs.db"),
        settings.max_parallel,
        max_running=settings.public_running if settings.public else 0,
        show_errors=not settings.public,
    )


def _store(settings: Settings, name: str) -> Path:
    home = settings.home.expanduser()
    home.mkdir(parents=True, exist_ok=True)
    return home / name


def _address(request: Request) -> str:
    return request.client.host if request.client else ""


def _needs_cookie(request: Request) -> None:
    if COOKIE not in request.cookies:
        raise RunError("Your posts are kept private with a cookie. Allow it, then reload the page.")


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
