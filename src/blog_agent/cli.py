"""The command line: open the app, or write a post in the terminal."""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import re
import socket
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Annotated, Literal, NoReturn

import typer
import uvicorn
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape

from blog_agent import __version__
from blog_agent.llm import providers
from blog_agent.runs import Message, Runs, RunView
from blog_agent.schemas import Brief, FailedAnswer, Length, OutlineAnswer, Provider, StrategyAnswer
from blog_agent.server import create_app, open_runs
from blog_agent.settings import Settings

app = typer.Typer(
    help="Research, outline and write blog posts, with your edits along the way.",
    invoke_without_command=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
out = Console(stderr=True, highlight=False)


@app.callback()
def main(
    context: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Show the version.")] = False,
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit
    if context.invoked_subcommand is None:
        serve()


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    allow_host: Annotated[
        list[str] | None, typer.Option(help="Another name browsers may use to reach the app.")
    ] = None,
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
) -> None:
    """Open the web app. This is also what `blog-agent` does on its own."""
    if not _is_free(host, port):
        out.print(f"[red]Port {port} is in use.[/] Pick another one, such as --port {port + 1}.")
        raise typer.Exit(1)
    url = f"http://localhost:{port}"
    settings = Settings()
    if settings.public:
        logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    runs = open_runs(settings)
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(settings, runs, frozenset(allow_host or [])),
            host=host,
            port=port,
            log_level="warning",
            timeout_graceful_shutdown=1,
            limit_concurrency=200 if settings.public else None,
            server_header=False,
        )
    )
    out.print(f"Blog Writing Agent is at [bold]{url}[/]. Press Ctrl+C to close it.")
    if open_browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    with contextlib.suppress(KeyboardInterrupt):
        server.run()
    _leave(runs, 0 if server.started else 1)


@app.command()
def write(
    topic: Annotated[str, typer.Argument(help="What the post is about.")],
    audience: Annotated[str, typer.Option(help="Who it is for.")] = "",
    length: Annotated[Length, typer.Option(help="How long it should be.")] = "standard",
    provider: Annotated[Provider | None, typer.Option(help="Where the model runs.")] = None,
    model: Annotated[str | None, typer.Option(help="Which model to use.")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="File to write.")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Accept every step.")] = False,
) -> None:
    """Write a post in the terminal."""
    settings = Settings()
    provider, model = _pick_model(settings, provider, model)
    try:
        brief = Brief(topic=topic, audience=audience, length=length, provider=provider, model=model)
    except ValidationError as error:
        first = error.errors()[0]
        raise typer.BadParameter(f"{first['loc'][0]}: {first['msg']}") from error
    out.print(f"Writing with {escape(model)} on {provider}.")
    runs = open_runs(settings)
    try:
        view = follow(runs, runs.start(brief), yes)
    finally:
        runs.close()
    if view.post is None:
        out.print(f"[red]{escape(view.error or 'The run stopped before it finished.')}[/]")
        _leave(runs, 1)
    path = output or Path(f"{slug(view.post.title)}.md")
    path.write_text(view.post.markdown, encoding="utf-8")
    for check in view.post.checks:
        out.print(f"[yellow]Check:[/] {escape(check)}")
    out.print(f"Wrote [bold]{escape(str(path))}[/] ({view.post.words} words).")


@app.command()
def models() -> None:
    """List the models you can use now."""
    for status in providers(Settings()):
        out.print(f"[bold]{status.id}[/]" + (f": {status.problem}" if status.problem else ""))
        for name in status.models:
            out.print(f"  {escape(name)}")


def follow(runs: Runs, run_id: str, yes: bool) -> RunView:
    """Print what the run does and ask at every stop, until it ends."""
    messages: queue.Queue[Message] = queue.Queue()
    leave = runs.watch(run_id, messages.put)
    printed = 0
    try:
        while True:
            message = messages.get()
            if message["type"] != "view":
                continue
            view = RunView.model_validate(message["view"])
            for line in view.log[printed:]:
                out.print(f"[dim]{line.at.astimezone():%H:%M:%S}[/] {escape(line.text)}")
            printed = len(view.log)
            if view.status == "waiting":
                runs.answer(run_id, ask(view, yes))
            elif view.status != "working":
                return view
    except KeyboardInterrupt:
        runs.stop(run_id)
        runs.wait(run_id, 10)
        return runs.view(run_id)
    finally:
        leave()


def ask(view: RunView, yes: bool) -> StrategyAnswer | OutlineAnswer | FailedAnswer:
    """Show what is waiting and read the answer."""
    if view.review == "failed":
        failed = [s for s in view.sections.values() if s.status == "failed"]
        for lost in failed:
            out.print(f"[red]“{escape(lost.title)}” failed:[/] {escape(lost.note)}")
        again: Literal["retry", "skip"] = "retry"
        if yes or (len(failed) < len(view.sections) and not typer.confirm("Try again?", err=True)):
            again = "skip"
        if yes and len(failed) == len(view.sections):
            raise typer.Exit(1)
        return FailedAnswer(action=again)
    if view.review == "strategy" and view.strategy:
        out.print(f"\n[bold]Research:[/] {escape(view.strategy.reason)}")
        for query in view.strategy.queries or ["No web search"]:
            out.print(f"  {escape(query)}")
        note = "" if yes else _note("Enter to go on, or say what to change")
        return StrategyAnswer(action="redo" if note else "approve", note=note)
    if view.outline:
        out.print(f"\n[bold]{escape(view.outline.title)}[/]")
        for section in view.outline.sections:
            out.print(f"  {section.id}. {escape(section.title)} [dim]{section.words} words[/]")
        for notice in view.notices:
            out.print(f"[yellow]Note:[/] {escape(notice)}")
    note = "" if yes else _note("Enter to write it, or say what to change")
    return OutlineAnswer(action="redo" if note else "approve", note=note)


def _leave(runs: Runs, code: int) -> NoReturn:
    """Exit. Python would wait for a busy model, but what is finished is already saved."""
    if runs.busy():
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    raise typer.Exit(code)


def _is_free(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as probe:
        # The same option the server uses, so a port that was just closed counts as free.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def _note(question: str) -> str:
    return str(typer.prompt(question, default="", show_default=False, err=True)).strip()


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60].strip("-") or "post"


def _pick_model(
    settings: Settings, provider: Provider | None, model: str | None
) -> tuple[Provider, str]:
    found = [p for p in providers(settings) if provider in (None, p.id)]
    if model:
        found.sort(key=lambda p: model not in p.models)
    for status in found:
        if status.ready:
            return status.id, model or status.models[0]
    for status in found:
        out.print(f"[red]{status.id}:[/] {status.problem}")
    out.print("Set GROQ_API_KEY, or start Ollama and pull a model.")
    raise typer.Exit(1)
