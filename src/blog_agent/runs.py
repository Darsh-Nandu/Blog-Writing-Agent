"""Runs: starting them, watching them, answering them, and keeping them between restarts."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from blog_agent.graph import State, Stopped, Tools, build_graph
from blog_agent.line import Line
from blog_agent.llm import Model, ModelError
from blog_agent.schemas import (
    Brief,
    FailedAnswer,
    Outline,
    OutlineAnswer,
    Post,
    Section,
    SectionPlan,
    Source,
    Strategy,
    StrategyAnswer,
)
from blog_agent.search import Search

log = logging.getLogger(__name__)

Status = Literal["working", "waiting", "done", "stopped", "error"]
Step = Literal["strategy", "research", "outline", "writing", "editing", "done"]
Review = Literal["strategy", "outline", "failed"]
Answer = StrategyAnswer | OutlineAnswer | FailedAnswer
Message = dict[str, Any]
Listener = Callable[[Message], None]

ANSWERS: dict[Review, type[Answer]] = {
    "strategy": StrategyAnswer,
    "outline": OutlineAnswer,
    "failed": FailedAnswer,
}
_STORED = (Brief, Strategy, Source, Outline, SectionPlan, Section, Post)


class RunError(RuntimeError):
    """The run cannot do that now."""


class NoSuchRun(RunError):
    """There is no run with this id."""


class LogLine(BaseModel):
    at: datetime
    text: str


class RunView(BaseModel):
    """Everything a screen needs to show a run."""

    id: str
    created: datetime
    status: Status = "working"
    step: Step = "strategy"
    review: Review | None = None
    brief: Brief
    notes: list[str] = Field(default_factory=list)
    strategy: Strategy | None = None
    sources: list[Source] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)
    outline: Outline | None = None
    sections: dict[int, Section] = Field(default_factory=dict)
    progress: float = 0
    ahead: int = Field(default=0, description="Place in the line, when it has to wait.")
    post: Post | None = None
    error: str = ""
    log: list[LogLine] = Field(default_factory=list)

    @property
    def title(self) -> str:
        return self.outline.title if self.outline else self.brief.topic


class RunSummary(BaseModel):
    id: str
    created: datetime
    status: Status
    title: str


class _Run:
    def __init__(self, view: RunView, owner: str) -> None:
        self.view = view
        self.owner = owner
        self.lock = threading.RLock()
        self.listeners: list[Listener] = []
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None


class Runs:
    """Runs each post in its own thread and keeps its state in one SQLite file."""

    def __init__(
        self,
        model: Model,
        search: Search,
        path: Path | None = None,
        max_parallel: int = 4,
        max_running: int = 0,
        show_errors: bool = True,
    ) -> None:
        """``max_running`` runs work at once, the others wait in line. 0 means no limit."""
        self._search, self._max_parallel = search, max_parallel
        self._show_errors = show_errors
        self._line = Line(max_running)
        # Which model a run gets. Public mode changes this to one that has the visitor's key.
        self.model_for: Callable[[str], Model] = lambda owner: model
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path or ":memory:", check_same_thread=False, timeout=30)
        self._db_lock = threading.RLock()
        # A second connection, because LangGraph guards its own with a different lock.
        self._checkpoints = sqlite3.connect(path or ":memory:", check_same_thread=False, timeout=30)
        saver = SqliteSaver(
            self._checkpoints,
            serde=JsonPlusSerializer(
                allowed_msgpack_modules=[(t.__module__, t.__name__) for t in _STORED]
            ),
        )
        saver.setup()
        self._graph = build_graph(saver)
        self._runs: dict[str, _Run] = {}
        self._runs_lock = threading.Lock()
        with self._db_lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS runs"
                " (id TEXT PRIMARY KEY, created TEXT NOT NULL, view TEXT NOT NULL,"
                " owner TEXT NOT NULL DEFAULT '')"
            )
            if "owner" not in [r[1] for r in self._db.execute("PRAGMA table_info(runs)")]:
                self._db.execute("ALTER TABLE runs ADD COLUMN owner TEXT NOT NULL DEFAULT ''")

    # Reading

    def list(self, owner: str = "") -> list[RunSummary]:
        with self._db_lock:
            rows = self._db.execute(
                "SELECT id FROM runs WHERE owner = ? ORDER BY created DESC", (owner,)
            )
            ids = [r[0] for r in rows]
        views = [self._get(i).view for i in ids]
        return [
            RunSummary(id=v.id, created=v.created, status=v.status, title=v.title) for v in views
        ]

    def owner(self, run_id: str) -> str:
        return self._get(run_id).owner

    @property
    def waiting(self) -> int:
        """How many runs are in line."""
        return self._line.length

    def view(self, run_id: str) -> RunView:
        run = self._get(run_id)
        with run.lock:
            return run.view.model_copy(deep=True)

    def watch(self, run_id: str, listener: Listener) -> Callable[[], None]:
        """Send the run as it is now, then every change. Returns a function that stops it."""
        run = self._get(run_id)
        with run.lock:
            listener(_whole(run.view))
            run.listeners.append(listener)

        def leave() -> None:
            with run.lock:
                if listener in run.listeners:
                    run.listeners.remove(listener)

        return leave

    # Acting

    def start(self, brief: Brief, owner: str = "") -> str:
        view = RunView(id=uuid.uuid4().hex[:12], created=datetime.now(UTC), brief=brief)
        run = _Run(view, owner)
        with self._runs_lock:
            self._runs[view.id] = run
        self._save(run)
        self._go(run, {"brief": brief, "notes": []})
        return view.id

    def answer(self, run_id: str, answer: Answer) -> None:
        run = self._get(run_id)
        with run.lock:
            review = run.view.review
            if run.view.status != "waiting" or review is None:
                raise RunError("This run is not waiting for an answer.")
            if not isinstance(answer, ANSWERS[review]):
                raise RunError("This run is waiting for a different answer.")
            run.view.review = None
            self._go(run, Command(resume=answer.model_dump()))

    def retry(self, run_id: str) -> None:
        """Carry on from the last finished step."""
        run = self._get(run_id)
        with run.lock:
            if run.view.status not in ("error", "stopped"):
                raise RunError("This run has not stopped.")
            config = _config(run_id)
            started = bool(self._graph.get_state(config).values)
            self._go(run, None if started else {"brief": run.view.brief, "notes": []})

    def stop(self, run_id: str) -> None:
        self._get(run_id).stop.set()

    def delete(self, run_id: str) -> None:
        run = self._get(run_id)
        run.stop.set()
        self.wait(run_id)
        with self._runs_lock:
            self._runs.pop(run_id, None)
        with self._db_lock, self._db:
            self._db.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        saver = self._graph.checkpointer
        assert isinstance(saver, SqliteSaver)
        saver.delete_thread(run_id)

    def tidy(self, before: datetime) -> None:
        """Delete the runs that were started before a moment."""
        with self._db_lock:
            rows = self._db.execute("SELECT id FROM runs WHERE created < ?", (before.isoformat(),))
            old = [r[0] for r in rows]
        for run_id in old:
            self.delete(run_id)

    def wait(self, run_id: str, timeout: float | None = None) -> None:
        thread = self._get(run_id).thread
        if thread:
            thread.join(timeout)

    def close(self) -> None:
        """Stop every run where it is, so it can be picked up later."""
        with self._runs_lock:
            runs = list(self._runs.values())
        for run in runs:
            run.stop.set()
        until = time.monotonic() + 3
        for run in runs:
            if run.thread:
                run.thread.join(max(0, until - time.monotonic()))

    def busy(self) -> bool:
        """Whether any run is still working, such as on a reply that cannot be cut short."""
        with self._runs_lock:
            return any(r.thread and r.thread.is_alive() for r in self._runs.values())

    # Working

    def _get(self, run_id: str) -> _Run:
        with self._runs_lock:
            if run_id in self._runs:
                return self._runs[run_id]
        with self._db_lock:
            row = self._db.execute(
                "SELECT view, owner FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            raise NoSuchRun("There is no such run.")
        view = RunView.model_validate_json(row[0])
        if view.status == "working":
            # The app closed while this run was working.
            view.status, view.ahead = "stopped", 0
        with self._runs_lock:
            return self._runs.setdefault(run_id, _Run(view, row[1]))

    def _go(self, run: _Run, given: State | Command[Any] | None) -> None:
        with run.lock:
            run.stop = threading.Event()
            run.view.status, run.view.error = "working", ""
            self._publish(run)
            run.thread = threading.Thread(
                target=self._drive, args=(run, given), name=f"run-{run.view.id}", daemon=True
            )
            run.thread.start()

    def _drive(self, run: _Run, given: State | Command[Any] | None) -> None:
        tools = Tools(self.model_for(run.owner), self._search, run.stop)
        config = _config(run.view.id) | {"max_concurrency": self._max_parallel}
        try:
            with self._line.turn(tools.check, lambda ahead: self._on_line(run, ahead)):
                self._work(run, given, tools, config)
            waiting = self._graph.get_state(config).interrupts
        except Stopped:
            self._finish(run, "stopped")
        except ModelError as error:
            log.warning("run %s: %s", run.view.id, error)
            self._finish(run, "error", error=str(error))
        except Exception as error:
            log.exception("run %s failed", run.view.id)
            detail = f": {error}" if self._show_errors else ". Try again."
            self._finish(run, "error", error=f"Something went wrong{detail}"[:600])
        else:
            if waiting:
                self._finish(run, "waiting", review=waiting[0].value["review"])
            else:
                run.view.step = "done"
                self._finish(run, "done")

    def _work(
        self, run: _Run, given: State | Command[Any] | None, tools: Tools, config: RunnableConfig
    ) -> None:
        for mode, chunk in self._graph.stream(
            given,
            config,
            context=tools,
            stream_mode=["updates", "custom"],
        ):
            assert isinstance(chunk, dict)
            if mode == "custom":
                self._on_event(run, chunk)
            else:
                self._on_update(run, chunk)

    def _on_line(self, run: _Run, ahead: int) -> None:
        with run.lock:
            run.view.ahead = ahead
            self._publish(run)

    def _on_event(self, run: _Run, event: Message) -> None:
        with run.lock:
            view = run.view
            match event["type"]:
                case "text":
                    view.sections[event["id"]].text += event["text"]
                    self._send(run, event)
                    return
                case "progress":
                    view.progress = event["done"]
                    self._send(run, event)
                    return
                case "section":
                    title = view.sections[event["id"]].title
                    view.sections[event["id"]] = Section(
                        id=event["id"], title=title, status=event["status"]
                    )
                case "step":
                    view.step, view.progress = event["step"], 0
                    view.log.append(LogLine(at=datetime.now(UTC), text=event["text"]))
                case "log":
                    view.log.append(LogLine(at=datetime.now(UTC), text=event["text"]))
            self._publish(run)

    def _on_update(self, run: _Run, chunk: dict[str, Any]) -> None:
        with run.lock:
            view = run.view
            for update in chunk.values():
                if not isinstance(update, dict):
                    continue
                for key in ("strategy", "sources", "notices", "outline", "notes", "post"):
                    if key in update:
                        setattr(view, key, update[key])
                if "sources" in update:
                    # The page text is for the writers. It would only slow the screen down.
                    view.sources = [s.model_copy(update={"text": ""}) for s in view.sources]
                if "sections" in update:
                    view.sections |= update["sections"]
                    if not update["sections"] and view.outline:
                        view.step = "writing"
                        view.sections = {
                            s.id: Section(id=s.id, title=s.title) for s in view.outline.sections
                        }
            self._publish(run)

    def _finish(
        self, run: _Run, status: Status, review: Review | None = None, error: str = ""
    ) -> None:
        with run.lock:
            run.view.status, run.view.review, run.view.error = status, review, error
            run.view.ahead = 0
            self._publish(run)

    def _publish(self, run: _Run) -> None:
        self._save(run)
        self._send(run, _whole(run.view))

    def _send(self, run: _Run, message: Message) -> None:
        for listener in list(run.listeners):
            listener(message)

    def _save(self, run: _Run) -> None:
        with self._db_lock, self._db:
            self._db.execute(
                "INSERT INTO runs (id, created, view, owner) VALUES (?, ?, ?, ?)"
                " ON CONFLICT(id) DO UPDATE SET view = excluded.view",
                (
                    run.view.id,
                    run.view.created.isoformat(),
                    run.view.model_dump_json(),
                    run.owner,
                ),
            )


def _config(run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": run_id}}


def _whole(view: RunView) -> Message:
    return {"type": "view", "view": view.model_dump(mode="json")}
