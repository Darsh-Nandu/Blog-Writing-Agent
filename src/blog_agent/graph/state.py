"""The state of a run, and what its steps can use."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event
from typing import Annotated, Any, TypedDict

from langgraph.runtime import Runtime

from blog_agent.llm import Model
from blog_agent.schemas import Brief, Outline, Post, Section, SectionPlan, Source, Strategy
from blog_agent.search import Search


class Stopped(Exception):
    """The person asked the run to stop."""


def merge_sections(old: dict[int, Section], new: dict[int, Section]) -> dict[int, Section]:
    """Collect sections written at the same time. An empty update clears them."""
    return {**old, **new} if new else {}


class State(TypedDict, total=False):
    brief: Brief
    notes: list[str]
    strategy: Strategy
    sources: list[Source]
    notices: list[str]
    outline: Outline | None
    sections: Annotated[dict[int, Section], merge_sections]
    post: Post


class SectionTask(TypedDict):
    """What one writer gets."""

    brief: Brief
    notes: list[str]
    sources: list[Source]
    outline: Outline
    section: SectionPlan


@dataclass(frozen=True)
class Tools:
    """Everything outside the graph that its steps use."""

    model: Model
    search: Search
    stop: Event = field(default_factory=Event)

    def check(self) -> None:
        if self.stop.is_set():
            raise Stopped


def begin(runtime: Runtime[Tools], step: str, text: str) -> None:
    """Announce a step to whoever is watching."""
    runtime.context.check()
    runtime.stream_writer({"type": "step", "step": step, "text": text})


def say(runtime: Runtime[Tools], text: str) -> None:
    runtime.context.check()
    runtime.stream_writer({"type": "log", "text": text})


Update = dict[str, Any]
