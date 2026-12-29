"""The steps that write: one writer per section, then a copy edit of the whole."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Literal

from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from blog_agent import markdown, prompts
from blog_agent.graph.planning import writers
from blog_agent.graph.state import SectionTask, State, Stopped, Tools, Update, begin, say
from blog_agent.llm import CutOff
from blog_agent.schemas import FailedAnswer, Outline, Post, Section, Source

FLUSH_SECONDS = 0.08


def write_section(state: SectionTask, runtime: Runtime[Tools]) -> Update:
    plan = state["section"]
    begin(runtime, "writing", f"Writing “{plan.title}”")
    runtime.stream_writer({"type": "section", "id": plan.id, "status": "writing"})
    section = Section(id=plan.id, title=plan.title)
    reply = runtime.context.model.stream(
        state["brief"],
        prompts.write_system(plan, state["sources"]),
        prompts.section_user(
            state["brief"], state["outline"], plan, state["sources"], state["notes"]
        ),
    )
    try:
        text, whole = _collect(
            reply, runtime, lambda new: {"type": "text", "id": plan.id, "text": new}
        )
        section.text = markdown.tidy_section(text, plan.title)
        section.status = "done"
        if not whole:
            section.note = f"“{plan.title}” stops early: the model ran out of room."
        if markdown.count_words(section.text) <= markdown.count_words(plan.title):
            section.status, section.note = "failed", "The model returned nothing."
    except Stopped:
        raise
    except Exception as error:
        # One failure must not throw away what the other writers are doing.
        section.status, section.note = "failed", str(error)
    return {"sections": {plan.id: section}}


def _collect(
    reply: Iterator[str], runtime: Runtime[Tools], event: Callable[[str], dict[str, object]]
) -> tuple[str, bool]:
    """Read a reply while passing it on. Returns the text and whether it is complete."""
    text, pending, sent, whole = "", "", time.monotonic(), True
    try:
        for piece in reply:
            runtime.context.check()
            text += piece
            pending += piece
            if time.monotonic() - sent >= FLUSH_SECONDS:
                runtime.stream_writer(event(pending))
                pending, sent = "", time.monotonic()
    except CutOff:
        whole = False
    if pending:
        runtime.stream_writer(event(pending))
    return text, whole


def check_sections(
    state: State,
) -> Command[Literal["write_section", "edit_post"]]:
    """Stop when a section failed, instead of leaving a hole in the post."""
    failed = [s.id for s in state["sections"].values() if s.status == "failed"]
    if not failed:
        return Command(goto="edit_post")
    answer = FailedAnswer.model_validate(interrupt({"review": "failed"}))
    if answer.action == "skip" and len(failed) < len(state["sections"]):
        return Command(goto="edit_post")
    return Command(goto=writers(state, failed))


def edit_post(state: State, runtime: Runtime[Tools]) -> Update:
    begin(runtime, "editing", "Copy-editing the whole post")
    outline = state["outline"]
    assert outline is not None
    sections = [state["sections"][s.id] for s in outline.sections if s.id in state["sections"]]
    written = [s for s in sections if s.status == "done"]
    checks = [s.note for s in written if s.note]
    checks += [
        f"“{s.title}” is missing: it could not be written." for s in sections if s not in written
    ]

    draft = "\n\n".join(s.text for s in written)
    body, problem = _copy_edit(draft, state, runtime)
    if problem:
        say(runtime, f"Kept the draft without the copy edit, because {problem}")
        checks.append(f"The sections were not copy-edited together, because {problem}.")

    sources = state.get("sources", [])
    body, cited, removed = markdown.link_sources(body, sources)
    if removed:
        links = "a link" if len(removed) == 1 else f"{len(removed)} links"
        checks.append(f"Removed {links} the search did not return: {', '.join(removed[:5])}")
    if sources and not cited:
        checks.append("The post cites none of the sources that were found.")
    if not sources:
        checks.append("Nothing here was checked against a source. Verify facts before publishing.")
    cited = [s.model_copy(update={"text": ""}) for s in cited]
    post = _assemble(outline, body, cited, checks)
    say(runtime, f"Finished: {post.words} words")
    return {"post": post}


def _copy_edit(draft: str, state: State, runtime: Runtime[Tools]) -> tuple[str, str | None]:
    """Edit the draft, and keep the result only if nothing was lost."""
    model, brief = runtime.context.model, state["brief"]
    text, code = markdown.protect(draft)
    room = model.room(brief)
    # Roughly 3.5 characters a token, once to read the post and once to write it out again.
    if room is not None and 2 * len(text) / 3.5 + 600 > room:
        return draft, f"it does not fit in what {brief.model} can read at once"
    words = markdown.count_words(text)
    seen = 0

    def progress(new: str) -> dict[str, object]:
        nonlocal seen
        seen += len(new.split())
        return {"type": "progress", "done": min(1.0, seen / max(1, words))}

    try:
        reply = model.stream(brief, prompts.edit_system(words), f"# {_title(state)}\n\n{text}")
        edited, whole = _collect(reply, runtime, progress)
    except Stopped:
        raise
    except Exception as error:
        return draft, f"the model failed ({error})"
    if not whole:
        return draft, "the model ran out of room"
    edited = markdown.unwrap(edited)
    if edited.startswith("# "):
        edited = edited.partition("\n")[2].strip()
    problem = markdown.edit_problem(text, edited)
    return (draft, problem) if problem else (markdown.put_back(edited, code), None)


def _title(state: State) -> str:
    outline = state["outline"]
    return outline.title if outline else state["brief"].topic


def _assemble(outline: Outline, body: str, cited: list[Source], checks: list[str]) -> Post:
    parts = [f"# {outline.title}", body.strip(), markdown.source_list(cited)]
    return Post(
        title=outline.title,
        markdown="\n\n".join(p for p in parts if p) + "\n",
        words=markdown.count_words(body),
        cited=cited,
        checks=checks,
    )
