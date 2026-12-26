"""The steps before any writing: the strategy, the search and the outline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Literal

from langgraph.runtime import Runtime
from langgraph.types import Command, Send, interrupt

from blog_agent import prompts
from blog_agent.graph.state import State, Tools, Update, begin, say
from blog_agent.reading import best_passages
from blog_agent.schemas import (
    MAX_QUERIES,
    MAX_SECTIONS,
    WINDOW_DAYS,
    Outline,
    OutlineAnswer,
    OutlineDraft,
    SectionPlan,
    Source,
    SourcePick,
    Strategy,
    StrategyAnswer,
    StrategyDraft,
)
from blog_agent.search import Hit, SearchError, same_page

MAX_SOURCES = 8
MIN_SOURCES = 4
KEEP_OF_A_PAGE = 5000
ENOUGH_NEWS = 4
WIDER_WINDOW = 31


def choose_strategy(state: State, runtime: Runtime[Tools]) -> Update:
    begin(runtime, "strategy", "Deciding whether this topic needs a web search")
    brief = state["brief"]
    draft = runtime.context.model.ask(
        brief,
        prompts.STRATEGY,
        prompts.the_brief(brief, state.get("notes", [])),
        StrategyDraft,
        runtime.context.check,
    )
    queries = list(dict.fromkeys(q.strip()[:400] for q in draft.queries if q.strip()))
    if draft.mode == "closed_book":
        queries = []
    elif not queries:
        queries = [brief.topic[:400]]
    strategy = Strategy(mode=draft.mode, reason=draft.reason.strip(), queries=queries[:MAX_QUERIES])
    return {"strategy": strategy}


def review_strategy(
    state: State,
) -> Command[Literal["choose_strategy", "research", "plan_outline"]]:
    answer = StrategyAnswer.model_validate(interrupt({"review": "strategy"}))
    notes = _with_note(state, answer.note)
    if answer.action == "redo":
        return Command(update={"notes": notes}, goto="choose_strategy")
    now = state["strategy"]
    mode = answer.mode or now.mode
    queries = now.queries if answer.queries is None else answer.queries
    if mode == "closed_book":
        queries = []
    elif not queries:
        queries = [state["brief"].topic[:400]]
    strategy = Strategy(mode=mode, reason=now.reason, queries=queries)
    return Command(
        update={
            "notes": notes,
            "strategy": strategy,
            "sources": [],
            "notices": [],
            "outline": None,
        },
        goto="research" if strategy.searches else "plan_outline",
    )


def research(state: State, runtime: Runtime[Tools]) -> Update:
    strategy, brief = state["strategy"], state["brief"]
    window = WINDOW_DAYS[strategy.mode]
    assert window is not None
    count = len(strategy.queries)
    begin(runtime, "research", f"Running {count} web {'search' if count == 1 else 'searches'}")

    hits, notices = _search_all(strategy.queries, window, runtime)
    if strategy.mode == "open_book" and len(hits) < ENOUGH_NEWS and not notices:
        say(runtime, "Little from the last week, so looking back a month")
        window = WIDER_WINDOW
        hits, notices = _search_all(strategy.queries, window, runtime)
        if hits:
            notices.append("The last week had few results, so the search went back a month.")

    oldest = brief.today - timedelta(days=window + 1)
    # A page without a date stays: dropping those used to leave news posts with no sources at all.
    hits = [h for h in hits if h.published is None or h.published >= oldest]
    say(runtime, f"Found {len(hits)} {'page' if len(hits) == 1 else 'pages'}")
    sources = _pick(hits, state, runtime) if hits else []
    if not sources:
        notices.append(
            "The search found nothing to use, so the post would rest on what the model remembers."
        )
    if len(sources) == 1:
        notices.append("There is only one source, so its mistakes would become the post's.")
    undated = sum(s.published is None for s in sources)
    if undated and strategy.mode == "open_book":
        are = "source has" if undated == 1 else "sources have"
        notices.append(f"{undated} {are} no date, so check that they are recent.")
    return {"sources": sources, "notices": notices}


def _search_all(
    queries: list[str], window: int, runtime: Runtime[Tools]
) -> tuple[list[Hit], list[str]]:
    """Run every search at once. Returns each page once, and what went wrong."""

    def one(query: str) -> list[Hit] | SearchError:
        try:
            return runtime.context.search.find(query, window)
        except SearchError as error:
            return error

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(one, queries))
    failures = [r for r in results if isinstance(r, SearchError)]
    found = [r for r in results if not isinstance(r, SearchError)]
    # Take the best result of every search first, then the second best, and so on.
    pages: dict[str, Hit] = {}
    for rank in range(max(map(len, found), default=0)):
        for hits in found:
            if rank < len(hits):
                pages.setdefault(same_page(hits[rank].url), hits[rank])
    notices = [
        f"{len(failures)} of {len(queries)} searches failed: {why}"
        for why in dict.fromkeys(str(f) for f in failures)
    ]
    return list(pages.values()), notices[:1]


def _pick(hits: list[Hit], state: State, runtime: Runtime[Tools]) -> list[Source]:
    """Let the model choose by number. Titles, dates and addresses stay as the search gave them."""
    chosen = hits
    if len(hits) > 3:
        say(runtime, "Choosing which pages to rely on")
        listing = "\n".join(
            f"{i}. {h.title} ({h.published or 'no date'})\n{h.url}\n{h.snippet[:240]}"
            for i, h in enumerate(hits, 1)
        )
        pick = runtime.context.model.ask(
            state["brief"],
            prompts.PICK_SOURCES.format(limit=MAX_SOURCES),
            f"{prompts.the_brief(state['brief'], state.get('notes', []))}\n\nResults:\n{listing}",
            SourcePick,
            runtime.context.check,
        )
        keep = [i for i in dict.fromkeys(pick.keep) if 1 <= i <= len(hits)]
        # Small models sometimes keep a single page, and a post should not rest on one.
        rest = [i for i in range(1, len(hits) + 1) if i not in keep]
        keep += rest[: max(0, MIN_SOURCES - len(keep))]
        chosen = [hits[i - 1] for i in keep][:MAX_SOURCES]
    return _read(chosen, state, runtime)


def _read(hits: list[Hit], state: State, runtime: Runtime[Tools]) -> list[Source]:
    """Open every page and keep the passages about the topic."""
    say(runtime, f"Reading {len(hits)} {'page' if len(hits) == 1 else 'pages'}")
    about = " ".join([state["brief"].topic, *state["strategy"].queries, *state.get("notes", [])])
    with ThreadPoolExecutor(max_workers=MAX_SOURCES) as pool:
        pages = list(pool.map(runtime.context.search.read, [h.url for h in hits]))
    unread = sum(not page for page in pages)
    if unread:
        say(runtime, f"{unread} could not be opened, so only the search result is used")
    return [
        Source(
            id=i,
            title=hit.title,
            url=hit.url,
            snippet=hit.snippet,
            text=best_passages(page, about, KEEP_OF_A_PAGE),
            published=hit.published,
        )
        for i, (hit, page) in enumerate(zip(hits, pages, strict=True), 1)
    ]


def plan_outline(state: State, runtime: Runtime[Tools]) -> Update:
    begin(runtime, "outline", "Drafting the outline")
    brief, now = state["brief"], state.get("outline")
    draft = runtime.context.model.ask(
        brief,
        prompts.outline_system(brief),
        prompts.outline_user(
            brief, state["strategy"], state.get("sources", []), state.get("notes", []), now
        ),
        OutlineDraft,
        runtime.context.check,
    )
    drafts = [s for s in draft.sections if s.title.strip()][:MAX_SECTIONS]
    # Models are poor at adding up, so scale the lengths to what was asked for.
    asked = sum(max(s.words, 40) for s in drafts)
    scale = prompts.WORDS[brief.length] / asked if asked and now is None else 1
    outline = Outline(
        title=_line(draft.title) or _line(brief.topic),
        audience=draft.audience.strip() or brief.audience,
        tone=draft.tone.strip(),
        kind="news_roundup" if state["strategy"].mode == "open_book" else draft.kind,
        sections=[
            SectionPlan(
                title=_line(s.title),
                goal=s.goal.strip()[:600],
                points=[_line(p) for p in s.points if p.strip()][:8],
                words=min(1500, max(80, round(max(s.words, 40) * scale / 10) * 10)),
                code=s.code,
            )
            for s in drafts
        ],
    )
    return {"outline": outline.numbered()}


def review_outline(
    state: State,
) -> Command[Literal["plan_outline", "review_strategy", "write_section"]]:
    answer = OutlineAnswer.model_validate(interrupt({"review": "outline"}))
    outline = (answer.outline or state["outline"] or _missing()).numbered()
    update: Update = {"notes": _with_note(state, answer.note), "outline": outline}
    if answer.action == "redo":
        return Command(update=update, goto="plan_outline")
    if answer.action == "back":
        return Command(update=update, goto="review_strategy")
    return Command(
        update={**update, "sections": {}},
        goto=writers({**state, **update}, [s.id for s in outline.sections]),  # type: ignore[typeddict-item]
    )


def writers(state: State, ids: list[int]) -> list[Send]:
    """One writer per section. They all work at the same time."""
    outline = state["outline"] or _missing()
    return [
        Send(
            "write_section",
            {
                "brief": state["brief"],
                "notes": state.get("notes", []),
                "sources": state.get("sources", []),
                "outline": outline,
                "section": section,
            },
        )
        for section in outline.sections
        if section.id in ids
    ]


def _with_note(state: State, note: str) -> list[str]:
    notes = state.get("notes", [])
    return [*notes, note] if note and note not in notes else notes


def _line(text: str) -> str:
    return " ".join(text.split()).strip("# ")[:400]


def _missing() -> Outline:
    raise RuntimeError("There is no outline yet.")
