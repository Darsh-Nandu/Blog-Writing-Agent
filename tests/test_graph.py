"""The whole agent, from a brief to a post, with a scripted model."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from blog_agent.llm import CutOff, ModelError
from blog_agent.runs import NoSuchRun, RunError, Runs, RunView
from blog_agent.schemas import (
    FailedAnswer,
    OutlineAnswer,
    SectionPlan,
    StrategyAnswer,
)
from blog_agent.search import SearchError
from fakes import FakeModel, FakeSearch, brief, hit, outline_draft

Settle = Callable[[str], RunView]


def to_outline(runs: Runs, settle: Settle, answer: StrategyAnswer | None = None) -> RunView:
    run_id = runs.start(brief())
    assert settle(run_id).review == "strategy"
    runs.answer(run_id, answer or StrategyAnswer())
    return settle(run_id)


def to_post(runs: Runs, settle: Settle) -> RunView:
    view = to_outline(runs, settle)
    assert view.review == "outline"
    runs.answer(view.id, OutlineAnswer())
    return settle(view.id)


def test_a_settled_topic_is_written_without_a_search(
    runs: Runs, settle: Settle, model: FakeModel, search: FakeSearch
) -> None:
    view = to_post(runs, settle)
    assert view.status == "done" and view.post
    assert search.windows == [] and view.strategy and view.strategy.queries == []
    titles = [line for line in view.post.markdown.splitlines() if line.startswith("#")]
    assert titles == ["# Bloom filters in practice", "## The idea", "## The cost", "## The catch"]
    assert "[S1]" not in view.post.markdown, "a citation without a source must not survive"
    assert any("Nothing here was checked" in c for c in view.post.checks)


def test_sources_are_searched_chosen_and_linked(
    runs: Runs, settle: Settle, model: FakeModel, search: FakeSearch
) -> None:
    model.strategy.mode = "hybrid"
    model.pick.keep = [3, 99, 3, 1]
    model.writes = lambda t: f"## {t}\n\n{'word ' * 40}[S2] and https://made-up.example/x here."
    view = to_post(runs, settle)
    assert [s.title for s in view.sources] == ["Page 3", "Page 1", "Page 2", "Page 4"]
    assert view.post
    assert "[[1]](https://example.com/1)" in view.post.markdown
    assert "made-up.example" not in view.post.markdown
    assert view.post.markdown.rstrip().endswith("1. [Page 1](https://example.com/1), 14 June 2026")
    assert any("made-up.example" in c for c in view.post.checks)
    assert "What page 1 says" in model.prompts("write")[0], "writers must see what a source says"


def test_edited_searches_and_notes_are_used(
    runs: Runs, settle: Settle, model: FakeModel, search: FakeSearch
) -> None:
    asked: list[str] = []
    find = search.find
    search.find = lambda q, w: asked.append(q) or find(q, w)
    view = to_outline(
        runs, settle, StrategyAnswer(mode="hybrid", queries=["my own search"], note="For beginners")
    )
    assert asked == ["my own search"]
    assert "For beginners" in model.prompts("OutlineDraft")[0]
    runs.answer(view.id, OutlineAnswer(note="Mention Redis"))
    settle(view.id)
    for prompt in model.prompts("write"):
        assert "For beginners" in prompt and "Mention Redis" in prompt


def test_asking_for_another_strategy(runs: Runs, settle: Settle, model: FakeModel) -> None:
    run_id = runs.start(brief())
    settle(run_id)
    runs.answer(run_id, StrategyAnswer(action="redo", note="Look at 2026 papers"))
    assert settle(run_id).review == "strategy"
    assert "Look at 2026 papers" in model.prompts("StrategyDraft")[1]


def test_an_edited_outline_is_what_gets_written(
    runs: Runs, settle: Settle, model: FakeModel
) -> None:
    view = to_outline(runs, settle)
    assert view.outline
    first, second, _ = view.outline.sections
    mine = view.outline.model_copy(
        update={
            "title": "My title",
            "sections": [second, SectionPlan(title="Added by me", points=["this"]), first],
        }
    )
    runs.answer(view.id, OutlineAnswer(outline=mine))
    view = settle(view.id)
    assert view.post and view.post.markdown.startswith("# My title\n\n## The cost\n")
    assert [s.title for s in view.sections.values()] == ["The cost", "Added by me", "The idea"]


def test_redoing_the_outline_keeps_the_edits_made_so_far(
    runs: Runs, settle: Settle, model: FakeModel
) -> None:
    view = to_outline(runs, settle)
    assert view.outline
    mine = view.outline.model_copy(update={"title": "My title"})
    model.outline = outline_draft("Only one")
    runs.answer(view.id, OutlineAnswer(action="redo", outline=mine, note="Make it shorter"))
    view = settle(view.id)
    prompt = model.prompts("OutlineDraft")[1]
    assert "Title: My title" in prompt and "Make it shorter" in prompt
    assert view.review == "outline" and view.outline and len(view.outline.sections) == 1


def test_going_back_to_the_research(runs: Runs, settle: Settle, search: FakeSearch) -> None:
    view = to_outline(runs, settle)
    runs.answer(view.id, OutlineAnswer(action="back"))
    assert settle(view.id).review == "strategy"
    runs.answer(view.id, StrategyAnswer(mode="open_book", queries=["news"]))
    view = settle(view.id)
    assert view.review == "outline" and view.sources
    assert view.outline and view.outline.kind == "news_roundup"


def test_news_without_dates_is_kept_and_pointed_out(
    runs: Runs, settle: Settle, search: FakeSearch
) -> None:
    search.hits = [hit(n, age=None) for n in range(1, 5)] + [hit(5, age=400)]
    view = to_outline(runs, settle, StrategyAnswer(mode="open_book"))
    assert len(view.sources) == 4 and all(s.published is None for s in view.sources)
    assert any("no date" in n for n in view.notices)


def test_a_quiet_week_widens_the_search(runs: Runs, settle: Settle, search: FakeSearch) -> None:
    search.hits = [hit(1, age=20)]
    view = to_outline(runs, settle, StrategyAnswer(mode="open_book", queries=["news"]))
    assert search.windows == [7, 31]
    assert [s.title for s in view.sources] == ["Page 1"]
    assert any("went back a month" in n for n in view.notices)


def test_writers_get_the_passages_about_their_section(
    runs: Runs, settle: Settle, model: FakeModel, search: FakeSearch
) -> None:
    about_cost = "The cost of a filter is about ten bits for every item you add to it."
    filler = "\n\n".join(f"Paragraph {i} is about something else entirely. " * 8 for i in range(40))
    search.pages["https://example.com/1"] = f"Home\nLogin\n\n{filler}\n\n{about_cost}"
    view = to_outline(runs, settle, StrategyAnswer(mode="hybrid", queries=["cost of a filter"]))
    assert all(s.text == "" for s in view.sources), "page text stays out of what the screen gets"
    assert any("could not be opened" in line.text for line in view.log)
    runs.answer(view.id, OutlineAnswer())
    settle(view.id)
    prompt = next(p for p in model.prompts("write") if "Your section: The cost" in p)
    assert about_cost in prompt and "Login" not in prompt
    assert "What page 2 says" in prompt, "an unread page still gives its search result"


def test_a_failed_search_is_reported(runs: Runs, settle: Settle, search: FakeSearch) -> None:
    def broken(query: str, window: int) -> list:
        raise SearchError("Tavily did not accept the key.")

    search.find = broken
    view = to_outline(runs, settle, StrategyAnswer(mode="hybrid", queries=["a", "b"]))
    assert view.review == "outline" and view.sources == []
    assert "2 of 2 searches failed: Tavily did not accept the key." in view.notices
    assert any("what the model remembers" in n for n in view.notices)


def test_sections_are_written_at_the_same_time(
    runs: Runs, settle: Settle, model: FakeModel
) -> None:
    together = threading.Barrier(3, timeout=5)

    def writes(title: str) -> str:
        together.wait()  # breaks unless all three writers get here at once
        return f"## {title}\n\n{'word ' * 40}"

    model.writes = writes
    assert to_post(runs, settle).status == "done"


def test_a_failed_section_can_be_tried_again(runs: Runs, settle: Settle, model: FakeModel) -> None:
    broken = {"The cost"}

    def writes(title: str) -> str:
        if title in broken:
            raise ModelError("The rate limit was reached.")
        return f"## {title}\n\n{'word ' * 40}"

    model.writes = writes
    view = to_post(runs, settle)
    assert view.review == "failed"
    assert [s.status for s in view.sections.values()] == ["done", "failed", "done"]
    before = len(model.prompts("write"))
    broken.clear()
    runs.answer(view.id, FailedAnswer())
    view = settle(view.id)
    assert view.status == "done" and view.post and "## The cost" in view.post.markdown
    assert len(model.prompts("write")) == before + 1, "only the failed section is written again"


def test_going_on_without_a_failed_section_says_so(
    runs: Runs, settle: Settle, model: FakeModel
) -> None:
    model.writes = lambda t: "" if t == "The cost" else f"## {t}\n\n{'word ' * 40}"
    view = to_post(runs, settle)
    runs.answer(view.id, FailedAnswer(action="skip"))
    view = settle(view.id)
    assert view.post and "## The cost" not in view.post.markdown
    assert any("“The cost” is missing" in c for c in view.post.checks)


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        (lambda t: t.replace("## The cost", "## Costs"), "section titles"),
        (lambda t: t[: len(t) // 3], ""),
        (lambda t: t.replace("⟦0⟧", ""), "code block"),
    ],
)
def test_a_copy_edit_that_loses_something_is_not_used(
    runs: Runs, settle: Settle, model: FakeModel, edit: Callable[[str], str], why: str
) -> None:
    code = "```python\nprint('kept')\n```"
    model.writes = lambda t: f"## {t}\n\n{'word ' * 40}\n\n{code}"
    model.edits = edit
    view = to_post(runs, settle)
    assert view.post and view.post.markdown.count(code) == 3
    assert any("not copy-edited" in c and why in c for c in view.post.checks)


def test_a_good_copy_edit_is_used(runs: Runs, settle: Settle, model: FakeModel) -> None:
    model.edits = lambda t: t.replace("word word", "better word")
    view = to_post(runs, settle)
    assert view.post and "better word" in view.post.markdown
    assert not any("copy-edited" in c for c in view.post.checks)


def test_a_post_too_long_for_the_model_skips_the_copy_edit(
    runs: Runs, settle: Settle, model: FakeModel
) -> None:
    model.tokens = 100
    view = to_post(runs, settle)
    assert model.prompts("edit") == []
    assert view.post and any("does not fit" in c for c in view.post.checks)


def test_a_section_that_was_cut_off_is_pointed_out(
    runs: Runs, settle: Settle, model: FakeModel
) -> None:
    whole = model.stream

    def stream(brief: object, system: str, user: str) -> Iterator[str]:
        yield from whole(brief, system, user)  # type: ignore[arg-type]
        if "Your section: The cost" in user:
            raise CutOff

    model.stream = stream  # type: ignore[method-assign]
    view = to_post(runs, settle)
    assert view.post and any("“The cost” stops early" in c for c in view.post.checks)


def test_an_error_can_be_retried_from_where_it_happened(
    runs: Runs, settle: Settle, model: FakeModel
) -> None:
    good, model.outline = model.outline, None  # type: ignore[assignment]
    view = to_outline(runs, settle)
    assert view.status == "error" and view.error
    model.outline = good
    runs.retry(view.id)
    assert settle(view.id).review == "outline"
    assert len(model.prompts("StrategyDraft")) == 1, "finished steps are not repeated"


def test_stopping_and_carrying_on(runs: Runs, settle: Settle, model: FakeModel) -> None:
    writing, go_on = threading.Event(), threading.Event()

    def writes(title: str) -> str:
        writing.set()
        go_on.wait(5)
        return f"## {title}\n\n{'word ' * 40}"

    model.writes = writes
    view = to_outline(runs, settle)
    runs.answer(view.id, OutlineAnswer())
    assert writing.wait(5)
    runs.stop(view.id)
    go_on.set()
    assert settle(view.id).status == "stopped"
    runs.retry(view.id)
    assert settle(view.id).status == "done"


def test_stopping_while_the_model_plans(runs: Runs, settle: Settle, model: FakeModel) -> None:
    planning, go_on = threading.Event(), threading.Event()

    def thinks(schema: str) -> None:
        if schema == "OutlineDraft":
            planning.set()
            go_on.wait(5)

    model.thinks = thinks
    run_id = runs.start(brief())
    settle(run_id)
    runs.answer(run_id, StrategyAnswer())
    assert planning.wait(5) and runs.busy()
    runs.stop(run_id)
    go_on.set()
    view = settle(run_id)
    assert view.status == "stopped" and view.outline is None and not runs.busy()
    runs.retry(run_id)
    assert settle(run_id).review == "outline"


def test_a_run_survives_a_restart(
    runs: Runs, settle: Settle, model: FakeModel, search: FakeSearch, tmp_path: Path
) -> None:
    view = to_outline(runs, settle)
    runs.close()
    later = Runs(model, search, tmp_path / "runs.db")
    assert [r.title for r in later.list()] == ["Bloom filters in practice"]
    assert later.view(view.id).review == "outline"
    later.answer(view.id, OutlineAnswer())
    later.wait(view.id, 10)
    assert later.view(view.id).status == "done"
    later.delete(view.id)
    assert later.list() == []
    with pytest.raises(NoSuchRun):
        later.view(view.id)


def test_a_run_only_takes_the_answer_it_waits_for(runs: Runs, settle: Settle) -> None:
    run_id = runs.start(brief())
    settle(run_id)
    with pytest.raises(RunError):
        runs.answer(run_id, OutlineAnswer())
    with pytest.raises(RunError):
        runs.retry(run_id)
    runs.answer(run_id, StrategyAnswer())
    settle(run_id)


def test_lengths_add_up_to_what_was_asked(runs: Runs, settle: Settle) -> None:
    view = to_outline(runs, settle)
    assert view.outline and sum(s.words for s in view.outline.sections) == pytest.approx(
        700, abs=30
    )


def test_watching_gives_the_whole_run_then_every_change(runs: Runs, settle: Settle) -> None:
    view = to_outline(runs, settle)
    seen: list[dict] = []
    leave = runs.watch(view.id, seen.append)
    runs.answer(view.id, OutlineAnswer())
    settle(view.id)
    leave()
    assert seen[0]["view"]["review"] == "outline" and seen[-1]["view"]["status"] == "done"
    texts = [m for m in seen if m["type"] == "text"]
    assert {m["id"] for m in texts} == {1, 2, 3}
