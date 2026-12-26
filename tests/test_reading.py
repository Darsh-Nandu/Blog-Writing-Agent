from __future__ import annotations

from blog_agent.reading import best_passages, passages

MENU = "Home\nAbout us\nLog in\nPython\nRust\nNews\nJobs\nContact us"


def test_menus_are_left_out() -> None:
    prose = "A stable ABI lets one build of an extension work\nwith many versions of Python."
    assert passages(f"{MENU}\n\n{prose}\n\nShare\n\n{prose}") == [prose.replace("\n", " ")]


def test_long_paragraphs_are_cut_at_sentences() -> None:
    parts = passages(" ".join(f"This is sentence number {i} out of sixty." for i in range(60)))
    assert all(len(p) <= 700 and p.endswith(".") for p in parts) and len(parts) > 3
    assert all(
        len(p) <= 700 for p in passages("x" * 2000 + " and a few more words here to pass by")
    )


def test_the_best_passages_come_first_and_stay_in_order() -> None:
    page = "\n\n".join(
        [f"Filler number {i} says nothing that anybody would want to read." for i in range(30)]
        + ["Lazy imports delay loading a module until it is first used."]
        + [f"More filler number {i} that is of no use to anyone at all." for i in range(30)]
        + ["With lazy imports, startup time of command line tools drops."]
    )
    text = best_passages(page, "How lazy imports change startup time", 140)
    assert text.splitlines() == [
        "Lazy imports delay loading a module until it is first used.",
        "With lazy imports, startup time of command line tools drops.",
    ]


def test_short_and_empty_pages() -> None:
    page = "Only this one paragraph, which is about something else."
    assert best_passages(page, "anything", 500) == page
    assert best_passages("", "anything", 500) == ""
    assert best_passages("word " * 100, "word", 50) != ""
