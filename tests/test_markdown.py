from __future__ import annotations

from datetime import date

import pytest

from blog_agent import markdown as md
from blog_agent.schemas import Source

SOURCES = [
    Source(id=1, title="One [v2]", url="https://a.com/x_(y)", published=date(2026, 5, 3)),
    Source(id=2, title="Two", url="https://www.b.com/two/?utm_source=z"),
]


def linked(text: str) -> str:
    return md.link_sources(text, SOURCES)[0]


def test_citations_are_numbered_by_appearance() -> None:
    text, cited, removed = md.link_sources("First [S2]. Then [S1, S2] and 【S1】.", SOURCES)
    two, one = "[[1]](https://www.b.com/two/?utm_source=z)", "[[2]](https://a.com/x_%28y%29)"
    assert text == f"First {two}. Then {one}{two} and {one}."
    assert [s.id for s in cited] == [2, 1] and removed == []


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("Unknown [S9].", "Unknown."),
        ("See [the docs](https://fake.dev/docs).", "See the docs."),
        ("See https://fake.dev/docs, and more.", "See, and more."),
        ("An image ![chart](https://fake.dev/c.png).", "An image chart."),
        ("Call `https://api.dev/v1` now.", "Call `https://api.dev/v1` now."),
        ("```sh\ncurl https://api.dev [S1]\n```", "```sh\ncurl https://api.dev [S1]\n```"),
        ("[Up](#top)", "[Up](#top)"),
    ],
)
def test_only_found_addresses_survive(given: str, expected: str) -> None:
    assert linked(given) == expected


def test_a_link_to_a_known_page_becomes_a_citation() -> None:
    assert linked("[Two](https://b.com/two) says so.").startswith("Two [[1]](https://www.b.com")
    assert linked("([S2])") == "[[1]](https://www.b.com/two/?utm_source=z)"


def test_source_list() -> None:
    assert md.source_list(SOURCES) == (
        "## Sources\n\n1. [One \\[v2\\]](https://a.com/x_%28y%29), 3 May 2026\n"
        "2. [Two](https://www.b.com/two/?utm_source=z)"
    )
    assert md.source_list([]) == ""


@pytest.mark.parametrize(
    "given",
    [
        "## The idea\n\nText",
        "# The idea\n\nText",
        "### The idea\n\nText",
        "```markdown\n## Another name\n\nText\n```",
        "Text",
    ],
)
def test_a_section_gets_the_agreed_title(given: str) -> None:
    assert md.tidy_section(given, "The idea") == "## The idea\n\nText"


def test_headings_inside_a_section_stay_below_it() -> None:
    text = md.tidy_section("## A\n\nx\n\n## B\n\n```sh\n# a comment\n```", "A")
    assert text == "## A\n\nx\n\n### B\n\n```sh\n# a comment\n```"


def test_code_survives_being_taken_out_and_put_back() -> None:
    text = "a\n\n```py\nx = '[S1]'\n```\n\nb `c` d\n\n~~~\ny\n~~~\n"
    out, kept = md.protect(text)
    assert len(kept) == 2 and "x =" not in out
    assert md.put_back(out, kept) == text


def test_unwrap_leaves_a_section_that_starts_with_code_alone() -> None:
    text = "```py\nx = 1\n```\n\nText\n\n```py\ny = 2\n```"
    assert md.unwrap(text) == text


BEFORE = "## A\n\n" + "word " * 50 + "[S1] ⟦0⟧"


@pytest.mark.parametrize(
    ("after", "problem"),
    [
        (BEFORE, None),
        (BEFORE.replace("⟦0⟧", ""), "code block"),
        (BEFORE.replace("## A", "## B"), "section titles"),
        (BEFORE.replace("[S1]", ""), "dropped a source"),
        (BEFORE + "[S4]", "added a source"),
        (BEFORE.replace("word " * 30, ""), "cut too much"),
        (BEFORE + "word " * 40, "added too much"),
    ],
)
def test_what_a_copy_edit_may_not_do(after: str, problem: str | None) -> None:
    found = md.edit_problem(BEFORE, after)
    assert found == problem if problem is None else problem in (found or "")


def test_words_do_not_count_code() -> None:
    assert md.count_words("It's two words\n\n```\nnot these at all\n```") == 3
