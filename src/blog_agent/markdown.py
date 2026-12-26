"""Checks and repairs on the Markdown the model writes.

The model cites a source as ``[S3]``. Code turns that into a link, so an address in the post can
only be one the search returned.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date
from itertools import count

from blog_agent.schemas import Source
from blog_agent.search import same_page

_FENCE = re.compile(r"^( {0,3})(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\2[`~]*[ \t]*$|\Z)", re.M | re.S)
_INLINE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)
_WRAPPER = re.compile(r"\A```(?:markdown|md)?[ \t]*\n(.*?)\n?```\s*\Z", re.S)
_TOKEN = re.compile(r"⟦(\d+)⟧")

_CITE_GROUP = re.compile(r"[\[【]\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*[\]】]")
_CITE = re.compile(r"\[S(\d+)\]")
_LINK = re.compile(r"(!?)\[([^\[\]]*)\]\(\s*<?([^()\s<>]*(?:\([^()\s]*\)[^()\s<>]*)*)>?[^()]*\)")
_BARE = re.compile(r"<?\bhttps?://[^\s<>()\[\]]+(?:\([^\s<>()]*\)[^\s<>()\[\]]*)*>?")
_BRACKET, _ESCAPED = re.compile(r"([\[\]])"), r"\\\1"
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.M)


def set_aside(text: str, pattern: re.Pattern[str], kept: list[str]) -> str:
    """Replace every match with a numbered token, so later edits cannot touch it."""

    def keep(match: re.Match[str]) -> str:
        kept.append(match.group(0))
        return f"⟦{len(kept) - 1}⟧"

    return pattern.sub(keep, text)


def put_back(text: str, kept: list[str]) -> str:
    return _TOKEN.sub(lambda m: kept[int(m.group(1))] if int(m.group(1)) < len(kept) else "", text)


def outside_code(text: str, change: Callable[[str], str]) -> str:
    """Apply ``change`` to everything except code."""
    kept: list[str] = []
    text = change(set_aside(set_aside(text, _FENCE, kept), _INLINE, kept))
    # Twice, because inline code can have picked up the token of a fence.
    return put_back(put_back(text, kept), kept)


def unwrap(text: str) -> str:
    """Remove a code fence around the whole reply."""
    text = text.strip()
    match = _WRAPPER.match(text)
    if match and "\n```" not in match.group(1):
        return match.group(1).strip()
    if text.startswith(("```markdown\n", "```md\n")) and text.endswith("\n```"):
        return text.split("\n", 1)[1][:-3].strip()
    return text


def tidy_section(text: str, title: str) -> str:
    """Give a section the title that was agreed on, and keep its other headings below it."""

    def fix(body: str) -> str:
        body = body.strip()
        first = _HEADING.match(body)
        if first and (len(first.group(1)) <= 2 or _plain(first.group(2)) == _plain(title)):
            body = body[first.end() :]
        body = _HEADING.sub(lambda m: f"{'#' * max(3, len(m.group(1)))} {m.group(2)}", body)
        return f"## {title}\n\n{body.strip()}"

    return outside_code(unwrap(text), fix).strip()


def _plain(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().lower()


def long_date(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def count_words(text: str) -> int:
    return len(re.findall(r"\w[\w'\u2019-]*", _FENCE.sub("", text)))


def cited_ids(text: str) -> set[int]:
    return {int(i) for i in _CITE.findall(_split_groups(text))}


def _split_groups(text: str) -> str:
    return _CITE_GROUP.sub(
        lambda m: "".join(f"[{s}]" for s in re.split(r"\s*[,;]\s*", m.group(1))), text
    )


def protect(text: str) -> tuple[str, list[str]]:
    """Take code blocks out before an edit. ``put_back`` restores them."""
    kept: list[str] = []
    return set_aside(text, _FENCE, kept), kept


def edit_problem(before: str, after: str) -> str | None:
    """Why an edited text cannot replace the original, or None when it can."""
    if _TOKEN.findall(before) != _TOKEN.findall(after):
        return "it dropped or moved a code block"
    if _headings(before) != _headings(after):
        return "it changed the section titles"
    if not cited_ids(before) <= cited_ids(after):
        return "it dropped a source"
    if not cited_ids(after) <= cited_ids(before):
        return "it added a source"
    ratio = count_words(after) / max(1, count_words(before))
    if not 0.7 <= ratio <= 1.3:
        return "it cut too much" if ratio < 1 else "it added too much"
    return None


def _headings(text: str) -> list[str]:
    return [_plain(m.group(2)) for m in _HEADING.finditer(text) if len(m.group(1)) == 2]


def link_sources(text: str, sources: list[Source]) -> tuple[str, list[Source], list[str]]:
    """Turn citations into links and remove every address the search did not return.

    Returns the text, the sources it cites in order of appearance, and the addresses removed.
    """
    by_id = {s.id: s for s in sources}
    by_page = {same_page(s.url): s for s in sources}
    order: dict[int, int] = {}
    numbers = count(1)
    removed: list[str] = []

    def mark(source: Source) -> str:
        if source.id not in order:
            order[source.id] = next(numbers)
        return f"[S{source.id}]"

    def link(match: re.Match[str]) -> str:
        image, label, url = match.groups()
        source = by_page.get(same_page(url))
        if source and not image:
            name = "" if _BARE.fullmatch(label.strip()) or label.strip() == "" else label
            return f"{name} [S{source.id}]".strip()
        if url.startswith("#"):
            return match.group(0)
        removed.append(url)
        return label

    def bare(match: re.Match[str]) -> str:
        raw = match.group(0)
        url = raw.strip("<>")
        tail = url[len(url.rstrip(".,;:!?")) :]
        url = url.removesuffix(tail) if tail else url
        source = by_page.get(same_page(url))
        if source:
            return f"[S{source.id}]{tail}"
        removed.append(url)
        return tail

    def cite(match: re.Match[str]) -> str:
        source = by_id.get(int(match.group(1)))
        return mark(source) if source else ""

    def change(body: str) -> str:
        body = _BARE.sub(bare, _LINK.sub(link, _split_groups(body)))
        body = _CITE.sub(cite, body)
        body = re.sub(r"\(\s*((?:\[S\d+\]\s*)+)\)", r"\1", body)  # ([S1]) -> [S1]
        body = re.sub(r"(\[S\d+\])(?:\s*\1)+", r"\1", body)
        body = re.sub(r"[ \t]+([.,;:!?])(?=\s|$)|\(\s*\)", r"\1", body)
        return _CITE.sub(
            lambda m: f"[[{order[int(m.group(1))]}]]({_safe(by_id[int(m.group(1))].url)})", body
        )

    text = outside_code(text, change)
    cited = [by_id[i] for i in sorted(order, key=lambda i: order[i])]
    return text, cited, list(dict.fromkeys(removed))


def source_list(cited: list[Source]) -> str:
    lines = [
        f"{n}. [{_BRACKET.sub(_ESCAPED, s.title)}]({_safe(s.url)})"
        + (f", {long_date(s.published)}" if s.published else "")
        for n, s in enumerate(cited, 1)
    ]
    return "## Sources\n\n" + "\n".join(lines) if lines else ""


def _safe(url: str) -> str:
    return url.replace("(", "%28").replace(")", "%29").replace(" ", "%20")
