"""Finding the parts of a web page that matter for a post, without another model call."""

from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9][a-z0-9_.+#-]*[a-z0-9+#]|[a-z0-9]")
_COMMON = frozenset(
    """a about all an and any are as at be but by can do for from has have how if in into is it
    its more most new no not of on one or our out so than that the their them then there they
    this to up use used using was we were what when where which who why will with you your
    """.split()  # noqa: SIM905
)
PASSAGE = 700


def terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _COMMON}


def passages(page: str) -> list[str]:
    """Split a page into paragraphs, leaving out menus and other lists of short labels."""
    found = []
    for block in re.split(r"\n\s*\n", page):
        lines = [" ".join(line.split()) for line in block.splitlines() if line.strip()]
        words = sum(len(line.split()) for line in lines)
        if words < 8 or words / len(lines) < 4:
            continue
        text = " ".join(lines)
        while len(text) > PASSAGE:
            cut = text.rfind(". ", PASSAGE // 3, PASSAGE) + 1 or text.rfind(" ", 0, PASSAGE)
            cut = cut if cut > 0 else PASSAGE
            found.append(text[:cut].strip())
            text = text[cut:].strip()
        if text:
            found.append(text)
    return list(dict.fromkeys(found))


def best_passages(page: str, about: str, limit: int) -> str:
    """The passages of a page that share the most telling words with ``about``."""
    blocks = passages(page)
    if sum(map(len, blocks)) <= limit:
        return "\n".join(blocks)
    wanted = terms(about)
    words = [terms(block) for block in blocks]
    # A word that is on every line of the page says little about any one of them.
    spread = Counter(w for block in words for w in block & wanted)
    value = {w: math.log(1 + len(blocks) / n) for w, n in spread.items()}
    order = sorted(
        range(len(blocks)),
        key=lambda i: (-sum(value[w] for w in words[i] & wanted) / math.sqrt(len(words[i]) + 5), i),
    )
    chosen, size = [], 0
    for i in order:
        if size + len(blocks[i]) > limit:
            continue
        chosen.append(i)
        size += len(blocks[i]) + 1
    if not chosen:
        return blocks[order[0]][:limit]
    return "\n".join(blocks[i] for i in sorted(chosen))
