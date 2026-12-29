"""The data that moves through a run, from the brief to the finished post."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

Provider = Literal["gateway", "groq", "ollama"]
Mode = Literal["closed_book", "hybrid", "open_book"]
Length = Literal["short", "standard", "long"]
Kind = Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"]

Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
Note = Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)]

MAX_QUERIES = 6
MAX_SECTIONS = 12

# How far back each mode looks. None means it does not search.
WINDOW_DAYS: dict[Mode, int | None] = {"closed_book": None, "hybrid": 365, "open_book": 7}


class Brief(BaseModel):
    """What the person asked for."""

    topic: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]
    audience: Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)] = ""
    length: Length = "standard"
    provider: Provider
    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    today: date = Field(default_factory=date.today)


class Strategy(BaseModel):
    """Whether to search the web, and for what."""

    mode: Mode
    reason: str = ""
    queries: list[Line] = Field(default_factory=list, max_length=MAX_QUERIES)

    @property
    def searches(self) -> bool:
        return self.mode != "closed_book" and bool(self.queries)


class Source(BaseModel):
    """One page the search returned. Every field comes from the search, never from the model."""

    id: int
    title: str
    url: str
    snippet: str = ""
    text: str = Field(default="", description="The parts of the page that matter for the topic.")
    published: date | None = None


class SectionPlan(BaseModel):
    id: int = 0
    title: Line
    goal: Annotated[str, StringConstraints(strip_whitespace=True, max_length=600)] = ""
    points: list[Line] = Field(default_factory=list, max_length=12)
    words: int = Field(default=200, ge=40, le=1500)
    code: bool = False


class Outline(BaseModel):
    title: Line
    audience: str = ""
    tone: str = ""
    kind: Kind = "explainer"
    sections: list[SectionPlan] = Field(min_length=1, max_length=MAX_SECTIONS)

    def numbered(self) -> Outline:
        """Number the sections in order. Models repeat and skip numbers, and people reorder."""
        sections = [s.model_copy(update={"id": i}) for i, s in enumerate(self.sections, 1)]
        return self.model_copy(update={"sections": sections})


class Section(BaseModel):
    id: int
    title: str
    text: str = ""
    status: Literal["waiting", "writing", "done", "failed"] = "waiting"
    note: str = ""


class Post(BaseModel):
    title: str
    markdown: str
    words: int
    cited: list[Source] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list, description="What a person should look at.")


# What a person can answer at each stop.


class StrategyAnswer(BaseModel):
    action: Literal["approve", "redo"] = "approve"
    mode: Mode | None = None
    queries: list[Line] | None = Field(default=None, max_length=MAX_QUERIES)
    note: Note = ""


class OutlineAnswer(BaseModel):
    action: Literal["approve", "redo", "back"] = "approve"
    outline: Outline | None = None
    note: Note = ""


class FailedAnswer(BaseModel):
    action: Literal["retry", "skip"] = "retry"


# What the model is asked to fill in. Kept apart from the types above so that nothing it
# writes, such as an address or a section number, is trusted without a check.


class StrategyDraft(BaseModel):
    mode: Mode
    reason: str
    queries: list[str]


class SourcePick(BaseModel):
    keep: list[int]


class SectionDraft(BaseModel):
    title: str
    goal: str
    points: list[str]
    words: int
    code: bool


class OutlineDraft(BaseModel):
    title: str
    audience: str
    tone: str
    kind: Kind
    sections: list[SectionDraft]
