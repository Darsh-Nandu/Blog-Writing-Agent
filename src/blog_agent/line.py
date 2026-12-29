"""A line to wait in, so that only a few runs work at the same time."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class Line:
    def __init__(self, places: int) -> None:
        """``places`` is how many may work at once. 0 means there is no limit."""
        self._places = places
        self._working = 0
        self._waiting: list[object] = []
        self._changed = threading.Condition()

    @property
    def length(self) -> int:
        with self._changed:
            return len(self._waiting)

    @contextmanager
    def turn(self, check: Callable[[], None], moved: Callable[[int], None]) -> Iterator[None]:
        """Wait for a place, first come first served. ``check`` may raise to give up.

        ``moved`` is told how many are in front, starting at 1, and 0 when it is over.
        """
        if not self._places:
            yield
            return
        me, told = object(), 0
        with self._changed:
            self._waiting.append(me)
            try:
                while (at := self._waiting.index(me)) or self._working >= self._places:
                    if told != at + 1:
                        told = at + 1
                        moved(told)
                    self._changed.wait(0.5)
                    check()
                self._working += 1
            finally:
                self._waiting.remove(me)
                self._changed.notify_all()
        try:
            if told:
                moved(0)
            yield
        finally:
            with self._changed:
                self._working -= 1
                self._changed.notify_all()
