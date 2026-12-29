"""Public mode: many visitors share one app, so posts are private and use is limited."""

from __future__ import annotations

import hashlib
import ipaddress
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, SecretStr

from blog_agent.llm import ProviderStatus, gateway_status, groq_status
from blog_agent.runs import RunError
from blog_agent.schemas import Brief, OutlineAnswer
from blog_agent.settings import Settings

DAY = 24 * 60 * 60
MAX_LINE = 10  # Posts that may wait for a place.
MAX_CHANGES = 12  # Times one post may be sent back or tried again.
MAX_WORDS = 2200  # In one post on the shared models.
MAX_OWN = 20  # Posts a day with a visitor's own key, which still use this server.
MAX_KEYS = 500


class LimitReached(RunError):
    """The visitor has to wait, or use their own key."""


class Allowance(BaseModel):
    """What a visitor may still do. Shown on the first page."""

    left: int
    per_day: int
    keep_days: int
    own_key: bool


class Public:
    """Who is asking, what they may still use, and the keys they brought."""

    def __init__(self, settings: Settings, path: Path | None = None) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path or ":memory:", check_same_thread=False, timeout=30)
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS uses (at REAL NOT NULL, visitor TEXT NOT NULL,"
                " address TEXT NOT NULL, kind TEXT NOT NULL, run TEXT NOT NULL DEFAULT '')"
            )
            self._db.execute("CREATE TABLE IF NOT EXISTS salt (value TEXT NOT NULL)")
            if not self._db.execute("SELECT 1 FROM salt").fetchone():
                self._db.execute("INSERT INTO salt VALUES (?)", (secrets.token_hex(16),))
        self._salt = bytes.fromhex(self._db.execute("SELECT value FROM salt").fetchone()[0])
        # Visitors' own keys, and what each can run. Only ever in memory.
        self._keys: OrderedDict[str, tuple[SecretStr, ProviderStatus]] = OrderedDict()
        self._shared: tuple[float, ProviderStatus] | None = None

    # Who

    @staticmethod
    def owner(cookie: str) -> str:
        """The name posts are kept under. The cookie itself is never stored."""
        return hashlib.sha256(cookie.encode()).hexdigest()[:32]

    def _address(self, address: str) -> str:
        """A fingerprint of the address, so the address itself is not stored."""
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            pass
        else:
            if ip.version == 6:
                # One household has a whole /64.
                address = str(ipaddress.ip_network((ip, 64), strict=False))
        return hashlib.blake2b(address.encode(), key=self._salt, digest_size=12).hexdigest()

    # What with

    def providers(self, owner: str) -> list[ProviderStatus]:
        with self._lock:
            own = self._keys.get(owner)
        return [self._gateway(), *([own[1]] if own else [])]

    def _gateway(self) -> ProviderStatus:
        with self._lock:
            if self._shared and time.monotonic() - self._shared[0] < 60:
                return self._shared[1]
        status = gateway_status(self.settings)
        # Which model answers is not a visitor's choice, so offer one.
        status = status.model_copy(update={"models": status.models[:1]})
        with self._lock:
            self._shared = (time.monotonic(), status)
        return status

    def settings_for(self, owner: str) -> Settings:
        with self._lock:
            own = self._keys.get(owner)
        return self.settings.model_copy(update={"groq_api_key": own[0] if own else None})

    def use_key(self, owner: str, key: SecretStr | None) -> None:
        """Keep a visitor's own Groq key until the server restarts, or forget it."""
        text = key.get_secret_value().strip() if key else ""
        if not text:
            with self._lock:
                self._keys.pop(owner, None)
            return
        status = groq_status(SecretStr(text), self.settings.groq_url)
        if not status.ready:
            raise RunError(status.problem or "This key has no models that can write.")
        with self._lock:
            self._keys[owner] = (SecretStr(text), status)
            self._keys.move_to_end(owner)
            while len(self._keys) > MAX_KEYS:
                self._keys.popitem(last=False)

    # How much

    def allowance(self, owner: str, address: str) -> Allowance:
        limits = self.settings
        with self._lock:
            left = min(
                limits.public_posts - self._used("shared", visitor=owner),
                limits.public_posts_per_address
                - self._used("shared", address=self._address(address)),
                limits.public_posts_total - self._used("shared"),
            )
            return Allowance(
                left=max(0, left),
                per_day=limits.public_posts,
                keep_days=limits.public_keep_days,
                own_key=owner in self._keys,
            )

    def admit(self, brief: Brief, owner: str, address: str, busy: bool, line: int) -> Brief:
        """Count a new post and return the brief to use, or raise ``LimitReached``."""
        if busy:
            raise LimitReached("Your other post is still being worked on. Wait for it, or stop it.")
        if line >= MAX_LINE:
            raise LimitReached("Many people are writing right now. Try again in a few minutes.")
        if brief.provider == "groq":
            return self._admit_own(brief, owner, address)
        shared = self._gateway()
        if not shared.ready:
            raise LimitReached("The free models are not answering right now. Try again later.")
        if brief.length == "long":
            raise LimitReached("Long posts need your own Groq key.")
        limits, place = self.settings, self._address(address)
        with self._lock:
            if self._used("shared", visitor=owner) >= limits.public_posts:
                raise LimitReached(
                    "You have used your free posts for today. "
                    "Come back tomorrow, or use your own Groq key."
                )
            if self._used("shared", address=place) >= limits.public_posts_per_address:
                raise LimitReached(
                    "Your network has used its free posts for today. "
                    "Come back tomorrow, or use your own Groq key."
                )
            if self._used("shared") >= limits.public_posts_total:
                raise LimitReached(
                    "Today's free posts are all used. Come back tomorrow, or use your own Groq key."
                )
            self._count("shared", owner, place)
        # The page may name any model. Only this one is offered.
        return brief.model_copy(update={"provider": "gateway", "model": shared.models[0]})

    def _admit_own(self, brief: Brief, owner: str, address: str) -> Brief:
        with self._lock:
            own = self._keys.get(owner)
            if not own:
                raise LimitReached("Your Groq key is no longer here. Enter it again.")
            if brief.model not in own[1].models:
                raise LimitReached("Your key does not offer that model. Pick another one.")
            place = self._address(address)
            if max(self._used("own", visitor=owner), self._used("own", address=place)) >= MAX_OWN:
                raise LimitReached("That is a lot of posts for one day. Come back tomorrow.")
            self._count("own", owner, place)
        return brief

    def change(self, run_id: str, owner: str) -> None:
        """Count a step that is done again."""
        with self._lock:
            if self._used("change", run=run_id) >= MAX_CHANGES:
                raise LimitReached("This post has been changed as often as it can be here.")
            self._count("change", owner, "", run_id)

    @staticmethod
    def check_outline(brief: Brief, answer: OutlineAnswer) -> None:
        if brief.provider != "gateway" or answer.outline is None:
            return
        words = sum(s.words for s in answer.outline.sections)
        if answer.action == "approve" and words > MAX_WORDS:
            raise LimitReached(
                f"The outline asks for {words:,} words. Free posts can have up to {MAX_WORDS:,}."
            )

    def tidy(self) -> None:
        with self._lock, self._db:
            keep = DAY * max(2, self.settings.public_keep_days)
            self._db.execute("DELETE FROM uses WHERE at < ?", (time.time() - keep,))

    def _used(self, kind: Literal["shared", "own", "change"], **who: str) -> int:
        where = "".join(f" AND {column} = ?" for column in who)
        # A post's changes count for as long as it is kept. The rest counts for a day.
        since = 0 if kind == "change" else time.time() - DAY
        row = self._db.execute(
            f"SELECT count(*) FROM uses WHERE kind = ? AND at > ?{where}",
            (kind, since, *who.values()),
        ).fetchone()
        return int(row[0])

    def _count(self, kind: str, visitor: str, address: str, run: str = "") -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO uses (at, visitor, address, kind, run) VALUES (?, ?, ?, ?, ?)",
                (time.time(), visitor, address, kind, run),
            )
