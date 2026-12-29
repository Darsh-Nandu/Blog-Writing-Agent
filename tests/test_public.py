"""Public mode: strangers share the app, but not their posts, their keys or their limits."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from blog_agent import public
from blog_agent.graph import Stopped
from blog_agent.line import Line
from blog_agent.llm import ProviderStatus
from blog_agent.runs import Runs, RunView
from blog_agent.server import create_app
from blog_agent.settings import Settings
from fakes import FakeModel, FakeSearch, brief

BRIEF = {"topic": "Bloom filters", "provider": "gateway", "model": "any", "length": "short"}
Visit = Callable[..., TestClient]


@pytest.fixture(autouse=True)
def gateway(monkeypatch: pytest.MonkeyPatch) -> ProviderStatus:
    status = ProviderStatus(id="gateway", ready=True, models=["shared-1", "shared-2"])
    monkeypatch.setattr(public, "gateway_status", lambda _: status)
    own = ProviderStatus(id="groq", ready=True, models=["big"])
    bad = ProviderStatus(id="groq", ready=False, problem="Groq did not accept this key.")
    monkeypatch.setattr(
        public, "groq_status", lambda key, _: own if "good" in key.get_secret_value() else bad
    )
    return status


@pytest.fixture
def visit(runs: Runs, model: FakeModel) -> Visit:
    """Open the site as a new visitor, from an address of choice."""
    settings = Settings(public=True, public_posts=2, public_posts_per_address=3)
    app = create_app(settings, runs, frozenset({"blog.example"}))
    runs.model_for = lambda owner: model

    def one(address: str = "203.0.113.1") -> TestClient:
        client = TestClient(app, base_url="https://blog.example", client=(address, 1))
        assert client.get("/").status_code == 200
        return client

    return one


def test_visitors_cannot_reach_each_others_posts(
    visit: Visit, settle: Callable[[str], RunView]
) -> None:
    ann, bob = visit(), visit()
    run_id = ann.post("/api/runs", json=BRIEF).json()["id"]
    settle(run_id)
    assert [r["id"] for r in ann.get("/api/runs").json()] == [run_id]
    assert bob.get("/api/runs").json() == []
    tries = [
        bob.get(f"/api/runs/{run_id}"),
        bob.get(f"/api/runs/{run_id}/events"),
        bob.post(f"/api/runs/{run_id}/answer", json={}),
        bob.post(f"/api/runs/{run_id}/retry"),
        bob.post(f"/api/runs/{run_id}/stop"),
        bob.delete(f"/api/runs/{run_id}"),
    ]
    assert [t.status_code for t in tries] == [404] * 6
    assert ann.get(f"/api/runs/{run_id}").json()["review"] == "strategy"


def test_the_cookie_is_locked_down_and_not_stored(visit: Visit, tmp_path: Path, runs: Runs) -> None:
    client = visit()
    fresh = TestClient(client.app, base_url="https://blog.example").get("/")
    given = fresh.headers["set-cookie"].lower()
    assert all(part in given for part in ("httponly", "secure", "samesite=lax"))
    assert "frame-ancestors 'none'" in fresh.headers["content-security-policy"]
    client.post("/api/runs", json=BRIEF)
    cookie = client.cookies["visitor"]
    for name in ("runs.db", "home/limits.db"):
        with sqlite3.connect(tmp_path / name) as db:
            assert cookie not in "\n".join(db.iterdump())
            assert "203.0.113.1" not in "\n".join(db.iterdump())


def test_a_visitor_without_a_cookie_is_told_why(visit: Visit) -> None:
    bare = TestClient(visit().app, base_url="https://blog.example")
    refused = bare.post("/api/runs", json=BRIEF)
    assert refused.status_code == 409 and "cookie" in refused.json()["detail"]


def test_the_free_posts_run_out(visit: Visit, settle: Callable[[str], RunView]) -> None:
    def post(client: TestClient) -> int:
        reply = client.post("/api/runs", json=BRIEF)
        if reply.status_code == 201:
            settle(reply.json()["id"])
        return reply.status_code

    ann = visit()
    assert ann.get("/api/setup").json()["public"]["left"] == 2
    assert [post(ann) for _ in range(3)] == [201, 201, 429]
    # A new cookie does not help for long, because the address is counted too.
    again = visit()
    assert again.get("/api/setup").json()["public"]["left"] == 1
    assert [post(again), post(again)] == [201, 429]
    assert post(visit("198.51.100.7")) == 201


def test_everyone_together_has_a_limit(runs: Runs) -> None:
    guard = public.Public(Settings(public_posts_total=2))
    for n in range(2):
        guard.admit(brief(provider="gateway"), f"v{n}", f"203.0.113.{n}", False, 0)
    with pytest.raises(public.LimitReached, match="all used"):
        guard.admit(brief(provider="gateway"), "v9", "203.0.113.9", False, 0)


def test_one_household_shares_an_ipv6_limit() -> None:
    guard = public.Public(Settings())
    assert guard._address("2001:db8:1:2::5") == guard._address("2001:db8:1:2:ffff::9")
    assert guard._address("2001:db8:1:2::5") != guard._address("2001:db8:1:3::5")


def test_the_page_cannot_pick_what_it_runs_on(visit: Visit) -> None:
    client = visit()
    made = client.post("/api/runs", json=BRIEF | {"provider": "ollama", "model": "x"}).json()
    assert (made["brief"]["provider"], made["brief"]["model"]) == ("gateway", "shared-1")
    assert visit().post("/api/runs", json=BRIEF | {"length": "long"}).status_code == 429
    assert client.get("/api/setup").json()["providers"][0]["models"] == ["shared-1"]


def test_one_post_at_a_time(visit: Visit, model: FakeModel) -> None:
    hold = threading.Event()
    model.thinks = lambda _: hold.wait(5)
    client = visit()
    try:
        assert client.post("/api/runs", json=BRIEF).status_code == 201
        second = client.post("/api/runs", json=BRIEF)
        assert second.status_code == 429 and "other post" in second.json()["detail"]
    finally:
        hold.set()


def test_a_key_belongs_to_one_visitor(visit: Visit) -> None:
    ann, bob = visit(), visit()
    assert ann.put("/api/keys", json={"groq": "bad"}).status_code == 409
    reply = ann.put("/api/keys", json={"groq": "good-secret", "tavily": "tvly"})
    assert reply.json()["public"]["own_key"] and "good-secret" not in reply.text
    assert reply.json()["search"] == "duckduckgo"
    assert [p["id"] for p in bob.get("/api/setup").json()["providers"]] == ["gateway"]
    mine = BRIEF | {"provider": "groq", "model": "big", "length": "long"}
    assert bob.post("/api/runs", json=mine).status_code == 429
    assert ann.post("/api/runs", json=mine).json()["brief"]["provider"] == "groq"
    assert ann.get("/api/setup").json()["public"]["left"] == 2
    assert not ann.put("/api/keys", json={"groq": ""}).json()["public"]["own_key"]


def test_a_run_uses_the_key_of_its_owner(tmp_path: Path) -> None:
    guard = public.Public(Settings(groq_api_key=SecretStr("the-servers")), tmp_path / "l.db")
    guard.use_key("ann", SecretStr("good-anns"))
    key = guard.settings_for("ann").groq_api_key
    assert key and key.get_secret_value() == "good-anns"
    assert guard.settings_for("bob").groq_api_key is None
    assert b"good-anns" not in (tmp_path / "l.db").read_bytes()


def test_a_post_cannot_be_redone_forever(
    visit: Visit, settle: Callable[[str], RunView], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(public, "MAX_CHANGES", 2)
    client = visit()
    run_id = client.post("/api/runs", json=BRIEF).json()["id"]
    codes = []
    for _ in range(3):
        settle(run_id)
        reply = client.post(f"/api/runs/{run_id}/answer", json={"action": "redo", "note": "No"})
        codes.append(reply.status_code)
    assert codes == [202, 202, 429]
    settle(run_id)
    assert client.post(f"/api/runs/{run_id}/answer", json={}).status_code == 202


def test_a_huge_outline_is_refused(visit: Visit, settle: Callable[[str], RunView]) -> None:
    client = visit()
    run_id = client.post("/api/runs", json=BRIEF).json()["id"]
    settle(run_id)
    client.post(f"/api/runs/{run_id}/answer", json={})
    outline = settle(run_id).model_dump(mode="json")["outline"]
    for section in outline["sections"]:
        section["words"] = 1500
    refused = client.post(f"/api/runs/{run_id}/answer", json={"outline": outline})
    assert refused.status_code == 429 and "4,500 words" in refused.json()["detail"]
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "waiting"


def test_old_posts_are_deleted(runs: Runs, settle: Callable[[str], RunView]) -> None:
    run_id = runs.start(brief(), "ann")
    settle(run_id)
    runs.tidy(datetime.now(UTC) - timedelta(days=1))
    assert len(runs.list("ann")) == 1
    runs.tidy(datetime.now(UTC) + timedelta(seconds=1))
    assert runs.list("ann") == []


def test_the_server_answers_its_health_check(visit: Visit) -> None:
    client = TestClient(visit().app, base_url="http://localhost:8000")
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/docs").status_code == 404


def test_errors_do_not_show_what_is_inside(model: FakeModel, tmp_path: Path) -> None:
    def broken(_: str) -> None:
        raise ValueError("http://10.0.0.5/secret")

    model.thinks = broken
    made = Runs(model, FakeSearch(), tmp_path / "q.db", show_errors=False)
    run_id = made.start(brief())
    made.wait(run_id, 5)
    assert made.view(run_id).error == "Something went wrong. Try again."
    made.close()


def test_posts_from_before_owners_are_kept(tmp_path: Path, model: FakeModel) -> None:
    old = Runs(model, FakeSearch(), tmp_path / "old.db")
    run_id = old.start(brief())
    old.wait(run_id, 5)
    old.close()
    with sqlite3.connect(tmp_path / "old.db") as db:
        db.execute("ALTER TABLE runs DROP COLUMN owner")
    new = Runs(model, FakeSearch(), tmp_path / "old.db")
    assert [r.id for r in new.list()] == [run_id]
    new.close()


@pytest.fixture
def narrow(model: FakeModel, tmp_path: Path) -> Iterator[Runs]:
    made = Runs(model, FakeSearch(), tmp_path / "narrow.db", max_running=1)
    yield made
    made.close()


def test_runs_wait_in_line(narrow: Runs, model: FakeModel) -> None:
    hold = threading.Event()
    model.thinks = lambda _: hold.wait(5)
    first = narrow.start(brief())
    _until(lambda: model.asked)
    second, third = narrow.start(brief()), ""
    _until(lambda: narrow.view(second).ahead == 1)
    third = narrow.start(brief())
    _until(lambda: narrow.view(third).ahead == 2)
    assert narrow.waiting == 2 and len(model.asked) == 1
    narrow.stop(second)
    narrow.wait(second, 5)
    assert narrow.view(second).status == "stopped"
    _until(lambda: narrow.view(third).ahead == 1)
    hold.set()
    for run_id in (first, third):
        narrow.wait(run_id, 5)
        assert (narrow.view(run_id).status, narrow.view(run_id).ahead) == ("waiting", 0)


def test_a_line_keeps_its_order_and_its_limit() -> None:
    line, working, most, order = Line(2), [0], [0], []
    lock = threading.Lock()

    def work(n: int) -> None:
        with line.turn(lambda: None, lambda _: None):
            with lock:
                order.append(n)
                working[0] += 1
                most[0] = max(most[0], working[0])
            time.sleep(0.02)
            with lock:
                working[0] -= 1

    threads = []
    for n in range(8):
        threads.append(threading.Thread(target=work, args=(n,)))
        threads[-1].start()
        time.sleep(0.005)
    for thread in threads:
        thread.join(5)
    assert most == [2] and order == sorted(order) and line.length == 0

    def give_up() -> None:
        raise Stopped

    full = line.turn(lambda: None, print), line.turn(lambda: None, print)
    with full[0], full[1], pytest.raises(Stopped), line.turn(give_up, lambda _: None):
        pass
    assert line.length == 0


def _until(ready: Callable[[], object]) -> None:
    for _ in range(500):
        if ready():
            return
        time.sleep(0.01)
    raise AssertionError("it did not happen")
