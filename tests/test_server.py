from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator

import pytest
import uvicorn
from fastapi.testclient import TestClient

from blog_agent.runs import Runs, RunView
from blog_agent.server import create_app
from blog_agent.settings import Settings
from fakes import FakeModel

BRIEF = {"topic": "Bloom filters", "provider": "ollama", "model": "fake", "length": "short"}


@pytest.fixture
def client(runs: Runs) -> TestClient:
    return TestClient(create_app(Settings(), runs), base_url="http://localhost:8000")


def test_a_post_from_start_to_finish(client: TestClient, settle: Callable[[str], RunView]) -> None:
    run_id = client.post("/api/runs", json=BRIEF).json()["id"]
    settle(run_id)
    assert client.get(f"/api/runs/{run_id}").json()["review"] == "strategy"
    assert client.post(f"/api/runs/{run_id}/answer", json={"mode": "hybrid"}).status_code == 202
    outline = settle(run_id).model_dump(mode="json")["outline"]
    outline["title"] = "Mine"
    client.post(f"/api/runs/{run_id}/answer", json={"outline": outline})
    settle(run_id)
    assert client.get("/api/runs").json()[0]["title"] == "Mine"
    assert client.get(f"/api/runs/{run_id}").json()["post"]["markdown"].startswith("# Mine")
    assert client.delete(f"/api/runs/{run_id}").status_code == 204
    assert client.get(f"/api/runs/{run_id}").status_code == 404


def test_bad_requests_are_explained(client: TestClient, settle: Callable[[str], RunView]) -> None:
    assert client.post("/api/runs", json=BRIEF | {"topic": " "}).status_code == 422
    run_id = client.post("/api/runs", json=BRIEF).json()["id"]
    settle(run_id)
    bad = client.post(f"/api/runs/{run_id}/answer", json={"mode": "psychic"})
    assert bad.status_code == 422 and "mode" in str(bad.json())
    assert client.post(f"/api/runs/{run_id}/retry").status_code == 409
    assert client.post("/api/runs/nope/stop").status_code == 404


def test_keys_go_in_but_never_come_out(client: TestClient) -> None:
    assert client.get("/api/setup").json()["search"] == "duckduckgo"
    reply = client.put("/api/keys", json={"tavily": "tvly-very-secret"})
    assert reply.json()["search"] == "tavily"
    assert "very-secret" not in reply.text + client.get("/api/setup").text
    assert client.put("/api/keys", json={"tavily": ""}).json()["search"] == "duckduckgo"


@pytest.mark.parametrize(
    "headers", [{"host": "evil.example"}, {"origin": "https://evil.example"}, {"origin": "null"}]
)
def test_other_sites_cannot_use_the_app(client: TestClient, headers: dict[str, str]) -> None:
    assert client.post("/api/runs", json=BRIEF, headers=headers).status_code == 403
    assert client.get("/api/runs").json() == []


def test_an_extra_host_can_be_allowed(runs: Runs) -> None:
    app = create_app(Settings(), runs, allowed_hosts=frozenset({"blog.lan"}))
    assert TestClient(app, base_url="http://blog.lan").get("/api/runs").status_code == 200


@pytest.fixture
def live(runs: Runs) -> Iterator[str]:
    """The app on a real port, because the test client cannot read an endless stream."""
    config = uvicorn.Config(
        create_app(Settings(), runs), port=0, log_level="error", timeout_graceful_shutdown=1
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        threading.Event().wait(0.02)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join(10)
    assert not thread.is_alive()


def test_changes_arrive_as_they_happen(live: str, runs: Runs, model: FakeModel) -> None:
    import httpx

    run_id = httpx.post(f"{live}/api/runs", json=BRIEF).json()["id"]
    kinds, answers = [], iter([{}, {}])
    with httpx.stream("GET", f"{live}/api/runs/{run_id}/events", timeout=10) as reply:
        assert reply.headers["content-type"].startswith("text/event-stream")
        for line in reply.iter_lines():
            if not line.startswith("data: "):
                continue
            message = json.loads(line[6:])
            kinds.append(message["type"])
            view = message.get("view", {})
            if view.get("status") == "waiting":
                httpx.post(f"{live}/api/runs/{run_id}/answer", json=next(answers))
            if view.get("status") == "done":
                break
    assert kinds[0] == "view" and {"text", "progress"} <= set(kinds)
