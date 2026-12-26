"""Record a real run, so the app can play it back to someone without a model.

uv run scripts/record_sample.py python "What changed in Python 3.15" --model qwen3.5:4b
"""

from __future__ import annotations

import argparse
import json
import queue
import time
from pathlib import Path

from blog_agent.llm import LiveModel
from blog_agent.runs import Runs
from blog_agent.schemas import Brief, OutlineAnswer, StrategyAnswer
from blog_agent.search import LiveSearch
from blog_agent.settings import Settings

SAMPLES = Path(__file__).parents[1] / "web" / "src" / "samples"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("topic")
    parser.add_argument("--audience", default="")
    parser.add_argument("--length", default="short")
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", help="Choose this over what the model suggests.")
    args = parser.parse_args()

    settings = Settings()
    runs = Runs(LiveModel(settings), LiveSearch(settings), max_parallel=settings.max_parallel)
    messages: queue.Queue[tuple[float, dict]] = queue.Queue()
    begun = time.monotonic()
    run_id = runs.start(
        Brief(
            topic=args.topic,
            audience=args.audience,
            length=args.length,
            provider=args.provider,
            model=args.model,
        )
    )
    runs.watch(run_id, lambda m: messages.put((round(time.monotonic() - begun, 2), m)))
    events = []
    while True:
        at, message = messages.get()
        events.append([at, message])
        view = message.get("view")
        if view is None:
            continue
        if view["log"]:
            print(f"{at:7.1f}s  {view['status']:8} {view['log'][-1]['text']}", flush=True)
        if view["status"] == "waiting":
            print(json.dumps(view[view["review"]], indent=1, ensure_ascii=False), flush=True)
            answers = {"strategy": StrategyAnswer(mode=args.mode), "outline": OutlineAnswer()}
            runs.answer(run_id, answers[view["review"]])
        elif view["status"] != "working":
            break
    if view["status"] != "done":
        raise SystemExit(view["error"])
    SAMPLES.mkdir(parents=True, exist_ok=True)
    path = SAMPLES / f"{args.name}.json"
    path.write_text(
        json.dumps(only_changes(events), ensure_ascii=False, separators=(",", ":")), "utf-8"
    )
    print(view["post"]["markdown"])
    print("CHECKS", view["post"]["checks"])
    print(f"{path}: {path.stat().st_size >> 10} kB, {len(events)} events, {events[-1][0]} s")


def only_changes(events: list) -> list:
    """Replace every view after the first with the parts that changed."""
    small, last = [], {}
    for at, message in events:
        if message["type"] == "view":
            view = message["view"]
            changed = {k: v for k, v in view.items() if last.get(k) != v}
            message = {"type": "patch" if last else "view", "view": changed}
            last = view
            if not changed:
                continue
        elif message["type"] == "text":
            section = last["sections"][str(message["id"])]
            section["text"] += message["text"]
        small.append([at, message])
    return small


if __name__ == "__main__":
    main()
