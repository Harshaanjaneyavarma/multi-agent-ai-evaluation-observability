"""Replay a complete, error-free raw candidate export using the unchanged grade and guard."""

import json
import sys

from lab.engine import check_sources, grade, guard, route


def replay(data):
    if data["config"]["mode"] != "ollama":
        raise ValueError("Use an original Ollama export.")
    rows = [r for r in data["rows"] if r["arm"] == "candidate"]
    if not rows or any(r["issue"] for r in rows):
        raise ValueError("Expected successful extraction records.")
    for r in rows:
        raw = r["facts"]
        if data["config"].get("hybrid"):
            raw = next(
                span for span in reversed(r["spans"]) if span["stage"] == "extract"
            )["raw_facts"]
        facts, changes = check_sources(r["documents"], raw)
        state = dict(docs=r["documents"], facts=facts, issue="", spans=[])
        state.update(route(state))
        state["final"] = (
            guard(state)["final"] if state["proposed"] == "READY" else state["proposed"]
        )
        yield dict(
            packet=r["id"],
            before=r["passed"],
            after=grade(r, state)["passed"],
            final=state["final"],
            changes=changes,
        )


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        results = list(replay(json.load(f)))
    print(json.dumps(results, indent=2))
    print("Replay passes", sum(x["after"] for x in results), "of", len(results))
