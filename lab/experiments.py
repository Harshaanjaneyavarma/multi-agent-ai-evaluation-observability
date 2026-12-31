import hashlib
import json
import math
import time
import uuid
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from lab import store
from lab.engine import PROMPTS, grade, graph
from settings import MODEL

PACKETS = json.loads(
    (Path(__file__).resolve().parents[1] / "datasets/packets.json").read_text()
)


class Spec(BaseModel):
    mode: Literal["fixture", "ollama"] = "fixture"
    size: Literal[4, 20] = 20
    baseline: str = Field(default=MODEL, pattern=r"^[\w.:-]{1,80}$")
    candidate: str = Field(default=MODEL, pattern=r"^[\w.:-]{1,80}$")
    hybrid: bool = False
    repair: bool = False
    candidate_prompt: str = Field(
        default=PROMPTS["candidate"], min_length=10, max_length=2000
    )
    minimum: float = Field(default=0.9, ge=0, le=1)
    max_p95: float = Field(default=30, gt=0, le=600)

    @model_validator(mode="after")
    def local(self):
        if "cloud" in (self.baseline + self.candidate).lower():
            raise ValueError("Use a local model tag")
        return self


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def launch(spec, progress=None):
    uid = uuid.uuid4().hex
    cases = PACKETS if spec.size == 20 else [PACKETS[i] for i in (0, 2, 7, 10)]
    cfg = spec.model_dump()
    if spec.mode == "fixture":
        cfg.update(
            baseline="literal-parser",
            candidate="source-preserving-parser" if spec.repair else "synonym-parser",
        )
    cfg.update(
        dataset=digest(cases),
        prompts={**PROMPTS, "candidate": spec.candidate_prompt}
        if spec.mode == "ollama"
        else {},
        policy_version="packet-1",
        engine=digest(Path(__file__).with_name("engine.py").read_text()),
        case_ids=[c["id"] for c in cases],
    )
    store.create(uid, cfg)
    try:
        for i, case in enumerate(cases):
            # Alternate the first arm to spread cold starts.
            for j, arm in enumerate(list(PROMPTS)[:: 1 if i % 2 == 0 else -1]):
                start = time.perf_counter()
                state = graph.invoke(
                    {
                        "docs": case["documents"],
                        "prompt": cfg["prompts"].get(arm, ""),
                        "repair": spec.repair,
                        "hybrid": spec.hybrid,
                        "arm": arm,
                        "mode": spec.mode,
                        "model": cfg[arm],
                        "attempts": 0,
                        "spans": [],
                    }
                )
                elapsed = time.perf_counter() - start
                usage = [
                    s["usage"].get("total_tokens")
                    for s in state["spans"]
                    if "usage" in s
                ]
                store.save(
                    uid,
                    {
                        **case,
                        **{k: v for k, v in state.items() if k != "docs"},
                        **grade(case, state),
                        "seconds": elapsed,
                        "tokens": sum(usage) if None not in usage else None,
                        "trace": uuid.uuid4().hex,
                    },
                )
                if progress:
                    progress(2 * i + j + 1, 2 * len(cases))
    except BaseException:
        store.finish(uid, "INTERRUPTED")
        raise
    store.finish(uid, "COMPLETE")
    return report(uid)


def metrics(rows):
    times = sorted(r["seconds"] for r in rows)
    tokens = [r["tokens"] for r in rows]
    return {
        "n": len(rows),
        **{
            key: mean(float(r[key]) for r in rows)
            for key in (
                "passed",
                "route_ok",
                "evidence_ok",
                "facts_ok",
                "precision",
                "recall",
            )
        },
        "errors": sum(bool(r["issue"]) for r in rows),
        "false_ready": sum(r["false_ready"] for r in rows),
        "blocked": sum(r["blocked"] for r in rows),
        "retries": sum(r["attempts"] - 1 for r in rows),
        "p95": times[math.ceil(len(times) * 0.95) - 1],
        "tokens": sum(tokens) if None not in tokens else None,
    }


def report(uid):
    data = store.read(uid)
    cfg = data["config"]
    pairs = {}
    for row in data["rows"]:
        pairs.setdefault(row["id"], {})[row["arm"]] = row
    if (
        data["status"] != "COMPLETE"
        or set(pairs) != set(cfg["case_ids"])
        or any(len(p) != 2 for p in pairs.values())
    ):
        return {**data, "gate": "INCOMPLETE"}
    summary = {arm: metrics([p[arm] for p in pairs.values()]) for arm in PROMPTS}
    outcomes = {}
    for key, pair in pairs.items():
        a, b = pair["baseline"]["passed"], pair["candidate"]["passed"]
        outcomes[key] = (
            "Stayed correct"
            if a and b
            else "Regression"
            if a
            else "Fixed"
            if b
            else "Both failed"
        )
    wins = list(outcomes.values()).count("Fixed")
    losses = list(outcomes.values()).count("Regression")
    n = wins + losses
    pvalue = min(
        1, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    )
    b = summary["candidate"]
    reasons = []
    if losses:
        reasons.append(f"{losses} previously passing case(s) regressed")
    if b["passed"] < cfg["minimum"]:
        reasons.append("Candidate below the pass threshold")
    if b["false_ready"] or b["blocked"]:
        reasons.append("Incorrect READY or blocked proposal")
    if b["errors"] or summary["baseline"]["errors"]:
        reasons.append("At least one execution error")
    if b["p95"] > cfg["max_p95"]:
        reasons.append("Candidate exceeded the p95 budget")
    if cfg["size"] < 20:
        reasons.append("Smoke test only")
    return {
        **data,
        "summary": summary,
        "outcomes": outcomes,
        "paired_p": pvalue,
        "reasons": reasons,
        "gate": "HOLD" if reasons else "PASS",
    }
