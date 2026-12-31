import logging
import os
from time import perf_counter

from evaluation.evaluator import evaluate_response
from observability.database import get_all_runs, initialize_database, save_workflow
from observability.tracer import AgentTracer
from settings import MODEL
from workflows.graph import app

log = logging.getLogger(__name__)


def run(topic, *, case=None, deep=False):
    topic = topic.strip()
    if not 1 <= len(topic) <= 1000:
        raise ValueError("Enter 1 to 1000 characters.")
    initialize_database()
    tracer = AgentTracer()
    start = perf_counter()
    evaluation = {"model": MODEL}
    error = None
    result = {}
    config = {"callbacks": [tracer], "metadata": {"local_id": tracer.trace_id}}
    try:
        if os.getenv("ENABLE_LANGFUSE") == "1":
            from langfuse.langchain import CallbackHandler

            config["callbacks"].append(CallbackHandler())
        result = app.invoke({"topic": topic}, config=config)
        evaluation.update(evaluate_response(result["review"]))
        if case:
            from evaluation.benchmark import measure

            evaluation["benchmark"] = measure(case, result["article"], deep)
    except Exception as exc:  # noqa: BLE001 - record provider failures without logging prompts
        error = type(exc).__name__
        log.error("Run %s failed (%s)", tracer.trace_id, error)
    duration = perf_counter() - start
    tokens = [t.get("total_tokens") for t in tracer.traces]
    total = sum(tokens) if tokens and None not in tokens else None
    save_workflow(
        tracer.trace_id,
        topic,
        "FAILED" if error else "SUCCESS",
        duration,
        total,
        evaluation,
        tracer.traces,
        error,
    )
    row = get_all_runs(trace_id=tracer.trace_id)[0]
    return {**row, "article": result.get("article"), "research": result.get("research")}
