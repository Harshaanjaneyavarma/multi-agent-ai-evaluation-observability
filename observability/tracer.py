import time
import uuid

from langchain_core.callbacks import BaseCallbackHandler


class AgentTracer(BaseCallbackHandler):
    def __init__(self):
        self.trace_id = str(uuid.uuid4())
        self.active_runs = {}
        self.traces = []

    def on_chat_model_start(
        self, serialized, messages, *, run_id, metadata=None, **kwargs
    ):
        metadata = metadata or {}

        self.active_runs[run_id] = {
            "agent": metadata.get("langgraph_node", "unknown"),
            "start": time.perf_counter(),
        }

    def on_llm_end(self, response, *, run_id, **kwargs):

        run = self.active_runs.pop(run_id, None)

        if run is None:
            return

        duration = time.perf_counter() - run["start"]

        message = response.generations[0][0].message

        usage = message.usage_metadata or {}

        self.traces.append(
            {
                "agent": run["agent"],
                "status": "SUCCESS",
                "duration_seconds": round(duration, 2),
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
        )

    def on_llm_error(self, error, *, run_id, **kwargs):

        run = self.active_runs.pop(run_id, None)

        if run is None:
            return

        duration = time.perf_counter() - run["start"]

        self.traces.append(
            {
                "agent": run["agent"],
                "status": "FAILED",
                "duration_seconds": round(duration, 2),
                "error": type(error).__name__,
            }
        )
