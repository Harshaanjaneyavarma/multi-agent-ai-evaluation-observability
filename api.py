from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field

from lab.experiments import Spec, launch, report
from lab.store import adjudicate, history
from observability.database import get_all_runs
from service import run

app = FastAPI(title="Agent evaluation", version="3.0")


class Request(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    topic: str = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    get_all_runs(1)
    return {"storage": "ok"}


@app.post(
    "/runs",
    status_code=201,
    responses={502: {"description": "Workflow failed, see error_type and trace_id"}},
)
def execute(body: Request, response: Response):
    result = run(body.topic)
    if result["status"] == "FAILED":
        response.status_code = 502
    return result


@app.get("/runs")
def workflow_history(
    limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)
):
    return get_all_runs(limit, offset)


@app.get("/runs/{trace_id}")
def detail(trace_id: str):
    rows = get_all_runs(trace_id=trace_id)
    if not rows:
        raise HTTPException(404, "Trace not found")
    return rows[0]


class Decision(BaseModel):
    actor: str
    label: str
    note: str


@app.post("/experiments", tags=["Experiments"])
def compare(spec: Spec):
    """Synchronous paired run. A full comparison uses 40 extractions plus retries."""
    return launch(spec)


@app.get("/experiments", tags=["Experiments"])
def recent():
    return history()


@app.get("/experiments/{uid}", tags=["Experiments"])
def inspect_experiment(uid: str):
    try:
        return report(uid)
    except KeyError as exc:
        raise HTTPException(404, "Unknown experiment") from exc


@app.post("/experiments/{uid}/reviews/{packet}", tags=["Experiments"], status_code=201)
def evaluate_case(uid: str, packet: str, decision: Decision):
    try:
        adjudicate(uid, packet, **decision.model_dump())
    except KeyError as exc:
        raise HTTPException(404, "Unknown packet") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"saved": True}
