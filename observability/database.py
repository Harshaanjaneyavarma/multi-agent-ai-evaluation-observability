import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

DB_PATH = Path(
    os.getenv("TRACE_DB", Path(__file__).resolve().parent.parent / "traces.db")
)


def initialize_database():

    with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS workflow_runs (
                trace_id TEXT PRIMARY KEY,
                timestamp TEXT,
                topic TEXT,
                status TEXT,
                execution_time REAL,
                total_tokens INTEGER,
                overall_score REAL,
                verdict TEXT,
                evaluation TEXT,
                agent_traces TEXT,
                error_type TEXT
            )
        """)


def save_workflow(
    trace_id, topic, status, duration, total_tokens, evaluation, traces, error_type=None
):

    with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn, conn:
        conn.execute(
            """
            INSERT INTO workflow_runs
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                trace_id,
                datetime.now(UTC).isoformat(),
                topic,
                status,
                round(duration, 2),
                total_tokens,
                evaluation.get("overall_score"),
                evaluation.get("verdict"),
                json.dumps(evaluation),
                json.dumps(traces),
                error_type,
            ),
        )


def get_all_runs(limit=500, offset=0, trace_id=None):
    initialize_database()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM workflow_runs WHERE (? IS NULL OR trace_id=?)
            ORDER BY timestamp DESC LIMIT ? OFFSET ?
        """,
            (trace_id, trace_id, limit, offset),
        ).fetchall()
    runs = []
    for row in rows:
        run = dict(row)
        for key in ("evaluation", "agent_traces"):
            run[key] = json.loads(run[key])
        runs.append(run)
    return runs
