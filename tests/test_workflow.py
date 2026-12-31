import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from api import app
from evaluation.benchmark import CASES
from evaluation.evaluator import evaluate_response
from observability import database
from service import run

review = {
    "relevance": 8,
    "clarity": 9,
    "completeness": 9,
    "factual_errors": 0,
    "unsupported_claims": 0,
    "feedback": "Clear.",
}


def reply(content):
    message = AIMessage(
        content=content,
        usage_metadata={"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
    )
    return ChatResult(generations=[ChatGeneration(message=message)])


def responses():
    return [
        reply("notes"),
        reply("A goal, a plan and tools."),
        reply(json.dumps(review)),
    ]


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(
            patch.object(database, "DB_PATH", Path(temp.name) / "test.db")
        )
        self.client = TestClient(app)
        self.enterContext(patch.dict("os.environ", ENABLE_LANGFUSE="0"))

    def test_scores(self):
        self.assertEqual(evaluate_response(review)["overall_score"], 9.2)
        self.assertEqual(
            evaluate_response(dict(review, factual_errors=4))["verdict"], "NEEDS REVIEW"
        )
        with self.assertRaises(ValidationError):
            evaluate_response(dict(review, clarity=11))

    def test_api(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(
            self.client.post("/runs", json={"topic": " "}).status_code, 422
        )
        self.assertEqual(self.client.get("/runs/missing").status_code, 404)
        with patch.object(ChatOllama, "_generate", side_effect=responses()):
            response = self.client.post("/runs", json={"topic": "AI"})
        self.assertEqual(response.status_code, 201, response.text)
        row = response.json()
        self.assertEqual(row["total_tokens"], 60)
        self.assertEqual(
            [t["agent"] for t in row["agent_traces"]],
            ["researcher", "writer", "reviewer"],
        )
        self.assertEqual(
            self.client.get("/runs/" + row["trace_id"]).json()["verdict"], "PASS"
        )
        self.assertEqual(len(self.client.get("/runs").json()), 1)

    def test_failure(self):
        with patch.object(ChatOllama, "_generate", side_effect=ConnectionError()):
            response = self.client.post("/runs", json={"topic": "AI"})
        self.assertEqual(response.status_code, 502)
        row = database.get_all_runs()[0]
        self.assertEqual(row["status"], "FAILED")
        self.assertEqual(row["agent_traces"][0]["status"], "FAILED")
        self.assertIsNone(row["total_tokens"])

    def test_retry(self):
        items = responses()
        items.insert(2, reply("broken"))
        with patch.object(ChatOllama, "_generate", side_effect=items):
            row = run("test", case=CASES[0])
        self.assertEqual(row["evaluation"]["benchmark"]["coverage"], 1)
        self.assertEqual(row["total_tokens"], 80)

    def test_dashboard(self):
        page = AppTest.from_file(
            str(Path("dashboard.py").resolve()), default_timeout=15
        ).run()
        self.assertFalse(page.exception)
        with patch.object(ChatOllama, "_generate", side_effect=responses()):
            page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[0].value, "1")
