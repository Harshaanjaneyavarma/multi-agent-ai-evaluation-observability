import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api import app
from lab.engine import grade, graph
from lab.experiments import PACKETS, Spec, launch
from lab.store import read
from observability import database


class LabTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(database, "DB_PATH", Path(tmp.name) / "db"))

    def test_pair(self):
        data = launch(Spec())
        self.assertEqual(data["gate"], "HOLD")
        self.assertEqual(data["summary"]["candidate"]["passed"], 0.95)
        self.assertEqual(data["summary"]["baseline"]["passed"], 0.65)
        self.assertEqual(data["outcomes"]["P16"], "Regression")
        self.assertEqual(data["paired_p"], 0.0703125)
        self.assertEqual(launch(Spec(repair=True))["gate"], "PASS")

    def test_failure_and_retry(self):
        with patch("lab.engine.ChatOllama") as cls:
            cls.return_value.invoke.return_value = SimpleNamespace(
                content='{"facts":[{"document":"D99","value":"signed"}]}',
                usage_metadata={"total_tokens": 10},
            )
            result = launch(Spec(mode="ollama", size=4))
            self.assertEqual(result["summary"]["baseline"]["errors"], 4)
            self.assertEqual(result["rows"][0]["tokens"], 20)
            self.assertEqual(result["gate"], "HOLD")
            self.assertNotIn("expected", str(cls.return_value.invoke.call_args))
            cls.return_value.invoke.side_effect = ConnectionError()
            result = launch(Spec(mode="ollama", size=4))
            self.assertEqual(result["rows"][0]["attempts"], 1)

    def test_guard(self):
        with patch("lab.engine.ChatOllama") as cls:
            cls.return_value.invoke.return_value = SimpleNamespace(
                content='{"facts":[{"document":"D1","value":"signed"},{"document":"D2","value":"attached"}]}',
                usage_metadata={},
            )
            s = graph.invoke(
                {
                    "docs": PACKETS[5]["documents"],
                    "arm": "baseline",
                    "mode": "ollama",
                    "model": "mock",
                    "prompt": "test",
                    "attempts": 0,
                    "spans": [],
                }
            )
            self.assertEqual(s["proposed"], "READY")
            self.assertEqual(s["final"], "HOLD")
            self.assertEqual(grade(PACKETS[5], s)["wrong_values"], ["D1"])

    def test_audit(self):
        c = TestClient(app)
        uid = c.post("/experiments", json={"size": 4}).json()["id"]
        self.assertEqual(c.get("/experiments").json()[0]["id"], uid)
        self.assertEqual(c.get("/experiments/" + uid).json()["gate"], "HOLD")
        for label in ["DISPUTE", "CONFIRM"]:
            self.assertEqual(
                c.post(
                    f"/experiments/{uid}/reviews/P01",
                    json={"actor": "AB", "label": label, "note": "Checked source"},
                ).status_code,
                201,
            )
        self.assertEqual(len(read(uid)["reviews"]), 2)
        self.assertEqual(len(read(uid)["rows"]), 8)

    def test_app(self):
        page = AppTest.from_file(
            str(Path("pages/1_Experiments.py").resolve()), default_timeout=20
        ).run()
        self.assertFalse(page.exception)
        page.sidebar.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[3].value, "1")
        page.sidebar.checkbox[0].check().run()
        page.sidebar.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[3].value, "0")

    def test_live_valid_mock(self):
        with patch("lab.engine.ChatOllama") as cls:
            cls.return_value.invoke.return_value = SimpleNamespace(
                content='{"facts":[{"document":"D1","value":"signed"},{"document":"D2","value":"attached"}]}',
                usage_metadata={"total_tokens": 10},
            )
            result = launch(
                Spec(
                    mode="ollama",
                    size=4,
                    candidate_prompt="Use only evidence provided.",
                )
            )
            prompts = [
                call.args[0][0][1] for call in cls.return_value.invoke.call_args_list
            ]
            self.assertIn(
                "Use only evidence provided.", [p.splitlines()[0] for p in prompts]
            )
            self.assertTrue(result["rows"][0]["passed"])
            self.assertEqual(result["summary"]["candidate"]["tokens"], 50)
            self.assertEqual(result["gate"], "HOLD")

    def test_p03_unknown_id_then_recovery(self):
        packet = PACKETS[2]
        self.assertEqual(packet["id"], "P03")
        with patch("lab.engine.ChatOllama") as cls:
            cls.return_value.invoke.side_effect = [
                SimpleNamespace(
                    content='{"facts":[{"document":"D1","value":"signed"},{"document":"D2","value":"unsigned"}]}',
                    usage_metadata={},
                ),
                SimpleNamespace(
                    content='{"facts":[{"document":"D1","value":"signed"}]}',
                    usage_metadata={},
                ),
            ]
            state = graph.invoke(
                dict(
                    docs=packet["documents"],
                    arm="candidate",
                    mode="ollama",
                    model="mock",
                    prompt="extract",
                    attempts=0,
                    spans=[],
                )
            )
            schema = cls.call_args.kwargs["format"]
            self.assertEqual(
                schema["$defs"]["Fact"]["properties"]["document"]["enum"], ["D1"]
            )
            self.assertEqual(schema["properties"]["facts"]["maxItems"], 1)
            self.assertEqual(state["spans"][0]["issue"], "Unknown source ID")
            self.assertEqual(state["final"], "MISSING")
            self.assertTrue(grade(packet, state)["passed"])

    def test_source_policy(self):
        from lab.engine import check_sources

        docs = {
            "D1": "Archived referral: signed.",
            "D2": "Referral has no signature.",
            "D3": "Referral: signed.",
            "D4": "Note: attached",
            "D5": "Intake: received",
        }
        raw = [{"document": key, "value": "signed"} for key in docs]
        facts, adjustments = check_sources(docs, raw)
        self.assertEqual(len(adjustments), 4)
        self.assertEqual([f["value"] for f in facts], ["unsigned", "signed"])
        self.assertEqual(raw[1]["value"], "signed")

    def test_opposing_referrals(self):
        from lab.engine import check_sources, route

        docs = {
            "D4": "Referral: unsigned.",
            "D5": "Referral: signed.",
            "D6": "Plan form: attached.",
        }
        raw = [
            {"document": k, "value": v}
            for k, v in zip(docs, ["signed", "missing", "attached"])
        ]
        facts, changes = check_sources(docs, raw)
        self.assertEqual(
            [f["value"] for f in facts], ["unsigned", "signed", "attached"]
        )
        self.assertEqual(len(changes), 2)
        self.assertEqual(raw[1]["value"], "missing")
        self.assertEqual(route({"facts": facts, "spans": []})["proposed"], "CONFLICT")

    def test_no_positive_inference(self):
        from lab.engine import check_sources

        for text in [
            "Referral: signed?",
            "Referral: signed pending verification.",
            "Referral: not yet signed.",
        ]:
            raw = [{"document": "D7", "value": "missing"}]
            self.assertEqual(check_sources({"D7": text}, raw), (raw, []))
