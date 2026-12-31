import json
import os
from pathlib import Path

CASES = json.loads(
    (Path(__file__).resolve().parents[1] / "datasets/test_cases.json").read_text()
)


def coverage(text, terms):
    missing = [term for term in terms if term.casefold() not in text.casefold()]
    return {"coverage": round(1 - len(missing) / len(terms), 3), "missing": missing}


def measure(case, article, deep=False):
    report = coverage(article, case["terms"])
    report["reference"] = case["reference"]
    if deep:
        os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
        from deepeval.metrics import BaseMetric
        from deepeval.test_case import LLMTestCase

        class TermCoverage(BaseMetric):
            threshold = 0.75

            def measure(self, test_case, *args, **kwargs):
                self.score = coverage(test_case.actual_output, case["terms"])[
                    "coverage"
                ]
                self.success = self.score >= self.threshold
                return self.score

            async def a_measure(self, test_case, *args, **kwargs):
                return self.measure(test_case)

            def is_successful(self):
                return self.success

            @property
            def __name__(self):
                return "Term coverage"

        metric = TermCoverage()
        test = LLMTestCase(
            input=case["topic"],
            actual_output=article,
            expected_output=case["reference"],
        )
        metric.measure(test)
        report["deepeval_pass"] = metric.is_successful()
    return report
