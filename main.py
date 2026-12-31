import argparse
import json

from evaluation.benchmark import CASES
from service import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("topic", nargs="?", default="What is Agentic AI?")
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--deep", action="store_true", help="Run dataset with DeepEval")
    args = parser.parse_args()
    failed = False
    for case in CASES if args.batch or args.deep else [None]:
        row = run(case["topic"] if case else args.topic, case=case, deep=args.deep)
        print(json.dumps(row, indent=2, ensure_ascii=False))
        if row["status"] == "FAILED":
            failed = True
            print("Check Ollama, installed model and optional dependencies.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
