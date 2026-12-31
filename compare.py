import argparse
import json
from pathlib import Path

from lab.experiments import Spec, launch
from settings import MODEL


def main():
    p = argparse.ArgumentParser(description="Compare two packet extraction strategies")
    p.add_argument("--live", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--candidate", default=MODEL)
    p.add_argument(
        "--gate", action="store_true", help="Exit 2 if the live comparison is held"
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.gate and not args.live:
        p.error("Fixture data cannot gate a live change")
    data = launch(
        Spec(
            mode="ollama" if args.live else "fixture",
            size=4 if args.smoke else 20,
            candidate=args.candidate,
        )
    )
    print(
        json.dumps(
            {k: v for k, v in data.items() if k not in ("rows", "reviews")}, indent=2
        )
    )
    if args.output:
        args.output.write_text(json.dumps(data, indent=2))
    return 2 if args.gate and data["gate"] != "PASS" else 0


if __name__ == "__main__":
    raise SystemExit(main())
