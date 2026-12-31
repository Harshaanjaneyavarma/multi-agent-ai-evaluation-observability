"""Generate the standalone demo from two real runs of the parser fixtures."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from lab.experiments import Spec, launch
from observability import database


def build():
    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(database, "DB_PATH", Path(folder) / "fixtures.db"),
    ):
        runs = [launch(Spec(repair=repair)) for repair in (False, True)]
    payload = json.dumps(runs).replace("<", "\\u003c")
    template = Path("lab/demo.template").read_text()
    Path("demo.html").write_text(template.replace("__RUNS__", payload))


if __name__ == "__main__":
    build()
