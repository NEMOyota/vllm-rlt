"""Build the review table from JUnit node IDs and the exact feature checkout."""

import ast
import csv
from collections import Counter
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parents[1] / "checks/cpu"


def aggregate(root):
    rev = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    assert rev == (HERE / "identity").read_text().splitlines()[0]
    tree = ET.parse(HERE / "pd.xml")
    counts = Counter()
    for case in tree.iter("testcase"):
        assert not any(
            case.find(tag) is not None for tag in ("failure", "error", "skipped")
        )
        counts[
            case.get("classname").replace(".", "/") + ".py",
            case.get("name").split("[")[0],
        ] += 1
    total = Counter()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["module", "line", "test", "cases", "scope"])
    for path in sorted({k[0] for k in counts}, reverse=True):
        module = ast.parse((root / path).read_text())
        for fun in module.body:
            if not isinstance(
                fun, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) or not fun.name.startswith("test_"):
                continue
            line = fun.lineno
            if path.endswith("graphs.py"):
                group = (
                    "Decode replay and shared graph gates"
                    if line < 344
                    else "Prefill replay and logical spans"
                )
            elif line < 189:
                group = "Prompt boundaries and handoff identity"
            elif line in {237, 313, 353, 400, 462}:
                group = "Cache plan, TP mapping and feature gates"
            elif line in {525, 634}:
                group = "Trusted proxy and example client"
            else:
                group = "Control steps, page leases, cancellation and progress"
            n = counts.pop((path, fun.name))
            total[group] += n
            out.writerow([path, line, fun.name, n, group])
    assert not counts and sum(total.values()) == 134
    for group, n in total.items():
        print(n, group, file=sys.stderr)


if __name__ == "__main__":
    aggregate(Path(sys.argv[1]))
