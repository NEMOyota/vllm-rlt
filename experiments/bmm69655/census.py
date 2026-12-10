"""Summarize observed scheduler geometries without inventing unrecorded kernel launches."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

base = Path("/home/nemo/experiments/pr257-final.ml6Bng/runs")
fields = [
    "tp",
    "source",
    "phase",
    "op",
    "depths",
    "live_tokens",
    "reported_pad",
    "mode",
    "path",
    "stages",
]
with Path(sys.argv[1]).open("w") as out:
    w = csv.writer(out)
    w.writerow(fields)
    for tp in (1, 2, 4):
        for pattern in (
            ["tp1-tp1-A-async-200/*/data/padExact-rank0.json"]
            if tp == 1
            else [
                f"natural-tp{tp}-{arm}-sync-100-*/*/data/padRecovery-rank0.json"
                for arm in ("B", "C")
            ]
        ):
            files = sorted(base.glob(pattern))
            if not files:
                continue
            p = files[0]
            groups = Counter()
            for row in json.loads(p.read_text())["rows"]:
                if row[2] != "stage":
                    continue
                op, spans, pad, mode, path = row[3]
                if not spans:
                    continue
                phases = {s[4] for s in spans}
                phase = "mixed" if len(phases) > 1 else "prefill" if True in phases else "decode"
                groups[
                    phase,
                    op,
                    "/".join(map(str, sorted({s[3] for s in spans}))),
                    sum(s[2] for s in spans),
                    pad,
                    mode,
                    path,
                ] += 1
            for k, n in groups.items():
                w.writerow([tp, str(p.relative_to(base)), *k, n])
