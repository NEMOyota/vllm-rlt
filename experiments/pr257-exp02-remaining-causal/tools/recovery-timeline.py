"""Materialize original B/C stage geometry from victim preemption through position 8."""

import json, sys
from pathlib import Path

root = Path(sys.argv[1])
case = "tp4-sync-100"
paths = json.loads((root / "paths.json").read_text())[case]
arms = []
for p in paths:
    d = Path(p)
    stages = [
        row[3]
        for row in json.loads((d / "padRecovery-rank0.json").read_text())["rows"]
        if row[2] == "stage" and row[3][1]
    ]
    geom = []
    for si, row in enumerate(stages):
        op, spans, width = row[:3]
        r = [[s[0].split("qualC8s")[-1].split("-")[0], *s[1:]] for s in spans]
        if (
            any(x[0] == "7" and x[4] and x[1] == 0 and x[2] == 5 for x in r)
            and op == "prelude"
        ):
            start = si
            break
    for si in range(start, len(stages)):
        op, spans, width = stages[si][:3]
        r = [[s[0].split("qualC8s")[-1].split("-")[0], *s[1:]] for s in spans]
        if any(x[0] == "7" and x[1] > 8 for x in r):
            break
        geom.append(dict(stage=si, op=op, rows=r, width=width or sum(x[2] for x in r)))
    arms.append(geom)
res = []
for a, b in zip(*arms, strict=True):
    assert (a["stage"], a["op"], a["rows"]) == (b["stage"], b["op"], b["rows"])
    res.append(
        dict(stage=a["stage"], op=a["op"], rows=a["rows"], B=a["width"], C=b["width"])
    )
(root / "export" / case / "historical-victim-resume-geometry.json").write_text(
    json.dumps(res, indent=2) + "\n"
)
