"""Cross-check all bounded dense/padded historical stage sequences, comparing logical member IDs."""

from pathlib import Path
import sys, json

root = Path(sys.argv[1])
n = int(sys.argv[2])
case = f"tp{n}-sync-100"
dest = root / "export" / case
sources = json.loads((root / "paths.json").read_text())[case]
runs = json.loads((dest / "runs.json").read_text())


def normal(op, rows, width):
    return [
        op,
        [[r[0].split("qualC8s")[-1].split("-")[0], *r[1:]] for r in rows],
        width or sum(r[2] for r in rows),
    ]


res = {}
for role, route in zip(("small", "padded"), sources):
    historical = {}
    for rank in range(n):
        hh = json.loads((Path(route) / f"padRecovery-rank{rank}.json").read_text())
        historical[rank] = [
            normal(*item[3][:3])
            for item in hh["rows"]
            if item[2] == "stage" and item[3][1]
        ]
    for rec in runs:
        if (
            rec["role"] != role
            or rec["exit"] != 0
            or not rec["source"].startswith("8388")
        ):
            continue
        d = Path(rec["path"])
        checks = []
        for rank in range(n):
            p = d / f"timeline-{rank}.json"
            if not p.exists():
                continue
            seq = [normal(*row) for row in json.loads(p.read_text())]
            good = [raw == ref for raw, ref in zip(seq, historical[rank])]
            checks.append(
                dict(
                    rank=rank,
                    stages=len(seq),
                    identical=sum(good),
                    first_difference=next(
                        (i for i, ok in enumerate(good) if not ok), None
                    ),
                )
            )
        res[rec["id"]] = dict(role=role, checks=checks)
(dest / "historical-trajectory.json").write_text(json.dumps(res, indent=2) + "\n")
