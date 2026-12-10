"""Compare actual returned outputs and effective stacks with operator taps enabled/disabled."""

import sys, json
from pathlib import Path

root = Path(sys.argv[1])
n = int(sys.argv[2])
case = root / f"export/tp{n}-sync-100"
from functools import lru_cache


@lru_cache(None)
def raw_digest(path, rank, stage, live):
    import hashlib, torch

    file = Path(path) / f"s{stage}-r{rank}.pt"
    if not file.exists():
        return None
    obj = torch.load(file, map_location="cpu", mmap=True, weights_only=False).get("out")
    if not torch.is_tensor(obj):
        return None
    part = obj[:, :live] if obj.ndim >= 3 else obj[:live]
    return hashlib.sha256(
        part.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    ).hexdigest()


runs = json.loads((case / "runs.json").read_text())
out = {}
for role in ("small", "large", "padded"):
    s = [
        r
        for r in runs
        if r["exit"] == 0
        and r["source"].startswith("8388")
        and r["role"] == role
        and r["deep"]
    ]
    t = max(
        (r for r in s if r["probed"]),
        key=lambda r: (Path(r["path"]).parent / "client-status.json").stat().st_mtime,
    )
    out[role] = {}
    for r in s:
        if r["probed"]:
            continue
        errors = []
        absent = []
        for rank in range(n):
            recs = [
                [
                    json.loads(l)
                    for l in (Path(x["path"]) / f"stages-{rank}.jsonl")
                    .read_text()
                    .splitlines()
                ]
                for x in (r, t)
            ]
            assert len(recs[0]) == len(recs[1])
            for a, b in zip(*recs):
                assert a["stage"] == b["stage"]
                aout, bout = [
                    x.get("output_hash")
                    or raw_digest(
                        w["path"], rank, x["stage"], sum(row[2] for row in x["rows"])
                    )
                    for x, w in [(a, r), (b, t)]
                ]
                match = None if not (aout and bout) else aout == bout
                if match is None:
                    absent.append([rank, a["stage"]])
                if match is False or a["stack_hash"] != b["stack_hash"]:
                    errors.append(
                        dict(
                            rank=rank,
                            stage=a["stage"],
                            output_matches=match,
                            stack_matches=a["stack_hash"] == b["stack_hash"],
                        )
                    )
        out[role][r["id"]] = dict(
            against=t["id"],
            ranks=n,
            stages=len(recs[0]),
            differences=errors,
            returned_output_hash_unavailable=absent,
        )
(case / "instrumentation-check.json").write_text(json.dumps(out, indent=2) + "\n")
