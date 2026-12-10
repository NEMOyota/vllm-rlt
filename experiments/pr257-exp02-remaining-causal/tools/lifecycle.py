import json, sys
from pathlib import Path

src, dest = map(Path, sys.argv[1:])
for c in ["tp2-sync-100", "tp4-sync-100", "tp2-async-100", "tp4-async-168"]:
    out = {}
    for arm in "BC":
        d = src / c / arm / "data"
        ev = list(
            map(json.loads, (d / "natural-preempt.jsonl").read_text().splitlines())
        )
        stages = [
            r
            for r in json.loads((d / "padRecovery-rank0.json").read_text())["rows"]
            if r[2] == "stage" and r[3][1]
        ]
        out[arm] = []
        for e in ev:
            qual = "qualC8s" in e["request"]
            after = [
                (i, r[3][0], s)
                for i, r in enumerate(stages)
                for s in r[3][1]
                if r[0] > e["ts"] and s[0] == e["request"]
            ]
            out[arm].append(
                dict(
                    wave="fixed" if qual else "free",
                    victim=e,
                    stages_before_eviction=sum(r[0] < e["ts"] for r in stages)
                    if qual
                    else None,
                    first_fixed_resubmission=after[0] if after else None,
                    refcount_history="not exported",
                )
            )
    dst = dest / c
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "preemption-timeline.json").write_text(json.dumps(out, indent=2))
    print(
        c,
        [
            (e["stages_before_eviction"], e["first_fixed_resubmission"])
            for e in out["B"]
            if e["wave"] == "fixed"
        ][:3],
    )
