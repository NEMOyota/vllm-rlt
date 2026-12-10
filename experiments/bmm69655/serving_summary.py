"""Pair measured throughput per workload/budget and export observed resource usage."""

import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root, dest = map(Path, sys.argv[1:])
groups = defaultdict(lambda: defaultdict(list))
with (dest / "serving-performance.csv").open() as f:
    for row in csv.DictReader(f):
        if int(row["rep"]) >= 0:
            key = (row["budget"], row["case"], int(row["c"]))
            groups[key][row["arm"]].append((int(row["rep"]), float(row["output_tps"])))
rows = []
for (budget, case, c), arms in sorted(groups.items()):
    vals = {
        arm: statistics.median(tps for _, tps in rs)
        for arm, rs in arms.items()
        if sorted(i for i, _ in rs) == [0, 1, 2]
    }
    if vals.keys() != {"A0", "B0", "C0", "B1", "C1"}:
        continue
    rows.append(
        dict(
            budget=budget,
            case=case,
            c=c,
            **vals,
            retention=vals["C1"] / vals["C0"],
            net_gain=vals["C1"] / vals["A0"] - 1,
        )
    )
with (dest / "serving-comparison.csv").open("w") as f:
    w = csv.DictWriter(
        f, fieldnames=["budget", "case", "c", "A0", "B0", "C0", "B1", "C1", "retention", "net_gain"]
    )
    w.writeheader()
    w.writerows(rows)
resources = []
for p in sorted((root / "serving").glob("*/effective.json")):
    arm = p.parent.name
    engine_log = p.parent / "engine.log"
    tokens = (
        re.findall(r"GPU KV cache size: ([0-9,]+) tokens", engine_log.read_text(errors="replace"))
        if engine_log.exists()
        else []
    )
    from collections import Counter

    jit = (
        Counter(
            re.findall(
                r"kernel JIT compilation during inference: ([\w.]+)",
                engine_log.read_text(errors="replace"),
            )
        )
        if engine_log.exists()
        else {}
    )
    for rank in json.loads(p.read_text()):
        rid = rank["rank"]
        di = p.parent / f"route-r{rid}.json"
        trace = json.loads(di.read_text()) if di.exists() else []
        decoded = [x for x in trace if not x["prefill"]]
        gpu = []
        with (p.parent / "gpu.csv").open() as f:
            for row in list(csv.reader(f))[1:]:
                if len(row) == 4 and row[1].strip() == str(rid + 2):
                    gpu.append(int(row[2].split()[0]))
        resources.append(
            dict(
                instance=arm,
                jit_warnings_instance=dict(jit),
                rank=rid,
                blocks=rank["blocks"],
                effective_kv_tokens=int(tokens[-1].replace(",", "")) if tokens else None,
                groups=rank["groups"],
                graphs=rank["graph_count"],
                capture=rank["capture_samples"],
                gpu_peak_mib=max(gpu, default=None),
                diag_decode_calls=len(decoded),
                diag_graph=sum(x["path"] == "graph" for x in decoded),
                diag_eager=sum(x["path"] == "eager" for x in decoded),
            )
        )
(dest / "serving-resources.json").write_text(json.dumps(resources, indent=2))
