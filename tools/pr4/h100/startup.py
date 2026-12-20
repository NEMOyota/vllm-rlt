"""Out-of-window resource snapshots. Per-op graph counts are RLT-specific."""

import csv
import json
import re
import subprocess as sp
from pathlib import Path


def gpu_snapshot(devices, folder, phase):
    fields = "index,uuid,memory.total,memory.used,temperature.gpu,power.draw"
    raw = sp.check_output(
        ["nvidia-smi", "-i", devices, "--query-gpu=" + fields, "--format=csv,nounits"],
        timeout=30,
        text=True,
    )
    (folder / ("gpus-" + phase + ".csv")).write_text(raw)


def parse_boot(text):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)

    def values(expr):
        return sorted({int(x.replace(",", "")) for x in re.findall(expr, text)})

    width_lines = re.findall(r"RLT shared TP graphs: FULL=(\([^)]*\)) PIECEWISE=(\([^)]*\))", text)
    coverage = [
        dict(
            full=list(map(int, re.findall(r"\d+", f))),
            piece=list(map(int, re.findall(r"\d+", p))),
        )
        for f, p in width_lines
    ]
    return dict(
        native_capture_counts={m:int(n) for m,n in re.findall(r'Capturing CUDA graphs \(([A-Z_]+)\):[^\n\r]*?100%[^\n\r]*?(\d+)/\2\s',text)},
        reported_blocks=values(r"num_gpu_blocks_override=(\d+)"),
        reported_kv_tokens=values(r"GPU KV cache size: ([\d,]+) tokens"),
        rlt_graphs_per_worker=values(
            r"RLT CUDA Graph startup warmup complete: (\d+) per-op graphs"
        ),
        rlt_shared=coverage,
        custom_disabled="Custom allreduce is disabled" in text,
    )


def check_candidate(c, info):
    shared = info["rlt_shared"]
    if not shared or any(v != shared[0] for v in shared):
        raise RuntimeError("Missing or inconsistent TP inventory in the startup log")
    if not shared[0]["full"] or not shared[0]["piece"]:
        raise RuntimeError("Empty TP coverage. See resources.json before benchmarking")
    if any(n != c["capacity"] for n in info["reported_blocks"]):
        raise RuntimeError("KV block override in startup log differs from plan")


def save_startup(c, folder, status):
    info = parse_boot((folder / "engine.log").read_text(errors="replace"))
    info.update(
        arm=c["id"],
        requested_blocks=c.get("capacity", 1024),
        ready_seconds=round(status["ready"] - status["started"], 3),
    )
    (folder / "resources.json").write_text(json.dumps(info, indent=1))
    if c["id"] == "candidate":
        check_candidate(c, info)
    elif c["id"] == "native" and (info["rlt_shared"] or info["rlt_graphs_per_worker"]):
        raise RuntimeError("RLT loaded in the native arm")


def summary(root: Path, jobs):
    rows = []
    for c in jobs:
        folder = root / c["id"]
        info = json.loads((folder / "resources.json").read_text())
        infos = info.pop("rlt_shared")
        info["shared_log_count"] = len(infos)
        info["shared_full"] = infos[0]["full"] if infos else []
        info["shared_piecewise"] = infos[0]["piece"] if infos else []
        rows.append(info)
    with (root / "resources.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
