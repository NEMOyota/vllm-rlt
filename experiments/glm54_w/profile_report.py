"""Parse a single fresh trace in a non-daemon process. No raw rows leave this host."""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

from .profile_worker import MODES


def rows(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)


def check_trace(folder: Path, *, rank: int | None = None) -> dict:
    """torch_npu may warn and return normally on error. Require positive evidence."""
    (raw,) = folder.glob("*_ascend_pt")
    (info,) = raw.glob("profiler_info*.json")
    meta = json.loads(info.read_text())
    config = meta["config"]["common_config"]
    level = meta["config"]["experimental_config"].get("_profiler_level")
    mode = folder.name.rsplit("_", 1)[-1]
    if mode not in MODES:
        raise ValueError("unknown_mode")
    full = mode == "full"
    flags = {
        "record_shapes": full,
        "profile_memory": full,
        "with_stack": full,
        "with_modules": False,
        "with_flops": False,
    }
    gaps = [k for k, expected in flags.items() if config.get(k) is not expected]
    if level != "Level1":
        gaps.append("level")
    if {v.split(".")[-1] for v in config.get("activities", [])} != {"CPU", "NPU"}:
        gaps.append("activities")
    # P12, MoE, and future per-rank windows share a suffix. Only old
    # single-worker traces may omit the rank. Validate, never infer from metadata.
    match = re.search(r"_r([0-9]+)_(?:ops|full)$", folder.name)
    expected = int(match[1]) if match else 0
    if rank is not None and match and expected != rank:
        gaps.append("label_rank")
    if str(meta.get("rank_id", None if match else 0)) != str(expected if rank is None else rank):
        gaps.append("rank")
    export = raw / "ASCEND_PROFILER_OUTPUT"
    trace = export / "trace_view.json"
    trace_size = trace.stat().st_size if trace.is_file() else 0
    if not trace_size:
        gaps.append("trace")
    else:
        # Very large timelines stay on disk. Detect empty and truncated wrappers here.
        with trace.open("rb") as file:
            start = file.read(4096).lstrip()
            file.seek(max(0, trace_size - 4096))
            tail = file.read().rstrip()
        if b'"ph"' not in start or (start[:1], tail[-1:]) not in ((b"[", b"]"), (b"{", b"}")):
            gaps.append("timeline_format")
    csv.field_size_limit(64 * 1024**2)
    ops = shapes = stacks = kernels = 0
    for r in rows(export / "operator_details.csv"):
        if r.get("Name"):
            ops += 1
            shapes += bool(re.search(r"\d", r.get("Input Shapes") or ""))
            stack = (r.get("Call Stack") or "").strip()
            stacks += bool(stack.lower() not in ("", "n/a", "none", "null", "[]", "-"))
    memory = sum(
        bool(r.get("Timestamp(us)") and r.get("Total Allocated(MB)"))
        for r in rows(export / "memory_record.csv")
    )
    work_us = Counter()
    for r in rows(export / "kernel_details.csv"):
        duration = float(r.get("Duration(us)") or r.get("Task Duration(us)") or 0)
        if duration > 0 and math.isfinite(duration):
            kernels += 1
            # Keep operation types only. Summed kernel work overlaps across streams.
            kind = r.get("Type") or r.get("OP Type") or "other"
            key = kind if re.fullmatch(r"[a-zA-Z0-9_:.+-]{1,64}", kind) else "other"
            work_us[key] += duration
    if not ops:
        gaps.append("cpu_ops")
    if not kernels:
        gaps.append("npu_kernels")
    if full:
        for name, count in (("shapes", shapes), ("stacks", stacks), ("memory", memory)):
            if not count:
                gaps.append(name)
    return dict(
        status="REVIEW" if gaps else "EXPORTED",
        gaps=gaps,
        flags={k: config.get(k) for k in flags},
        level=level,
        ops=ops,
        shape_rows=shapes,
        stack_rows=stacks,
        memory_rows=memory,
        kernels=kernels,
        trace_bytes=trace_size,
        kernel_work_us_top5={k: round(v, 2) for k, v in work_us.most_common(5)},
    )


def export(folder: Path):
    from torch_npu.profiler.profiler import analyse

    started = time.monotonic()
    analyse(str(folder), max_process_number=1)
    result = check_trace(folder)
    result["export_s"] = round(time.monotonic() - started, 2)
    print("EXPORT_JSON=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
