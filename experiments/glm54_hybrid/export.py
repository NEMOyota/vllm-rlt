"""Bounded-memory, post-release export. Raw profiles stay on their originating host."""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .engine import TP
from .node import save

# Same communication.json semantics as P15. Per-rank sums may overlap.
COLUMNS = ("ops", "transit_mb", "transit_ms", "wait_ms", "sync_ms", "mean_wait_ms")
TIMES = ("Transit Time(ms)", "Wait Time(ms)", "Synchronization Time(ms)")
COLLECTIVE = re.compile(
    r"^(?:hcom|hccl)?(allreduce|allgather|reducescatter|alltoall|broadcast|reduce|scatter)"
)


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _sum(values):
    # An incomplete transport or op must not silently lower an aggregate.
    values = list(values)
    return math.fsum(values) if values and None not in values else None


def rank_stats(data):
    """Read step -> collective -> operation, ignoring P2P and synthetic totals."""
    groups = defaultdict(list)
    for step, section in data.items():
        if not step.startswith("step"):
            continue
        for name, op in section.get("collective", {}).items():
            key = re.sub(r"[ _-]", "", name.lower().split("@", 1)[0])
            if key.startswith("total"):
                continue
            match = COLLECTIVE.match(key)
            kind = match[1] if match else "other"
            time = op.get("Communication Time Info", {})
            transports = op.get("Communication Bandwidth Info", {})
            mb = _sum(
                _number(link.get("Transit Size(MB)"))
                for mode, link in transports.items()
                if not mode.lower().startswith("total")
            )
            groups[kind].append([mb, *(_number(time.get(field)) for field in TIMES)])
    if not groups:
        raise ValueError("no_collectives")
    result = {}
    for kind, events in groups.items():
        size, transit, wait, sync = map(_sum, zip(*events))
        mean = wait / len(events) if wait is not None else None
        fields = (size, transit, wait, sync, mean)
        result[kind] = [len(events), *(round(x, 6) if x is not None else None for x in fields)]
    return result


def inspect(folder, rank):
    (raw,) = folder.glob("*_ascend_pt")
    (info,) = raw.glob("profiler_info*.json")
    meta = json.loads(info.read_bytes())
    output = raw / "ASCEND_PROFILER_OUTPUT"
    timeline = output / "trace_view.json"
    result = dict(trace_bytes=timeline.stat().st_size, reported_rank=meta.get("rank_id"))
    gaps = []
    # Some versions report a per-engine rather than a global EP rank.
    if str(result["reported_rank"]) not in (str(rank), str(rank % TP)):
        gaps.append("rank")
    if not result["trace_bytes"]:
        gaps.append("timeline")
    kernels = Counter()
    count = 0
    csv.field_size_limit(64 * 1024**2)
    with (output / "kernel_details.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            duration = _number(row.get("Duration(us)") or row.get("Task Duration(us)"))
            if duration:
                count += 1
                name = row.get("Type") or row.get("OP Type") or "other"
                if re.fullmatch(r"[a-zA-Z0-9_:.+-]{1,64}", name):
                    kernels[name] += duration
    if not count:
        gaps.append("kernels")
    result.update(kernels=count, top_us={k: round(v, 2) for k, v in kernels.most_common(5)})
    try:
        result["communication"] = rank_stats(
            json.loads((output / "communication.json").read_bytes())
        )
    except (OSError, ValueError, TypeError, AttributeError):
        gaps.append("communication")
    return dict(result, gaps=gaps, status="REVIEW" if gaps else "EXPORTED")


def export(node):
    from torch_npu.profiler.profiler import analyse

    report = dict(node=node, status="INCOMPLETE", columns=COLUMNS, windows={})
    for kind in ("decode", "overlap"):
        rows = report["windows"][kind] = {}
        for rank in range(node * TP, (node + 1) * TP):
            folder = Path("traces") / f"{kind}_r{rank}"
            start = time.monotonic()
            try:
                if not folder.is_dir():
                    raise FileNotFoundError(folder)
                if not list(folder.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/communication.json")):
                    analyse(str(folder.resolve()), max_process_number=1)
                row = inspect(folder, rank)
            except Exception as exc:
                row = dict(status="REVIEW", reason=type(exc).__name__)
            rows[rank] = dict(row, seconds=round(time.monotonic() - start, 2))
            save("profile.json", report)
            print("P18_EXPORT", kind, rank, row["status"], flush=True)
    report["status"] = (
        "EXPORTED"
        if all(
            row["status"] == "EXPORTED"
            for window in report["windows"].values()
            for row in window.values()
        )
        else "REVIEW"
    )
    save("profile.json", report)


if __name__ == "__main__":
    export(int(sys.argv[1]))
