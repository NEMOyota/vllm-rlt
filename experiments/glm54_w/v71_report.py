"""Host-only reduction of rank-zero exports. No token IDs or trace paths in the handoff."""

from __future__ import annotations

import csv
import math
import re
import shutil
from collections import Counter, defaultdict

from . import ablation_plan as ap
from . import host, measure, profile_host, profile_report
from .profile_run import RESERVE_GIB

ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, csv.Error)


def union_us(intervals):
    """Union work across streams rather than summing concurrent tasks."""
    total = 0.0
    end = -math.inf
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def family(kind, name):
    text = re.sub(r"[ _-]", "", (kind + " " + name).lower())
    if re.search("hccl|hcom|all(reduce|gather|toall)|reducescatter", text):
        return "collective"
    if "indexer" in text or "topk" in text:
        return "indexer_topk"
    if "attention" in text or "sfa" in text or "flashmla" in text or "mlaprolog" in text:
        return "attention"
    if "moe" in text or "groupedmatmul" in text:
        return "moe_gmm"
    if "matmul" in text:
        return "matmul"
    return "other"


def kernels(path):
    """Kernel work can overlap. Only report unions with complete start timestamps."""
    csv.field_size_limit(64 * 1024**2)
    names, groups = Counter(), Counter()
    comm, other, gmm = [], [], []
    operations = defaultdict(list)
    shared, routed = [], []
    rows = missing = mega = 0
    for r in profile_report.rows(path):
        us = float(r.get("Duration(us)") or r.get("Task Duration(us)") or 0)
        if us <= 0 or not math.isfinite(us):
            continue
        rows += 1
        kind = r.get("Type") or r.get("OP Type") or "unknown"
        name = r.get("Name") or r.get("Op Name") or ""
        if re.search(r"mega[_ -]?moe", kind + " " + name, re.I):
            mega += 1
        group = family(kind, name)
        groups[group] += us
        names[kind if re.fullmatch(r"[a-zA-Z0-9_:.+-]{1,64}", kind) else "other"] += us
        try:
            ts = float(r.get("Start Time(us)") or r.get("Task Start Time(us)") or "nan")
        except ValueError:
            ts = math.nan
        if not math.isfinite(ts):
            missing += 1
            continue
        interval = ts, ts + us
        text = re.sub(r"[ _-]", "", (kind + " " + name).lower())
        if group == "collective":
            comm.append(interval)
            match = re.search("allreduce|allgather|alltoall|reducescatter", text)
            operations[match[0] if match else "other_hccl"].append(interval)
        else:
            other.append(interval)
            if "groupedmatmul" in text:
                gmm.append(interval)
            if "sharedexpert" in text:
                shared.append(interval)
            elif "groupedmatmul" in text:
                routed.append(interval)
            # These can be fused kernels. Do not add them to HCCL union time.
            for op in ("dispatch", "combine"):
                if op in text and "moe" in text:
                    operations[op].append(interval)

    def ms(us):
        return round(us / 1000, 3)

    result = dict(
        rows=rows,
        mega_named_rows=mega,
        missing_start=missing,
        work_ms={k: ms(v) for k, v in groups.items()},
        top_ms={k: ms(v) for k, v in names.most_common(10)},
        collective_union_ms=None,
        collective_overlap_ms=None,
        gmm_union_ms=None,
        gmm_collective_overlap_ms=None,
        named_union_ms={},
        shared_union_ms=None,
        shared_gmm_overlap_ms=None,
    )
    if rows and not missing:
        spans = comm + other
        busy = union_us(spans)
        span = max(b for _, b in spans) - min(a for a, _ in spans)
        result.update(span_ms=ms(span), busy_ms=ms(busy), gap_ms=ms(max(0, span - busy)))
        result["named_union_ms"] = {k: ms(union_us(v)) for k, v in operations.items()}
        if shared:
            result["shared_union_ms"] = ms(union_us(shared))
            if routed:
                overlap = union_us(shared) + union_us(routed) - union_us(shared + routed)
                result["shared_gmm_overlap_ms"] = ms(max(0, overlap))
        if gmm:
            result["gmm_union_ms"] = ms(union_us(gmm))
            if comm:
                # Only separately visible grouped matmuls qualify. A fused kernel
                # does not expose the duration of its internal communication.
                overlap = union_us(comm) + union_us(gmm) - union_us(comm + gmm)
                result["gmm_collective_overlap_ms"] = ms(max(0, overlap))
        if comm:
            result["collective_union_ms"] = ms(union_us(comm))
            result["collective_overlap_ms"] = ms(max(0, union_us(comm) + union_us(other) - busy))
    return result


def export_window(cid, folder, label, window):
    row = dict(window)
    gaps = row["gaps"] = list(row.get("gaps", []))
    row["status"] = "REVIEW"
    if not row.get("route_verified"):
        gaps.append("unverified")
    path = folder / "traces" / label
    if not path.is_dir():
        gaps.append("no_trace")
        return row
    if shutil.disk_usage(folder).free < RESERVE_GIB * 2**30:
        gaps.append("disk_reserve")
        return row
    outcome = profile_host.export_one(cid, folder, label)
    row["trace_bytes"] = outcome.get("trace_bytes")
    if outcome.get("status") != "EXPORTED":
        gaps.extend(outcome.get("gaps") or ["export"])
    (csv_file,) = path.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv")
    data = row["kernels"] = kernels(csv_file)
    if not data["rows"] or data["missing_start"]:
        gaps.append("kernel_timestamps")
    if data["collective_union_ms"] is None:
        gaps.append("collective_not_identified")
    if not gaps:
        row["status"] = "EXPORTED"
    return row


def export(cid, root, job):
    """Save after every trace so a failed export does not invalidate other pairs."""
    folder = root / "run/rlt_tp8"
    dest = root.parent / "profile.json"
    windows = host.progress(folder / "profile").get("captures", {})
    result = dict(
        status="REVIEW",
        product=job["sha"],
        profile_rank=0,
        source=job["corpus"].get("source"),
        clean_ttft50_ms={},
        traces={},
        note="host_ms and stream_ms overlap. Kernel work sums overlap across streams.",
    )
    measure.write(dest, result)
    complete = True
    for arm in ap.TOPICS["pw_profile"].arms:
        timed = job["results"][arm]["cases"]
        result["clean_ttft50_ms"][arm] = {k: v["median"]["ttft50"] for k, v in timed.items()}
        for case in ap.PROFILE_PROBES:
            label = f"{arm}_{case.name}_ops"
            if (root.parents[1] / "STOP").exists():
                return "STOPPED"
            try:
                row = export_window(cid, folder, label, windows.get(label, {}))
            except ERRORS as exc:
                row = dict(status="REVIEW", gaps=[type(exc).__name__])
            result["traces"][label] = row
            complete &= row["status"] == "EXPORTED"
            print("TRACE", label, row["status"], flush=True)
            measure.write(dest, result)
    if complete:
        result["status"] = "EXPORTED"
    measure.write(dest, result)
    return result["status"]
