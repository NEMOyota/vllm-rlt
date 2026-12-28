"""Extract request-aligned evidence from an existing pair. CPU only, Python stdlib."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import re
from array import array
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .profile_figures import ARMS, check_pair, kernel_figure, refill_figure, timeline_figure
else:
    from profile_figures import ARMS, check_pair, kernel_figure, refill_figure, timeline_figure

# Each byte is union coverage in one time cell, never a sum of overlapping work.
CELLS = 320
ZOOM_US = 120_000
LANES = ("cpu", "runtime", "stream", "kernels", "hccl")
STAGES = ("prelude", "core0", "core1", "coda")
FILE_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, csv.Error)


def read(path):
    return json.loads(path.read_bytes())


def events(path, chunk=1 << 20):
    """Iterate large Chrome arrays (including traceEvents wrappers) without loading a DOM."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as src:
        data = src.read(chunk).lstrip()
        if data.startswith("["):
            pos = 1
        else:
            match = re.search(r'"traceEvents"\s*:\s*\[', data)
            if not match:
                raise ValueError("missing trace event array")
            pos = match.end()
        first = True
        while True:
            pos = skip(data, pos)
            if pos == len(data):
                data = src.read(chunk)
                if not data:
                    raise ValueError("truncated trace")
                pos = 0
                continue
            if data[pos] == "]":
                break
            if not first:
                if data[pos] != ",":
                    raise ValueError("missing separator")
                pos = skip(data, pos + 1)
            first = False
            while True:
                try:
                    row, pos = decoder.raw_decode(data, pos)
                    break
                except json.JSONDecodeError:
                    tail = src.read(chunk)
                    if not tail or len(data) - pos > 32 * 1024 * 1024:
                        raise
                    data = data[pos:] + tail
                    pos = skip(data, 0)
            if isinstance(row, dict):
                yield row


def skip(data, pos):
    while pos < len(data) and data[pos].isspace():
        pos += 1
    return pos


def merged(pairs):
    """Sort before union. Trace events may be nested or grouped by stream."""
    it = iter(pairs)
    start = end = None
    for a, b in sorted(zip(it, it)):
        if end is None:
            start, end = a, b
        elif a > end:
            yield start, end
            start, end = a, b
        else:
            end = max(b, end)
    if end is not None:
        yield start, end


def clip(start, duration, origin, limit):
    # Chrome and CANN exports use microseconds. Keep the provided wall clock.
    a = float(start) - origin
    b = a + float(duration)
    if math.isfinite(a) and math.isfinite(b) and a < b and b > 0 and a < limit:
        return max(a, 0), min(limit, b)
    return None


def runtime_group(name):
    # Only explicit rt* events. Exclude enclosing AscendCL calls to avoid double counting.
    api = name.lower().removeprefix("runtime@")
    if not api.startswith("rt"):
        return None
    if "synchronize" in api:
        return "sync"
    if "memcpy" in api:
        return "memcpy"
    if "modelexecute" in api:
        return "model_execute"
    if "launch" in api and "kernel" in api:
        return "kernel_launch"
    return None


def trace_tracks(path, origin, limit, first):
    """Resolve thread metadata even when the M events follow the X events."""
    processes, threads = {}, {}
    api_calls = {"before_first": Counter(), "after_first": Counter()}
    groups = defaultdict(lambda: array("d"))
    for e in events(path):
        pid, tid = str(e.get("pid")), str(e.get("tid"))
        name = str(e.get("name", ""))
        if e.get("ph") == "M":
            desc = str((e.get("args") or {}).get("name", "")).lower()
            if name == "process_name":
                processes[pid] = desc
            elif name == "thread_name":
                threads[pid, tid] = desc
            continue
        if e.get("ph") != "X":
            continue
        try:
            pair = clip(e.get("ts"), e.get("dur"), origin, limit)
        except (TypeError, ValueError):
            continue
        if not pair:
            continue
        cat = str(e.get("cat", "")).lower()
        if cat == "cpu_op":
            kind = "cpu"
        elif cat in ("runtime", "ascendcl", "acl") or name.lower().startswith(
            ("runtime@", "ascendcl@", "aclrt", "aclmdl")
        ):
            kind = "api"
            api = runtime_group(name)
            if api:
                api_calls["before_first" if pair[0] < first else "after_first"][api] += 1
        else:
            kind = "other"
        groups[pid, tid, kind].extend(pair)
    lanes = defaultdict(lambda: array("d"))
    for (pid, tid, kind), pairs in groups.items():
        proc = processes.get(pid, "")
        thread = threads.get((pid, tid), "")
        if kind == "cpu":
            lane = "cpu"
        elif "hardware" in proc and "stream" in thread:
            lane = "stream"
        elif kind == "api" or ("cann" in proc and thread.startswith(("runtime", "ascendcl"))):
            lane = "runtime"
        else:
            continue
        lanes[lane, pid, tid].extend(pairs)
    # Report one physical thread/stream per row. Anonymous selection by union time.
    selection = {}
    for (lane, _, _), pairs in lanes.items():
        spans = list(merged(pairs))
        cost = sum(b - a for a, b in spans)
        if lane not in selection or cost > selection[lane][0]:
            selection[lane] = (cost, spans)
    return {k: v[1] for k, v in selection.items()}, api_calls


def kernel_tracks(path, origin, limit, first):
    spans = defaultdict(lambda: array("d"))
    starts = Counter()
    total = 0
    with path.open(encoding="utf-8-sig", newline="") as src:
        for r in csv.DictReader(src):
            duration = float(r.get("Duration(us)") or r.get("Task Duration(us)") or 0)
            if not math.isfinite(duration) or duration <= 0:
                continue
            total += 1
            ts = r.get("Start Time(us)") or r.get("Task Start Time(us)")
            span = clip(ts, duration, origin, limit)
            if not span:
                continue
            spans["kernels"].extend(span)
            starts["before_first" if span[0] < first else "after_first"] += 1
            kind = (r.get("Type") or r.get("OP Type") or "").lower()
            name = (r.get("Name") or r.get("Op Name") or "").lower()
            if kind.startswith(("hcom", "hccl")) or name.startswith(("hcom", "hccl")):
                spans["hccl"].extend(span)
    stats = dict(csv_rows=total, in_request=len(spans["kernels"]) // 2, starts=dict(starts))
    return {k: list(merged(v)) for k, v in spans.items()}, stats


def relative_spans(spans, start, end):
    for a, b in spans:
        if a >= end:
            break
        if b > start:
            yield max(a, start) - start, min(b, end) - start


def track(spans, start, width):
    """Exclude leading and trailing gaps, which are censored by request/window edges."""
    cells = [0.0] * CELLS
    step = width / CELLS
    previous = gap = None
    for a, b in relative_spans(spans, start, start + width):
        if previous is not None and a > previous and (gap is None or a - previous > gap[1]):
            gap = (previous, a - previous)
        previous = b
        for i in range(int(a / step), min(CELLS, math.ceil(b / step))):
            cells[i] += max(0.0, min(b, (i + 1) * step) - max(a, i * step))
    values = bytes(min(255, round(255 * t / step)) for t in cells)
    return dict(
        bins=base64.b64encode(values).decode(),
        union_ms=round(sum(cells) / 1000, 4),
        longest_internal_gap_ms=[round(x / 1000, 4) for x in gap] if gap else None,
    )


def check_replays(root, label):
    rows = [read(root / f"{label}-{when}-ranks.json") for when in ("before", "after")]
    if any(sorted(r["rank"] for r in side) != list(range(8)) for side in rows):
        raise ValueError("rank set")
    left, right = [{r["rank"]: r["replays"] for r in side} for side in rows]
    return [[right[i][s] - left[i][s] for s in STAGES] for i in range(8)]


def export_path(root, label):
    (path,) = (root / "traces" / label).glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT")
    return path


def source_evidence(root, case):
    """Count full-profile rows with source references, never export stack strings."""
    counts = Counter()
    files = ("npu_graph", "npu_model", "input_batch", "npu_model_runner", "state")
    path = export_path(root, case + "_full") / "operator_details.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if not row.get("Name"):
                continue
            counts["rows"] += 1
            stack = (row.get("Call Stack") or "").replace("\\", "/")
            if "vllm_rlt/" not in stack:
                continue
            counts["with_rlt_frame"] += 1
            for file in files:
                if f"/{file}.py" in stack:
                    counts[file] += 1
    return dict(counts)


def extract_arm(folder, arm, case, job):
    label = case + "_ops"
    root = folder / arm
    spec = job["exports"][label]
    (row,) = read(root / (label + ".json"))["requests"]
    expected = job["run"]["captures"][label]
    if any(row[k] != expected[k] for k in ("input", "output", "finish", "preemptions")):
        raise ValueError("request mismatch")
    origin = row["submit_wall_ns"] / 1000
    first = (row["first_wall_ns"] - row["submit_wall_ns"]) / 1000
    end = (row["end_wall_ns"] - row["submit_wall_ns"]) / 1000
    if not 0 < first < end or not math.isfinite(end):
        raise ValueError("request timestamps")
    out = export_path(root, label)
    file = out / "trace_view.json"
    issues = []
    info = dict(first_ms=first / 1000, end_ms=end / 1000, review=issues)
    if not file.is_file() or file.stat().st_size != spec["trace_bytes"]:
        issues.append("trace_size")
    try:
        (meta,) = out.parent.glob("profiler_info*.json")
        meta = read(meta)
        info["versions"] = {
            k: str(meta[k])
            for k in ("torch_npu_version", "cann_version")
            if re.fullmatch(r"[0-9][a-zA-Z0-9_.+-]{0,60}", str(meta.get(k)))
        }
        if str(meta.get("rank_id", 0)) != "0":
            issues.append("wrong_rank")
    except FILE_ERRORS:
        issues.append("profiler_info")
    if arm == "rlt_tp8":
        for mode in ("ops", "full"):
            try:
                rows = check_replays(root, case + "_" + mode)
                info[mode + "_ranks_at_127"] = rows.count([127] * 4)
                if rows != [[127] * 4] * 8:
                    issues.append(mode + "_replay_counts")
            except FILE_ERRORS:
                issues.append(mode + "_rank_files")
    spans = {}
    try:
        spans, info["named_rt_calls"] = trace_tracks(file, origin, end, first)
    except FILE_ERRORS:
        issues.append("trace_read")
    try:
        kernels, info["events"] = kernel_tracks(out / "kernel_details.csv", origin, end, first)
        spans.update(kernels)
        if info["events"]["csv_rows"] != spec["kernels"]:
            issues.append("kernel_count")
        if not all(info["events"]["starts"].get(k) for k in ("before_first", "after_first")):
            issues.append("kernel_clock_or_coverage")
    except FILE_ERRORS:
        issues.append("kernel_csv")
    for lane in LANES:
        if not spans.get(lane):
            issues.append("unresolved_" + lane)
    try:
        sources = source_evidence(root, case)
        info["full_sources"] = sources
        if sources.get("rows") != job["exports"][case + "_full"]["ops"]:
            issues.append("full_operator_count")
    except FILE_ERRORS:
        issues.append("full_sources")
    return info, spans


def pair(run, case, jobs):
    arms = {}
    for arm in ARMS:
        print("Reading", case, arm, flush=True)
        try:
            arms[arm] = extract_arm(run, arm, case, jobs[arm])
        except FILE_ERRORS as exc:
            arms[arm] = ({"review": ["request_or_export_" + type(exc).__name__]}, {})
    if not all("end_ms" in result for result, _ in arms.values()):
        return dict(arms={a: row for a, (row, _) in arms.items()}, status="REVIEW")
    width = max(x["end_ms"] * 1000 for x, _ in arms.values())
    zoom = min(ZOOM_US, *(1000 * (x["end_ms"] - x["first_ms"]) for x, _ in arms.values()))
    for info, spans in arms.values():
        first = 1000 * info["first_ms"]
        info["overview"] = {k: track(v, 0, width) for k, v in spans.items() if v}
        info["zoom"] = {k: track(v, first, zoom) for k, v in spans.items() if v}
        info["until_first_ms"] = {
            k: round(sum(b - a for a, b in relative_spans(v, 0, first)) / 1000, 4)
            for k, v in spans.items()
            if v
        }
    return dict(
        arms={a: row for a, (row, _) in arms.items()},
        width_ms=width / 1000,
        zoom_ms=zoom / 1000,
        status="REVIEW" if any(i["review"] for i, _ in arms.values()) else "EXTRACTED",
    )


def extract(work, dest):
    run = work / "run"
    csv.field_size_limit(64 * 1024 * 1024)
    source = run / "summary.json"
    data = read(source)
    jobs = check_pair(data)
    digest = dict(
        product=data["product"],
        summary_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        inputs_sha256=jobs[ARMS[0]]["run"]["inputs_sha256"],
        profile_rank=0,
        cases={},
    )
    original = run / "feedback.txt"
    if original.is_file():
        digest["feedback_sha256"] = hashlib.sha256(original.read_bytes()).hexdigest()
    for name, fn in (("kernels", kernel_figure), ("refill", refill_figure)):
        try:
            fn(data, dest / (name + ".svg"))
        except FILE_ERRORS as exc:
            print("Review", name, type(exc).__name__)
    for case in ("W1", "W3"):
        result = digest["cases"][case] = pair(run, case, jobs)
        print(case, result["status"], [a["review"] for a in result["arms"].values()], flush=True)
        text = json.dumps(digest, separators=(",", ":"), allow_nan=False)
        (dest / "timeline.json").write_text(text + "\n")
        if "width_ms" in result:
            timeline_figure(digest, case, dest / (case + ".svg"))
    print("FEEDBACK", dest / "timeline.json", "bytes", len(text) + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="existing profile315.pair.* directory")
    parser.add_argument(
        "--out", type=Path, required=True, help="fresh directory outside the capture"
    )
    args = parser.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    if out == work or work in out.parents or not (work / "run/summary.json").is_file():
        parser.error("use a pair directory and a separate output directory")
    os.umask(0o077)
    out.mkdir(mode=0o700)
    extract(work, out)


if __name__ == "__main__":
    main()
