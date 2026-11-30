"""W1 first-token trace attribution. All durations in the exports are microseconds."""

import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict

from benchmarks import ascend_w1_ttft as w1
from benchmarks.ascend_single_fia import timed_events

READ = "p003.attention_read"
WRITE = "p003.kv_write"
PAGED = "p003.paged_dispatch"
FUSED = "p003.fused_call"
MAP_OPS = {"aten::lt", "aten::slice", "aten::where", "aten::mul", "aten::add"}


def intervals(spans):
    spans = sorted(spans)
    return [s for s, _ in spans], spans


def enclosing(index, start, end):
    starts, spans = index
    i = bisect_right(starts, start) - 1
    return i if i >= 0 and end <= spans[i][1] + 0.01 else None


def linked_mapping_tasks(events, timed, mapping, roi):
    """Accept unambiguous CANN async flows from a marked CPU op to a device task."""
    device_pids = {
        e["pid"]
        for e in events
        if e.get("name") == "process_name"
        and "ascend hardware" in str(e.get("args", {}).get("name", "")).lower()
    }
    tasks = defaultdict(list)
    for e in timed:
        if e["pid"] in device_pids or str(e.get("cat", "")).lower() in {
            "kernel",
            "memcpy",
            "memset",
        }:
            tasks[e["pid"], e["tid"]].append(e)
    by_start = intervals((e["ts"], e["ts"] + e["dur"]) for e in mapping)
    flows = defaultdict(lambda: defaultdict(list))
    for e in events:
        if e.get("ph") in ("s", "f") and str(e.get("cat", "")).lower() == "async_npu" and "id" in e:
            flows[e["id"]][e["ph"]].append(e)
    linked, sources = {}, set()
    for flow in flows.values():
        if len(flow["s"]) != 1 or len(flow["f"]) != 1:
            continue
        src, dest = flow["s"][0], flow["f"][0]
        if not mapping or (src["pid"], src["tid"]) != (mapping[0]["pid"], mapping[0]["tid"]):
            continue
        idx = enclosing(by_start, float(src["ts"]), float(src["ts"]))
        track = dest["pid"], dest["tid"]
        if idx is None or track not in tasks:
            continue
        t = float(dest["ts"])
        lo, hi = roi["ts"], roi["ts"] + roi["dur"]
        if not lo <= t < hi or t < float(src["ts"]):
            continue
        candidates = [e for e in tasks[track] if e["ts"] <= t < e["ts"] + e["dur"]]
        if len(candidates) == 1:
            task = candidates[0]
            linked[id(task)] = min(hi, task["ts"] + task["dur"]) - max(lo, task["ts"])
            sources.add(idx)
    return dict(
        mapping_host_ops=len(mapping),
        host_ops_with_flow=len(sources),
        linked_device_tasks=len(linked),
        linked_device_ms=sum(linked.values()) / 1000 if linked else None,
    )


def readback_counts(trace):
    raw = json.loads(trace.read_text())
    events = raw["traceEvents"] if isinstance(raw, dict) else raw
    timed = list(timed_events(events))
    roi = [e for e in timed if e["name"] == w1.ROI]
    if len(roi) != 1:
        raise ValueError("missing or ambiguous first-token window")
    r = roi[0]
    host = [
        e
        for e in timed
        if (e["pid"], e["tid"]) == (r["pid"], r["tid"])
        and r["ts"] <= e["ts"]
        and e["ts"] + e["dur"] <= r["ts"] + r["dur"] + 0.01
    ]
    scopes = {
        name: intervals((e["ts"], e["ts"] + e["dur"]) for e in host if e["name"] == name)
        for name in (READ, WRITE, PAGED, FUSED)
    }
    per_read = [Counter() for _ in scopes[READ][1]]
    lengths, writes = Counter(), Counter()
    mapping, map_counts, map_ms = [], Counter(), Counter()
    top_level_aten_end = {}
    for e in sorted(host, key=lambda e: (e["ts"], -e["dur"])):
        start, end, name = e["ts"], e["ts"] + e["dur"], e["name"]
        if not name.startswith("aten::"):
            continue
        if enclosing(scopes[WRITE], start, end) is not None:
            writes[name] += 1
            continue
        i = enclosing(scopes[READ], start, end)
        if i is None:
            continue
        per_read[i][name] += 1
        if name == "aten::index_select":
            args = e.get("args", {})
            shape = next(
                (
                    v
                    for k, v in args.items()
                    if k.lower().replace("_", " ") in {"input dims", "input shapes", "input shape"}
                ),
                None,
            )
            nums = re.findall(r"\d+", str(shape))
            lengths[nums[-1] if nums else "unknown"] += 1
        # At this pinned dispatcher the table operators execute before entering FIA.
        # Exclude the fused callable and nested implementations of a mapped ATen op.
        dispatch = enclosing(scopes[PAGED], start, end)
        if dispatch is None or enclosing(scopes[FUSED], start, end) is not None:
            continue
        if end <= top_level_aten_end.get(dispatch, float("-inf")) + 0.01:
            continue
        top_level_aten_end[dispatch] = end
        if name in MAP_OPS:
            mapping.append(e)
            map_counts[name] += 1
            map_ms[name] += e["dur"] / 1000
    return dict(
        read_windows=len(per_read),
        write_windows=len(scopes[WRITE][1]),
        write_host_ops=dict(writes),
        paged_windows=len(scopes[PAGED][1]),
        fused_windows=len(scopes[FUSED][1]),
        index_lengths=dict(lengths),
        kv_gathers=lengths["128"],
        q_gathers=lengths["32"],
        unclassified_gathers=sum(v for k, v in lengths.items() if k not in {"32", "128"}),
        output_scatters=sum(c["aten::index_copy_"] for c in per_read),
        per_read_histogram=dict(
            Counter(f"{c['aten::index_select']},{c['aten::index_copy_']}" for c in per_read)
        ),
        block_table_host_ops={
            n: dict(count=map_counts[n], inclusive_ms=map_ms[n]) for n in map_counts
        },
        block_table_device=linked_mapping_tasks(events, timed, mapping, r),
    )


def operator_changes(ops):
    totals = defaultdict(lambda: {"A": [0, 0.0], "B": [0, 0.0]})
    for row in ops:
        if row["side"] == "host" and row["op"].startswith(("p003.", "w1.")):
            continue
        v = totals[row["side"], row["op"]][row["arm"]]
        v[0] += row["count"]
        v[1] += row["total_ms"]
    changes = []
    for (side, op), arms in totals.items():
        (ca, ta), (cb, tb) = arms["A"], arms["B"]
        changes.append(
            dict(
                side=side,
                op=op,
                A_count=ca,
                B_count=cb,
                delta_count=cb - ca,
                A_inclusive_ms=ta,
                B_inclusive_ms=tb,
                delta_ms=tb - ta,
            )
        )
    return sorted(changes, key=lambda r: (r["side"], -abs(r["delta_ms"]), r["op"]))
