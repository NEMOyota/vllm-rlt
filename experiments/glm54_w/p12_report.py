"""Host-only P12 export. Keep per-rank records locally and return a compact comparison."""

from __future__ import annotations

import json
import subprocess
from statistics import median

from . import ablation_plan as ap
from . import host, measure, npu_inventory, report, v3_memory, v71_report

ERRORS = (*v71_report.ERRORS, subprocess.SubprocessError, ArithmeticError)
RANKS = range(npu_inventory.DEVICE_COUNT)
TIME_FIELDS = ("span_ms", "busy_ms", "gap_ms", "collective_union_ms", "collective_overlap_ms")
WORK_FIELDS = ("attention", "indexer_topk", "moe_gmm", "matmul", "other")


def summarize(item, rows):
    """Keep rank order. Missing values are not zeros and never qualify a pair."""
    gaps = set(item["gaps"])
    metrics = []
    failed = {}
    targets = {}
    for rank in RANKS:
        row = rows.get(rank, {})
        if row.get("status") != "EXPORTED":
            failed[rank] = row.get("gaps") or ["missing_rank"]
        data = row.get("kernels", {})
        work = data.get("work_ms", {})
        targets[rank] = [s for s in row.get("stages", []) if s["target"]]
        metrics.append([data.get(k) for k in TIME_FIELDS] + [work.get(k) for k in WORK_FIELDS])

    def times(field):
        return [[s[field] for s in targets[i]] for i in RANKS]

    streams = times("stream_ms")
    totals = [sum(v) if len(v) == len(measure.STAGES) and None not in v else None for v in streams]
    skew = None
    if None not in totals:
        skew = dict(
            slowest_rank=totals.index(max(totals)),
            max_minus_median_ms=round(max(totals) - median(totals), 3),
        )
    if failed:
        gaps.add("rank_export")
    return dict(
        status="REVIEW" if gaps else "EXPORTED",
        gaps=sorted(gaps),
        failed=failed,
        by_rank=metrics,
        kernel_rows=[rows.get(i, {}).get("kernels", {}).get("rows") for i in RANKS],
        stream_ms=streams,
        host_ms=times("host_ms"),
        target_skew=skew,
    )


def shape_key(window):
    # Check all interleaved groups too. A whole-window kernel sum is not the
    # cost of an isolated chunk if the surrounding work changed.
    return [(s["stage"], s["target"], s["spans"]) for s in window["ranks"][0]["stages"]]


def export_ranks(cid, root, label, item):
    folder = root / "run/rlt_tp8"
    rows = {}
    for source in item["ranks"]:
        if (root.parents[1] / "STOP").exists():
            return None
        rank = source["rank"]
        name = f"{label}_r{rank}_{item.get('mode', 'ops')}"
        try:
            row = v71_report.export_window(
                cid,
                folder,
                name,
                dict(source, route_verified=item.get("route_verified", False)),
            )
        except ERRORS as exc:
            row = dict(source, status="REVIEW", gaps=[*source["gaps"], type(exc).__name__])
        rows[rank] = row
        measure.write(folder / "profile" / (name + ".json"), row)
        print("TRACE", name, row["status"], flush=True)
    return rows


def export(cid, root, job):
    folder = root / "run/rlt_tp8"
    progress = host.progress(folder / "profile")
    windows = progress.get("captures", {})
    gates = progress.get("gates", [])
    result = dict(
        status="REVIEW",
        product=job["sha"],
        floor=report.FLOOR,
        source=job["corpus"].get("source"),
        screens=gates,
        profile_hbm=v3_memory.profile_hbm(folder),
        rank_order=list(RANKS),
        stage_order=measure.STAGES,
        metric_order_ms=TIME_FIELDS + WORK_FIELDS,
        windows={},
        note="Stage host and stream durations overlap. Window kernel work overlaps across streams.",
    )
    dest = root.parent / "profile.json"

    def save():
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
        tmp.replace(dest)

    save()
    complete = (
        progress.get("phase") == "done"
        and len(gates) == len(ap.P12_PAIRS) * len(ap.TOPICS["p12"].cases)
        and all(g["status"] in ("TRIGGERED", "NOT_REPRODUCED") for g in gates)
    )
    for label, item in windows.items():
        rows = export_ranks(cid, root, label, item)
        if rows is None:
            return "STOPPED"
        summary = result["windows"][label] = summarize(item, rows)
        complete &= summary["status"] == "EXPORTED"
        save()

    for g in gates:
        if g["status"] != "TRIGGERED":
            continue
        pair = [w for w in windows.values() if w["arm"] in g["arms"] and w["case"] == g["case"]]
        g["same_window_work"] = (
            sorted(w["arm"] for w in pair) == sorted(g["arms"])
            and all(w.get("route_verified") for w in pair)
            and shape_key(pair[0]) == shape_key(pair[1])
        )
        complete &= g["same_window_work"]
    if complete:
        result["status"] = "EXPORTED" if windows else "NOT_REPRODUCED"
    save()
    return result["status"]
