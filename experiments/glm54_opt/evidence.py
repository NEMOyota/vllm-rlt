"""Non-blocking observations. Missing evidence is never a reason to kill another case."""

from __future__ import annotations

from .matrix import points


def stage_counts(capacity):
    if not capacity:
        return {}
    return {f"{stage}/{capacity}": 1 for stage in ("prelude0", "core0", "core1", "coda0")}


def _prefill_hit(topic, n, control):
    if control:
        return None
    if topic == "continuation":
        return 2048 if n >= 2048 else None
    return next((size for size in (64, 128, 256) if n <= size), None)


def evidence(report):
    runtime = report.get("runtime") or {}
    name, control = report["topic"], report["control"]
    expected = {
        "topology": [8, 8, 1],
        "runner": "LoopNPUModelRunner",
        "backbone": "LoopGlmModel",
        "ranks": list(range(8)),
        "mode": "FULL_DECODE_ONLY",
        "async_scheduling": True,
        "prefix": name == "prefix" and not control,
        "sizes": report["options"]["compilation_config"]["decode_cudagraph_capture_request_sizes"],
    }
    result = {
        "assembly": all(runtime.get(k) == v for k, v in expected.items()),
        "kv_blocks": (runtime.get("kv_blocks") or 0) > 0,
    }
    rows = report["rows"]
    if name in ("prefill", "continuation"):
        cases = {case.name: case.lengths[0] for case in points(name)}
        for row in rows:
            n = cases[row["name"]]
            observed = row.get("replays") or {}
            same = observed.get("prefill") == stage_counts(_prefill_hit(name, n, control))
            if name == "continuation":
                chunk = 2048 if n >= 4096 and not control else None
                same &= observed.get("continuation") == stage_counts(chunk)
            row["prefill_dispatch_matches"] = same
        result["dispatch_matches"] = sum(r["prefill_dispatch_matches"] for r in rows)
        result["planned"] = len(cases)
    if name == "prefix":
        counts = {r["name"]: r.get("cached") for r in rows}
        if control:
            result["no_hits"] = len(counts) == 4 and all(v == 0 for v in counts.values())
        else:
            result["cold_and_isolated"] = counts.get("cold") == counts.get("isolated") == 0
            result["warm_pages"] = all(
                isinstance(counts.get(k), int) and 0 < counts[k] <= 384 and counts[k] % 128 == 0
                for k in ("warm", "repeat")
            )
    if name == "moe":
        obs = runtime.get("overlap") or {}
        result["native_overlap_setting"] = bool(
            obs.get("confirmed") and obs.get("effective") == (not control)
        )
    if name == "prepared":
        result["retained_hits"] = ((runtime.get("prepared") or {}).get("hits") or 0) > 0
    if name == "hidden":
        links = runtime.get("linked_stages") or []
        result["links_expected"] = len(links) == 8 and all((x > 0) != control for x in links)
    if name == "decode":
        result["measured_widths"] = ((runtime.get("plan") or {}).get("steps") or 0) > 0
    if name in ("depth", "draft"):
        counts = runtime.get("coda_depths") or {}
        result["both_producers"] = all(counts.get(d, 0) > 0 for d in ("0", "1"))
    if name == "chunk":
        result["physical_chunks_seen"] = bool(runtime.get("chunk_histogram"))
    if name == "kv":
        result["rank_budgets"] = len(runtime.get("kv_budget", [])) == 8
    return result
