"""Compare two arms only after both complete their requested waves."""

from __future__ import annotations

import hashlib
import json
from statistics import median

from .plan import ARMS, PLANS, REQUIRED, WARMUPS

METRICS = ("tok_s", "ttft50", "ttft95", "tpot50", "tpot95")
FLOOR = 0.95


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    i = int(index)
    return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * (index - i)


def work_hash(wave):
    """Ordered lengths and stop reasons, identical to the #315 archive."""
    work = [(r["output"], r["finish"]) for r in wave["requests"]]
    return hashlib.sha256(json.dumps(work).encode()).hexdigest()


def wave_metrics(data: dict) -> dict:
    rows = data["requests"]
    tokens = sum(r["output"] for r in rows)
    preemptions = [r["preemptions"] for r in rows]
    result = dict(
        tok_s=tokens / data["wall_s"],
        req_s=len(rows) / data["wall_s"],
        completed=len(rows),
        tokens=tokens,
        single_token=sum(r["output"] == 1 for r in rows),
        preemptions=None if None in preemptions else sum(preemptions),
        max_output=max(r["output"] for r in rows),
        min_output=min(r["output"] for r in rows),
    )
    for key in ("ttft", "tpot", "e2e"):
        values = [r[key + "_ms"] for r in rows if r[key + "_ms"] is not None]
        for p in (50, 95):
            result[f"{key}{p}"] = percentile(values, p / 100)
    return result


def aggregate(waves: list[dict], repeats: int) -> dict:
    # Never pool requests across waves or substitute zero for unavailable TPOT.
    stats = {}
    spread = {}
    for key in (*METRICS, "req_s", "e2e50", "e2e95"):
        values = [wave[key] for wave in waves]
        valid = len(values) == repeats and None not in values
        stats[key] = median(values) if valid else None
        spread[key] = [min(values), max(values)] if valid else None
    return dict(median=stats, spread=spread, waves=waves)


def compare(plan, jobs):
    return compare_pair(plan, *(jobs.get(name, {}) for name in ARMS))


def compare_pair(plan, a, b):
    cases, repeats = PLANS[plan]
    if not all(j.get("status") == "PASS" and j.get("release") == "PASS" for j in (a, b)):
        return {}
    if not a.get("corpus") or a["corpus"] != b.get("corpus"):
        raise ValueError("input_mismatch")
    matched = a.get("runtime") == b.get("runtime") and bool(a.get("runtime"))
    kv = a.get("kv") == b.get("kv") and bool(a.get("kv"))
    pairs = {}
    for case in cases:
        left, right = (j["cases"][case.key] for j in (a, b))
        for side in (left, right):
            if len(side["waves"]) != repeats or any(
                w["completed"] != case.requests for w in side["waves"]
            ):
                raise ValueError("incomplete_pair")
        ratios = {}
        for key in METRICS:
            x, y = left["median"][key], right["median"][key]
            ratios[key] = (y / x if key == "tok_s" else x / y) if x and y else None
        work = left["work_hashes"] == right["work_hashes"]
        valid = (
            matched
            and kv
            and repeats >= 3
            and not left.get("warnings")
            and not right.get("warnings")
            and all(r is not None for r in ratios.values())
        )
        floor = all(r >= FLOOR for r in ratios.values()) if valid else None
        candidate = None
        if valid and work and case.concurrency == 32:
            candidate = floor and right["spread"]["tok_s"][0] > left["spread"]["tok_s"][1]
        pairs[case.key] = dict(
            ratios=ratios, same_work=work, numeric_floor=floor, c32_candidate=candidate
        )
    checks = [pairs[c.key]["numeric_floor"] for c in REQUIRED if c.key in pairs]
    hits = sum(checks) if len(checks) == len(REQUIRED) and None not in checks else None
    return dict(runtime_matched=matched, kv_matched=kv, numeric_hits=hits, pairs=pairs)


def fmt(x):
    return "NA" if x is None else f"{x:.3f}"


def render(summary):
    jobs = summary["jobs"]
    plan = summary["plan"]
    cases, repeats = PLANS[plan]
    lines = [
        "# GLM-5.4 TP8 EP8 DP1 — " + plan + " / " + summary["status"],
        f"product_sha={summary['product_sha']} harness={summary['harness']}",
        "Offline AsyncLLM, async scheduling, Prefill ACLGraphs, FULL_DECODE_ONLY, automatic KV.",
        f"{len(cases)} cases, {WARMUPS} warmup requests before each, {repeats} measured wave(s).",
        "Times in ms. Native sizes indicate capture only. Sampled HBM may miss peaks.",
        "Collection and numeric thresholds do not confer RFC qualification.",
    ]
    if summary.get("error"):
        lines.append("error=" + summary["error"])
    for arm, j in jobs.items():
        meta = {k: v for k, v in j.items() if k != "cases"}
        lines.extend(
            [
                "",
                "## " + arm,
                json.dumps(meta, separators=(",", ":")),
                "case tok/s[min,max] req/s TTFT50/95 TPOT50/95 done tokens/wave pre replay/rank",
            ]
        )
        for key, item in j.get("cases", {}).items():
            m = item["median"]
            lo, hi = item["spread"]["tok_s"]
            rows = item["waves"]
            tokens = "/".join(str(w["tokens"]) for w in rows)
            events = [w["preemptions"] for w in rows]
            lines.append(
                f"{key} {fmt(m['tok_s'])}[{fmt(lo)},{fmt(hi)}] {fmt(m['req_s'])} "
                f"{fmt(m['ttft50'])}/{fmt(m['ttft95'])} {fmt(m['tpot50'])}/{fmt(m['tpot95'])} "
                f"{sum(w['completed'] for w in rows)} {tokens} "
                f"{'NA' if None in events else sum(events)} {item.get('replays', 'NA')}"
            )
            if item.get("warnings"):
                lines.append(f"DIAGNOSTIC {key} " + " ".join(item["warnings"]))
    match = summary.get("comparison")
    if match:
        hits = match["numeric_hits"]
        lines.extend(
            [
                "",
                f"## runtime_matched={match['runtime_matched']} kv_matched={match['kv_matched']} "
                + ("numeric_floor=NA" if hits is None else f"numeric_floor={hits}/14"),
                "Throughput RLT/Native and latency Native/RLT. Higher favors RLT.",
                "Unequal KV/runtime is diagnostic. Work compares lengths and stop reasons.",
                "case tok/s TTFT50 TTFT95 TPOT50 TPOT95 same_work floor C32_candidate",
            ]
        )
        for key, p in match["pairs"].items():
            metrics = " ".join(fmt(p["ratios"][k]) for k in METRICS)
            flags = " ".join(
                "NA" if p[k] is None else str(p[k])
                for k in ("same_work", "numeric_floor", "c32_candidate")
            )
            lines.append(f"{key} {metrics} {flags}")
    return "\n".join(lines) + "\n"
