"""Aggregate each wave independently before comparing paired full-depth engines."""

from __future__ import annotations

import json
from statistics import median

from .w_plan import CASES, REPEATS, REQUIRED, WARMUPS

METRICS = ("tok_s", "ttft50", "ttft95", "tpot50", "tpot95")
FLOOR = 0.95


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    i = int(index)
    return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * (index - i)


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


def aggregate(waves: list[dict]) -> dict:
    # Never pool requests across waves or substitute zero for unavailable TPOT.
    stats = {}
    spread = {}
    for key in (*METRICS, "req_s", "e2e50", "e2e95"):
        values = [wave[key] for wave in waves]
        valid = len(values) == REPEATS and None not in values
        stats[key] = median(values) if valid else None
        spread[key] = [min(values), max(values)] if valid else None
    return dict(median=stats, spread=spread, waves=waves)


def compare(jobs: dict) -> dict:
    result = {}
    for layout in ("tp8", "dp4"):
        a = jobs.get("native_" + layout, {})
        b = jobs.get("rlt_" + layout, {})
        if not a and not b:
            continue
        comparable = (
            a.get("status") == b.get("status") == "PASS"
            and a.get("corpus") == b.get("corpus") is not None
            and a.get("runtime") == b.get("runtime") is not None
        )
        # Automatic sizing can leave different room for KV after model profiling.
        # Ratios still describe the two deployments, but cannot credit the scheduler.
        kv_matched = bool(a.get("kv_by_dp")) and a["kv_by_dp"] == b.get("kv_by_dp")
        matched = comparable and kv_matched
        pairs = {}
        for case in CASES:
            left = a.get("cases", {}).get(case.key)
            right = b.get("cases", {}).get(case.key)
            if (
                not comparable
                or not left
                or not right
                or any(
                    len(side["waves"]) != REPEATS
                    or any(w["completed"] != case.requests for w in side["waves"])
                    for side in (left, right)
                )
            ):
                continue
            ratios = {}
            for key in METRICS:
                x, y = left["median"][key], right["median"][key]
                ratios[key] = (y / x if key == "tok_s" else x / y) if x and y else None
            complete = all(v is not None for v in ratios.values())
            floor = (
                all(v is not None and v >= FLOOR for v in ratios.values())
                if matched and complete
                else None
            )
            same_work = [w["tokens"] for w in left["waves"]] == [
                w["tokens"] for w in right["waves"]
            ]
            pair = dict(ratios=ratios, numeric_floor=floor, equal_output_tokens=same_work)
            if matched and case.concurrency == 32:
                # Conservative screen, not a significance test. A shorter natural
                # output or overlapping range cannot establish a gain.
                pair["gain_candidate"] = bool(
                    floor and same_work and right["spread"]["tok_s"][0] > left["spread"]["tok_s"][1]
                )
            pairs[case.key] = pair
        result[layout] = dict(
            matched=matched,
            kv_matched=kv_matched,
            cases=pairs,
            required_at_floor=sum(
                pairs.get(c.key, {}).get("numeric_floor") is True for c in REQUIRED
            )
            if matched
            else None,
        )
    return result


def fmt(value) -> str:
    return "NA" if value is None else f"{value:.3f}"


def tables(summary: dict) -> str:
    """Fit four arms and all paired ratios in the existing small feedback channel."""
    jobs = summary.get("jobs", {})
    lines = [
        "Offline AsyncLLM, fixed two passes, sync scheduler, eager prefill, FULL_DECODE_ONLY.",
        f"{WARMUPS} warmup requests then {REPEATS} measured waves per case. Times in ms.",
        "No async or serving qualification. Native capture sizes do not prove replay.",
        "Auto KV per DP replica. Unequal or unknown capacities give diagnostic ratios only.",
    ]
    for name, job in jobs.items():
        meta = {
            key: job[key]
            for key in (
                "status",
                "exit",
                "phase",
                "progress",
                "elapsed_s",
                "runtime",
                "verified_8_ranks",
                "kv_by_dp",
                "corpus",
                "peak_allocated_mib",
                "sampled_hbm_mib",
                "stage_replays",
                "error",
                "diagnostic",
                "child_signal",
                "timeout_snapshot",
            )
            if key in job
        }
        lines.extend(
            [
                f"\n## {name}",
                json.dumps(meta, separators=(",", ":")),
                "case tok/s[min,max] req/s TTFT50/95 TPOT50/95 done tokens/wave preemptions",
            ]
        )
        for key, row in job.get("cases", {}).items():
            m = row["median"]
            waves = row["waves"]
            low, high = row["spread"]["tok_s"]
            tokens = "/".join(str(w["tokens"]) for w in waves)
            events = [w["preemptions"] for w in waves]
            lines.append(
                f"{key} {fmt(m['tok_s'])}[{fmt(low)},{fmt(high)}] {fmt(m['req_s'])} "
                f"{fmt(m['ttft50'])}/{fmt(m['ttft95'])} {fmt(m['tpot50'])}/{fmt(m['tpot95'])} "
                f"{sum(w['completed'] for w in waves)} {tokens} "
                f"{'NA' if None in events else sum(events)}"
            )
    for layout, result in summary.get("comparison", {}).items():
        count = result["required_at_floor"]
        floor = f"{count}/{len(REQUIRED)}" if count is not None else "NA"
        lines.extend(
            [
                f"\n## {layout} matched={result['matched']} "
                f"kv_matched={result['kv_matched']} numeric_floor={floor}",
                "case tok/s(B/A) TTFT50/95(A/B) TPOT50/95(A/B) floor equal_work C32_candidate",
            ]
        )
        for key, pair in result["cases"].items():
            ratios = " ".join(fmt(pair["ratios"][k]) for k in METRICS)
            verdict = pair["numeric_floor"]
            lines.append(
                f"{key} {ratios} {verdict if verdict is not None else 'NA'} "
                f"{pair['equal_output_tokens']} "
                f"{pair.get('gain_candidate', 'NA')}"
            )
    for arm in ("native", "rlt"):
        single = jobs.get(arm + "_tp8", {})
        hybrid = jobs.get(arm + "_dp4", {})
        if (
            single.get("status") == hybrid.get("status") == "PASS"
            and single.get("corpus") == hybrid.get("corpus") is not None
        ):
            lines.append(f"\n## {arm} throughput DP4/TP8 (layout comparison only)")
            for case in CASES:
                a = single["cases"][case.key]["median"]["tok_s"]
                b = hybrid["cases"][case.key]["median"]["tok_s"]
                lines.append(f"{case.key} {fmt(b / a)}")
    return "\n".join(lines) + "\n"
