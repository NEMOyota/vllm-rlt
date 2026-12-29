"""Reduce per-rank route histograms on the host. No vLLM or accelerator imports."""

from __future__ import annotations

from collections import Counter, defaultdict

from . import ablation_plan as ap
from . import measure, report


def _ratio(hit, total):
    return [hit, total, round(100 * hit / total, 2) if total else None]


def _padding_candidate(layouts, queries, decodes):
    """Geometric upper bound only. SFA support for inactive rows is unproven."""
    live = sum(queries) + decodes
    for size, rows, d, limit in layouts:
        if d == decodes and rows > len(queries) + d and size >= live:
            if max(queries) <= (limit or size - d - 2 * (rows - d - 1)):
                return f"{size}x{rows}d{d}"
    return None


def shapes(counts):
    """Decode the live per-stage histogram, including optional V8 tail markers."""
    for key, n in counts.items():
        if not n or not key.startswith("shape/"):
            continue
        _, stage, reason, decode, lengths, fresh, bucket = key.removesuffix("/tail").split("/")
        yield (
            stage,
            reason,
            int(decode),
            tuple(map(int, lengths.split(","))),
            int(fresh),
            bucket,
            key.endswith("/tail"),
            n,
        )


def profile_route_matches(counts, case, arm):
    """Require exactly one intact cohort per stage, including the Eager reference."""
    if not counts or counts.get("route_gap"):
        return False
    hits = arm == "wide"
    expected = f"{case.width}xPW" if hits else "-"
    stages = []
    for stage, reason, d, queries, fresh, bucket, _, n in shapes(counts):
        if (d, queries, fresh, bucket, n) != (
            0,
            ap.PROFILE_PROBES[case],
            case.requests,
            expected,
            1,
        ):
            return False
        if (reason == "piecewise") != hits:
            return False
        stages.append(stage)
    want = {}
    if hits:
        key = ap.piecewise_key(case.width)
        want = {f"{key}/{stage}": 1 for stage in measure.STAGES}
        want[key + "/live"] = case.width
    actual = {k: v for k, v in counts.items() if v and k.startswith(("prefill/", "decode/"))}
    return sorted(stages) == sorted(measure.STAGES) and actual == want


def _coverage(counts, layouts, requests, tokens):
    """Check four independent stage totals against actual graph-manager deltas."""
    if not counts or counts.get("route_gap"):
        return {"issues": ["missing_counts" if not counts else "route_gap"]}
    totals = {s: Counter() for s in measure.STAGES}
    hits = {s: Counter() for s in measure.STAGES}
    reasons = defaultdict(Counter)
    observed = defaultdict(Counter)
    candidates = defaultdict(Counter)
    replay = Counter()
    pw_requests = Counter()
    for stage, reason, d, q, fresh, bucket, _, n in shapes(counts):
        units = dict(groups=n, new_requests=n * fresh, prefill_tokens=n * sum(q))
        totals[stage].update(units)
        reasons[reason][stage] += n
        observed[(len(q), d, sum(q), max(q), reason)][stage] += n
        if bucket != "-":
            hits[stage].update(units)
            width = int(bucket.split("x")[0])
            live = sum(q) + d
            hits[stage]["pad_tokens"] += n * (width - live)
            replay[f"prefill/{bucket}/{stage}"] += n
            if stage == "prelude":
                if reason == "piecewise":
                    pw_requests[width] += units["new_requests"]
                replay[f"prefill/{bucket}/live"] += n * live
                replay[f"prefill/{bucket}/padding"] += n * (width - live)
        elif reason == "row_split":
            target = _padding_candidate(layouts, q, d)
            candidates[target or "no_fit"][stage] += n

    actual = {k: v for k, v in counts.items() if k.startswith("prefill/") and v}
    issues = []
    if not all(totals.values()):
        issues.append("missing_stage")
    if (
        totals["prelude"]["new_requests"] != requests
        or totals["prelude"]["prefill_tokens"] != tokens
    ):
        issues.append("input_mismatch")
    if actual != {k: v for k, v in replay.items() if v}:
        issues.append("replay_mismatch")
    if issues:
        if "input_mismatch" in issues:
            entry = totals["prelude"]
            return dict(
                issues=issues, observed_input=(entry["new_requests"], entry["prefill_tokens"])
            )
        return {"issues": issues}

    def vector(row):
        return [row[stage] for stage in measure.STAGES]

    ranked = sorted(observed, key=lambda key: (-sum(observed[key].values()), key))
    return dict(
        issues=[],
        coverage={
            stage: {
                **{k: _ratio(hits[stage][k], v) for k, v in total.items()},
                "pad_tokens": hits[stage]["pad_tokens"],
            }
            for stage, total in totals.items()
        },
        reasons={k: vector(v) for k, v in reasons.items()},
        **({"pw_requests": dict(pw_requests)} if pw_requests else {}),
        row_padding_upper_bound={k: vector(v) for k, v in candidates.items()},
        top_shapes=[[*key, vector(observed[key])] for key in ranked[:8]],
        distinct_shapes=len(observed),
    )


def summarize(job):
    cases = {}
    for key in ap.TOPICS["routes"].cases:
        data = job.get("cases", {}).get(key)
        if not data:
            cases[key] = {"issues": ["missing_case"]}
            continue
        row = cases[key] = dict(
            metrics={
                m: round(v, 3)
                for m, v in data["median"].items()
                if m in report.METRICS and v is not None
            },
            preemptions=[w["preemptions"] for w in data["waves"]],
        )
        try:
            row.update(
                _coverage(data["counts"], job["layouts"], data["requests"], data["input_tokens"])
            )
            row["issues"].extend(data["issues"])
        except (AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
            row["issues"] = ["invalid_counts:" + type(exc).__name__]

    valid = (
        job.get("status") == "COLLECTED"
        and job.get("engine_loads") == 1
        and job.get("release") == "PASS"
        and job.get("exit") == 0
        and all(not row["issues"] for row in cases.values())
    )
    return dict(
        status="COLLECTED" if valid else "REVIEW",
        stages=list(measure.STAGES),
        ratio_columns=["graph", "total", "percent"],
        shape_columns=[
            "prefill_rows",
            "decode_rows",
            "prefill_tokens",
            "max_query",
            "reason",
            "stages",
        ],
        layouts=job.get("layouts"),
        cases=cases,
    )
