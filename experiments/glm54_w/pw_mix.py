"""Summarize mixed graph replays and verify resident scheduling limits."""

from __future__ import annotations

from collections import Counter, defaultdict

from . import ablation_plan as ap
from . import route_report
from .measure import STAGES


def _groups(counts):
    """One observation per stage. A tail takes precedence over a larger suffix."""
    for stage, reason, d, queries, fresh, bucket, tail, n in route_report.shapes(counts):
        kind = "chunk" if fresh < len(queries) else "first"
        if tail:
            kind = "tail"
        if d:
            kind = "mixed_" + kind
        width = int(bucket.split("x")[0]) if reason == "piecewise" else None
        yield stage, kind, width, sum(queries), d, n


def added(counts, arm, case=None):
    """Do not credit a 2048-token prefix for a hit on its last token."""
    hits = dict.fromkeys(STAGES, 0)
    for stage, kind, width, _, _, n in _groups(counts):
        if not width:
            continue
        if arm == "mixed":
            match = kind in ("mixed_first", "mixed_chunk")
            if case == ap.PW_LATE_CHUNK:
                match = kind == "mixed_chunk"
        elif arm == "mixed_with_tails":
            match = kind.endswith("tail")
            if case == ap.PW_LATE_TAIL:
                match = kind == "mixed_tail"
        else:
            match = False
        if match:
            hits[stage] += n
    return list(hits.values())


def describe(point, data, arm, coverage):
    """route_report has already reconciled shape counts with per-stage graph deltas."""
    total, hit = defaultdict(Counter), defaultdict(Counter)
    buckets = defaultdict(Counter)
    for stage, kind, width, q, d, n in _groups(data["counts"]):
        total[kind][stage] += n
        if not width:
            continue
        hit[kind][stage] += n
        row = buckets[width]
        row[stage] += n
        if stage == "prelude":
            row.update(prompt=n * q, decode=n * d, pad=n * (width - q - d))
    if arm == "prefill" and any(k.startswith("mixed_") for k in hit):
        point["issues"].append("unexpected_mixed")
    if arm != "mixed_with_tails" and any(k.endswith("tail") for k in hit):
        point["issues"].append("unexpected_tail")

    def vector(row):
        return [row[s] for s in STAGES]

    point["pw_groups"] = {k: [vector(hit[k]), vector(total[k])] for k in sorted(total)}
    point["pw_by_size"] = {
        str(size): [vector(r), r["prompt"], r["decode"], r["pad"]]
        for size, r in sorted(buckets.items())
    }
    point["replay_pct"] = [coverage["coverage"][s]["groups"][2] for s in STAGES]
    free = [w.get("post_wave_free_mib") for w in data["waves"]]
    point["post_wave_min_mib"] = min(free) if free and None not in free else None


def describe_budget(point, data, arm, coverage):
    """Check actual scheduler output and worker group sizes independently."""
    budget = ap.BUDGET_ARMS[arm].scheduled_tokens
    totals = coverage["coverage"]
    point["prefill_replay_pct"] = totals["prelude"]["prefill_tokens"][2]
    point["eager_groups"] = [totals[s]["groups"][1] - totals[s]["groups"][0] for s in STAGES]
    peak = Counter()
    for stage, _, d, q, _, _, _, n in route_report.shapes(data["counts"]):
        peak[stage] = max(peak[stage], sum(q) + d)
    point["max_live"] = [peak[s] for s in STAGES]
    if max(point["max_live"]) > budget:
        point["issues"].append("group_over_budget")

    # Snapshots surround the timed wave only. Widths exclude padded rows.
    before, after = data.get("scheduler", [{}, {}])
    expected = dict(arm=arm, engine_limit=ap.PW_BUDGET, budget=budget, chunk=budget)
    if any(s.get(k) != v for s in (before, after) for k, v in expected.items()):
        point["issues"].append("budget_unverified")
        return
    widths = Counter(after["widths"])
    widths.subtract(before["widths"])
    live = [int(width) for width, n in widths.items() if n > 0]
    if not live or any(n < 0 for n in widths.values()):
        point["issues"].append("missing_schedule_delta")
        return
    peak_step = max(live)
    point["scheduler"] = dict(
        budget=after["budget"],
        chunk=after["chunk"],
        window=after["window"],
        steps=sum(widths.values()),
        max_tokens=peak_step,
        above_1024=sum(n for w, n in widths.items() if int(w) > ap.V8_MAX),
    )
    if peak_step > budget or max(point["max_live"]) > peak_step:
        point["issues"].append("schedule_width_mismatch")


def budget_notes(left, right, arm):
    # Reducing the budget can help or hurt even with zero extra graph hits.
    # A and C use the same mask, so V8's "new replay" test does not apply.
    if arm == "wide":
        if str(ap.BUDGET_ARMS[arm].max_graph) not in right.get("pw_by_size", {}):
            return ["no_wide_replay"]
    elif not left.get("scheduler", {}).get("above_1024"):
        return ["budget_not_binding_in_reference"]
    return []
