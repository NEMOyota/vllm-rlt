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


def describe_budget(point, data, arm, coverage, *, adaptive=False, window_arms=None):
    """Check actual scheduler output and worker group sizes independently."""
    fixed_window = window_arms is not None
    specs = window_arms or ap.BUDGET_ARMS
    budget = ap.PW_BUDGET if adaptive else specs[arm].scheduled_tokens
    totals = coverage["coverage"]
    point["prefill_replay_pct"] = totals["prelude"]["prefill_tokens"][2]
    point["eager_groups"] = [totals[s]["groups"][1] - totals[s]["groups"][0] for s in STAGES]
    peak = Counter()
    for stage, _, d, q, _, _, _, n in route_report.shapes(data["counts"]):
        peak[stage] = max(peak[stage], sum(q) + d)
        if stage == "prelude":
            peak["request"] = max(peak["request"], max(q))
            peak["admitted"] = max(peak["admitted"], sum(q))
    point["max_live"] = [peak[s] for s in STAGES]
    if max(point["max_live"]) > budget:
        point["issues"].append("group_over_budget")

    # Snapshots surround the timed wave only. Widths exclude padded rows.
    before, after = data.get("scheduler", [{}, {}])
    expected = dict(arm=arm, engine_limit=ap.PW_BUDGET, budget=budget)
    if adaptive:
        policy = ap.P10_ARMS[arm]
        expected.update(
            threshold=policy.threshold or budget,
            adaptive=bool(policy.threshold),
            decode_aware=policy.decode_aware,
            window=ap.P10_WINDOW,
        )
    else:
        expected["chunk"] = budget
        if fixed_window:
            expected["window"] = ap.P11_WINDOW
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
    if adaptive:
        scheduler = point["scheduler"]
        # The last chunk observed on pause may be a Decode-only decision.
        # Keep the range of caps on timed Prelude dispatches instead.
        scheduler.pop("chunk")
        caps = Counter(after["caps"])
        caps.subtract(before["caps"])
        live_caps = [int(k) for k, n in caps.items() if n > 0]
        at_limit = after["at_limit"] - before["at_limit"]
        if not live_caps or min(caps.values()) < 0 or not 0 <= at_limit <= sum(caps.values()):
            point["issues"].append("missing_policy_delta")
        else:
            scheduler.update(
                caps=[min(live_caps), max(live_caps)],
                at_limit=at_limit,
                prefill_steps=sum(caps.values()),
                max_request=peak["request"],
                max_admitted=peak["admitted"],
                page=after["page"],
            )
            if (peak["admitted"] if policy.decode_aware else peak["request"]) > max(live_caps):
                point["issues"].append("prefill_over_limit")
    if adaptive or fixed_window:
        point["full_hits"] = [
            h - sum(row[0][index] for row in point["pw_by_size"].values())
            for index, h in enumerate(point["stage_hits"])
        ]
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


def window_notes(left, right, first, second, topic="p11"):
    """Report exposure to a changed mask or budget, independently of performance."""
    specs = ap.WINDOW_ARMS[topic]
    a, b = specs[first], specs[second]
    notes = []
    if (
        a.scheduled_tokens > b.scheduled_tokens
        and left.get("scheduler", {}).get("max_tokens", 0) <= b.scheduled_tokens
    ):
        notes.append("budget_not_binding_in_reference")
    for width in sorted(set(b.widths) - set(a.widths)):
        hits = right.get("pw_by_size", {}).get(str(width))
        if not hits or not any(hits[0]):
            notes.append(f"no_replay_{width}")
        elif not all(hits[0]):
            notes.append(f"partial_replay_{width}")
    return notes
