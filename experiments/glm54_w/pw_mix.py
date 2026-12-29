"""Classify V8 groups by the live requests, independently of capture capacity."""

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
