"""Choose a fixed-size replay mask from a bounded, already captured inventory."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from itertools import combinations

from . import ablation_plan as ap
from . import measure, plan


def cost(sizes, histogram):
    return sum((sizes[bisect_left(sizes, width)] - width) * n for width, n in histogram.items())


def calibrate(histogram):
    """Minimize padded stage rows. Keep both endpoints and prefer A on ties."""
    baseline = tuple(plan.SIZES)
    pool = ap.DECODE_POOL
    if not histogram or not all(0 < w <= pool[-1] and n > 0 for w, n in histogram.items()):
        raise ValueError("missing or invalid calibration")
    # 210 possibilities with the current pool. No workload-dependent recapture.
    choices = ((pool[0], *mid, pool[-1]) for mid in combinations(pool[1:-1], len(baseline) - 2))
    best = min(choices, key=lambda s: (cost(s, histogram), len(set(s) - set(baseline)), s))
    return dict(
        status="UNCHANGED" if best == baseline else "CALIBRATED",
        widths=dict(sorted(histogram.items())),
        sizes=list(best),
        predicted_padding={
            k: cost(s, histogram) for k, s in zip("ABC", (baseline, ap.DECODE_WIDE, best))
        },
    )


def mask(arm, calibration):
    if arm == "C":
        return calibration.get("sizes", plan.SIZES)
    return {"A": plan.SIZES, "B": list(ap.DECODE_WIDE)}[arm]


def statistics(counts, sizes):
    """Count one execution of a single stage on one rank per observation."""
    widths, buckets, eager = Counter(), Counter(), Counter()
    observed, actual = Counter(), Counter()
    exact = padded = live_rows = padding = 0
    if not counts or counts.get("observer_gap"):
        return None
    for key, n in counts.items():
        if not n:
            continue
        if key.startswith("bucket/"):
            _, stage, bucket = key.split("/")
            actual[stage, int(bucket)] += n
        elif key.startswith("width/"):
            _, stage, live, bucket = key.split("/")
            width, target = int(live), int(bucket)
            if stage not in measure.STAGES or not 0 < width <= ap.DECODE_POOL[-1] or n < 0:
                return None
            widths[width] += n
            if target == 0:
                eager[width] += n
                continue
            if target != next((s for s in sizes if s >= width), None):
                return None
            observed[stage, target] += n
            buckets[target] += n
            live_rows += n * width
            padding += n * (target - width)
            if target == width:
                exact += n
            else:
                padded += n
    hits = [sum(n for (stage, _), n in actual.items() if stage == s) for s in measure.STAGES]
    if (
        not widths
        or observed != actual
        or hits != [counts.get(f"decode/{s}", 0) for s in measure.STAGES]
    ):
        return None
    total_rows = live_rows + padding
    return dict(
        widths=dict(sorted(widths.items())),
        buckets=dict(sorted(buckets.items())),
        stage_replays=hits,
        exact=exact,
        padded=padded,
        eager=sum(eager.values()),
        eager_widths=dict(sorted(eager.items())),
        live_rows=live_rows,
        padding_rows=padding,
        padding_fraction=round(padding / total_rows, 6) if total_rows else None,
        replay_fraction=round((exact + padded) / sum(widths.values()), 6),
        excluded_prefill_mixed=sum(counts.get(f"other/{s}", 0) for s in measure.STAGES),
    )
