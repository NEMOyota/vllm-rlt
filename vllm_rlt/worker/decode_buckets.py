"""Offline decode capture selection. Keep live TP graph inventories immutable."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence


def _padding(sizes: Sequence[int], counts: Mapping[int, int]) -> int:
    return sum((sizes[bisect_left(sizes, width)] - width) * n for width, n in counts.items())


def plan_decode_buckets(sizes: Sequence[int], counts: Mapping[int, int]) -> dict[str, object]:
    """Minimize padded rows for a workload at fixed graph count and largest size.

    Retain the smallest bucket for latency-sensitive requests. Each interval
    ending at a bucket boundary rounds up to that boundary. An optimal internal
    boundary may be chosen from observed widths or an existing unused bucket.
    Integer weights are numbers of decode steps, not token counts or rank counts.
    """
    if (
        not sizes
        or any(type(n) is not int or n < 1 for n in sizes)
        or list(sizes) != sorted(set(sizes))
    ):
        raise ValueError("Expected increasing positive capture sizes")
    if any(
        type(k) is not int or not 1 <= k <= sizes[-1] or type(n) is not int or n < 0
        for k, n in counts.items()
    ):
        raise ValueError("Expected in-range widths and nonnegative integer frequencies")
    baseline = _padding(sizes, counts)
    selected = tuple(sizes)
    if baseline and len(sizes) > 2:
        widths = sorted(set(sizes) | {k for k, n in counts.items() if k > sizes[0] and n})
        # The first bucket is fixed and its error contributes the same amount to every plan.
        steps = [0]
        rows = [0]
        for width in widths:
            weight = counts.get(width, 0)
            steps.append(steps[-1] + weight)
            rows.append(rows[-1] + width * weight)

        def cost(left: int, right: int) -> int:
            return widths[right] * (steps[right + 1] - steps[left + 1]) - (
                rows[right + 1] - rows[left + 1]
            )

        previous: dict[int, tuple[int, tuple[int, ...]]] = {0: (0, (widths[0],))}
        for used in range(2, len(sizes) + 1):
            remaining = len(sizes) - used
            previous = {
                right: min(
                    (prior + cost(left, right), path + (widths[right],))
                    for left, (prior, path) in previous.items()
                    if left < right
                )
                for right in range(used - 1, len(widths) - remaining)
            }
        candidate = previous[len(widths) - 1][1]
        if _padding(candidate, counts) < baseline:
            selected = candidate
    return {
        "sizes": list(sizes),
        "width_counts": dict(sorted(counts.items())),
        "steps": sum(counts.values()),
        "live_rows": sum(k * n for k, n in counts.items()),
        "padding_before": baseline,
        "padding_after": _padding(selected, counts),
        "compilation_config": {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": list(selected),
        },
    }
