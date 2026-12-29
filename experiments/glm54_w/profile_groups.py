"""Re-evaluate historical TTFT cohorts with Phase 3's per-wave quantiles."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median

from .plan import REQUIRED
from .report import percentile

CASES = [c for c in REQUIRED if c.key in {"W3-C16-N32", "W4-C32-N64"}]


def split(waves, case):
    c = case.concurrency
    selected = [w for w in waves if w["case"] == case.key and w["wave"] != 0]
    if [w["wave"] for w in selected] != [1, 2, 3]:
        raise ValueError("wave_numbers")
    batches = [[row["ttft_ms"] for row in w["requests"]] for w in selected]
    if any(len(b) != 2 * c or any(not math.isfinite(t) or t <= 0 for t in b) for b in batches):
        raise ValueError("ttft_rows")

    def stats(lo, hi):
        return [round(median(percentile(b[lo:hi], p) for b in batches), 2) for p in (0.5, 0.95)]

    # The P50 is the midpoint of the two central order statistics in each wave.
    # Store their original indices so the source cohort remains observable.
    centers = []
    for b in batches:
        centers.append(
            [[i, round(t, 2)] for i, t in sorted(enumerate(b), key=lambda x: x[1])[c - 1 : c + 1]]
        )
    return dict(
        all_ms=stats(0, 2 * c),
        first_ms=stats(0, c),
        refill_ms=stats(c, 2 * c),
        last8_ms=stats(2 * c - 8, 2 * c),
        center_index_ms=centers,
    )


def history(previous: Path):
    result = {}
    native = os.environ.get("RLT_NATIVE_WORK")
    for arm, root in (("native_tp8", Path(native) if native else None), ("rlt_tp8", previous)):
        if root is None:
            result[arm] = {"review": "no_native_reference"}
            continue
        try:
            raw = (root / "run" / arm / "waves.jsonl").read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            waves = [json.loads(line) for line in raw.splitlines()]
            result[arm] = dict(sha256=digest)
            if arm == "native_tp8" and not digest.startswith("c49f3c7c"):
                result[arm]["review"] = "unexpected_native"
                continue
        except (OSError, ValueError) as e:
            result[arm] = {"review": type(e).__name__}
            continue
        for case in CASES:
            try:
                result[arm][case.key] = split(waves, case)
            except (KeyError, TypeError, ValueError) as e:
                result[arm][case.key] = {"review": type(e).__name__}
    return result
