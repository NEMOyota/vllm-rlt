"""Replay only observed fresh 1P+nD groups against the real CPU bucket selector.

Run as a module with the capacity backend on PYTHONPATH. The compact V4
feedback truncates its shape list. A raw summary supplies the full histogram.
No throughput is predicted. No source token IDs are needed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import ablation_plan as ap


def histogram(data):
    """Count Prelude only. Other stages may have different decode populations."""
    rows = Counter()
    if "active" in data:
        cases = data["active"]["cases"]
        scope = "local_histogram"
    else:
        cases = data["cases"]
        scope = "reported_shapes"
    for key, case in cases.items():
        if not key.startswith("W") or case.get("issues"):
            continue
        if scope == "local_histogram":
            for name, n in (case.get("counts") or {}).items():
                if n and name.startswith("shape/prelude/row_split/"):
                    _, _, _, d, q, fresh, _ = name.split("/")
                    if int(d) and "," not in q and fresh == "1":
                        rows[key, int(d), int(q)] += n
        else:
            for p, d, q, longest, reason, hits in case["top_shapes"]:
                if p == 1 and d and q == longest and reason == "row_split" and hits[0]:
                    rows[key, d, q] += hits[0]
    return rows, scope


def simulate(rows, pages, budget, alignment, max_prompt=256):
    from vllm_rlt.worker.ascend_prefill import PrefillPlan

    from vllm_rlt.config import AscendPrefillBucket
    from vllm_rlt.core.loop_types import LoopSpan

    batches = {}
    for row in rows:
        _, d, q = row
        batches[row] = (
            *(LoopSpan(str(i), 1, 1, 0) for i in range(d)),
            LoopSpan("incoming", 0, q, 0, prefill=True),
        )

    def resolve(layouts):
        plan = PrefillPlan(tuple(AscendPrefillBucket(*r) for r in layouts))
        matched = {}
        for row, spans in batches.items():
            bucket, _ = plan.resolve(spans, pages)
            if bucket:
                _, d, q = row
                matched[row] = bucket.tokens - d - q
        return matched

    def describe(layouts):
        found = resolve(layouts)
        return dict(
            hits=sum(rows[r] for r in found),
            pad_tokens=sum(rows[r] * pad for r, pad in found.items()),
            per_case={
                k: [
                    sum(rows[r] for r in found if r[0] == k),
                    sum(n for r, n in rows.items() if r[0] == k),
                ]
                for k in sorted({r[0] for r in rows})
            },
        )

    # Round up each observed query to an alignment boundary. Larger sizes
    # never recover an earlier page crossing for this same decode population.
    options = ap.plan.options("rlt_tp8")
    candidates = set()
    for _, d, q in rows:
        capacity = ((q + alignment - 1) // alignment) * alignment
        if d < options["max_num_seqs"] and capacity <= min(
            max_prompt, options["max_num_batched_tokens"] - d
        ):
            candidates.add((d + capacity, d + 1, d))
    selected = []
    remaining = set(rows)
    coverage = {r: resolve([r]) for r in candidates}
    for _ in range(budget):

        def score(layout):
            new = remaining.intersection(coverage[layout])
            return (
                -sum(rows[r] for r in new),
                sum(rows[r] * coverage[layout][r] for r in new),
                layout,
            )

        if not remaining or not candidates:
            break
        best = min(candidates, key=score)
        if not remaining.intersection(coverage[best]):
            break
        selected.append(best)
        remaining.difference_update(coverage[best])
        candidates.remove(best)
    return dict(
        observed=sum(rows.values()),
        reference=describe(ap.phase3_layouts()),
        v5=describe(ap.layouts("capacity", "mixed")),
        greedy_layouts=selected,
        greedy=describe(selected),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("json", type=Path)
    cli.add_argument("--page", type=int, nargs="+", default=[128])
    cli.add_argument("--budget", type=int, default=len(ap.capacity.HOT))
    cli.add_argument("--alignment", type=int, default=8)
    cli.add_argument("--max-prompt", type=int, default=256)
    args = cli.parse_args()
    if min(args.page + [args.alignment, args.budget, args.max_prompt]) < 1:
        cli.error("expected positive page sizes, alignment and layout budget")
    counts, scope = histogram(json.loads(args.json.read_bytes()))
    result = simulate(counts, tuple(args.page), args.budget, args.alignment, args.max_prompt)
    print(
        json.dumps(
            dict(scope=scope, page_sizes=args.page, max_prompt=args.max_prompt, **result), indent=2
        )
    )


if __name__ == "__main__":
    main()
