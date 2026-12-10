"""Identify the first observable state difference and the first execution geometry difference."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def timeline(p, label, rank):
    trace = json.loads((p / f"pad{label}-rank{rank}.json").read_text())["rows"]
    result = []
    for _, _, kind, data, *_ in trace:
        if kind != "stage":
            continue
        op, items, pad, variant, path = data
        if not items:
            continue
        spans = []
        for rid, pos, n, depth, prefill in items:
            m = re.search(r"qualC(\d+)s(\d+)", rid)
            if not m:
                raise ValueError("unexpected request identity")
            spans.append((int(m[1]), int(m[2]), pos, n, depth, prefill))
        result.append(
            dict(
                op=op,
                spans=spans,
                physical=pad or sum(s[3] for s in spans),
                path=path,
                variant=variant,
            )
        )
    return result


def locate(left, right, label, rank, tracked_only=False):
    a, b = (timeline(p, label, rank) for p in (left, right))

    def signature(e):
        if not tracked_only:
            return e
        return (
            e["op"],
            e["physical"],
            e["path"],
            e["variant"],
            tuple((i, *s) for i, s in enumerate(e["spans"]) if s[1] < s[0]),
        )

    split = next(
        (i for i, (x, y) in enumerate(zip(a, b)) if signature(x) != signature(y)),
        min(len(a), len(b)),
    )

    def index(trace):
        keys = defaultdict(list)
        for i, e in enumerate(trace):
            for count, member, pos, _, depth, prefill in e["spans"]:
                if not prefill and member < count:
                    k = f"{count}-{pos}-{e['op']}-{depth}" + (f"-row{member}" if member else "")
                    keys[k].append(i)
        return keys

    ka, kb = index(a), index(b)
    result = dict(
        rank=rank,
        steps=[len(a), len(b)],
        equal_prefix_steps=split,
        first_geometry=[x[split] if len(x) > split else None for x in (a, b)],
        first_any=None,
        first_same_current=None,
    )
    with (
        np.load(left / f"pad{label}-states-r{rank}.npz", allow_pickle=False) as aa,
        np.load(right / f"pad{label}-states-r{rank}.npz", allow_pickle=False) as bb,
    ):
        by_stage = defaultdict(list)
        for f in sorted(set(aa.files) & set(bb.files)):
            by_stage[f.partition(":")[0]].append(f)
        for k, where in ka.items():
            if len(where) != 1 or len(kb.get(k, [])) != 1:
                continue
            i, j = where[0], kb[k][0]
            matched = signature(a[i]) == signature(b[j])
            if result["first_any"] and (not matched or result["first_same_current"]):
                continue
            differences = []
            for f in by_stage[k]:
                x, y = aa[f], bb[f]
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise ValueError("shape or dtype mismatch: " + f)
                if x.tobytes() == y.tobytes():
                    continue
                delta = np.abs(x.astype(np.float64) - y)
                differences.append(
                    dict(
                        field=f.partition(":")[2],
                        size=x.size,
                        count=int(
                            np.count_nonzero(
                                (
                                    np.frombuffer(x.tobytes(), np.uint8)
                                    != np.frombuffer(y.tobytes(), np.uint8)
                                )
                                .reshape(-1, x.itemsize)
                                .any(axis=1)
                            )
                        ),
                        max_abs=float(delta.max()),
                    )
                )
            if differences:
                record = dict(
                    key=k,
                    steps=[i, j],
                    equal_current=matched,
                    prior_geometry_identical=i == j and i <= split,
                    fields=differences,
                )
                if result["first_any"] is None:
                    result["first_any"] = record
                if matched and result["first_same_current"] is None:
                    result["first_same_current"] = record
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--label", default="Recovery")
    p.add_argument("--tracked-only", action="store_true")
    a = p.parse_args()
    n = len(json.loads((a.left / "ranks.json").read_text()))
    print(
        json.dumps(
            [locate(a.left, a.right, a.label, i, a.tracked_only) for i in range(n)], indent=2
        )
    )
