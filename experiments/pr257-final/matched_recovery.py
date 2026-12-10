"""Compare fixed-history state only on joint B/C rows with identical physical geometry."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def geometry(root, rank, label):
    import re

    trace = json.loads((root / f"pad{label}-rank{rank}.json").read_text())
    keys = {}
    repetition = Counter()
    for _, _, kind, v, *_ in trace["rows"]:
        if kind != "stage":
            continue
        op, spans, padded, _, path = v
        if not spans or any(s[4] for s in spans):
            continue
        order = []
        for req, pos, count, depth, _ in spans:
            m = re.search(r"qualC(\d+)s(\d+)(?:-|$)", req)
            if not m:
                break
            order.append((int(m[2]), pos, count, depth))
        if len(order) != len(spans):
            continue
        for member, pos, count, depth in order:
            key = f"{m[1]}-{pos}-{op}-{depth}" + (f"-row{member}" if member else "")
            repetition[key] += 1
            keys[key] = (padded or len(spans), tuple(order), path)
    return keys, repetition


def compare(left, right, label):
    ranks = json.loads((left / "ranks.json").read_text())
    result = []
    for rank in range(len(ranks)):
        ga, ca = geometry(left, rank, label)
        gb, cb = geometry(right, rank, label)

        def file(p):
            return p / f"pad{label}-states-r{rank}.npz"

        missing = Counter()
        same = Counter()
        differences = []
        unmatched = Counter()
        with (
            np.load(file(left), allow_pickle=False) as a,
            np.load(file(right), allow_pickle=False) as b,
        ):
            for k in sorted(set(a.files) | set(b.files)):
                stage, _, field = k.partition(":")
                if k not in a.files or k not in b.files:
                    missing[field.split(".")[-1]] += 1
                    continue
                if (
                    stage not in ga
                    or stage not in gb
                    or ga[stage] != gb[stage]
                    or ca[stage] != 1
                    or cb[stage] != 1
                ):
                    unmatched[field.split(".")[-1]] += 1
                    continue
                x, y = a[k], b[k]
                if x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y):
                    same[field.split(".")[-1]] += 1
                else:
                    differences.append(k)
        result.append(
            dict(
                rank=rank,
                matched_equal=dict(same),
                different=differences,
                missing=dict(missing),
                unmatched=dict(unmatched),
            )
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--label", default="Recovery")
    a = p.parse_args()
    print(json.dumps(compare(a.left, a.right, a.label), indent=2))
