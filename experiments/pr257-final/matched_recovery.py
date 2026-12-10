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
        for row, (req, pos, count, depth, _) in enumerate(spans):
            m = re.search(r"qualC(\d+)s(\d+)(?:-|$)", req)
            if not m:
                break
            order.append((row, int(m[1]), int(m[2]), pos, count, depth))
        if len(order) != len(spans):
            continue
        retained = tuple(item for item in order if item[2] < item[1])
        for row, num, member, pos, count, depth in retained:
            key = f"{num}-{pos}-{op}-{depth}" + (f"-row{member}" if member else "")
            repetition[key] += 1
            keys[key] = (padded or len(spans), retained, path)
    return keys, repetition


def compare(left, right, label, right_label=None):
    right_label = right_label or label
    cfg = "ranks.json" if (left / "ranks.json").exists() else "effective-config.json"
    ranks = json.loads((left / cfg).read_text())
    right_ranks = json.loads((right / cfg).read_text())
    if [r["rank"] for r in ranks] != [r["rank"] for r in right_ranks]:
        raise ValueError("rank mapping differs")
    result = []
    for rank in range(len(ranks)):
        ga, ca = geometry(left, rank, label)
        gb, cb = geometry(right, rank, right_label)

        def file(p, mode):
            return p / f"pad{mode}-states-r{rank}.npz"

        missing = Counter()
        same = Counter()
        differences = []
        unmatched = Counter()
        with (
            np.load(file(left, label), allow_pickle=False) as a,
            np.load(file(right, right_label), allow_pickle=False) as b,
        ):
            ak, bk = set(a.files), set(b.files)
            for k in sorted(ak | bk):
                stage, _, field = k.partition(":")
                if k not in ak or k not in bk:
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
                if x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes():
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
    p.add_argument("--right-label")
    a = p.parse_args()
    print(json.dumps(compare(a.left, a.right, a.label, a.right_label), indent=2))
