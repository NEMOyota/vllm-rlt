"""Locate earliest differing observed tensor in execution order; retain values and error scale."""

import argparse
import json
import re
from pathlib import Path

import numpy as np


def examine(left, right, lname, rname, rank):
    def keys(path, label):
        return json.loads((path / f"pad{label}-rank{rank}.json").read_text())["rows"]

    with (
        np.load(left / f"pad{lname}-states-r{rank}.npz", allow_pickle=False) as a,
        np.load(right / f"pad{rname}-states-r{rank}.npz", allow_pickle=False) as b,
    ):
        for _, _, kind, v, *_ in keys(left, lname):
            if kind != "stage":
                continue
            op, spans, padded, _, path = v
            if any(s[4] for s in spans):
                continue
            for row, (req, pos, _, depth, _) in enumerate(spans):
                m = re.search(r"qualC(\d+)s(\d+)(?:-|$)", req)
                if not m or int(m[2]) >= int(m[1]):
                    continue
                h = f"{m[1]}-{pos}-{op}-{depth}" + (f"-row{m[2]}" if int(m[2]) else "") + ":"
                fields = [s for s in a.files if s.startswith(h) and s in b]
                # Report the first stage and all its recorded differences. A producer earlier
                # in the prefill may not have been observed.
                diffs = []
                for f in fields:
                    x, y = a[f], b[f]
                    if x.dtype != y.dtype or x.shape != y.shape:
                        diffs.append(dict(key=f, shapes=[x.shape, y.shape]))
                        continue
                    nonzero = np.flatnonzero(x != y)
                    if nonzero.size:
                        i = int(nonzero[0])
                        delta = np.abs(x.astype(np.float64) - y)
                        diffs.append(
                            dict(
                                key=f,
                                first_index=i,
                                left=float(x.flat[i]),
                                right=float(y.flat[i]),
                                changed=int(nonzero.size),
                                count=x.size,
                                max_abs=float(np.max(delta)),
                            )
                        )
                if diffs:
                    return dict(
                        rank=rank,
                        op=op,
                        depth=depth,
                        row=row,
                        pos=pos,
                        physical=padded or len(spans),
                        path=path,
                        fields=diffs,
                    )
    return dict(rank=rank, fields=[])


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("lname")
    p.add_argument("rname")
    a = p.parse_args()
    print(
        json.dumps(
            [
                examine(a.left, a.right, a.lname, a.rname, r)
                for r in range(len(json.loads((a.left / "ranks.json").read_text())))
            ],
            indent=2,
        )
    )
