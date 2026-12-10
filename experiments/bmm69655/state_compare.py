"""Compare high-volume fixed-history tensors on jointly observed visits."""

from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from compare_model import discover

r = Path(sys.argv[1])
cases = discover(r / "long")
sys.path.insert(0, str(r / "long/tools"))
from matched_recovery import geometry

out = []
for flag in ("0", "1"):
    ds = [cases.get(k + flag) for k in ("B", "C")]
    if not all(ds):
        continue
    for rank in (0, 1):
        ga, gb = (geometry(d, rank, "Recovery") for d in ds)
        counts = Counter()
        first = {}
        with (
            np.load(ds[0] / f"padRecovery-states-r{rank}.npz") as a,
            np.load(ds[1] / f"padRecovery-states-r{rank}.npz") as b,
        ):
            for k in sorted(set(a.files) | set(b.files)):
                visit, field = k.split(":", 1)
                field = field.split(".")[-1]
                if k not in a or k not in b or ga[1][visit] != 1 or gb[1][visit] != 1:
                    counts["unpaired", field] += 1
                    continue
                physical = "same_geometry" if ga[0][visit] == gb[0][visit] else "different_geometry"
                x, y = a[k], b[k]
                eq = x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
                counts[physical + "_" + ("equal" if eq else "different"), field] += 1
                if not eq:
                    first.setdefault(field, k)
        out.append(
            dict(
                flag=flag,
                rank=rank,
                counts={"/".join(k): v for k, v in counts.items()},
                example_differences=first,
            )
        )
(r / "long-state-comparison.json").write_text(json.dumps(out, indent=2))
