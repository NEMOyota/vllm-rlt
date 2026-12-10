"""Compare independent OFF physical controls with ON matched-history resumes."""

import argparse
import json
from pathlib import Path

from case_summary import tensor_diff


def compare(disabled, enabled):
    arms = [json.loads((p / "ranks.json").read_text()) for p in (disabled, enabled)]
    tp = len(arms[0])
    if any(sorted(r["rank"] for r in arm) != list(range(tp)) for arm in arms):
        raise ValueError("incomplete ranks")
    if any(r["enabled"] for r in arms[0]) or not all(r["enabled"] for r in arms[1]):
        raise ValueError("unexpected padding configuration")
    out = []
    for temp in (0, 85):
        names = [f"{temp}-physical-resume", f"{temp}-matched-resume"]
        for rank in range(tp):
            row = dict(temp=temp, rank=rank)
            for prefix in ("recompute-states", "history"):
                files = [
                    p / f"{prefix}-{name}-r{rank}.npz"
                    for p, name in zip((disabled, enabled), names)
                ]
                row[prefix] = tensor_diff(*files)

            def matched(part):
                return [
                    json.loads((p / f"{part}-{name}-r{rank}.json").read_text())
                    for p, name in zip((disabled, enabled), names)
                ]

            a, b = matched("recompute-geometry")
            row["same_prefill_geometry"] = bool(a) and a == b
            a, b = matched("history")

            def samples(rows):
                return {(r[0], r[1]): (r[2], r[3], r[5]) for r in rows if r[0] < 3}

            row["sample_rows"] = [len(samples(a)), len(samples(b))]
            row["same_candidates"] = samples(a) == samples(b)
            out.append(row)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("off", type=Path)
    p.add_argument("on", type=Path)
    a = p.parse_args()
    print(json.dumps(compare(a.off, a.on), indent=2))
