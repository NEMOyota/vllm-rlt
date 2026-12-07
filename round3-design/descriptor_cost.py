"""Summarize measured diagnostic READs by file and phase; stdout is CSV."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(path):
    with path.open(encoding="utf8") as f:
        meta = json.loads(next(f))
        if meta["kind"] != "setup":
            raise ValueError(f"{path}: missing setup")
        groups = defaultdict(list)
        for line in f:
            r = json.loads(line)
            if r["kind"] == "end":
                if r["expected_reads"] != sum(len(v) for v in groups.values()):
                    raise ValueError("incomplete READ run")
                break
            if r["kind"] != "read" or r["bytes"] != meta["kib"] * 1024:
                raise ValueError("invalid READ or payload")
            groups[r["phase"]].append(r)
        else:
            raise ValueError(f"{path}: missing completion record")
    for phase, rows in groups.items():
        if phase == "warmup":
            continue
        wall = np.array([r["submit_to_observed_done_ns"] for r in rows])
        if np.any(wall <= 0):
            raise ValueError("invalid clock")
        p50, p95 = np.quantile(wall / 1000, [.5, .95])
        count = sorted({r["desc"] for r in rows})
        yield dict(file=str(path), **{k: meta[k] for k in
                   ("kib", "requested_desc", "regions", "gaps", "remap")}, phase=phase,
                   native_desc="|".join(map(str,count)), n=len(rows), host_p50_us=p50,
                   host_p95_us=p95, host_min_us=wall.min()/1000, host_max_us=wall.max()/1000,
                   effective_p50_GBps=np.median(rows[0]["bytes"] / wall),
                   create_handle_p50_us=np.median([r["create_handle_ns"]/1000 for r in rows]),
                   native_xfer_p50_us=np.median([r["native_xfer_us"] for r in rows]),
                   native_post_p50_us=np.median([r["native_post_us"] for r in rows]),
                   first_cold_setup_inclusive_us=(rows[0]["cold_harness_to_done_ns"]/1000
                                                  if phase == "first_after_metadata" else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", type=Path, nargs="+")
    args = ap.parse_args()
    writer = None
    for path in args.files:
        for row in summarize(path):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
