"""Compare fixed-history sampler evidence without equating sampler and operator geometry."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def logical_id(rid):
    tag = re.search(r"qualhist(\d+)end", rid)
    if tag is None:
        raise ValueError(f"unknown history request {rid!r}")
    return int(tag[1])


def load_trace(folder, label, histories):
    trace = {}
    for file in sorted(folder.glob(f"fixed-{label}-*.jsonl")):
        for line in file.read_text().splitlines():
            r = json.loads(line)
            row, pos = r["row"], r["position"]
            key = (row, pos)
            if key in trace or not (0 <= row < len(histories) and 127 <= pos < 159):
                raise ValueError(f"duplicate or out-of-range observation {key}")
            order = [logical_id(x) for x in r["batch"]]
            if logical_id(r["rid"]) != row or order.count(row) != 1 or r["rid"] not in r["batch"]:
                raise ValueError(f"inconsistent sampler identity at {key}")
            if r["forced"] != histories[row][pos - 127]:
                raise ValueError(f"history mismatch at {key}")
            trace[key] = r
    if set(trace) != {(i, p) for i in range(len(histories)) for p in range(127, 159)}:
        raise ValueError(f"incomplete {label} sampler evidence")
    return trace


def geometry(r):
    return r["physical"], tuple(map(logical_id, r["batch"]))


def analyze(folder):
    rows = json.loads((folder / "natural-source.json").read_bytes())
    if [r["request"] for r in rows] != list(range(len(rows))):
        raise ValueError("missing or reordered natural requests")
    for r in rows:
        if len(r["reference"]) != 32 or len(r["received"]) != 32:
            raise ValueError("incomplete natural token history")
        if r["equal"] != (r["reference"] == r["received"]):
            raise ValueError("incorrect natural equality flag")
    histories = [r["reference"] for r in rows]
    ref, pd = (load_trace(folder, label, histories) for label in ("reference", "pd"))
    counts = Counter()
    first = None
    for row, pos in sorted(ref, key=lambda k: (k[1], k[0])):
        a, b = ref[row, pos], pd[row, pos]
        different = a["sha"] != b["sha"]
        group = (
            "same_sampler_geometry" if geometry(a) == geometry(b) else "different_sampler_geometry"
        )
        counts[group] += 1
        if different:
            counts[group + "_hash_differences"] += 1
            counts["hash_differences"] += 1
            if first is None:
                first = dict(row=row, position=pos, reference=a, pd=b)
        counts["different_greedy_token"] += int(a["sampled"] != b["sampled"])
    natural = []
    for r in rows:
        for index, (a, b) in enumerate(zip(r["reference"], r["received"], strict=True)):
            if a != b:
                natural.append(dict(row=r["request"], output_index=index, reference=a, pd=b))
                break
    return dict(compared=len(ref), counts=dict(counts), first=first, natural=natural)


def logit_metrics(reference, observed):
    a, b = np.asarray(reference), np.asarray(observed)
    if (
        a.dtype != np.float32
        or b.dtype != np.float32
        or a.ndim != 1
        or a.shape != b.shape
        or a.size < 2
    ):
        raise ValueError("expected complete, same-shape FP32 vocabulary rows")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite logits require inspection")
    x, y = a.astype(np.float64), b.astype(np.float64)
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)

    def ranks(z):
        ids = np.argsort(-z, kind="stable")[:2]
        return dict(tokens=ids.tolist(), margin=float(z[ids[0]] - z[ids[1]]))

    def bf16_bits(z):
        bits = z.view("u4")
        return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16

    return dict(
        shape=list(a.shape),
        dtype=str(a.dtype),
        fp32_bitwise_equal=np.array_equal(a.view("u4"), b.view("u4")),
        rounded_bf16_bitwise_equal=np.array_equal(bf16_bits(a), bf16_bits(b)),
        max_abs=float(np.max(np.abs(x - y))),
        relative_l2=float(np.linalg.norm(x - y) / nx) if nx else None,
        cosine=float(np.dot(x, y) / (nx * ny)) if nx and ny else None,
        reference=ranks(x),
        pd=ranks(y),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history_folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.history_folder), indent=2))
