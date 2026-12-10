"""Compare replicated, full-vocabulary logits and independent greedy outputs across TP."""

import argparse
import json
from pathlib import Path

import numpy as np
from case_summary import first
from first_recovery import timeline
from verify_trace import rows


def evaluate(left, right):
    labels = ("Physical", "TPReference")
    outlines = []
    for data, label in zip((left, right), labels):
        result = []
        for e in timeline(data, label, 0):
            if any(s[5] for s in e["spans"]):
                continue
            rows_real = [(s[1], s[2], s[4]) for s in e["spans"]]
            if len(rows_real) != 4 or e["physical"] != 4:
                raise ValueError("reference is not a four-row decode")
            result.append((e["op"], rows_real, e["physical"]))
        if not result:
            raise ValueError("missing decode traces")
        outlines.append(result)
    if outlines[0] != outlines[1] or {
        d for op, sp, _ in outlines[0] if op == "core" for _, _, d in sp
    } != {0, 1, 2}:
        raise ValueError("unmatched three-pass traces")
    out = []
    ranks = [json.loads((d / "ranks.json").read_text()) for d in (left, right)]
    vocab = ranks[0][0]["vocab_size"]
    if any(r["vocab_size"] != vocab for side in ranks for r in side):
        raise ValueError("incompatible vocabulary")
    with (
        np.load(left / "padPhysical-states-r0.npz", allow_pickle=False) as a,
        np.load(right / "padTPReference-states-r0.npz", allow_pickle=False) as b,
    ):
        for pos in range(32, 36):
            for row in range(3):
                key = f"3-{pos}-coda-2" + (f"-row{row}" if row else "") + ":logits"
                x, y = a[key].astype(np.float64), b[key].astype(np.float64)
                if (
                    x.shape != (vocab,)
                    or y.shape != x.shape
                    or not np.isfinite(x).all()
                    or not np.isfinite(y).all()
                ):
                    raise ValueError("invalid complete vocabulary vector")
                delta = np.abs(x - y)
                norm = float(np.linalg.norm(x - y) / max(np.linalg.norm(x), np.finfo(float).tiny))
                top = [np.argsort(-v, kind="stable")[:5].tolist() for v in (x, y)]
                out.append(
                    dict(
                        key=key,
                        count=vocab,
                        relative_l2=norm,
                        max_abs=float(delta.max()),
                        abs_p50_p95_p99=np.percentile(delta, [50, 95, 99]).tolist(),
                        top5=top,
                        top1_equal=top[0][0] == top[1][0],
                        top5_overlap=len(set(top[0]) & set(top[1])),
                    )
                )
    free = [
        rows(d / f)[-1] for d, f in [(left, "free.jsonl"), (right, "tp-reference-greedy.jsonl")]
    ]
    if not all(len(w) == 3 and all(len(ids) == 8 for ids in w) for w in free):
        raise ValueError("missing free generation")
    return dict(
        tp=[len(x) for x in ranks],
        inputs=[str(left), str(right)],
        vectors=out,
        within_registered_tolerance=all(r["relative_l2"] <= 0.02 for r in out),
        greedy_first_difference=[first(a, b) for a, b in zip(*free)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("tp1", type=Path)
    p.add_argument("tpN", type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.tp1, a.tpN), indent=2))
