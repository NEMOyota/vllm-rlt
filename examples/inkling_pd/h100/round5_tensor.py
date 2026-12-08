"""Locate the first observed tensor difference after three-way geometry validation."""

import argparse
import json
from pathlib import Path

import numpy as np
from round5_geometry import verify


def metrics(left, right, dtype, logits=False):
    expected = {"bfloat16": np.uint16, "float32": np.float32, "float16": np.float16}[dtype]
    if (
        left.dtype != expected
        or right.dtype != expected
        or left.shape != right.shape
        or not left.size
    ):
        raise ValueError("tensor shape or storage dtype differs from the capture contract")
    bits = np.dtype(f"u{left.dtype.itemsize}")
    changed = left.view(bits) != right.view(bits)

    def numbers(raw):
        if dtype == "bfloat16":
            raw = (raw.astype(np.uint32) << 16).view(np.float32)
        return raw.astype(np.float64)

    a, b = numbers(left), numbers(right)
    finite = np.isfinite(a) & np.isfinite(b)
    if (
        np.isnan(a).any()
        or np.isnan(b).any()
        or np.isposinf(a).any()
        or np.isposinf(b).any()
        or not finite.any()
        or (not logits and not finite.all())
    ):
        raise ValueError("invalid numerical observation")
    x, y = a[finite], b[finite]
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    result = dict(
        shape=list(a.shape),
        dtype=dtype,
        differing=int(changed.sum()),
        first=np.argwhere(changed)[0].tolist() if changed.any() else None,
        max_finite_abs=float(np.max(np.abs(x - y))),
        neginf_mask_differences=int(np.count_nonzero(np.isneginf(a) != np.isneginf(b))),
        relative_l2=float(np.linalg.norm(x - y) / nx) if nx else None,
        cosine=float(np.dot(x, y) / (nx * ny)) if nx and ny else None,
    )
    if logits:
        for key, z in (("reference", a), ("observed", b)):
            if z.ndim != 1 or np.isfinite(z).sum() < 2:
                raise ValueError("expected full vocabulary row")
            top = np.argsort(-z, kind="stable")[:2]
            result[key] = dict(top2=top.tolist(), margin=float(z[top[0]] - z[top[1]]))
    return result


def localize(plan, reference, observed, folders):
    check = verify(plan, reference, observed)
    if check["status"] != "MATCHED_GEOMETRY":
        return check
    points = plan.get("tensor_points")
    if not points or len(set(points)) != len(points):
        raise ValueError("expected ordered unique model observation points")
    records = [doc["tensors"] for doc in (reference, observed)]
    if any([r["point"] for r in rec] != points for rec in records):
        raise ValueError("partial or reordered tensor series")
    previous = None
    for left, right in zip(*records, strict=True):
        if left["dtype"] != right["dtype"] or left["kind"] != right["kind"]:
            raise ValueError("tensor contracts differ")
        arrays = [
            np.load(folder / r["file"], allow_pickle=False)
            for folder, r in zip(folders, (left, right))
        ]
        result = metrics(*arrays, left["dtype"], logits=left["kind"] == "logits")
        if result["differing"]:
            return dict(
                status="FIRST_OBSERVED_DIFFERENCE",
                last_equal=previous,
                first_different=left["point"],
                metrics=result,
            )
        previous = left["point"]
    return dict(status="RECORDED_TENSORS_EQUAL", points=len(points))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "reference", "observed"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    paths = (args.plan, args.reference, args.observed)
    report = localize(*(json.loads(p.read_bytes()) for p in paths), [p.parent for p in paths[1:]])
    print(json.dumps(report, indent=2))
    raise SystemExit(int(report["status"] != "RECORDED_TENSORS_EQUAL"))
