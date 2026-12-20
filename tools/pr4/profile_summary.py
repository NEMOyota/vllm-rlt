"""Summarize the isolated G2 PyTorch trace without publishing host identifiers."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from aggregate import ROOT, emit


def union_us(intervals):
    """Union of intervals observed on one device across its streams."""
    total = 0.0
    end = float("-inf")
    for a, b in sorted(intervals):
        assert b >= a
        total += max(0, b - max(a, end))
        end = max(b, end)
    return total


def read_file(file):
    opener = gzip.open if file.suffix == ".gz" else open
    with opener(file, "rb") as f:
        doc = json.load(f)
    return doc["traceEvents"]


def classify(name):
    for label, regex in [
        ("nccl", r"\bnccl|ncclKernel|ncclDevKernel"),
        ("other_reduce", r"all_?reduce|all_?gather|reduce_?scatter"),
        (
            "attention",
            r"attention|flash(_|::)?(fwd|attn)|fmha|paged_?(?:decode|prefill)",
        ),
        ("matrix", r"gemm|bmm|matmul|cutlass|cublas"),
        ("convolution", r"conv1d|conv_state"),
        ("normalization", r"rms_?norm|layer_?norm"),
        ("copy", r"memcpy|memset|copy_kernel"),
    ]:
        if re.search(regex, name, re.I):
            return label
    return "other"


def profile(folder, dst):
    service = folder / "audit-G2"
    request = json.loads((service / "profile-request.json").read_text())
    assert len(request["prompt"]) == 128 and request["max_tokens"] == 8
    files = sorted(p for p in (service / "profile").glob("**/*trace*") if p.is_file())
    assert files
    stats = []
    types = []
    for idx, path in enumerate(files):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        activity = read_file(path)
        gpu = defaultdict(list)
        cats = Counter()
        launches = Counter()
        for x in activity:
            if x.get("ph") != "X":
                continue
            cat = x.get("cat", "").lower()
            cats[cat] += 1
            name = x.get("name", "")
            if cat in ("cuda_runtime", "cuda_driver"):
                if re.search(r"(?:cuda|cu)GraphLaunch", name):
                    launches["graph_api"] += 1
                if re.search(r"(?:cuda|cu)LaunchKernel", name):
                    launches["kernel_api"] += 1
            if cat != "kernel":
                continue
            device = x.get("args", {}).get("device", "unspecified")
            gpu[device].append((x["ts"], x["ts"] + x["dur"], classify(name)))
        slots = list(gpu) or [None]
        for device in slots:
            events = gpu[device]
            times = [(a, b) for a, b, k in events]
            first = min((x[0] for x in times), default=0)
            end = max((x[1] for x in times), default=0)
            union = union_us(times)
            stats.append(
                dict(
                    trace_index=idx,
                    sha256=digest,
                    trace_device=device,
                    trace_cpu_ops=cats["cpu_op"],
                    trace_runtime_graph_calls=launches["graph_api"],
                    trace_runtime_kernel_calls=launches["kernel_api"],
                    kernel_events=len(events),
                    kernel_duration_sum_us=sum(b - a for a, b in times),
                    kernel_span_us=end - first,
                    kernel_union_us=union,
                    without_observed_kernel_us=max(0, end - first - union)
                    if times
                    else None,
                )
            )
            for k in sorted({x[2] for x in events}):
                visits = [b - a for a, b, t in events if t == k]
                types.append(
                    dict(
                        trace_index=idx,
                        trace_device=device,
                        name_category=k,
                        kernel_events=len(visits),
                        sum_us=sum(visits),
                        max_us=max(visits),
                    )
                )
    assert sum(r["kernel_events"] for r in stats) == sum(
        r["kernel_events"] for r in types
    )
    emit(dst / "profile-traces.csv", stats)
    if types:
        emit(dst / "profile-kernel-names.csv", types)
    print(len(files), "traces", sum(r["kernel_events"] for r in stats), "kernel events")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("destination", type=Path, nargs="?", default=ROOT)
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    profile(args.runs, args.destination)
