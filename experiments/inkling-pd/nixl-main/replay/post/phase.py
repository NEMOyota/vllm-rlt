"""Slice profiler intervals on client-visible boundaries and retain true trace durations."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

from reduce import table, dump
from trace_reduce import length, merge

LABELS = {
    "A": "Native · dense",
    "G": "RLT · dense exact",
    "S": "Native · sparse",
    "F": "RLT · padded",
    "H": "RLT · colocated",
}
PAIRS = [("A", "G"), ("S", "F"), ("H", "G"), ("G", "F")]
TASKS = ("W1", "W3", "match128", "match4096")
SHAPES = {
    "W1": "128 / 128",
    "W3": "4096 / 128",
    "match128": "128 / 8",
    "match4096": "4096 / 8",
}


def read_trace(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def clip(spans, left, right):
    return [
        [max(a, left), min(b, right)]
        for a, b in spans
        if a < right and b > left and b > a
    ]


def boundaries(info):
    first = info["first_us"]
    end = info["e2e_us"]
    yield "request", 0, end
    yield "to_token1", 0, first
    if info["first_decode_us"]:
        second = first + info["first_decode_us"]
        yield "token1_to_token2", first, second
        yield "remaining_decode", second, end
    yield "after_token1", first, end


def active(leg):
    return merge(leg["bands"].get("kernel", []) + leg["bands"].get("copy", []))


def clipped_totals(leg, left, right):
    tracks = leg["bands"]
    model = clip(tracks.get("model", []), left, right)
    work = clip(active(leg), left, right)
    gaps = [(s2 - e1, e1, s2) for (_, e1), (s2, _) in zip(work, work[1:])]
    clocks = leg.get("clocks", [])
    t = dict(
        visible_us=right - left,
        gpu_active_us=length(work),
        gpu_leading_us=work[0][0] - left if work else None,
        gpu_trailing_us=right - work[-1][1] if work else None,
        internal_gap_us=sum(x[0] for x in gaps),
        biggest_gap_us=max([x[0] for x in gaps] or [0]),
        gap50_us=sum(x[0] for x in gaps if x[0] >= 50),
        graph_api=sum(left <= a < right for _, a, b in leg.get("graph_apis", [])),
        model_steps=sum(1 for t in clocks if left <= t[0] < right and t[3]),
        ctrl_steps=sum(1 for t in clocks if left <= t[0] < right and not t[3]),
        first_submit_us=min(
            [t[0] for t in clocks if left <= t[0] < right and t[3]] or [None]
        ),
        model_us=length(model),
    )
    for b in (
        "kernel",
        "copy",
        "cpu",
        "sample",
        "control",
        "runtime",
        "host_sync",
        "stream_order",
    ):
        t[b + "_us"] = length(clip(tracks.get(b, []), left, right))
    return t


def phase_rows(d):
    info = d["info"]
    for name, left, right in boundaries(info):
        assert right >= left
        for role, leg in d["legs"].items():
            yield dict(
                arm=info["arm"],
                workload=info["workload"],
                mode=info["mode"],
                role=role,
                phase=name,
                left_us=left,
                right_us=right,
                **clipped_totals(leg, left, right),
            )
        pieces = merge(
            [p for leg in d["legs"].values() for p in clip(active(leg), left, right)]
        )
        yield dict(
            arm=info["arm"],
            workload=info["workload"],
            mode=info["mode"],
            role="union",
            phase=name,
            left_us=left,
            right_us=right,
            visible_us=right - left,
            gpu_active_us=length(pieces),
            outside_trace_activity_us=right - left - length(pieces),
        )


def first(d):
    info = d["info"]
    split = "D" in d["legs"]
    p = d["legs"]["P"]
    dst = d["legs"]["D"] if split else p

    def firstof(role, name):
        a = role["bands"].get(name, [])
        return a[0][0] if a else None

    # Counts come from actual execute_model invocations. Zero-token control steps stay separate.
    positive = [row for row in dst["clocks"] if row[3]]
    samples = [(t, u) for op, t, u in p["markers"] if op == "pd261/sample"]
    t = info["first_us"]
    out = dict(
        **info,
        p_first_model_us=firstof(p, "model"),
        p_first_sample_us=samples[0][0] if samples else None,
        p_gpu_first_us=p["metrics"].get("first_gpu_us"),
        is_split=split,
    )
    if split:
        out.update(
            d_first_model_us=positive[0][0] if positive else None,
            d_first_control_us=firstof(dst, "control"),
            d_first_gpu_us=dst["metrics"]["first_gpu_us"],
            p_last_gpu_us=p["metrics"]["last_gpu_us"],
            read_us=dst["metrics"]["read_us"],
            read_bytes=dst["metrics"]["read_bytes"],
            p_to_d_host_us=positive[0][0] - t if positive else None,
        )
    return out


def compile_all(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    phases = []
    views = []
    files = []
    hot = []
    gaps = []
    passed = []
    data = {}
    marks = []
    for arm in LABELS:
        path = src / arm
        for key in TASKS:
            for mode in ("ops", "full"):
                f = path / (key + "-" + mode + ".json.gz")
                if not f.is_file():
                    continue
                rec = read_trace(f)
                c = rec["info"]
                k = (arm, key, mode)
                assert k == (c["arm"], c["workload"], c["mode"])
                assert c["output_tokens"] == (128 if key.startswith("W") else 8)
                data[k] = rec
                phases.extend(phase_rows(rec))
                views.append(first(rec))
                for role, leg in rec["legs"].items():
                    m = leg["metrics"]
                    valid = bool(
                        m["mode_ok"]
                        and m["real_kernel_trace"]
                        and m["annotation_n"]
                        and m["max_clock_skew_us"] is not None
                        and m["max_clock_skew_us"] <= 50
                    )
                    files.append(
                        dict(
                            **m,
                            aligned=valid,
                            relative_from_archive="audit"
                            + arm
                            + "/profiles/"
                            + f"{key}-{mode}/{role}.pt.trace.json.gz",
                        )
                    )
                    passed.append(valid)
                    for i, row in enumerate(leg["clocks"]):
                        marks.append(
                            dict(
                                arm=arm,
                                workload=key,
                                mode=mode,
                                role=role,
                                step=i,
                                start_us=row[0],
                                end_us=row[1],
                                op=row[2] if row[3] else "control",
                                tokens=row[3],
                                connector=row[4],
                                depths=" ".join(map(str, row[5])),
                            )
                        )
        for filename, store in [("top.csv", hot), ("gaps.csv", gaps)]:
            f = path / filename
            if f.is_file():
                with f.open() as g:
                    store.extend(list(csv.DictReader(g)))
    table(dest / "phase.csv", phases)
    table(dest / "profile-windows.csv", views)
    table(dest / "profile-files.csv", files)
    table(dest / "kernel-op-top.csv", hot)
    table(dest / "largest-gaps.csv", gaps)
    table(dest / "worker-clock.csv", marks)
    changes = []
    phdiff = []
    by = {
        (r["arm"], r["workload"], r["mode"], r["role"], r["phase"]): r for r in phases
    }
    for b, a in PAIRS:
        for k in TASKS:
            for mode in ["ops", "full"]:
                if (b, k, mode) not in data or (a, k, mode) not in data:
                    continue
                before = data[b, k, mode]
                after = data[a, k, mode]
                for phase, _, _ in boundaries(before["info"]):
                    for role in ("union", "P", "D"):
                        x = by.get((b, k, mode, role, phase))
                        y = by.get((a, k, mode, role, phase))
                        if not (x and y):
                            continue
                        for col, n in x.items():
                            if (
                                col in ("left_us", "right_us", "first_submit_us")
                                or not isinstance(n, (int, float))
                                or y.get(col) is None
                            ):
                                continue
                            phdiff.append(
                                dict(
                                    before=b,
                                    after=a,
                                    workload=k,
                                    mode=mode,
                                    role=role,
                                    phase=phase,
                                    metric=col,
                                    ref=n,
                                    test=y[col],
                                    diff=y[col] - n,
                                )
                            )
                for role in ("client", "P", "D"):
                    if role == "client":
                        x = before["info"]
                        y = after["info"]
                        cols = ["first_us", "first_decode_us", "e2e_us", "request_us"]
                    elif role in before["legs"] and role in after["legs"]:
                        x = before["legs"][role]["metrics"]
                        y = after["legs"][role]["metrics"]
                        cols = [
                            "model_us",
                            "sample_us",
                            "control_us",
                            "runtime_us",
                            "host_sync_us",
                            "stream_order_us",
                            "kernel_us",
                            "kernel_sum_us",
                            "kernel_calls",
                            "gpu_union_us",
                            "internal_gap_us",
                            "max_gap_us",
                            "gaps_ge50us",
                            "copy_us",
                            "graph_launch_n",
                            "kernel_api_n",
                            "logical_forwards",
                            "control_forwards",
                            "replay",
                            "read_us",
                            "read_bytes",
                        ]
                    else:
                        continue
                    for col in cols:
                        m = x.get(col)
                        n = y.get(col)
                        if m is None or n is None:
                            continue
                        changes.append(
                            dict(
                                before=b,
                                after=a,
                                workload=k,
                                mode=mode,
                                role=role,
                                metric=col,
                                ref=m,
                                test=n,
                                diff=n - m,
                                tokens_match=before["info"]["tokhash"]
                                == after["info"]["tokhash"],
                            )
                        )
    table(dest / "trace-deltas.csv", changes)
    table(dest / "phase-deltas.csv", phdiff)
    manifest = dict(
        expected_files=72,
        requests=len(data),
        files=len(files),
        aligned_and_valid=sum(passed),
        mode_ok=sum(f["mode_ok"] for f in files),
        kernels=sum(f["kernel_calls"] for f in files),
        events=sum(f["events"] for f in files),
        total_gzip_bytes=sum(f["size"] for f in files),
        invalid=[f["relative_from_archive"] for f in files if not f["aligned"]],
        missing=[
            (a, t, m)
            for a in LABELS
            for t in TASKS
            for m in ("ops", "full")
            if (a, t, m) not in data
        ],
    )
    dump(dest / "trace-validation.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "missing"}))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("timelines", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    compile_all(a.timelines, a.dest)
