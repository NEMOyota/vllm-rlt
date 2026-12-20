"""Compute per-request and per-device evidence without redistributing generated text."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import shutil
import statistics
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

from aggregate import ROOT, W, emit, load


def read(p):
    return json.loads(p.read_bytes())


def stat(raw, k, reducer):
    v = [row[k] for row in raw]
    return round(reducer(v), 3) if v else None


def gpu_times(p):
    out = defaultdict(list)
    with p.open() as f:
        for r in csv.reader(f, skipinitialspace=True):
            if len(r) != 7:
                continue
            t = (
                dt.datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=dt.timezone.utc)
                .timestamp()
            )
            out[int(r[1])].append((t, *(float(q) for q in r[2:])))
    assert set(out) == {0, 1}
    assert all(x == sorted(x) for x in out.values())
    return out


def gpu_slice(table, start, end, windows=None):
    result = {}
    for i, seq in table.items():
        values = seq[bisect_left(seq, (start,)) : bisect_left(seq, (end,))]
        if windows is not None:
            values = [v for v in values if any(a <= v[0] <= b for a, b in windows)]
        tag = "gpu" + str(i) + "_"
        result.update(
            {
                tag + "samples": len(values),
                tag + "avg_util_pct": stat(values, 1, statistics.mean),
                tag + "peak_used_mib": stat(values, 2, max),
                tag + "mean_power_w": stat(values, 3, statistics.mean),
                tag + "max_temp_C": stat(values, 4, max),
                tag + "mean_sm_mhz": stat(values, 5, statistics.mean),
            }
        )
    return result


def events_native(path):
    data = read(path / "bench.json")
    ev = read(path / "evidence.json")
    n = ev["failed"] + data["completed"]
    assert all(
        len(data[key]) == n
        for key in ("start_times", "input_lens", "output_lens", "ttfts", "latencies", "itls")
    )
    reqs = []
    for i in range(n):
        nt = data["output_lens"][i]
        first = data["ttfts"][i]
        lat = data["latencies"][i]
        delta = len(data["itls"][i])
        reqs.append(
            dict(
                request=i,
                input_tokens=data["input_lens"][i],
                output_tokens=nt,
                ok=not data["errors"][i] if data.get("errors") else nt > 0,
                start_s=data["start_times"][i],
                ttft_ms=first * 1e3,
                tpot_ms=(lat - first) * 1e3 / (nt - 1) if nt > 1 else None,
                e2e_ms=lat * 1e3,
                itl_count=delta,
                itl_matches=(delta == max(0, nt - 1)),
                merged=None,
            )
        )
    return ev, reqs


def events_custom(path, cols):
    v = read(path)
    reqs = []
    assert len(v["raw"]) == len(cols)
    for i, (r, j) in enumerate(zip(v["raw"], cols, strict=True)):
        e = r["events"]
        ok = "error" not in r
        nt = len(r["ids"])
        merged = any(n != 1 for _, n in e)
        good = ok and not merged
        start = r["start"]
        reqs.append(
            dict(
                request=i,
                input_tokens=len(j["prompt"]),
                output_tokens=nt,
                ok=ok,
                start_s=start / 1e9,
                ttft_ms=(e[0][0] - start) / 1e6 if ok else None,
                tpot_ms=(e[-1][0] - e[0][0]) / 1e6 / (nt - 1) if ok and nt > 1 else None,
                e2e_ms=(r["end"] - start) / 1e6,
                itl_count=len(e) - 1 if good else 0,
                itl_matches=(nt == len(e)) if ok else None,
                merged=merged,
                first_gap_ms=(e[1][0] - e[0][0]) / 1e6 if good and nt >= 2 else None,
                time_to_8_ms=(e[7][0] - start) / 1e6 if good and nt >= 8 else None,
                offset_lag_ms=(start - r["scheduled"]) / 1e6 if "scheduled" in r else None,
            )
        )
    return v, reqs


def critical_log(d):
    raw = (d / "engine.log").read_text(errors="replace")
    pattern = r"Triton kernel JIT compilation during inference: ([a-zA-Z0-9_.]+)"
    events = defaultdict(int)
    for s in raw.splitlines():
        match = re.search(pattern, s)
        if match:
            rank = re.search(r"Worker_TP(\d+)", s)
            events[(rank[1] if rank else "unknown", match[1].rstrip("."))] += 1
    return sorted(
        set(
            float(x)
            for x in re.findall(r"Graph capturing finished in [\d.]+ secs, took ([\d.]+) GiB", raw)
        )
    ), events


def extract(folder, dest):
    raw = load(folder / "windows.csv")
    indexed = {(r["phase"], r["arm"], r["workload"], int(r["rep"])): r for r in raw}
    stats = load(folder / "resources.csv")
    by_s = {r["label"]: r for r in stats}
    checks = read(folder / "verification.json")
    assert len(raw) == checks["windows"] == 330 and len(by_s) == 21
    stamps = [read(f) for f in (folder.parent / "metadata").glob("clock-*.json")]
    if not stamps:
        raise ValueError("No clock anchor")
    assert all(
        z["width_ns"] < 1e6 and abs(z["perf_counter_ns"] - z["monotonic_ns"]) < 1e6 for z in stamps
    )
    table = gpu_times(folder / "gpu.csv")
    data = read(folder.parent / "h100/waves.json")
    requests = []
    resources = []
    jit = []
    windows = []
    for label, res in by_s.items():
        d = folder / label
        c = read(d / "config.json")
        status = read(d / "status.json")
        graph, jits = critical_log(d)
        for (rank, k), n in jits.items():
            jit.append(dict(label=label, rank=rank, kernel=k, warnings=n))
        start = status["ready"]
        end = status["end"]
        matching = [
            (t, i, r) for (p, a, t, i), r in indexed.items() if p == c["phase"] and a == c["arm"]
        ]
        periods = []
        max_error = 0
        for t, i, r in matching:
            if t in W:
                ev, reqs = events_native(d / (t + "-r" + str(i + 1)))
            else:
                wave = data[t][i % len(data[t])]
                ev, reqs = events_custom(d / f"p{i + 1}w{c['names'].index(t)}.json", wave["jobs"])
            ref = dict(phase=c["phase"], arm=c["arm"], workload=t, rep=i)
            epoch = ev["end"] / 1e9
            offset = min(stamps, key=lambda x: abs(x["wall_ns"] - ev["end"]))["offset_ns"] / 1e9
            begin = min(q["start_s"] for q in reqs)
            last = max(q["start_s"] + q["e2e_ms"] / 1e3 for q in reqs)
            assert 0 < last - begin <= float(r["wall_s"]) + 0.010
            max_error = max(max_error, abs(epoch - (last + offset)))
            a, b = begin + offset, last + offset
            assert (
                start - 0.1 <= a < b <= end + 0.1
                and b <= epoch + 0.1
                and a >= ev.get("begin", ev.get("start_with_warmup")) / 1e9 - 0.1
            )
            periods.append((a, b))
            assert sum(1 for q in reqs if not q["ok"]) == int(r["failed"])
            assert sum(q["output_tokens"] for q in reqs if q["ok"]) == int(r["output_tokens"])
            assert sum(q["itl_count"] for q in reqs) == int(r["itl_intervals"])
            if t not in W:
                assert sum(q["merged"] for q in reqs) == int(r["merged_requests"])
            for q in reqs:
                elapsed = (q.pop("start_s") - begin) * 1e3
                row = {**ref, "offset_ms": elapsed, **q}
                requests.append(
                    {k: round(x, 5) if isinstance(x, float) else x for k, x in row.items()}
                )
            windows.append({**ref, **gpu_slice(table, a, b)})
        resources.append(
            dict(
                label=label,
                seconds=round(status["end"] - status["start"], 2),
                startup_s=res["ready"],
                blocks=res["blocks"],
                effective_tokens=res["tokens"],
                entries=res["graph_entries"],
                graph_log_gib="|".join(map(str, graph)),
                jit_warning_lines=sum(jits.values()),
                sample_basis="formal requests" if periods else "audit service",
                finalization_max_ms=round(max_error * 1000, 2) if periods else None,
                **gpu_slice(table, start, end, periods or None),
            )
        )
    assert len(requests) == checks["requests"] and len(windows) == 330
    emit(dest / "devices.csv", resources)
    emit(dest / "window-devices.csv", windows)
    emit(dest / "request-timings.csv", requests)
    emit(dest / "jit-log-counts.csv", jit)
    print(
        "requests",
        len(requests),
        "windows",
        len(windows),
        "timed and observer services",
        len(resources),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("destination", nargs="?", type=Path, default=ROOT)
    a = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    a.destination.mkdir(parents=True, exist_ok=True)
    for f in [
        "windows.csv",
        "observations.csv",
        "wait-requests.csv",
        "resources.csv",
        "pairs.csv",
        "differences.csv",
        "verification.json",
    ]:
        shutil.copyfile(a.runs / f, a.destination / f)
    extract(a.runs, a.destination)
