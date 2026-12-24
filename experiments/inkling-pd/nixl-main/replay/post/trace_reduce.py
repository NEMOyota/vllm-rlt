"""Read Kineto exports as a stream. The default output stores aggregates and µs interval unions only."""

from __future__ import annotations
import argparse
import hashlib
import gzip
import json
import re
from pathlib import Path
from collections import Counter, defaultdict
from reduce import read, dump, lines, table, times


def stream(file):
    """Bound memory even for multi-GiB uncompressed stack traces."""
    with gzip.open(file, "rt", encoding="utf-8", errors="strict") as f:
        hdr = ""
        while len(hdr) < 524288:
            hdr += f.read(65536)
            match = re.search(r'"traceEvents"\s*:\s*\[', hdr)
            if match:
                break
        assert match, (file, "No traceEvents")
        origin = int(
            re.search(r'"baseTimeNanoseconds"\s*:\s*(\d+)', hdr[: match.start()])[1]
        )
        yield origin
        buf = hdr[match.end() :]
        decoder = json.JSONDecoder()
        i = 0
        while True:
            while i < len(buf) and buf[i] in " \t\n\r,":
                i += 1
            if i < len(buf):
                if buf[i] == "]":
                    # Exhaust the gzip stream to verify the trailing checksum.
                    while f.read(1024 * 1024):
                        pass
                    break
                try:
                    ev, i = decoder.raw_decode(buf, i)
                except json.JSONDecodeError:
                    if len(buf) - i > 33554432:
                        raise
                else:
                    yield ev
                    continue
            nxt = f.read(1048576)
            if not nxt:
                raise ValueError(f"Truncated trace {file.name}")
            buf = buf[i:] + nxt
            i = 0


def merge(rows, sep=0.0):
    out = []
    for s, e in sorted(rows):
        if e <= s:
            continue
        if out and s <= out[-1][1] + sep:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def length(rows):
    return sum(b - a for a, b in rows)


def sha(p):
    m = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            m.update(b)
    return m.hexdigest()


def short(k):
    return re.sub(r"\s+", " ", k).removeprefix("void ")[:170]


def extract(file, start_ns, end_ns):
    ev = stream(file)
    origin = next(ev)
    shift = (origin - start_ns) / 1000.0
    last = (end_ns - start_ns) / 1e3
    assert abs(shift) < 1e16 and last > 0
    totals = Counter()
    bands = defaultdict(list)
    counts = Counter()
    gross = Counter()
    detail = defaultdict(Counter)
    nops = defaultdict(Counter)
    flows = Counter()
    stream_count = Counter()
    markers = []
    cpu_threads = Counter()
    launches = []
    units = Counter()
    # Clip only to the actual client request interval. Profiler activation and
    # trace flush are outside the benchmark and outside these timing figures.
    for x in ev:
        cat = x.get("cat", "")
        phase = x.get("ph")
        name = x.get("name", "")
        totals["events"] += 1
        if cat == "python_function":
            totals["stack_events"] += 1
        if name == "[memory]":
            totals["memory_events"] += 1
        if cat == "cpu_op" and "Input Dims" in x.get("args", {}):
            totals["shaped_ops"] += 1
        if phase != "X":
            continue
        t = shift + x["ts"]
        e = t + x.get("dur", 0)
        if e < 0 or t > last:
            continue
        t = max(0, t)
        e = min(last, e)
        if e < t:
            continue
        span = e - t
        if cat == "user_annotation" and name.startswith("pd261/"):
            sub = name.split("/")[1]
            band = (
                "control"
                if sub == "connector"
                else "sample"
                if sub == "sample"
                else "model"
            )
            markers.append((name, t, e))
            totals["annotation_n"] += 1
            cpu_threads[x.get("tid", "?")] += 1
        elif cat == "cpu_op":
            band = "cpu"
        elif cat in ("cuda_runtime", "cuda_driver"):
            band = "runtime"
            if re.search(
                r"(Synchronize|WaitEvent|DeviceWait|cuEventQuery|cudaEventQuery)", name
            ):
                kind = "host_sync" if "Synchronize" in name else "stream_order"
                bands[kind].append((t, e))
                counts[kind] += 1
                gross[kind] += span
            if "GraphLaunch" in name:
                totals["graph_launch_n"] += 1
                launches.append([name, t, e])
            if "LaunchKernel" in name:
                totals["kernel_api_n"] += 1
        elif cat == "kernel":
            band = "kernel"
        elif cat in ("gpu_memcpy", "gpu_memset"):
            band = "copy"
        else:
            continue
        if band in ("kernel", "copy"):
            s = x.get("args", {}).get("stream", x.get("tid", "?"))
            stream_count[s] += span
            units[str(x.get("args", {}).get("device", x.get("pid", "?")))] += 1
            bands["stream-" + str(s)].append((t, e))
            if band == "copy":
                amt = x.get("args", {}).get("bytes", 0)
                if isinstance(amt, (int, float)):
                    flows[short(name)] += amt
        if band in ("kernel", "cpu", "runtime", "copy"):
            detail[band][name] += span
            nops[band][name] += 1
        if band in ("cpu", "runtime"):
            bands[f"thread-{band}-{x.get('tid', '?')}"].append((t, e))
        bands[band].append((t, e))
        counts[band] += 1
        gross[band] += span
    totals.update(
        {
            k: 0
            for k in [
                "graph_launch_n",
                "kernel_api_n",
                "stack_events",
                "shaped_ops",
                "memory_events",
                "annotation_n",
            ]
            if k not in totals
        }
    )
    assert totals["events"] > 0
    unions = {k: merge(v) for k, v in bands.items()}
    gpu = merge(unions.get("kernel", []) + unions.get("copy", []))
    gaps = sorted(
        [(b[0] - a[1], a[1], b[0]) for a, b in zip(gpu, gpu[1:])], reverse=True
    )
    result = dict(totals)
    result.update(
        first_gpu_us=gpu[0][0] if gpu else None,
        last_gpu_us=gpu[-1][1] if gpu else None,
        gpu_union_us=length(gpu),
        internal_gap_us=sum(x[0] for x in gaps),
        large_gap_us=sum(x[0] for x in gaps if x[0] >= 50),
        gaps_ge50us=sum(x[0] >= 50 for x in gaps),
        max_gap_us=gaps[0][0] if gaps else 0.0,
        stream_count=len(stream_count),
        copy_trace_bytes=sum(flows.values()),
    )
    for band in [
        "kernel",
        "copy",
        "control",
        "model",
        "sample",
        "cpu",
        "runtime",
        "host_sync",
        "stream_order",
    ]:
        result[band + "_us"] = length(unions.get(band, []))
        result[band + "_sum_us"] = gross[band]
        result[band + "_calls"] = counts[band]
    streams = [str(i) for i, _ in stream_count.most_common(3)]
    tids = [str(i) for i, _ in cpu_threads.most_common(2)]
    result["worker_tids"] = ",".join(tids)
    result["trace_devices"] = ",".join(k for k, n in units.most_common())
    result["main_gpu_stream"] = streams[0] if streams else None
    feats = {
        k: [[round(a, 2), round(b, 2)] for a, b in v]
        for k, v in unions.items()
        if (not k.startswith("stream-") or k[7:] in streams)
        and (not k.startswith("thread-") or k.rsplit("-", 1)[1] in tids)
    }
    specs = dict(
        bands=feats,
        streams=streams,
        tids=tids,
        graph_apis=launches,
        gaps=gaps[:24],
        markers=markers,
        copy_bytes=dict(flows),
    )
    names = []
    for band, functions in detail.items():
        for name, cu in functions.most_common(30):
            names.append(
                dict(
                    track=band,
                    function=short(name),
                    signature=hashlib.sha256(name.encode()).hexdigest()[:12],
                    calls=nops[band][name],
                    gross_us=cu,
                    mean_us=cu / nops[band][name],
                )
            )
    return result, specs, names


def produce(d, out):
    out.mkdir(parents=True, exist_ok=True)
    arm = d.name.removeprefix("audit")
    sec = out / arm
    sec.mkdir(exist_ok=True)
    jobs = list(lines(d / "profile.jsonl"))
    groups = defaultdict(int)
    rows = []
    funcs = []
    markers = []
    smry = []
    gaps = []
    for j in jobs:
        key = j["key"]
        pos = groups[key]
        groups[key] += 1
        mode = ["ops", "full"][pos]
        path = d / "profiles" / (key + "-" + mode)
        if not (path / "files.json").is_file():
            continue
        files = read(path / "files.json")
        timing = read(path / "timing.json")
        single = read(path / "request.json")
        assert len(j["requests"]) == 1 and j["requests"] == single["rows"]
        assert all(k["status"] == 200 for k in timing["calls"])
        req = j["requests"][0]
        asserts, _, _ = times(req)
        start = j["start_ns"] + round(1e9 * (req["start"] - req["scheduled"]))
        end = j["end_ns"]
        assert single["start_ns"] <= start <= end <= single["end_ns"]
        e2e = asserts["e2e"] * 1000
        first = asserts["ttft"] * 1e3
        item = dict(arm=arm, workload=key, mode=mode)
        dur = (end - start) / 1e3
        uid = hashlib.sha256(json.dumps(req["ids"]).encode()).hexdigest()
        context = dict(
            **item,
            request_us=dur,
            first_us=first,
            e2e_us=e2e,
            first_decode_us=asserts.get("gap1", 0.0) * 1e3,
            output_tokens=len(req["ids"]),
            tokhash=uid,
            decode_submit_us=(req["submit_stream"] - req["start"]) * 1e6,
            p_reply_us=(req["p_return"] - req["start"]) * 1e6
            if req.get("handoff")
            else None,
        )
        event = dict(info=context, legs={})
        for role, nbytes in files.items():
            trace = path / (role + ".pt.trace.json.gz")
            assert trace.stat().st_size == nbytes
            obj = timing["routes"][role]
            sz, tracks, top = extract(trace, start, end)
            features = dict(**item, role=role)
            sz.update(
                **features,
                request_us=dur,
                size=nbytes,
                path=str(trace.relative_to(d.parent.parent)),
                sha256=sha(trace),
            )
            source = obj["counts"]
            sz.update(
                replay=sum(
                    n
                    for k, n in source.items()
                    if (k.startswith("replay/") and k.endswith("/1"))
                    or k.startswith(("native/", "native_pw/"))
                ),
                logical_forwards=sum(bool(x[3]) for x in obj.get("clocks", [])),
                control_forwards=sum(not x[3] and x[4] for x in obj.get("clocks", [])),
                sample_calls_observed=len(obj.get("sampling_ns", [])),
                read_bytes=sum(
                    sum(t["bytes_transferred"]) for t in obj.get("nixl_stats", [])
                ),
                read_us=1e6
                * sum(sum(t["transfer_duration"]) for t in obj.get("nixl_stats", [])),
            )
            if mode == "ops":
                sz["mode_ok"] = not (
                    sz["stack_events"] or sz["shaped_ops"] or sz["memory_events"]
                )
            else:
                sz["mode_ok"] = bool(
                    sz["stack_events"] and sz["shaped_ops"] and sz["memory_events"]
                )
            sz["real_kernel_trace"] = sz["kernel_calls"] > 0
            clocks = [
                [(t - start) / 1e3, (u - start) / 1e3, *v]
                for t, u, *v in obj.get("clocks", [])
            ]
            reads = [c[0] for c in clocks if c[3]]
            sz["model_submit_first_us"] = reads[0] if reads else None
            sz["max_clock_skew_us"] = None
            x = sorted(t[1] for t in tracks["markers"] if t[0] != "pd261/sample")
            if len(clocks) == len(x) and clocks:
                # record_function is placed *inside* the wall-clock observation.
                sz["max_clock_skew_us"] = max(
                    max(c[0] - t, t - c[1], 0) for t, c in zip(x, clocks)
                )
            rows.append(sz)
            for r in top:
                funcs.append(dict(**features, **r))
            for gt, gl, gr in tracks["gaps"]:
                gaps.append(dict(**features, start_us=gl, end_us=gr, elapsed_us=gt))
            for name, t, t2 in tracks["markers"]:
                markers.append(dict(**features, op=name, begin_us=t, end_us=t2))
            event["legs"][role] = dict(
                metrics=sz, counts=source, clocks=clocks, **tracks
            )
        smry.append(context)
        filename = sec / (key + "-" + mode + ".json.gz")
        filename.write_bytes(
            gzip.compress(
                json.dumps(event, separators=(",", ":")).encode(),
                compresslevel=4,
                mtime=0,
            )
        )
        print(
            arm,
            key,
            mode,
            [
                (r["role"], r["kernel_calls"], r["mode_ok"], r["max_clock_skew_us"])
                for r in rows[-len(files) :]
            ],
            flush=True,
        )
    table(sec / "profiles.csv", rows)
    table(sec / "top.csv", funcs)
    table(sec / "timelines.csv", smry)
    table(sec / "markers.csv", markers)
    table(sec / "gaps.csv", gaps)
    if rows:
        dump(
            sec / "trace-verification.json",
            dict(
                arm=arm,
                requests=len(smry),
                files=len(rows),
                kernels=sum(x["kernel_calls"] for x in rows),
                events=sum(x["events"] for x in rows),
                valid=sum(int(x["mode_ok"] and x["real_kernel_trace"]) for x in rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("audit", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    produce(a.audit, a.dest)
