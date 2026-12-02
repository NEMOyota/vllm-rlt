"""Offline reader for large Ascend Chrome exports. Standard library only."""

import bisect
import csv
import json
import math
import re
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from capture import CAPTURE_WINDOWS, digest, public_request, save


def events(path):
    """Stream the top-level list or Chrome's traceEvents array in bounded chunks."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as f:
        buf = f.read(1 << 20)
        pos = len(buf) - len(buf.lstrip())
        if buf[pos : pos + 1] == "{":
            header = re.search(r'"traceEvents"\s*:\s*\[', buf)
            if not header:
                raise ValueError("Unsupported Chrome export header")
            pos = header.end()
        elif buf[pos : pos + 1] == "[":
            pos += 1
        else:
            raise ValueError("Expected a Chrome event array")
        while True:
            while pos < len(buf) and buf[pos] in " \n\r\t,":
                pos += 1
            if pos == len(buf):
                buf = f.read(1 << 20)
                pos = 0
                if not buf:
                    raise ValueError("Truncated event array")
                continue
            if buf[pos] == "]":
                return
            try:
                obj, pos = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                extra = f.read(1 << 20)
                if not extra:
                    raise
                buf = buf[pos:] + extra
                pos = 0
                continue
            yield obj


def extent(e):
    start = float(e["ts"])
    return start, start + float(e.get("dur") or 0)


def metadata(path, run):
    procs = {}
    threads = {}
    marks = defaultdict(list)
    for e in events(path):
        name = e.get("name", "")
        pid = e.get("pid")
        if e.get("ph") == "M":
            value = e.get("args", {}).get("name", "")
            if name == "process_name":
                procs[pid] = value
            elif name == "thread_name":
                threads[(pid, e.get("tid"))] = value
        elif e.get("ph") == "X" and name.startswith("w3."):
            marks[name].append((*extent(e), pid, e.get("tid")))
    window = run["window"]

    def one(key):
        items = marks[key]
        if len(items) != 1:
            raise ValueError(f"Expected one {key}, found {len(items)}")
        return items[0]

    lo, hi, pid, tid = one("w3.roi." + window)
    first = one("w3.token.001")[0]
    second = one("w3.token.002")[0]
    drain = one("w3.drain." + window)
    if not lo < first <= second <= drain[0] <= drain[1] <= hi:
        raise ValueError("Invalid request markers")
    if window == "request" and not second < one("w3.token.128")[0] <= drain[0]:
        raise ValueError("Last delivery or final sync missing")
    if window == "short" and (
        marks["w3.token.128"]
        or any(
            end > second
            for key, spans in marks.items()
            if key.startswith("w3.submit.")
            for _, end, _, _ in spans
        )
    ):
        raise ValueError(
            "Short Full window contains work after the second output token"
        )
    pre = sorted(marks["w3.submit.prefill"])
    n = 1 if window == "short" else len(run["spans"])
    if len(pre) != n or not lo <= pre[-1][0] < pre[-1][1] <= first:
        raise ValueError(f"Expected {n} prefill submissions, saw {len(pre)}")
    windows = dict(overview=(lo, hi), prefill=pre[-1][:2], decode=(first, second))
    return procs, threads, pid, tid, windows, first, drain[0], marks


def safe_name(value):
    # Imported stacks, host paths and correlation parameters stay with the private capture.
    s = str(value)
    if "/" in s or "\\" in s:
        return "path-labelled event"
    return s[:160]


def domain_for(e, procs, host):
    pid = e.get("pid")
    proc = procs.get(pid, "").lower()
    cat = str(e.get("cat", "")).lower()
    if "ascend hardware" in proc or cat in {"kernel", "memcpy", "memset"}:
        return "NPU"
    if "cann" in proc or cat in {"runtime", "ascendcl", "node@launch", "model@", "acl"}:
        return "CANN"
    if pid == host:
        return "CPU"
    return None


def op_group(name):
    n = name.lower()
    for group, words in (
        ("sync", ("synchroniz", "waitevent", "wait_event", "streamwait", "eventwait")),
        (
            "copy/layout",
            ("memcpy", "memset", "copy", "transpose", "contiguous", "transdata"),
        ),
        (
            "gather/scatter",
            ("gather", "scatter", "index_select", "indexselect", "index_put"),
        ),
        ("attention", ("attention", "scaled_dot_product")),
        ("matmul", ("matmul", "linear", "gemm", "addmm")),
    ):
        if any(w in n for w in words):
            return group
    return "other"


def write_csv(path, columns, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)


BINS = 960


def intervals(bits):
    start = None
    for i, v in enumerate(bytes(bits) + b"\0"):
        if v and start is None:
            start = i
        elif not v and start is not None:
            yield start, i
            start = None


def detail_evidence(raw, shape_count, stack_count, memory_count):
    # Some torch_npu releases export evidence as sidecar CSVs rather than trace args.
    files = []
    memory_tables = []
    peaks = {}
    for p in sorted(raw.rglob("*.csv")):
        if p.name.lower() not in {
            "memory_record.csv",
            "operator_memory.csv",
            "operator_details.csv",
            "npu_module_mem.csv",
        }:
            continue
        with p.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            first = next(reader, None)
            if first is None:
                continue
            files.append(dict(name=p.name, bytes=p.stat().st_size, sha256=digest(p)))
            if "mem" in p.name.lower():
                memory_tables.append(p.name)
            if p.name.lower() == "memory_record.csv":
                from itertools import chain

                for row in chain([first], reader):
                    scope = (
                        row.get("Component") or "unspecified",
                        row.get("Device") or row.get("Device_id") or "unspecified",
                    )
                    for key, val in row.items():
                        if not key or not (
                            "allocated" in key.lower() or "reserved" in key.lower()
                        ):
                            continue
                        try:
                            amount = float(val)
                        except (ValueError, TypeError):
                            continue
                        if math.isfinite(amount):
                            tag = (*scope, key)
                            peaks[tag] = max(amount, peaks.get(tag, amount))
            if p.name.lower() == "operator_details.csv":
                shape_fields = [k for k in first if k and "shape" in k.lower()]
                stack_fields = [
                    k
                    for k in first
                    if k and "stack" in k.lower() and "id" not in k.lower()
                ]
                from itertools import chain

                for row in chain([first], reader):
                    if (
                        shape_fields
                        and not shape_count
                        and any(re.search(r"\d", row[k] or "") for k in shape_fields)
                    ):
                        shape_count = 1
                    if (
                        stack_fields
                        and not stack_count
                        and any(meaningful_stack(row[k]) for k in stack_fields)
                    ):
                        stack_count = 1
                    if (shape_count or not shape_fields) and (
                        stack_count or not stack_fields
                    ):
                        break
    return dict(
        shapes_observed=bool(shape_count),
        stacks_observed=bool(stack_count),
        memory_observed=bool(memory_count or memory_tables),
        memory_events=memory_count,
        sidecars=files,
        memory_record_peaks=[
            dict(component=k[0], device=k[1], exported_column=k[2], maximum=v)
            for k, v in sorted(peaks.items())
        ],
    )


def meaningful_stack(value):
    return (
        isinstance(value, (list, str))
        and bool(re.search(r"[a-zA-Z_]{2,}", str(value)))
        and str(value).lower() not in {"none", "null", "n/a", "unknown"}
    )


def extract(folder, public):
    run = json.loads((folder / "request.json").read_text())
    idx = json.loads((folder / "trace.json.index").read_text())
    path = folder / idx["relative"]
    if run["verdict"] != "MATCH" or path.stat().st_size != idx["bytes"]:
        raise ValueError("Incomplete capture")
    name = folder.name
    dest = public / name
    dest.mkdir(parents=True, exist_ok=True)
    summary = dest / "summary.json"
    if (
        summary.exists()
        and json.loads(summary.read_text()).get("sha256") == idx["sha256"]
    ):
        return
    procs, threads, host, main_tid, windows, first, drain, marks = metadata(path, run)
    lo, hi = windows["overview"]
    boundaries = [lo, first, drain, hi]
    phases = ["through-first-token", "after-first-token", "drain"]
    tracks = defaultdict(dict)
    ops = defaultdict(lambda: [0, 0.0, 0, 0])
    seen = Counter()
    shape = stack = mem = 0
    # External ordering gives an exact union over all visible device streams.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        db = sqlite3.connect(str(Path(tmp) / "intervals.db"))
        db.execute("create table spans(a real,b real)")
        pending = []
        for e in events(path):
            if "ts" not in e:
                continue
            a, b = extent(e)
            if b < lo or a >= hi:
                continue
            n = str(e.get("name", ""))
            cat = str(e.get("cat", ""))
            args = e.get("args") or {}
            if "[memory]" in n.lower() or cat.lower() in {"memory", "memory_record"}:
                mem += 1
            if e.get("ph") != "X" or b <= a or n.startswith("w3."):
                continue
            side = domain_for(e, procs, host)
            if not side:
                continue
            if not shape or not stack:
                for key, value in args.items():
                    key = key.lower().replace("_", " ")
                    if "shape" in key and re.search(r"\d", str(value)):
                        shape = 1
                    if "stack" in key and "id" not in key and meaningful_stack(value):
                        stack = 1
            a = max(lo, a)
            b = min(hi, b)
            if a >= b:
                continue
            seen[side] += 1
            pid = e.get("pid")
            tid = e.get("tid")
            lane = (side, pid, tid)
            if side == "NPU":
                pending.append((a, b))
                if len(pending) >= 8192:
                    db.executemany("insert into spans values (?,?)", pending)
                    pending.clear()
            group = op_group(n)
            length = None
            if side in {"CANN", "NPU"} and "memcpy" in n.lower():
                for k in ("bytes", "Bytes", "size (Bytes)", "Size(bytes)"):
                    if k in args:
                        try:
                            length = int(args[k])
                        except (TypeError, ValueError):
                            pass
                        break
            start_phase = bisect.bisect_right(boundaries, a) - 1
            for i in range(start_phase, 3):
                dur = min(b, boundaries[i + 1]) - max(a, boundaries[i])
                if dur <= 0:
                    break
                v = ops[phases[i], side, group, safe_name(n)]
                v[0] += int(i == start_phase)
                v[1] += dur
                if i == start_phase and length is not None:
                    v[2] += length
                    v[3] += 1
            for view, (left, right) in windows.items():
                clipped_start = max(left, a)
                clipped_end = min(right, b)
                if clipped_end <= clipped_start:
                    continue
                bins = tracks[lane].get(view)
                if bins is None:
                    bins = tracks[lane][view] = bytearray(BINS)
                scale = BINS / (right - left)
                il = max(0, min(BINS - 1, int((clipped_start - left) * scale)))
                ir = min(BINS, math.ceil((clipped_end - left) * scale))
                bins[il:ir] = b"\1" * (ir - il)
        db.executemany("insert into spans values (?,?)", pending)
        union = [0.0] * 3

        def add(a, b):
            for i in range(3):
                union[i] += max(0, min(b, boundaries[i + 1]) - max(a, boundaries[i]))

        start = end = lo
        for a, b in db.execute("select a,b from spans order by a,b"):
            if a > end:
                add(start, end)
                start = a
            end = max(end, b)
        add(start, end)
        db.close()
    evidence = detail_evidence(folder / "raw", shape, stack, mem)
    missing = [f"{side} activity" for side in ("CPU", "CANN", "NPU") if not seen[side]]
    if run["mode"] == "full":
        missing.extend(
            k
            for k in ("shapes_observed", "memory_observed", "stacks_observed")
            if not evidence[k]
        )
    rows = sorted(ops.items(), key=lambda r: (r[0][:2], -r[1][1]))
    write_csv(
        dest / "operators.csv",
        [
            "delivery_phase",
            "domain",
            "family",
            "event",
            "starts",
            "inclusive_ms",
            "reported_copy_bytes",
            "copies_with_byte_count",
        ],
        [
            (*k, v[0], round(v[1] / 1000, 6), v[2] if v[3] else "", v[3])
            for k, v in rows
        ],
    )
    lanes = []
    for (side, pid, tid), views in tracks.items():
        label = (
            "main"
            if (pid, tid) == (host, main_tid)
            else safe_name(threads.get((pid, tid), "track"))
        )
        # Omit numeric process/thread identity from the public projection.
        label = re.sub(r"\b\d{5,}\b", "thread", label)
        lanes.append(
            dict(
                domain=side,
                label=label,
                views={v: list(intervals(bs)) for v, bs in views.items()},
            )
        )
    spans = {v: [(a - lo) / 1000, (b - lo) / 1000] for v, (a, b) in windows.items()}
    submissions = {
        k.rsplit(".", 1)[1]: dict(
            count=len(xs), host_ms=sum(b - a for a, b, _, _ in xs) / 1000
        )
        for k, xs in marks.items()
        if k.startswith("w3.submit.")
    }
    phase_values = {
        p: dict(
            wall_ms=(boundaries[i + 1] - boundaries[i]) / 1000,
            visible_device_union_ms=union[i] / 1000 if seen["NPU"] else None,
            no_visible_device_ms=(boundaries[i + 1] - boundaries[i] - union[i]) / 1000
            if seen["NPU"]
            else None,
        )
        for i, p in enumerate(phases)
    }
    save(
        dest / "timeline.json",
        dict(
            bins=BINS,
            windows_ms=spans,
            first_ms=(first - lo) / 1000,
            drain_ms=(drain - lo) / 1000,
            lanes=lanes,
        ),
    )
    save(dest / "request.json", public_request(run))
    save(
        summary,
        dict(
            arm=run["arm"],
            mode=run["mode"],
            window=run["window"],
            sha256=idx["sha256"],
            trace_bytes=idx["bytes"],
            trace_index="trace.json.index",
            phases=phase_values,
            submissions=submissions,
            tracks_present=dict(seen),
            full_evidence=evidence,
            missing=missing,
        ),
    )


def figure(path, pair, view, mode, window):
    width = 1350
    left = 260
    right = 1240
    end = max(t["windows_ms"][view][1] - t["windows_ms"][view][0] for t in pair)
    factor = (right - left) / end
    svg = []

    def msg(x, y, s, size=13, color="#23384c"):
        svg.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="sans-serif" font-size="{size}" fill="{color}">{escape(str(s))}</text>'
        )

    def line(x1, y1, x2, y2, colour):
        svg.append(
            f'<path d="M{x1:.2f} {y1}L{x2:.2f} {y2}" fill="none" stroke="{colour}"/>'
        )

    titles = dict(
        overview="Submission through synchronized drain"
        if window == "request"
        else "Final prefill chunk through token 2 and sync",
        prefill="Last 256-token prefill submission",
        decode="First to second visible token",
    )
    msg(12, 30, f"W3 · 910B3 · {titles[view]} · {mode} ({window})", 22)
    msg(
        12,
        55,
        "Each lane marks bins containing recorded events. Both arms use the same time scale. Warmup and primer precede capture.",
    )
    y = 82
    for arm, t in zip(("A · upstream OFF", "D · final PR, primed HIT"), pair):
        a, b = t["windows_ms"][view]
        duration = b - a
        msg(12, y, f"{arm}   |   {duration:,.2f} ms", 16)
        y += 24
        top = y
        for side, colour in (
            ("CPU", "#4a7393"),
            ("CANN", "#ba681b"),
            ("NPU", "#007c71"),
        ):
            lanes = [
                lane
                for lane in t["lanes"]
                if lane["domain"] == side and view in lane["views"]
            ]
            for index, lane in enumerate(lanes, 1):
                msg(12, y + 1, f"{side} {index} · {lane['label'][:22]}", 11)
                for lo, hi in lane["views"][view]:
                    x = left + duration * factor * lo / t["bins"]
                    w = max(0.25, (hi - lo) * duration * factor / t["bins"])
                    svg.append(
                        f'<rect x="{x:.3f}" y="{y - 9}" width="{w:.3f}" height="9" fill="{colour}"/>'
                    )
                y += 15
        if view == "overview":
            for p, label in ((t["first_ms"], "token 1"), (t["drain_ms"], "drain")):
                x = left + (p - a) * factor
                line(x, top - 12, x, y, "#9b4664")
                msg(min(right - 32, x + 2), y + 12, label, 10, "#9b4664")
        y += 29
    line(left, y, right, y, "#23384c")
    for i in range(6):
        x = left + (right - left) * i / 5
        line(x, y, x, y + 4, "#23384c")
        msg(x - 5, y + 21, f"{end * i / 5:,.1f}", 11)
    msg(12, y + 21, "Elapsed time (ms)")
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {y + 40}"><rect width="100%" height="100%" fill="white"/>'
        + "".join(svg)
        + "</svg>"
    )


def report(public):
    md = [
        "# W3 single-request profiling on 910B3",
        "",
        "A ran upstream 4821d47 with caching off. D ran the final PR 145e71f with a primed prefix and paged FIA. "
        "Profiler durations describe diagnostic windows. The unprofiled Phase 2 A/D target throughput changed by +10.31% and +9.03% in the two B3 W3 pairs. "
        "[Frozen unprofiled results](https://github.com/NEMOyota/vllm-rlt/blob/6e436fcc49a6be6ef7509dfef9e1a9214b1ea4e1/performance/rounds-all.csv).",
        "",
    ]
    source = []
    gaps = []
    jobs = []
    plan = None
    for mode, window in CAPTURE_WINDOWS.items():
        dirs = [public / f"{mode}-{window}-{arm}" for arm in "AD"]
        entries = []
        for d in dirs:
            arm = d.name.rsplit("-", 1)[1]
            job = dict(arm=arm, mode=mode, window=window, evidence=None)
            jobs.append(job)
            if not (d / "request.json").is_file():
                gaps.append(f"{d.name}: no validated request record")
                continue
            r = json.loads((d / "request.json").read_text())
            if plan is None:
                plan = r["plan"]
            elif plan != r["plan"]:
                raise ValueError("Evidence contains different run plans")
            job.update(
                request_record=f"{d.name}/request.json",
                request_verdict=r["verdict"],
                output_check=r["output_check"],
                drain=r["drain"],
                physical_card=r["identity"]["card"],
                runtime=r["identity"]["runtime"],
                profiler=r["profiler"],
                last_profiled_token=r["tokens_at_window_end"],
                profiled_spans=r["profiled_spans"],
                affinity=r["identity"]["affinity"],
            )
            if not (d / "summary.json").exists():
                gaps.append(
                    f"{d.name}: exported evidence unavailable (request {r['verdict']})"
                )
                continue
            s = json.loads((d / "summary.json").read_text())
            if (s["arm"], s["mode"], s["window"]) != (arm, mode, window) or (
                r["arm"],
                r["mode"],
                r["window"],
                r["verdict"],
            ) != (arm, mode, window, "MATCH"):
                raise ValueError(
                    f"Unexpected capture identity or output verdict: {d.name}"
                )
            job.update(evidence=f"{d.name}/summary.json", trace_sha256=s["sha256"])
            if any(
                r["profiler"][k] != (mode == "full")
                for k in ("record_shapes", "profile_memory", "with_stack")
            ):
                raise ValueError(f"Profiler flags differ from plan: {d.name}")
            entries.append(s)
            source.append(
                (
                    d.name,
                    s["arm"],
                    s["mode"],
                    s["window"],
                    s["trace_bytes"],
                    s["sha256"],
                    str(Path("private") / d.name / s["trace_index"]),
                    "",
                )
            )
            gaps.extend(f"{d.name}: {v}" for v in s["missing"])
        if len(entries) != 2:
            continue
        timelines = [json.loads((d / "timeline.json").read_text()) for d in dirs]
        runs = [json.loads((d / "request.json").read_text()) for d in dirs]
        for field in ("plan", "inputs", "output_check", "sampling"):
            if field == "inputs":
                ok = runs[0][field]["target_sha"] == runs[1][field]["target_sha"]
            else:
                ok = runs[0][field] == runs[1][field]
            if not ok:
                raise ValueError(f"Unmatched paired field {field}")
        identity = runs[0]["identity"]
        for field in ("card", "affinity"):
            if identity.get(field) != runs[1]["identity"].get(field):
                raise ValueError(f"Unmatched A/D worker {field}")
        md += [
            "## Whole-request Ops-only"
            if mode == "ops-only"
            else "## Local Full window",
            "",
            "Submission through token 128 and synchronized drain."
            if window == "request"
            else "Both Full captures start at input position 3840 and stop after token 2 and synchronization. Tokens 3–128 ran outside the profiler. The first delivery span below starts at the last prefill chunk.",
            "",
        ]
        if runs[0]["plan"].get("layout") == "parallel":
            placement = runs[0]["plan"]["placements"][mode]
            md += [
                f"Both arms ran on physical 910B3 card {placement['card']} with CPU set "
                f"{placement['cpu_list']}. The two profiler modes ran on separate cards "
                "with a shared host. Timing comparisons are within each mode.",
                "",
            ]
        for view in ("overview", "prefill", "decode"):
            img = f"{mode}-{window}-{view}.svg"
            figure(public / img, timelines, view, mode, window)
            md.append(f"[{view.capitalize()} timeline]({img})")
        md += [
            "",
            "| Measured quantity | A | D | D minus A |",
            "| --- | ---: | ---: | ---: |",
        ]

        def row(label, vals):
            if None in vals:
                md.append(f"| {label} | {vals[0]} | {vals[1]} | unavailable |")
            else:
                md.append(
                    f"| {label} | {vals[0]:,.2f} | {vals[1]:,.2f} | {vals[1] - vals[0]:+,.2f} |"
                )

        for k in ("hits", "rows", "fia", "sdpa"):
            row(k + " (complete target)", [r[k] for r in runs])
        row(
            "Target allocator high-water mark (MiB)",
            [r["peak_allocated_bytes"] / 2**20 for r in runs],
        )
        for phase in entries[0]["phases"]:
            for k in ("wall_ms", "visible_device_union_ms", "no_visible_device_ms"):
                row(f"{phase}, {k}", [s["phases"][phase][k] for s in entries])
        for phase in sorted(
            set(entries[0]["submissions"]) | set(entries[1]["submissions"])
        ):
            row(
                phase + " host submit span (ms)",
                [s["submissions"].get(phase, {}).get("host_ms") for s in entries],
            )
        # Retain event counts and inclusive durations, with separate sides and phases.
        groups = []
        for d in dirs:
            totals = defaultdict(lambda: [0, 0.0])
            for r in csv.DictReader((d / "operators.csv").open()):
                key = (r["delivery_phase"], r["domain"], r["family"])
                totals[key][0] += int(r["starts"])
                totals[key][1] += float(r["inclusive_ms"])
            groups.append(totals)
        deltas = []
        for k in sorted(groups[0].keys() | groups[1].keys()):
            av, dt = groups[0][k], groups[1][k]
            deltas.append((*k, *av, *dt, dt[0] - av[0], dt[1] - av[1]))
        csvname = f"{mode}-{window}-operator-deltas.csv"
        write_csv(
            public / csvname,
            [
                "delivery_phase",
                "domain",
                "family",
                "A_calls",
                "A_ms",
                "D_calls",
                "D_ms",
                "delta_calls",
                "delta_ms",
            ],
            deltas,
        )
        md += [
            "",
            f"[Operator counts and inclusive time differences]({csvname}). "
            "Device union counts overlapping streams once. Host and CANN durations may overlap each other and device work. "
            "Synchronization and copy families follow exported operator names. Blank byte counts mean unavailable. "
            "Memory peaks include resident allocations and profiling effects.",
            "",
        ]
    status = "PARTIAL" if gaps else "COMPLETE_FOR_PLANNED_WINDOWS"
    save(
        public / "manifest.json",
        dict(
            status=status,
            plan=plan,
            planned_target_requests=4,
            capture_windows=CAPTURE_WINDOWS,
            full_request_full_profile=False,
            jobs=jobs,
            missing=gaps,
        ),
    )
    md += [
        "## Source attribution",
        "",
        "D reuses 3,072 input tokens and schedules four chunks. A schedules sixteen. On eligible chunks D supplies pool views, per-layer page IDs and query/KV lengths to FIA. "
        "The remaining 127 output intervals run the regular decode path. The combined A/D comparison changes both prefill rows and attention routing. "
        "[Final FIA dispatch](https://github.com/NEMOyota/vllm-rlt/blob/145e71fdae0d156712cbac1233d0b6feceec83fa/vllm_rlt/kernels/ascend_attention.py#L353-L420) · "
        "[Upstream Ascend path](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/kernels/ascend_attention.py)",
        "",
        "## Coverage",
        "",
        *(
            ["- " + g for g in gaps]
            or [
                "Both Ops-only whole-request captures and both local Full captures exported with the planned evidence."
            ]
        ),
        "",
        "Full coverage is limited to the final 256-token prefill chunk and the first decode iteration. The complete-request CPU/CANN/NPU timeline comes from Ops-only.",
        "",
        "The trace index identifies the original exports by relative path, size and SHA-256. The public URI is filled after the owner releases a trace.",
    ]
    write_csv(
        public / "trace-index.csv",
        [
            "run",
            "arm",
            "mode",
            "window",
            "bytes",
            "sha256",
            "server_path",
            "approved_public_uri",
        ],
        source,
    )
    (public / "report.md").write_text("\n".join(md) + "\n")
    files = sorted(
        f for f in public.rglob("*") if f.is_file() and f.name != "SHA256SUMS"
    )
    (public / "SHA256SUMS").write_text(
        "".join(f"{digest(f)}  {f.relative_to(public)}\n" for f in files)
    )
    print(f"{public}/report.md · {status}", flush=True)
    return not gaps


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "report":
        sys.exit(0 if report(Path(sys.argv[2])) else 1)
    else:
        raise SystemExit("Use extract or report")
