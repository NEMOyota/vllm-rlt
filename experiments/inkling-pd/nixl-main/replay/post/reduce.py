"""Offline calculations. Raw token arrays stay private inside their experiment archive."""

from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

RATIOS = ["tps", "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95"]
EXTRAS = [
    "e2e_p50",
    "e2e_p95",
    "itl_p50",
    "itl_p95",
    "itl_p99",
    "gap1_p50",
    "gap1_p95",
    "tt8_p50",
    "rest_tpot_p50",
    "requests_s",
    "read_ms",
    "bytes_per_req",
]
PRIMARY = [("A", "G"), ("S", "F"), ("H", "G"), ("H", "F"), ("G", "F"), ("A", "S")]
ABLATE = [
    ("B", "C"),
    ("C", "D"),
    ("C", "E"),
    ("D", "I"),
    ("E", "I"),
    ("I", "F"),
    ("E", "G"),
    ("D", "F"),
    ("B", "F"),
    ("B", "G"),
]
FIELDS = [
    "ttft",
    "tpot",
    "itl",
    "e2e",
    "gap1",
    "tt8",
    "rest_tpot",
    "queue",
    "post_delay",
    "finish_delay",
]


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open("rb") as f:
        for row in f:
            if row.strip():
                yield json.loads(row)


def table(path, records):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(records)


def dump(p, a):
    p.write_text(json.dumps(a, indent=2, allow_nan=False) + "\n")


def med(x):
    values = [v for v in x if v is not None and math.isfinite(v)]
    return st.median(values) if values else None


def ratio(b, t, k):
    if b is None or t is None or b <= 0 or t <= 0:
        return None
    return (t / b if k in ("tps", "requests_s") else b / t) * 100.0


def q(ordered, p):
    if not ordered:
        return None
    point = (len(ordered) - 1) * (p / 100.0)
    i = math.floor(point)
    return ordered[i] + (point - i) * (ordered[math.ceil(point)] - ordered[i])


def times(r):
    assert r["status"] == "PASS"
    t = [x[0] for x in r["events"]]
    sizes = [x[1] for x in r["events"]]
    assert (
        t
        and t == sorted(t)
        and t[0] >= r["start"]
        and sum(sizes) == len(r["ids"])
        and min(sizes) > 0
    )
    assert r["finish"] >= t[-1]
    n = sum(sizes)
    vals = dict(
        ttft=(t[0] - r["start"]) * 1000,
        e2e=(t[-1] - r["start"]) * 1000,
        queue=r.get("queue_ms"),
        tpot=(t[-1] - t[0]) * 1000 / (n - 1) if n > 1 else None,
        finish_delay=(r["finish"] - t[-1]) * 1000,
    )
    # First two tokens are valid only if taken from two single-token events.
    if n > 1 and sizes[:2] == [1, 1]:
        vals.update(gap1=(t[1] - t[0]) * 1000)
        if n > 2:
            vals.update(rest_tpot=(t[-1] - t[1]) * 1000 / (n - 2))
    if n >= 8 and sizes[:8] == [1] * 8:
        vals["tt8"] = (t[7] - r["start"]) * 1000
    if r.get("handoff"):
        vals["post_delay"] = (r["submit_stream"] - r["p_return"]) * 1000
    itl = [(y - x) * 1e3 for x, y in zip(t, t[1:])] if max(sizes) == 1 else []
    return vals, itl, any(i > 1 for i in sizes)


def gpu_rows(path):
    out = []
    if not path.exists():
        return out
    with path.open() as f:
        for row in csv.reader(f):
            if not row or row[0] == "timestamp":
                continue
            if len(row) != 7:
                continue
            stamp = dt.datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=dt.timezone.utc
            )
            out.append(
                (
                    int(stamp.timestamp() * 1e9),
                    int(row[1]),
                    *(float(v) for v in row[2:]),
                )
            )
    return out


def nv(path):
    out = Counter()
    g = None
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.startswith("GPU "):
            g = line.split()[1].rstrip(":")
        if m := re.search(r"Data (Tx|Rx):\s*(\d+) KiB", line):
            out[g + m[1]] += int(m[2])
    return out


def telemetry(root):
    rows = list(lines(root / "metrics.jsonl"))
    result = {}
    for x, y in zip(rows, rows[1:]):
        result[y["name"]] = {
            r: {k: v - x["roles"][r][k] for k, v in d.items()}
            for r, d in y["roles"].items()
        }
    return result


def summarize(w, delta, gpu, plan=None):
    arm = w["arm"]
    name, j = w["key"].rsplit("-", 1)
    v = w["requests"]
    assert [r["j"] for r in v] == list(range(len(v)))
    good = [r for r in v if r["status"] == "PASS"]
    assert len(v) - len(good) == w["failed"]
    n = sum(len(r["ids"]) for r in good)
    assert abs(n / w["elapsed"] - w["tps"]) < 1e-6
    durations = defaultdict(list)
    merged = valid = 0
    out = []
    for r in v:
        item = dict(
            arm=arm,
            key=w["key"],
            case=name,
            round=int(j) + 1,
            index=r["j"],
            status=r["status"],
            tokens=len(r["ids"]),
            endpoint=r.get("endpoint"),
        )
        if r["status"] != "PASS":
            if plan:
                budget = plan["requests"][r["j"]]
                assert budget["arrival"] == r["arrival"]
                item.update(prompt_len=len(budget["prompt"]), cap=budget["count"])
            item.update(
                queue=r.get("queue_ms"),
                elapsed_to_error_ms=(r["finish"] - r["start"]) * 1e3,
                first_response_seen="p_return" in r,
                d_delegated=bool(r.get("handoff")),
                stream_submitted="submit_stream" in r,
                exception_message=r.get("error"),
            )
            out.append(item)
            continue
        vals, itls, is_grouped = times(r)
        if plan:
            budget = plan["requests"][r["j"]]
            assert len(r["ids"]) <= budget["count"] and (
                r["ids"]
                and (budget.get("allow_eos") or len(r["ids"]) == budget["count"])
            )
            assert budget["arrival"] == r["arrival"]
            item.update(prompt_len=len(budget["prompt"]), cap=budget["count"])
        for f, val in vals.items():
            if val is not None:
                durations[f].append(val)
        durations["itl"].extend(itls)
        valid += bool(itls)
        merged += is_grouped
        item.update(vals)
        item.update(
            itl_merged=is_grouped,
            itl_samples=len(itls),
            out_sha256=hashlib.sha256(
                json.dumps(r["ids"], separators=(",", ":")).encode()
            ).hexdigest(),
            finish_reason=r.get("finish_reason"),
        )
        out.append(item)
    row = dict(
        arm=arm,
        key=w["key"],
        case=name,
        round=int(j) + 1,
        offered=len(v),
        completed=len(good),
        failed=w["failed"],
        tokens=n,
        wall_s=w["elapsed"],
        tps=w["tps"],
        requests_s=len(good) / w["elapsed"],
        delivered_pct=100 * len(good) / len(v),
        merged=merged,
        itl_valid=valid,
        itl_samples=len(durations["itl"]),
        itl_coverage_pct=100 * valid / len(v),
        start_ns=w["start_ns"],
        end_ns=w["end_ns"],
        expected_reads=sum(r.get("handoff", False) for r in v),
    )
    for f in FIELDS:
        values = sorted(durations[f])
        for p in (50, 95, 99):
            row[f"{f}_p{p}"] = q(values, p)
        row[f + "_max"] = max(values) if values else None
    if delta:
        d = delta["D"]
        reads = d["nixl_xfer_time_seconds_count"]
        row.update(
            reads=reads,
            read_covered=(reads == row["expected_reads"]),
            read_sum_ms=d["nixl_xfer_time_seconds_sum"] * 1e3,
            read_ms=d["nixl_xfer_time_seconds_sum"] * 1e3 / reads if reads else None,
            read_bytes=d["nixl_bytes_transferred_sum"],
            bytes_per_req=d["nixl_bytes_transferred_sum"] / reads if reads else None,
            descriptors=d["nixl_num_descriptors_sum"],
            post_sum_ms=d["nixl_post_time_seconds_sum"] * 1e3,
            preemptions=sum(val["num_preemptions_total"] for val in delta.values()),
        )
    for i in [0, 1]:
        ns = [t for t in gpu if t[1] == i and w["start_ns"] <= t[0] <= w["end_ns"]]
        row[f"samples{i}"] = len(ns)
        if ns:
            for pos, label in [
                (2, "mhz"),
                (3, "temp_c"),
                (4, "power_w"),
                (5, "mem_mib"),
                (6, "util_pct"),
            ]:
                row[f"{label}{i}"] = st.mean(z[pos] for z in ns)
            row[f"peak_mib{i}"] = max(z[5] for z in ns)
    return row, out


def equipment(base, arm):
    hist = read(base / "effective.json")
    times = read(base / "startup.json")
    a, b = nv(base / "nvlink-before.txt"), nv(base / "nvlink-after.txt")
    result = []
    for idx, r in enumerate(("P", "D")):
        s = hist[r]
        text = (base / (r + ".log")).read_text(errors="replace")
        patterns = dict(
            kv_tokens=r"GPU KV cache size:\s*([\d,]+) tokens",
            max_active=r"Maximum concurrency for [0-9,]+ tokens per request:\s*([\d.]+)x",
            graph_s=r"Graph capturing finished in ([\d.]+) secs",
            graph_gib=r"Graph capturing finished in [\d.]+ secs, took ([\d.]+) GiB",
        )
        v = dict(
            arm=arm,
            role=r,
            startup_s=times[r],
            allocated_gib=s["gpu_bytes"] / 2**30,
            reserved_gib=s.get("reserved_bytes", 0) / 2**30 or None,
            cache_blocks=s["blocks"],
            kv_budget_gib=s["budget"] / 2**30,
            groups=len(s["groups"]),
            views=s["cache_views"],
            regions=s["registration_regions"],
            graph_entries=s["graphs"],
            pw_buckets=len(s["piecewise"] or s.get("native_pw", ())),
            d_buckets=len(s["widths"]),
            padding=s.get("padding"),
            scheduler=s["scheduler"],
            dtype=s["dtype"],
            eager=s["eager"],
            ipc_lines=len(re.findall("cuda_ipc", text)),
            read_cuda_ipc=len(
                re.findall(
                    r"(?is)remote memory read[^\n]*into cuda[^\n]*from cuda.{0,950}?zero-copy[^\n]*cuda_ipc/cuda",
                    text,
                )
            ),
            tx_mib=(b[str(idx) + "Tx"] - a[str(idx) + "Tx"]) / 1024 if b else None,
            rx_mib=(b[str(idx) + "Rx"] - a[str(idx) + "Rx"]) / 1024 if b else None,
        )
        for key, pattern in patterns.items():
            m = re.search(pattern, text)
            v[key] = float(m[1].replace(",", "")) if m else None
        result.append(v)
    return result


def aggregate(rows):
    parts = defaultdict(list)
    for r in rows:
        parts[r["arm"], r["case"]].append(r)
    result = {}
    for (arm, name), xs in parts.items():
        assert len({r["round"] for r in xs}) == len(xs)
        base = dict(
            arm=arm,
            case=name,
            windows=len(xs),
            valid=len(xs) == 3 and sum(r["failed"] for r in xs) == 0,
        )
        for k in (
            "offered",
            "completed",
            "tokens",
            "failed",
            "merged",
            "itl_valid",
            "itl_samples",
            "read_bytes",
            "reads",
            "descriptors",
            "preemptions",
            "read_sum_ms",
        ):
            base[k] = sum(r[k] for r in xs if k in r)
        for k in (
            "tps",
            "requests_s",
            "read_ms",
            "bytes_per_req",
            "util_pct0",
            "util_pct1",
            "power_w0",
            "power_w1",
            "mem_mib0",
            "mem_mib1",
            "peak_mib0",
            "peak_mib1",
            *[f"{f}_p{p}" for f in FIELDS for p in [50, 95, 99]],
        ):
            v = [r[k] for r in xs if r.get(k) is not None]
            base[k] = med(v) if len(v) == len(xs) else None
            if k in RATIOS + EXTRAS and v:
                base[k + "_min"] = min(v)
                base[k + "_max"] = max(v)
        base.update(
            itl_coverage_pct=100 * base["itl_valid"] / base["offered"],
            tps_cv=st.pstdev(r["tps"] for r in xs) * 100 / base["tps"]
            if base["tps"]
            else None,
            matched_reads=all(r.get("read_covered") for r in xs),
        )
        result[arm, name] = base
    return result


def compare(cells, windows):
    by = {(r["arm"], r["case"], r["round"]): r for r in windows}
    out = []
    for ref, test in PRIMARY + ABLATE:
        for a, case in cells:
            if ref != a or (test, case) not in cells:
                continue
            b = cells[ref, case]
            t = cells[test, case]
            row = dict(ref=ref, arm=test, case=case)
            ok = b["valid"] and t["valid"]
            passed = 0
            for k in RATIOS + EXTRAS:
                b1, t1 = b[k], t[k]
                p = ratio(b1, t1, k)
                v = [
                    ratio(by[ref, case, n].get(k), by[test, case, n].get(k), k)
                    for n in (1, 2, 3)
                    if (ref, case, n) in by
                    and (test, case, n) in by
                    and not by[ref, case, n]["failed"]
                    and not by[test, case, n]["failed"]
                ]
                row.update(
                    {
                        f"ref_{k}": b1,
                        f"test_{k}": t1,
                        k + "_pct": p,
                        k + "_delta_pct": (t1 / b1 - 1) * 100
                        if b1 and t1 is not None
                        else None,
                    }
                )
                if k in RATIOS:
                    row[k + "_rounds95"] = sum(
                        1 for v1 in v if v1 is not None and v1 >= 95.0
                    )
                    ok = ok and p is not None
                    passed += int(p is not None and p >= 95.0)
            row.update(
                n_pass=passed if ok else None,
                threshold_status="PASS"
                if ok and passed == 5
                else "FAIL"
                if ok
                else "INCOMPLETE",
            )
            out.append(row)
    return out


def parse(root, dest, kit, partial):
    sys.path.insert(0, str(kit / "scripts"))
    from plan import get_plans, formals, ARMS

    inputs = get_plans()
    rows = []
    request_table = []
    resources = []
    reasons = []
    for arm in ARMS:
        d = root / arm
        if not (d / "formal.jsonl").exists():
            continue
        ts = telemetry(d)
        g = gpu_rows(d / "gpu.csv")
        if not partial:
            assert (d / "complete.json").exists()
        keys = []
        for w in lines(d / "formal.jsonl"):
            keys.append(w["key"])
            assert w["phase"] == "formal" and w["arm"] == arm
            exp = inputs[w["key"]]
            assert len(exp["requests"]) == len(w["requests"])
            qrow, requests = summarize(w, ts.get(w["key"]), g, exp)
            rows.append(qrow)
            request_table += requests
        if keys != list(formals(arm)):
            reasons.append(arm + ": missing or permuted windows")
        resources += equipment(d, arm)
    dest.mkdir(parents=True, exist_ok=True)
    cells = aggregate(rows)
    paired = compare(cells, rows)
    table(dest / "windows.csv", rows)
    table(dest / "requests.csv", request_table)
    table(dest / "cells.csv", cells.values())
    table(dest / "comparison.csv", paired)
    table(dest / "resources.csv", resources)
    table(dest / "w-comparison.csv", [x for x in paired if x["case"].startswith("W")])
    table(
        dest / "coverage.csv",
        [
            {
                k: x.get(k)
                for k in [
                    "arm",
                    "key",
                    "completed",
                    "merged",
                    "itl_valid",
                    "itl_samples",
                    "itl_coverage_pct",
                    "expected_reads",
                    "reads",
                    "read_covered",
                    "samples0",
                    "samples1",
                    "failed",
                ]
            }
            for x in rows
        ],
    )
    summary = dict(
        arms=sorted(set(w["arm"] for w in rows)),
        windows=len(rows),
        w_windows=sum(x["case"].startswith("W") for x in rows),
        offered=len(request_table),
        completed=sum(r["completed"] for r in rows),
        failed=sum(r["failed"] for r in rows),
        tokens=sum(r["tokens"] for r in rows),
        reasons=reasons,
        vs={},
    )
    for before, after in PRIMARY:
        values = [
            r
            for r in paired
            if r["ref"] == before and r["arm"] == after and r["case"].startswith("W")
        ]
        if values:
            summary["vs"][after + "/" + before] = dict(
                rows=sum(r["threshold_status"] == "PASS" for r in values),
                n=len(values),
                gate=sum(r["n_pass"] or 0 for r in values),
                each={
                    k: sum((r[k + "_pct"] or 0) >= 95.0 for r in values) for k in RATIOS
                },
            )
    summary["credits"] = {
        a: dict(
            expected=sum(r["expected_reads"] for r in rows if r["arm"] == a),
            measured=sum(r.get("reads", 0) for r in rows if r["arm"] == a),
            mismatches=sum(not r.get("read_covered") for r in rows if r["arm"] == a),
        )
        for a in summary["arms"]
    }
    print(json.dumps(summary, indent=1))
    dump(dest / "verification.json", summary)
    if not partial:
        assert (
            len(rows) == 555
            and summary["w_windows"] == 210
            and len(request_table) == 18120
            and not reasons
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("kit", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    parse(args.runs, args.dest, args.kit, args.partial)
