"""Reconcile physical transfer counters and capture-window attribution outside the service."""

from __future__ import annotations
import argparse
import datetime as dt
import re
import sys
from collections import Counter
from pathlib import Path
from reduce import read, lines, table, telemetry, nv, med


def predict(settings, count):
    # Source and destination trim a per-group tail. Reads transfer pages, including conv slack.
    pages = raw = total = 0
    for (size, b, owners), reach in zip(
        settings["groups"], settings["reach"], strict=True
    ):
        i = max(0, count - reach) if reach else 0
        n = (count + size - 1) // size - i // size
        pages += n
        total += n * b
        raw += n * owners
    return pages, total, raw


def counters(p):
    x = Counter()
    for line in p.read_text().splitlines():
        m = re.match(r"^vllm:(nixl_[\w]+_total)\{[^}]*\} ([\d.Ee+-]+)", line)
        if m:
            x[m[1]] += float(m[2])
    return x


def extract(root, dest, kit):
    sys.path.insert(0, str(kit / "scripts"))
    from plan import get_plans, ARMS

    plans = get_plans()
    events = []
    xfer = []
    server = []
    window_ct = []
    integrity = []
    qps = []
    for name in ARMS:
        d = root / name
        if not (d / "formal.jsonl").exists():
            continue
        roles = read(d / "effective.json")
        c = roles["D"]
        is_split = bool(c["kv_connector"])
        metrics = telemetry(d)
        windows = []
        for scope in ("formal", "w-warmup", "warmup", "diagnostic"):
            p = d / (scope + ".jsonl")
            if not p.exists():
                continue
            for w in lines(p):
                t = w["start_ns"] / 1e9
                end = w["end_ns"] / 1e9
                windows.append((t, end, scope, w["key"]))
                if scope != "formal":
                    continue
                requests = w["requests"]
                held = [r for r in requests if r.get("handoff")]
                ep = plans[w["key"]]["requests"]
                assert len(ep) == len(requests)
                predict_rows = [predict(c, len(ep[r["j"]]["prompt"])) for r in held]
                ticks = metrics.get(w["key"], {}).get("D", {})
                presents = ticks.get("nixl_xfer_time_seconds_count")
                wire = ticks.get("nixl_bytes_transferred_sum")
                desc = ticks.get("nixl_num_descriptors_sum")
                expect = sum(s[1] for s in predict_rows)
                logical_desc = sum(s[2] for s in predict_rows)
                bad = w["failed"]
                match = wire == expect and presents == len(held)
                row = dict(
                    arm=name,
                    key=w["key"],
                    case=w["key"].rsplit("-", 1)[0],
                    split=is_split,
                    completed=len(requests) - bad,
                    handoffs=len(held),
                    read_count=presents,
                    physical_pages=sum(s[0] for s in predict_rows),
                    group_predicted_bytes=expect,
                    actual_bytes=wire,
                    uncollapsed_descriptors=logical_desc,
                    nixl_descriptors=desc,
                    expected_matches=match,
                    post_ms_per_read=ticks["nixl_post_time_seconds_sum"]
                    * 1000
                    / presents
                    if presents
                    else None,
                    read_ms_per_request=ticks["nixl_xfer_time_seconds_sum"]
                    * 1000
                    / presents
                    if presents
                    else None,
                )
                xfer.append(row)
                if w["rate"]:
                    first = min(r["start"] for r in requests)
                    qps.append(
                        dict(
                            arm=name,
                            key=w["key"],
                            offered_rps=w["rate"],
                            concurrency_cap=plans[w["key"]]["concurrency"],
                            requests=len(requests),
                            sustained_rps=(len(requests) - 1)
                            / (max(r["start"] for r in requests) - first),
                            max_queue_ms=max(r["queue_ms"] for r in requests),
                            median_queue_ms=med(r["queue_ms"] for r in requests),
                            duration_s=w["elapsed"],
                            finish_rps=(len(requests) - bad) / w["elapsed"],
                            tokens_per_second=w["tps"],
                        )
                    )
        windows.sort()
        lo, hi = windows[0][0], windows[-1][1]
        year = dt.datetime.fromtimestamp(lo, dt.timezone.utc).year
        for side in ("P", "D"):
            if (d / (side + "-after.prom")).exists():
                delta = counters(d / (side + "-after.prom"))
                delta.subtract(counters(d / (side + "-before.prom")))
                integrity.append(dict(arm=name, role=side, **dict(delta)))
            text = (d / (side + ".log")).read_text(errors="replace")
            tracking = Counter()
            for i, line in enumerate(text.splitlines(), 1):
                m = re.search(
                    r"(\d\d-\d\d \d\d:\d\d:\d\d) \[jit_monitor.py:\d+\].*?JIT compilation during inference: (\S+)",
                    line,
                )
                if not m:
                    continue
                sec = (
                    dt.datetime.strptime(f"{year}-" + m[1], "%Y-%m-%d %H:%M:%S")
                    .replace(tzinfo=dt.timezone.utc)
                    .timestamp()
                )
                related = [
                    (stage, key)
                    for s, e, stage, key in windows
                    if sec < e and sec + 1 > s
                ]
                full = [
                    (stage, key)
                    for s, e, stage, key in windows
                    if s <= sec and sec + 1 <= e
                ]
                status = full[0][0] if full else "boundary" if related else "outside"
                k = full[0][1] if full else ",".join(key for stage, key in related)
                tracking[status] += 1
                events.append(
                    dict(
                        arm=name,
                        role=side,
                        line=i,
                        kernel=m[2],
                        utc=m[1],
                        scope=status,
                        window=k,
                    )
                )
            # P samples once and the gateway appends that ID. Native pull uses remote_num_tokens.
            notices = list(
                re.finditer(
                    r"Prefiller stopped at (\d+) of (\d+) prompt tokens, but this decoder expected (\d+)",
                    text,
                )
            )
            one_tail = sum(
                int(m[2]) == int(m[1]) + 1 and int(m[3]) == int(m[2]) for m in notices
            )
            server.append(
                dict(
                    arm=name,
                    role=side,
                    origin_utc=dt.datetime.fromtimestamp(
                        lo, dt.timezone.utc
                    ).isoformat(),
                    duration_s=hi - lo,
                    warnings=sum(tracking.values()),
                    formal=tracking["formal"],
                    boundary=tracking["boundary"],
                    diagnostic=tracking["diagnostic"],
                    warmup=tracking["warmup"],
                    w_warmup=tracking["w-warmup"],
                    outside=tracking["outside"],
                    cache_advance_warnings=len(
                        re.findall(r"Prefiller stopped at \d+ of \d+", text)
                    ),
                    recognized_one_new_token=one_tail,
                    other_frontier_warnings=len(
                        re.findall(r"Prefiller stopped at \d+ of \d+", text)
                    )
                    - one_tail,
                    recomputing_due_to_frontier=len(
                        re.findall("recomputing the prompt locally", text)
                    ),
                    errors=len(re.findall(r" ERROR \d\d-\d\d ", text)),
                    ack_expiry_logs=len(
                        re.findall(r"(?i)KV blocks (?:have )?expired", text)
                    ),
                )
            )
        after = nv(d / "nvlink-after.txt")
        before = nv(d / "nvlink-before.txt")
        measured = [r for r in xfer if r["arm"] == name]
        reads = sum(r["read_count"] or 0 for r in measured)
        observed = sum(r["actual_bytes"] or 0 for r in measured)

        def link(key):
            return (after[key] - before[key]) * 1024 if after and before else None

        m = (
            read(d / "measured.json")["metrics"]
            if (d / "measured.json").exists()
            else {}
        )
        window_ct.append(
            dict(
                arm=name,
                windows=len(measured),
                client_reads=sum(x["handoffs"] for x in measured),
                formal_reads=reads,
                formal_payload=observed,
                formal_predicted=sum(x["group_predicted_bytes"] for x in measured),
                matched_windows=sum(x["expected_matches"] for x in measured),
                inc_warm_reads=m.get("nixl_xfer_time_seconds_count"),
                inc_warm_payload=m.get("nixl_bytes_transferred_sum"),
                inc_warm_P_tx=link("0Tx"),
                inc_warm_D_rx=link("1Rx"),
            )
        )
    dest.mkdir(parents=True, exist_ok=True)
    for name, seq in [
        ("transfers", xfer),
        ("offered-rates", qps),
        ("jit", events),
        ("engine", server),
        ("nixl-errors", integrity),
        ("payload", window_ct),
    ]:
        if seq:
            table(dest / (name + ".csv"), seq)
    print([(r["arm"], r["matched_windows"], r["windows"]) for r in window_ct])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["runs", "dest", "kit"]:
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    extract(a.runs, a.dest, a.kit)
