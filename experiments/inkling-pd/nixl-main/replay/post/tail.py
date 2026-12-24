"""Offline temporal overlap checks. A log second is an interval, never a measured compile duration."""

from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import csv
import argparse
import json
from reduce import table, times, q


def iso(x):
    return datetime.fromtimestamp(x, timezone.utc).isoformat(timespec="milliseconds")


def collect(root, label, dest):
    with (dest / "window-index.csv").open() as f:
        assigned = {
            (x["session"], x["arm"], x["key"])
            for x in csv.DictReader(f)
            if x["selected"] == "True" and x["key"].startswith("W")
        }
    by = defaultdict(list)
    with (dest / "jit.csv").open() as f:
        for x in csv.DictReader(f):
            if x["scope"] not in ("formal", "boundary"):
                continue
            for win in x["window"].split(","):
                k = (x["session"], x["arm"], win)
                if k in assigned:
                    by[k].append(x)
    observations = []
    peaks = []
    cuts = []
    for tag, arm in sorted({k[:2] for k in assigned}):
        path = root / (label + "-" + tag) / "unpacked" / "runs" / arm
        with (path / "formal.jsonl").open() as f:
            for line in f:
                w = json.loads(line)
                k = (tag, arm, w["key"])
                if k not in assigned:
                    continue
                assigned.remove(k)
                t0 = w["start_ns"] / 1e9
                t1 = w["end_ns"] / 1e9
                origin = w["requests"][0]["scheduled"] - w["requests"][0]["arrival"]
                assert all(
                    abs((r["scheduled"] - r["arrival"]) - origin) < 1e-6
                    for r in w["requests"]
                )
                last = t0 + max(r["finish"] for r in w["requests"]) - origin
                assert t0 < last < t1 + 0.010 and t1 - last < 0.120, (k, last - t1)
                year = datetime.fromtimestamp(t0, timezone.utc).year
                logs = [
                    (
                        datetime.strptime(
                            str(year) + "-" + x["utc"], "%Y-%m-%d %H:%M:%S"
                        )
                        .replace(tzinfo=timezone.utc)
                        .timestamp(),
                        x,
                    )
                    for x in by[k]
                ]

                def stamps(a, b, endpoint):
                    return [
                        f"{x['role']}:{x['kernel']}@{x['utc']}#{x['line']}"
                        for t, x in logs
                        if t < b
                        and t + 1 > a
                        and (not endpoint or x["role"] == endpoint)
                    ]

                rows = []
                for r in w["requests"]:
                    if r["status"] != "PASS":
                        continue
                    t, _, _ = times(r)
                    s = t0 + (r["start"] - origin)
                    a = t0 + (r["events"][0][0] - origin)
                    b = t0 + (r["events"][1][0] - origin) if "gap1" in t else None
                    p = stamps(s, a, r["endpoint"])
                    g = (
                        stamps(a, b, "D" if arm != "H" else r["endpoint"])
                        if b is not None
                        else []
                    )
                    rows.append(
                        dict(
                            session=tag,
                            arm=arm,
                            key=k[2],
                            index=r["j"],
                            endpoint=r["endpoint"],
                            ttft_ms=t["ttft"],
                            gap_ms=t.get("gap1"),
                            queue_ms=r["queue_ms"],
                            start=iso(s),
                            t0=iso(a),
                            t1=iso(b) if b else None,
                            producer_warning_overlap=bool(p),
                            consumer_warning_overlap=bool(g),
                            before_first=" | ".join(p),
                            between_first_second=" | ".join(g),
                        )
                    )
                for metric, flag in (
                    ("ttft_ms", "producer_warning_overlap"),
                    ("gap_ms", "consumer_warning_overlap"),
                ):
                    rr = sorted(
                        [x for x in rows if x[metric] is not None],
                        key=lambda x: x[metric],
                    )
                    if not rr:
                        continue
                    obs = [x[metric] for x in rr]
                    p95 = q(obs, 95)
                    tail = [x for x in rr if x[metric] >= p95]
                    cuts.append(
                        dict(
                            session=tag,
                            arm=arm,
                            key=k[2],
                            metric=metric,
                            p95=p95,
                            observations=len(rr),
                            tail_observations=len(tail),
                            maximum=max(obs),
                            window_warnings=len(logs),
                            overlaps=sum(x[flag] for x in rr),
                            tail_overlaps=sum(x[flag] for x in tail),
                            max_id=rr[-1]["index"],
                            max_overlap=rr[-1][flag],
                            end_clock_slack_ms=(t1 - last) * 1e3,
                        )
                    )
                    peaks.extend(dict(x, metric=metric) for x in tail)
                observations.extend(
                    x
                    for x in rows
                    if x["producer_warning_overlap"] or x["consumer_warning_overlap"]
                )
    assert not assigned
    table(dest / "warning-overlap.csv", observations)
    table(dest / "tail-observations.csv", peaks)
    table(dest / "tail-windows.csv", cuts)
    print(
        "Paired clock intervals",
        len(cuts),
        "tail observations",
        len(peaks),
        "requests with possible overlaps",
        len(observations),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("label")
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    collect(a.root, a.label, a.dest)
