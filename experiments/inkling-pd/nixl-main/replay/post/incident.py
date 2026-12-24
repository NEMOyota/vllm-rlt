"""Check request boundaries with no retries or double counting.

A gap since the last P response is an observation on a connection pool, not
the lifetime of any one socket. The formal client stored str(e), not type(e).
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
from collections import Counter
from reduce import table, telemetry, dump


def before(r, role):
    if r.get("handoff"):
        return "after-p"
    if role == "H":
        return "colocated"
    return "before-recorded-p-return" if "p_return" not in r else "local-eos"


def process(root, ident, dest):
    with (dest / "window-index.csv").open() as f:
        expected = {
            (x["session"], x["arm"], x["key"]): x["row_sha256"]
            for x in csv.DictReader(f)
            if x["selected"] == "True"
        }
    stats = Counter()
    failures, coverage, near = [], [], []
    for tag, arm in sorted({(u, v) for u, v, _ in expected}):
        path = root / (ident + "-" + tag) / "unpacked" / "runs" / arm
        counts = telemetry(path)
        with (path / "formal.jsonl").open("rb") as f:
            for line in f:
                w = json.loads(line)
                k = w["key"]
                if (tag, arm, k) not in expected:
                    continue
                assert hashlib.sha256(line).hexdigest() == expected.pop((tag, arm, k))
                xs = w["requests"]
                first = min(x["start"] for x in xs)
                delta = counts[k]
                ps = delta["P"]["request_success_total"]
                ds = delta["D"]["request_success_total"]
                nr = delta["D"]["nixl_xfer_time_seconds_count"]
                expected_reads = sum(x.get("handoff", False) for x in xs)
                p_returns = sum("p_return" in x for x in xs)
                meta = dict(
                    session=tag,
                    arm=arm,
                    key=k,
                    offered=len(xs),
                    failed=w["failed"],
                    handoffs=expected_reads,
                    p_return=p_returns,
                    p_success=ps,
                    d_success=ds,
                    reads=nr,
                )
                if arm != "H":
                    closed = nr == expected_reads == ds and ps == p_returns
                else:
                    closed = ps + ds == len(xs) - w["failed"] and nr == 0
                coverage.append(dict(**meta, reconciled=closed))
                for r in sorted(xs, key=lambda x: x["start"]):
                    fail = r["status"] != "PASS"
                    stats["offered"] += 1
                    stats["failed"] += int(fail)
                    t = r["start"]
                    prior = [
                        (x["p_return"], x["j"])
                        for x in xs
                        if "p_return" in x and x["p_return"] < t
                    ]
                    last = max(prior, default=(None, None))
                    interval = (t - last[0]) * 1000 if prior else None
                    label = before(r, arm)
                    if not fail and arm == "H":
                        continue
                    # Only compare intervals within a single measured window. There is
                    # no mapping from a request to a connection ID in these logs.
                    aged = [idx for ts, idx in sorted(prior) if abs(t - ts - 5) <= 0.05]
                    if not (aged or fail):
                        continue
                    row = dict(
                        **meta,
                        index=r["j"],
                        status=r["status"],
                        stage=label,
                        queue_ms=r.get("queue_ms"),
                        start_ms=(t - first) * 1000,
                        until_finish_ms=(r["finish"] - t) * 1000,
                        ids_seen=len(r["ids"]),
                        last_p_index=last[1],
                        last_p_gap_ms=interval,
                        p_returns_within_50ms_of_5s=",".join(map(str, aged)),
                        events=len(r["events"]),
                        p_seen="p_return" in r,
                        d_handoff=bool(r.get("handoff")),
                        stream_open_attempted="submit_stream" in r,
                        error_text_nonempty=bool(r.get("error")),
                        reason_text_nonempty=bool(r.get("reason")),
                    )
                    if fail:
                        failures.append(row)
                    if aged:
                        near.append(row)
    assert not expected
    assert stats["failed"] == len(failures)
    check = json.loads((dest / "verification.json").read_bytes())
    assert all(stats[k] == check[k] for k in ("failed", "offered"))
    stats.update(
        {
            "reconciled_windows": sum(v["reconciled"] for v in coverage),
            "total_windows": len(coverage),
            "other_same_window_p_response_4950_5050ms": len(near),
            "failed_among_those": sum(x["status"] != "PASS" for x in near),
        }
    )
    table(dest / "request-accounting.csv", coverage)
    table(dest / "failure-boundaries.csv", failures)
    table(dest / "nearby-p-returns.csv", near)
    dump(dest / "events-accounted.json", dict(stats))
    print(dict(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("id")
    p.add_argument("dest", type=Path)
    o = p.parse_args()
    process(o.root, o.id, o.dest)
