"""Recompute client metrics from every formal request. No code runs inside a server."""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

from collect import quant, read, save


def main(src, dest):
    dest.mkdir(exist_ok=True, parents=True)
    requests, cells, diffs = [], [], []
    for f in sorted(src.glob("*/formal-*/*.json")):
        if f.name.endswith("-drain.json"):
            continue
        folder = f.parents[1]
        cfg = read(folder / "contract.json")
        if cfg["test"] != "formal":
            continue
        obj = read(f)
        http = obj["http"]
        key = dict(job=folder.name, grid=cfg["grid"], arm=cfg["arm"], work=obj["name"],
                   trial=obj["stage"])
        rows = obj["raw"]
        indexes = set()
        first = min(s["start"] for s in rows)
        last = max(s["end"] for s in rows)
        counts = collections.Counter()
        assert len(rows) == http["requests"]
        metrics = collections.defaultdict(list)
        for r in rows:
            i = r["index"]
            assert i not in indexes
            indexes.add(i)
            valid = (r.get("done") and r.get("http") == 200 and not r.get("error")
                     and r.get("budget") == len(r["ids"]) == sum(e[1] for e in r["events"]))
            if not valid:
                diffs.append(dict(**key, index=i, error=r.get("error", "HTTP count mismatch")))
                continue
            counts["complete"] += 1
            size = len(r["ids"])
            events = r["events"]
            counts["tokens"] += size
            merged = any(amt != 1 for _, amt in events)
            counts["merged"] += int(merged)
            t0 = r["start"]
            elapsed = (r["end"] - t0) / 1e6
            times = [t for t, _ in events]
            assert t0 <= min(times) <= max(times) <= r["end"]
            assert times == sorted(times)
            gap = [(b-a)/1e6 for a, b in zip(times, times[1:])] if not merged else []
            ttft = (times[0] - t0) / 1e6
            tpot = (times[-1] - times[0]) / 1e6 / (size-1) if size > 1 else None
            metrics["ttft"].append(ttft)
            metrics["e2e"].append(elapsed)
            if tpot is not None:
                metrics["tpot"].append(tpot)
            if gap:
                metrics["first_gap"].append(gap[0])
                metrics["itl"].extend(gap)
            requests.append(dict(**key, index=i, request_id=r["request_id"], prompt=r["prompt"],
                                 tokens=size, finish=r["finish"], start_ms=(t0-first)/1e6, e2e_ms=elapsed,
                                 ttft_ms=ttft, tpot_ms=tpot, itl_count=len(gap), merged=merged,
                                 first_gap_ms=gap[0] if gap else None, max_gap_ms=max(gap, default=None),
                                 max_gap_at_0=gap.index(max(gap)) if gap else None, itl95_ms=quant(gap,.95)))
        vals = dict(complete=counts["complete"], output_tokens=counts["tokens"],
                    output_tps=counts["tokens"]*1e9/(last-first), itl_intervals=len(metrics["itl"]),
                    merged_requests=counts["merged"])
        for name, seq in metrics.items():
            for q in (50, 95, 99):
                vals[f"{name}_p{q}_ms"] = quant(seq, q/100)
        for m, v in vals.items():
            if v != http.get(m) and (v is None or http.get(m) is None or not math.isclose(v, http[m], rel_tol=1e-10, abs_tol=1e-9)):
                diffs.append(dict(**key, field=m, error=str((v,http.get(m)))))
        itl = metrics["itl"]
        cells.append(dict(**key, n=counts["complete"], tokens=counts["tokens"], merged=counts["merged"],
                          n_intervals=len(itl), over_50=sum(g>50 for g in itl),
                          over_250=sum(g>250 for g in itl), max_ms=max(itl, default=None)))
    save(dest / "waves.csv", cells)
    save(dest / "requests.csv", requests)
    save(dest / "disagreements.csv", diffs)
    summary = dict(windows=len(cells), requests=len(requests), disagreements=len(diffs),
                   finish_counts=collections.Counter(x["finish"] for x in requests),
                   tokens=sum(x["tokens"] for x in requests), itl=sum(x["itl_count"] for x in requests),
                   merged=sum(x["merged"] for x in requests))
    print(summary)
    (dest / "verified.json").write_text(json.dumps(summary,indent=2)+"\n")
    assert cells and not diffs


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
