"""Evaluate individual observed behaviors without promoting them to suite-level PASS."""

import argparse
import json
from pathlib import Path


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def read(path):
    return json.loads(path.read_text())


def plans(data, label):
    tp = len(
        read(data / ("ranks.json" if (data / "ranks.json").exists() else "effective-config.json"))
    )
    key = ("op", "depth", "req", "pos", "live", "physical", "prefill", "required", "path")
    traces = [read(data / f"{label}-r{r}.json") for r in range(tp)]
    summaries = [[[e[k] for k in key] for e in trace] for trace in traces]
    if not traces[0] or any(s != summaries[0] for s in summaries[1:]):
        raise ValueError("missing or inconsistent rank traces")
    return traces[0]


def widths(data):
    result = {}
    for n in (3, 5, 6, 7):
        w = 4 if n == 3 else 8
        trace = plans(data, f"width{n}")
        stages = {
            (e["op"], e["depth"])
            for e in trace
            if not e["prefill"]
            and e["live"] == n
            and e["physical"] == w
            and e["path"] == "graph"
            and e["required"]
        }
        result[str(n)] = sorted(stages)
        if {("prelude", 0), ("core", 0), ("core", 1), ("core", 2), ("coda", 2)} - stages:
            raise ValueError(f"missing required replay stages at {n}->{w}: {stages}")
    return result


def natural(data):
    reqs = rows(data / "natural-preempt.jsonl") if (data / "natural-preempt.jsonl").exists() else []
    trace = plans(data, "natural")
    plan = rows(data / "natural-plan.jsonl")[-1] if (data / "natural-plan.jsonl").exists() else None
    singles = rows(data / "individual.jsonl")
    outputs = rows(data / "concurrent.jsonl")
    drained = rows(data / "drain.jsonl")[-1]
    if plan is None:
        plan = dict(prompt=64, output=96, live=len(outputs[-1]))
    if (
        len(singles[-1]) != 1
        or len(singles[-1][0]) != plan["output"]
        or len(outputs[-1]) != plan["live"]
        or any(len(r) != plan["output"] for r in outputs[-1])
    ):
        raise ValueError("incomplete wave or unserviceable individual")
    result = []
    for r in reqs:
        rid = r["request"]
        if "-naturals" not in rid:
            continue
        later = [
            e
            for e in trace
            if e["required"]
            and e["path"] == "graph"
            and rid in e["req"]
            and e["pos"][e["req"].index(rid)] >= len(r["ids"])
        ]
        result.append(
            dict(
                request=rid,
                committed=r["emitted"],
                pending=r["inflight"],
                post_history_replays=len(later),
            )
        )
    return dict(
        plan=plan, victims=result, drain=drained, peak_proof_required="allocation-driven trace"
    )


def cancellation(data):
    pending = {}
    matches = []
    for e in rows(data / "receipts.jsonl"):
        if e["event"] == "submit":
            pending[e["output"]] = e
        elif e["event"] == "receipt":
            pending.pop(e["output"], None)
        elif e["event"] == "finish" and "cancelwave-s4" in e["request"] and e["inflight"] > 0:
            for q in pending.values():
                if len(q["spans"]) == 5 and any(s[0] == e["request"] for s in q["spans"]):
                    matches.append((q, e))
    if not matches:
        raise ValueError("no cancellation with a pending five-row submission")
    trace = plans(data, "cancelwave")
    log = rows(data / "receipts.jsonl")
    for submit, abort in matches:
        spans = submit["spans"]
        for q in trace:
            if not (
                q["required"]
                and q["path"] == "graph"
                and q["physical"] == 8
                and q["op"] == submit["op"]
                and q["req"] == [s[0] for s in spans]
                and q["pos"] == [s[1] for s in spans]
                and q["depth"] == spans[0][2]
            ):
                continue
            late = next(
                (
                    r
                    for r in log
                    if r["event"] == "receipt"
                    and r["output"] == submit["output"]
                    and r["ns"] > abort["ns"]
                ),
                None,
            )
            released = next(
                (r for r in log if r["event"] == "release" and r["request"] == abort["request"]),
                None,
            )
            if late and released and released["inflight"] == 0 and released["ns"] >= late["ns"]:
                return dict(submit=submit, cancel=abort, receipt=late, release=released)
    raise ValueError("missing matching 5→8 replay, late receipt or ordered release")


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("action", choices=("widths", "natural", "cancellation"))
    p.add_argument("data", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            {"widths": widths, "natural": natural, "cancellation": cancellation}[a.action](a.data),
            indent=2,
        )
    )
