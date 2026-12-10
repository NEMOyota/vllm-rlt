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


def capacity_probe(data):
    """Freeze by event coverage; keep the subsequent numerical assertions independent."""
    workload = rows(data / "natural-plan.jsonl")[-1]
    single = rows(data / "individual.jsonl")[-1]
    if len(single) != 1 or len(single[0]) != workload["output"]:
        raise ValueError("individual request did not complete")
    evictions = data / "natural-preempt.jsonl"
    events = rows(evictions) if evictions.is_file() else []
    trace = plans(data, "natural")
    victims = []
    for event in events:
        rid = event["request"]
        if "-naturals" not in rid:
            continue
        n = sum(
            1
            for e in trace
            if e["required"]
            and e["path"] == "graph"
            and rid in e["req"]
            and e["pos"][e["req"].index(rid)] >= len(event["ids"])
        )
        victims.append(dict(request=rid, committed=event["emitted"], post_history_replays=n))
    return dict(plan=workload, victims=victims)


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
    import re

    submissions = data / "victim-submissions.jsonl"
    scheduled = rows(submissions) if submissions.is_file() else None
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
        if r.get("after_computed") != 0 or (
            "history_preserved" in r and not r["history_preserved"]
        ):
            raise ValueError("incorrect eviction reset or lost token history")
        if any(r.get("after_blocks", [])):
            raise ValueError("eviction retained request-owned pages")
        if "after_preemptions" in r and (
            r["after_preemptions"] != r["prior_preemptions"] + 1 or r["after_status"] != "PREEMPTED"
        ):
            raise ValueError("missing request preemption transition")
        if scheduled is not None:
            keys = {
                (record["op"], span["pos"], span["depth"])
                for record in scheduled
                if record["ns"] > r["ts"]
                for span in record["spans"]
                if span["request"] == rid and not span["prefill"]
            }
            later = [
                e for e in later if (e["op"], e["pos"][e["req"].index(rid)], e["depth"]) in keys
            ]
        index = int(re.search(r"naturals(\d+)-", rid)[1])
        history = r["ids"][plan["prompt"] :]
        if history != outputs[-1][index][: r["emitted"]]:
            raise ValueError("victim lost its committed output history: " + rid)
        result.append(
            dict(
                request=rid,
                committed_prefix_equal=True,
                committed=r["emitted"],
                pending=r["inflight"],
                post_history_replays=len(later),
                resubmission_audited=scheduled is not None,
            )
        )
    release_path = data / "lifecycle-releases.jsonl"
    releases = None
    if release_path.is_file():
        observed = [r for r in rows(release_path) if "-naturals" in r["request"]]
        if len(observed) != plan["live"] or len({r["request"] for r in observed}) != plan["live"]:
            raise ValueError("missing or duplicate release")
        if any(r["placeholders"] or r["inflight"] or any(r["final_blocks"]) for r in observed):
            raise ValueError("release retained tokens, unfinished work or request-owned KV")
        releases = dict(requests=len(observed), remaining=observed[-1]["remaining"])
        if releases["remaining"]:
            raise ValueError("wave did not drain request states")
    return dict(plan=plan, victims=result, drain=drained, release_witness=releases)


def cancellation(data):
    cfg = data / ("ranks.json" if (data / "ranks.json").exists() else "effective-config.json")
    enabled = read(cfg)[0].get("enabled", True)
    pending = {}
    matches = []
    for e in rows(data / "receipts.jsonl"):
        if e["event"] == "submit":
            pending[e["output"]] = e
        elif e["event"] == "receipt":
            pending.pop(e["output"], None)
        elif (
            e["event"] == "finish"
            and "ABORT" in e.get("status", "")
            and "cancelwave-s4" in e["request"]
            and e["inflight"] > 0
        ):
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
                q["required"] == enabled
                and q["path"] == "graph"
                and q["physical"] == (8 if enabled else 5)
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
                bad = [
                    r
                    for r in log
                    if r["ns"] > abort["ns"]
                    and (
                        (
                            r["event"] == "submit"
                            and any(s[0] == abort["request"] for s in r["spans"])
                        )
                        or (
                            r["event"] == "delivered"
                            and r["request"] == abort["request"]
                            and r["ids"]
                        )
                    )
                ]
                if bad:
                    raise ValueError("canceled request reactivated")
                return dict(
                    submit=submit,
                    cancel=abort,
                    receipt=late,
                    release=released,
                    delivery_audited=any(
                        r["event"] == "delivered"
                        and r["ns"] > abort["ns"]
                        and r["ids"]
                        and r["request"] != abort["request"]
                        for r in log
                    ),
                )
    raise ValueError("missing matching 5→8 replay, late receipt or ordered release")


def cancellation_reuse(data, observation):
    release = observation["release"]
    victim = release["request"]
    log = rows(data / "receipts.jsonl")
    first = {}
    for r in log:
        if r["event"] == "submit":
            for rid, *_ in r["spans"]:
                first.setdefault(rid, r["ns"])
    cfg = data / ("ranks.json" if (data / "ranks.json").exists() else "effective-config.json")
    result = []
    for rank in range(len(read(cfg))):
        owners = read(data / f"reuse-r{rank}.json")
        old = [row for row in owners if row[0] == victim]
        if len(old) != 1:
            raise ValueError(f"rank {rank}: missing unique victim ownership observation")
        _, _, slot, loc, size, _ = old[0]
        reuse = []
        for rid, _, new_slot, new_loc, new_size, _ in owners:
            if ("afterreuse" in rid or "replacement" in rid or "qualC8s" in rid) and first.get(
                rid, 0
            ) >= release["ns"]:
                same_slot = slot == new_slot
                same_page = (
                    loc >= 0
                    and new_loc >= 0
                    and size == new_size
                    and loc // size == new_loc // size
                )
                if same_slot or same_page:
                    reuse.append(dict(request=rid, slot=same_slot, page=same_page))
        result.append(dict(rank=rank, victim_slot=slot, victim_page=loc // size, reuse=reuse))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("action", choices=("widths", "natural", "capacity", "cancellation"))
    p.add_argument("data", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            {
                "widths": widths,
                "natural": natural,
                "capacity": capacity_probe,
                "cancellation": cancellation,
            }[a.action](a.data),
            indent=2,
        )
    )
