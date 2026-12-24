"""Audit per-request page ownership. Only PROC calls starting after a terminal event count."""

from __future__ import annotations
import argparse
from collections import defaultdict, Counter
from pathlib import Path
from reduce import read, lines, table, dump


def evaluate(events, case):
    rows = [x for x in events if x["case"] == case]

    def select(role, action):
        return [x for x in rows if x["role"] == role and x["action"] == action]

    def every(role):
        add = {x["rid"] for x in select(role, "add")}
        freed = [x["rid"] for x in select(role, "freed")]
        return bool(add) and add == set(freed) and len(freed) == len(add)

    ack = select("D", "accepted")
    polls = select("worker", "poll")
    real = [r for r in polls if r["state"] == "PROC"]
    late = [
        p
        for p in real
        if any(p["rid"] == a["rid"] and p["start"] > a["t"] for a in ack)
    ]
    held = [a for a in ack if a["admitted"] and a["pages"]]
    receipts = select("D", "receipt")
    first = select("D", "first")
    src = select("P", "publish")
    bad = []
    for role in ("P", "D"):
        for x in select(role, "freed"):
            if x["leased"] or x["pages"] or x["admitted"]:
                bad.append("owned_on_free")
            if role == "P" and any(p["rid"] == x["rid"] for p in src):
                if not any(
                    r["rid"] == x["rid"] and r["t"] < x["t"]
                    for r in select("P", "receipt")
                ):
                    bad.append("source_early")
            if role == "D" and any(p["rid"] == x["rid"] for p in select("D", "dest")):
                if not any(r["rid"] == x["rid"] and r["t"] < x["t"] for r in receipts):
                    bad.append("dest_early")
    for x in first:
        if not any(
            r["rid"] == x["rid"] and r["t"] < x["t"] and not r["failed"]
            for r in receipts
        ):
            bad.append("first_before_ready")
    return dict(
        case=case,
        src=len(src),
        src_done=every("P"),
        dst_done=every("D"),
        dest=len(select("D", "dest")),
        receipts=len(receipts),
        first=len(first),
        aborts=len(ack),
        held=len(held),
        observed_proc=len(real),
        late_proc=len(late),
        controlled_timeout=len(select("D", "controlled_deadline")),
        xfer_setup_fault=len(select("worker", "controlled_setup_error")),
        rejects=[x["reason"] for x in select("D", "reject")],
        bad=bad,
    )


def analyze(root, dest, kit):
    import ast
    import inspect

    # Reuse the exact evaluator without requiring the online httpx client on the archive host.
    original = ast.parse((kit / "scripts/lifetime.py").read_text())
    archived = next(
        n
        for n in original.body
        if isinstance(n, ast.FunctionDef) and n.name == "evaluate"
    )
    assert ast.dump(archived) == ast.dump(
        ast.parse(inspect.getsource(evaluate)).body[0]
    )
    dest.mkdir(parents=True, exist_ok=True)
    all_rows = sorted(
        [x for f in root.glob("*-events.jsonl") for x in lines(f)], key=lambda x: x["t"]
    )
    clients = (
        {x["case"]: x["result"] for x in lines(root / "lifecycle-client.jsonl")}
        if (root / "lifecycle-client.jsonl").exists()
        else {}
    )
    cases = list(dict.fromkeys(x["case"] for x in all_rows if x.get("case")))
    codes = []
    instance = defaultdict(list)
    for r in all_rows:
        if r["role"] in ("P", "D") and r.get("rid") is not None:
            instance[r["role"], r["rid"]].append(r)
    ledgers = []
    reuse_records = []
    assignments = defaultdict(dict)
    actions = []
    totals = Counter()
    problems = defaultdict(list)
    for (role, rid), events in instance.items():
        c = events[0]["case"]
        n = Counter(e["action"] for e in events)

        def first(flag):
            return next((q["t"] for q in events if q["action"] == flag), None)

        observed = next(
            (
                q
                for q in events
                if q["action"] == ("publish" if role == "P" else "dest")
            ),
            None,
        )
        received = first("receipt")
        released = first("freed")
        step = first("first")
        aborted = first("accepted")
        if n["add"] != 1 or n["freed"] != 1:
            problems[c].append(f"{role}_release_count")
        if role == "D" and step and (not received or received > step):
            problems[c].append("early_decode")
        if observed:
            if not (received and released and observed["t"] < received <= released):
                problems[c].append(f"{role}_unfenced")
            if role == "D":
                blocks = observed["pages"]
            else:
                blocks = observed["physical"]
            if blocks and released:
                for block in set(blocks):
                    assignments[role, block][rid] = (observed["t"], released, c)
        else:
            blocks = []
        for i, q in enumerate(events):
            if q["action"] == "freed" and (q["admitted"] or q["leased"] or q["pages"]):
                problems[c].append("outstanding_at_free")
            actions.append(
                dict(
                    case=c,
                    role=role,
                    id=rid,
                    action=q["action"],
                    relative_us=round((q["t"] - events[0]["t"]) / 1000, 3),
                    physical=len(q["physical"]),
                    targets=len(q["pages"]),
                    status=q["status"],
                )
            )

        def elapsed(a, b):
            return (b - a) / 1e6 if a and b else None

        ledgers.append(
            dict(
                case=c,
                role=role,
                id=rid,
                adds=n["add"],
                releases=n["freed"],
                receipts=n["receipt"],
                physical=len(blocks),
                first_executed=bool(step),
                control_to_ack_ms=elapsed(observed["t"], received)
                if observed
                else None,
                ack_to_free_ms=elapsed(received, released),
                accepted_to_free_ms=elapsed(aborted, released),
                receipt_to_model_ms=elapsed(received, step) if role == "D" else None,
            )
        )
    for (role, block), jobs in assignments.items():
        ordered = sorted(jobs.items(), key=lambda v: v[1][0])
        for (rid, (start, end, c)), (rid2, (b, e, c2)) in zip(ordered, ordered[1:]):
            if b <= end:
                problems[c2].append("reuse_before_free")
            if c2.startswith("reuse-"):
                totals["verified_reuse_" + role] += 1
            reuse_records.append(
                dict(
                    role=role,
                    block=block,
                    old_case=c,
                    case=c2,
                    old_id=rid,
                    id=rid2,
                    release_ns=end,
                    next_lease_ns=b,
                    gap_ms=(b - end) / 1e6,
                )
            )
    by_client = (
        {r["case"]: r for r in lines(root / "lifecycle.jsonl")}
        if (root / "lifecycle.jsonl").exists()
        else {}
    )
    for case in cases:
        v = evaluate(all_rows, case)
        events = [x for x in all_rows if x.get("case") == case]
        late = []
        lags = []
        for a in events:
            if a["action"] not in ["accepted", "controlled_deadline"]:
                continue
            for poll in events:
                if (
                    poll["role"] == "worker"
                    and poll["action"] == "poll"
                    and poll["state"] == "PROC"
                    and poll.get("rid") == a["rid"]
                    and poll["start"] > a["t"]
                ):
                    late.append(poll)
                    lags.append((poll["start"] - a["t"]) / 1e3)
        if v["bad"]:
            problems[case] += v["bad"]
        safe = v["src_done"] and (v["dst_done"] or case == "one") and not problems[case]
        witnessed = True
        expected = case.split("-")[0]
        if case.endswith("-after"):
            witnessed = bool(v["first"] == 1 and v["receipts"] == 1)
        elif expected in ("abort", "http"):
            witnessed = bool(
                v["aborts"]
                and v["held"]
                and v["late_proc"]
                and not v["first"]
                and v["receipts"]
            )
        elif expected == "expire":
            witnessed = bool(
                v["controlled_timeout"]
                and any("timed out" in s for s in v["rejects"])
                and not v["first"]
                and v["receipts"]
            )
        elif expected == "setup":
            witnessed = bool(
                v["xfer_setup_fault"]
                and v["rejects"]
                and not v["first"]
                and v["receipts"]
            )
        elif expected == "live":
            witnessed = bool(v["first"] and v["aborts"] and v["receipts"])
        elif expected == "one":
            witnessed = bool(
                not v["dest"] and not v["src"] and not v["receipts"] and not v["first"]
            )
        elif expected == "reuse":
            witnessed = bool(v["dest"] == v["first"] == v["receipts"] == 4)
        label = "FAIL" if not safe else "PASS" if witnessed else "BLOCKED"
        if case == "start":
            label = "WARMUP"
        cl = clients.get(case, {})
        codes.append(
            {
                **v,
                "outcome": label,
                "after_trigger_proc": len(late),
                "first_late_us": min(lags) if lags else None,
                "last_late_us": max(lags) if lags else None,
                "client": cl.get("exception") or cl.get("status"),
                "quiesced_during_wait": bool(
                    by_client.get(case, {}).get("src_done")
                    and (by_client[case]["dst_done"] or case == "one")
                ),
                "ownership_flags": ",".join(sorted(set(problems[case]))),
            }
        )
    table(dest / "cases.csv", codes)
    table(dest / "leases.csv", ledgers)
    table(dest / "transitions.csv", actions)
    table(dest / "reuse.csv", reuse_records)
    transfer = (
        read(root / "outstanding.json") if (root / "outstanding.json").exists() else {}
    )
    final = read(root / "checks.json") if (root / "checks.json").exists() else []
    statuses = {}
    for test in ("canary", "one", "abort", "http", "expire", "setup", "live", "reuse"):
        a = [
            s
            for s in codes
            if (s["case"] == test or s["case"].startswith(test + "-"))
            and not s["case"].endswith("-after")
        ]
        values = {s["outcome"] for s in a}
        statuses[test] = (
            "FAIL"
            if "FAIL" in values
            else "PASS"
            if "PASS" in values
            else "BLOCKED"
            if values
            else "NOT RUN"
        )
    if statuses["reuse"] == "PASS" and (
        not all(totals["verified_reuse_" + r] > 0 for r in ("P", "D"))
        or len([s for s in codes if s["case"].startswith("reuse-")]) != 3
    ):
        statuses["reuse"] = "BLOCKED"
    summary = dict(
        completed=(root / "complete.json").exists(),
        checks=len(final),
        tests=statuses,
        events=len(all_rows),
        requests=dict(Counter(r["role"] for r in ledgers)),
        flags={k: dict(Counter(v)) for k, v in problems.items() if v},
        outstanding=transfer.get("outstanding"),
        reuse=dict(totals),
        clients=len(clients),
        successors=sum(
            q["case"].endswith("-after") and q["outcome"] == "PASS" for q in codes
        ),
    )
    print(summary)
    dump(dest / "lifetime.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "dest", "kit"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    analyze(a.root, a.dest, a.kit)
