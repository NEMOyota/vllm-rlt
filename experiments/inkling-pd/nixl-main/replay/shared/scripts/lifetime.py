"""Test-only live cancellation at the scheduler boundary on a disposable PD pair."""

import asyncio
import json
import time

from measure import log, save


def read(root):
    rows = []
    for f in root.glob("*-events.jsonl"):
        for line in f.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return sorted(rows, key=lambda x: x["t"])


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
    late = [p for p in real if any(p["rid"] == a["rid"] and p["start"] > a["t"] for a in ack)]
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
                    r["rid"] == x["rid"] and r["t"] < x["t"] for r in select("P", "receipt")
                ):
                    bad.append("source_early")
            if role == "D" and any(p["rid"] == x["rid"] for p in select("D", "dest")):
                if not any(r["rid"] == x["rid"] and r["t"] < x["t"] for r in receipts):
                    bad.append("dest_early")
    for x in first:
        if not any(r["rid"] == x["rid"] and r["t"] < x["t"] and not r["failed"] for r in receipts):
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


async def exercise(r):
    root = r.work

    def mark(label):
        tmp = root / "next-scenario"
        tmp.write_text(label)
        tmp.replace(root / "scenario")

    async def wait(label, timeout=10):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            v = evaluate(read(root), label)
            if v["src_done"] and (v["dst_done"] or label in ("one",)):
                break
            await asyncio.sleep(0.05)
        v = evaluate(read(root), label)
        log(root / "lifecycle.jsonl", v)
        print("LIFE", v, flush=True)
        return v

    # No probe is armed while these reference copies are being validated.
    mark("canary")
    await r.check_match("match513")
    await wait("canary")
    mark("one")
    await r.window("one", "boundary")
    await wait("one")
    complete = []
    await r.rpc("D", "pd_lifetime", True)
    try:
        for mode in ("abort", "http", "expire", "live", "setup"):
            attempts = 3 if mode == "abort" else 1
            for attempt in range(attempts):
                label = mode + "-" + str(attempt)
                mark(label)
                row = dict(r.plans["match4096"]["requests"][0], count=128)
                task = asyncio.create_task(r.one(row))
                begin = time.monotonic()
                while not task.done() and time.monotonic() - begin < 8:
                    if mode == "http" and (root / (label + ".proc")).exists():
                        task.cancel()
                        break
                    if mode == "live" and evaluate(read(root), label)["first"]:
                        await asyncio.sleep(0.04)
                        task.cancel()
                        break
                    if (
                        mode == "abort"
                        and (root / (label + ".proc")).exists()
                        and evaluate(read(root), label)["aborts"]
                    ):
                        task.cancel()
                        break
                    await asyncio.sleep(0.00035)
                if not task.done():
                    task.cancel()
                result = (await asyncio.gather(task, return_exceptions=True))[0]
                if isinstance(result, BaseException):
                    result = {"exception": type(result).__name__}
                log(root / "lifecycle-client.jsonl", dict(case=label, result=result))
                v = await wait(label, timeout=42 if mode == "setup" else 12)
                complete.append(v)
                if v["bad"] or not v["src_done"] or not v["dst_done"]:
                    raise RuntimeError("page-lifetime violation or outstanding lease: " + str(v))
                mark(label + "-after")
                await r.window("match128", "successor")
                await wait(label + "-after")
                if v["late_proc"]:
                    break
        # Real allocator reuse after pressure. The control service has only 1024 physical blocks.
        for j in range(3):
            label = f"reuse-{j}"
            mark(label)
            r.plans["bounded"] = dict(
                r.plans["match4096"],
                concurrency=2,
                requests=[
                    dict(r.plans["match4096"]["requests"][0], index=i, count=12) for i in range(4)
                ],
            )
            await r.window("bounded", "reuse")
            complete.append(await wait(label))
    finally:
        state = (await r.rpc("D", "pd_lifetime", False))[0]
        save(root / "outstanding.json", state)
    save(root / "checks.json", complete)
