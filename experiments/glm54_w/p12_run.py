"""P12: trigger paired TP8 samples only after all clean timings are durable."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace

from . import ablation_plan as ap
from . import ablation_report as ar
from . import ablation_run as run
from . import capacity_report as cr
from . import measure, npu_inventory, report, route_report
from .arrivals import arrivals
from .profile_run import RESERVE_GIB

RANKS = list(range(npu_inventory.DEVICE_COUNT))


def signatures(data, bucket):
    return {
        (d, tuple(sorted(q)), fresh)
        for stage, _, d, q, fresh, layout, _, n in route_report.shapes(data["counts"])
        if stage == "prelude" and n and layout == bucket and sum(q) + d > ap.V8_MAX
    }


def decision(session, left, right, key):
    """Reuse the ordinary pairing checks. Exit/release are evaluated on the host."""
    a, b = (session["results"][arm] for arm in (left, right))
    warnings = ar.comparison_warnings(a, b, session, before_release=True)
    pair = cr._pair(a, b, key, cr._point(a, key), cr._point(b, key), warnings)
    budget = ap.P12_ARMS[right].scheduled_tokens
    x, y = a["cases"][key], b["cases"][key]
    # A coalesced output event affects ITL, not throughput or TTFT.
    gaps = [n for n in pair["notes"] if n not in ("coalesced_events", "missing_itl")]
    row = dict(width=budget, gaps=gaps, status="REVIEW")
    if gaps:
        return row
    rate = y["median"]["tok_s"] / x["median"]["tok_s"]
    latency = x["median"]["ttft50"] / y["median"]["ttft50"]
    row.update(tok_ratio=round(rate, 5), ttft_ratio=round(latency, 5))
    if min(rate, latency) >= report.FLOOR:
        row["status"] = "NOT_REPRODUCED"
        return row

    # Select an actually observed shape common to both timed waves. Prefer a
    # fresh prompt for W3 and the first continuation for W4 to probe both paths.
    shared = signatures(x, "-") & signatures(y, f"{budget}xPW")
    if not shared:
        gaps.append("no_common_shape")
        return row

    def priority(signature):
        d, q, fresh = signature
        return (d != 0, (fresh == 0) != (key == ap.W4), -(sum(q) + d), signature)

    row.update(status="TRIGGERED", signature=min(shared, key=priority))
    return row


def select(session):
    gates = []
    for left, right in ap.P12_PAIRS:
        for key in ap.TOPICS["p12"].cases:
            try:
                row = decision(session, left, right, key)
            except cr.OPTIONAL_ERRORS as exc:
                row = dict(status="REVIEW", gaps=[type(exc).__name__])
            gates.append(dict(arms=[left, right], case=key, **row))
    return gates


def check_rows(rows, expected):
    gaps = []
    if sorted(r["rank"] for r in rows) != RANKS:
        return ["ranks"]
    reference = None
    for r in rows:
        stages = [s for s in r["stages"] if s["target"]]
        if [s["stage"] for s in stages] != list(measure.STAGES):
            gaps.append("stages")
        elif any(s["route"] != expected for s in stages):
            gaps.append("target_route")
        groups = [(s["stage"], s["spans"], s["route"], s["target"]) for s in r["stages"]]
        if reference is not None and reference != groups:
            gaps.append("tp_disagreement")
        reference = groups
        gaps.extend(r["gaps"])
    return sorted(set(gaps))


async def capture(engine, case, prompts, label, signature, expected):
    # Preserve initial concurrency but do not profile a full generation or refill.
    # Split2048 needs its original all-at-once cohort gate even at cap=1.
    probe = replace(case, requests=case.concurrency, cap=1 if case == ap.SPLIT_MAX else 8)
    batch = ap.batch(case, prompts)[: probe.requests]
    opened = await engine.collective_rpc("w_p12_arm", args=(label, signature))
    try:
        async with arrivals(engine, case) as (source, gate):
            wave = await measure.wave(
                source, probe, batch, 1, prefix=f"{label}-{case.key}-", before_submit=gate
            )
    finally:
        rows = await engine.collective_rpc("w_p12_finish", args=())
    gaps = check_rows(rows, expected)
    if sorted(opened) != RANKS:
        gaps.append("open_ranks")
    if not run.legal(probe, wave["requests"]) or any(r["preemptions"] for r in wave["requests"]):
        gaps.append("completion")
    return dict(gaps=gaps, ranks=rows, requests=probe.requests, input_tokens=sum(map(len, batch)))


async def profile_suite(engine, folder, job, prompts):
    dest = folder / "profile"
    dest.mkdir()
    frozen = json.loads((folder / "benchmark.json").read_bytes())
    gates = select(frozen)
    windows = {}

    def mark(phase):
        measure.write(dest / "progress.json", dict(phase=phase, gates=gates, captures=windows))
        print("PROFILE_PHASE", phase, flush=True)
        if (folder.parents[3] / "STOP").is_file():
            raise measure.Stopped()

    mark("screen")
    for gate in gates:
        print("P12_SCREEN", *gate["arms"], gate["case"], gate["status"], *gate["gaps"], flush=True)
    for arm in ap.P12_ARMS:
        selected = [g for g in gates if g["status"] == "TRIGGERED" and arm in g["arms"]]
        if not selected:
            continue
        path = dest / arm
        path.mkdir()
        spec = dict(job, arm=arm)
        switch = await run.begin_arm(engine, folder, path, spec)
        previous = frozen["results"][arm]["switch"]
        for gate in selected:
            case = ap.CASES[gate["case"]]
            label = f"p12_{arm}_{case.name}"
            item = windows[label] = dict(arm=arm, case=case.key, gaps=[], ranks=[])
            mark(label)
            if switch["residual_states"] or any(
                switch[k] != previous[k] for k in ("workers", "allowed")
            ):
                item["gaps"].append("switch")
                continue
            if shutil.disk_usage(folder).free < RESERVE_GIB * 2**30:
                item["gaps"].append("disk_reserve")
                continue
            before = await run.observe(engine, spec, path, label + "-before")
            expected = "eager" if arm == gate["arms"][0] else str(gate["width"]) + "xPW"
            try:
                item.update(
                    await capture(engine, case, prompts, label, gate["signature"], expected)
                )
            except measure.CheckFailed as exc:
                if not run.recoverable(exc):
                    raise
                item["gaps"].append("completion")
                continue
            after = await run.observe(engine, spec, path, label + "-after")
            try:
                counts = run.delta(before, after)
                coverage = route_report._coverage(
                    counts, before["layouts"], item["requests"], item["input_tokens"]
                )
                item["gaps"].extend(coverage["issues"])
                if expected != "eager" and not all(cr._pw_hits(counts, gate["width"])):
                    item["gaps"].append("missing_replay")
            except cr.OPTIONAL_ERRORS:
                item["gaps"].append("missing_counters")
            item["route_verified"] = not item["gaps"]
            mark(label + "_saved")
    mark("done")
