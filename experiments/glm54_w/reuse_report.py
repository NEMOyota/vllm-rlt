"""Evidence for cumulative state reuse. Compare timings separately from token equality."""

from __future__ import annotations

from . import ablation_plan as ap
from . import measure, plan, prefill_probe


def _checks(job, key, *, treatment):
    arm = job["arm"]
    flags = ap.reuse_flags(arm)
    allowed = job["switch"]["allowed"]
    expected = dict(
        inputs=flags["rlt_ascend_reuse_inputs"],
        anchors=flags["rlt_ascend_reuse_anchors"],
        linked=flags["rlt_ascend_link_stages"],
        sizes=plan.SIZES,
        groups=7,
        graphs=len(plan.SIZES) * len(measure.STAGES),
    )
    if any(allowed.get(k) != v for k, v in expected.items()):
        yield "switch_unverified"
    if bool(allowed.get("edges")) != expected["linked"]:
        yield "link_layout_unverified"
    if expected["anchors"]:
        probes = job["switch"].get("probes", [])
        if probes != [dict(groups=7, packed=0, reordered=0)] * 8:
            yield "anchor_probe_unverified"
    runtime = job["runtime"]
    if runtime.get("utilization") != 0.96 or not runtime.get("async_scheduling"):
        yield "runtime_unverified"
    for wave in job["cases"][key]["waves"]:
        c = wave.get("dispatch") or {}
        if not all(
            k in c
            for k in ("prepared_promotions", "anchor_restored", "consumer_replays", "input_copies")
        ):
            yield "counter_gap"
            continue
        if not expected["inputs"] and c["prepared_promotions"]:
            yield "unexpected_promotion"
        if not expected["anchors"] and c["anchor_restored"]:
            yield "unexpected_anchor_restore"
        if not expected["linked"] and c.get("linked"):
            yield "unexpected_link"
        # A missed B promotion does not invalidate C's anchor comparison.
        if treatment and arm == "inputs" and not c["prepared_promotions"]:
            yield "no_promotion"
        if treatment and arm == "anchors" and not c["anchor_restored"]:
            yield "no_packed_restore"
        if (
            treatment
            and arm == "linked"
            and (not c.get("linked") or c["consumer_replays"] <= c["input_copies"])
        ):
            yield "no_direct_input"


def _differences(a, b):
    if not a or not b:
        return None
    try:
        result = prefill_probe.differences(a, b)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return {k: result[k] for k in ("n", "changed", "first_token", "first_pos") if k in result}


def _detail(data):
    counts = data.get("counts") or {}
    consumers = counts.get("consumer_replays")
    copies = counts.get("input_copies")
    direct = consumers - copies if consumers is not None and copies is not None else None
    gaps = []
    for wave in data["waves"]:
        times = wave.get("intervals", {})
        # Coalesced client events do not give individual token timestamps.
        gaps.append({k: times[k] for k in ("itl_ms", "event_gap_ms") if k in times})
    return dict(
        counts=data.get("counts"),
        direct=direct,
        direct_fraction=round(direct / consumers, 5) if consumers and direct is not None else None,
        gaps=gaps,
    )


def summarize(out, jobs, session):
    from .ablation_report import compare, side

    out["corpus"] = session.get("corpus")
    out["order"] = ap.REUSE_ARMS
    complete = (
        session.get("engine_loads") == 1
        and session.get("exit") == 0
        and session.get("release") == "PASS"
    )
    for arm in ap.REUSE_ARMS:
        job = jobs.get(arm, {})
        if not job.get("runtime") or not job.get("switch"):
            complete = False
            continue
        item = out["arms"][arm]
        switch = item["switch"] = dict(job["switch"])
        probes = switch.pop("probes", [])
        if arm in ("anchors", "linked"):
            switch["anchor_probe_pass_ranks"] = probes.count(dict(groups=7, packed=0, reordered=0))
        repeat = job.get("repeat") or []
        item["repeat"] = _differences(*repeat) if len(repeat) == 2 else None
        item["cases"] = {}
        for key in ap.cases("reuse", arm):
            if key not in job.get("cases", {}):
                complete = False
                continue
            data = job["cases"][key]
            result = side(job, key)
            result.update(_detail(data))
            item["cases"][key] = result
    # Store measurements once per arm. Pairs reference them by name.
    baseline = ap.REUSE_ARMS[0]
    pairs = [*zip(ap.REUSE_ARMS, ap.REUSE_ARMS[1:]), (baseline, ap.REUSE_ARMS[-1])]
    for a, b in pairs:
        if not all(jobs.get(k, {}).get("switch") and jobs[k].get("runtime") for k in (a, b)):
            continue
        left, right = jobs[a], jobs[b]
        pair = compare(left, right, session=session)
        ar, br = left.get("repeat"), right.get("repeat")
        pair["repeat_cross"] = _differences(ar[0], br[0]) if ar and br else None
        for key, case in pair["cases"].items():
            if case["status"] == "MISSING":
                continue
            case.pop("a")
            case.pop("b")
            notes = set(case["notes"])
            notes.update(_checks(left, key, treatment=False))
            notes.update(_checks(right, key, treatment=True))
            if b == "linked":
                fractions = [out["arms"][k]["cases"][key]["direct_fraction"] for k in (a, b)]
                if None in fractions or fractions[1] <= fractions[0]:
                    notes.add("no_copy_rate_reduction")
            if notes:
                case.update(status="DIAGNOSTIC", notes=sorted(notes))
        out["pairs"].append(pair)
    out["status"] = "COLLECTED" if complete else "REVIEW"
    return out
