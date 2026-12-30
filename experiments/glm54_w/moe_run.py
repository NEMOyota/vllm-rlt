"""Bounded diagnostics after the last unprofiled measurement and repeat check."""

from __future__ import annotations

import shutil

from . import ablation_plan as ap
from . import ablation_run, measure, plan
from .arrivals import arrivals
from .p12_run import RANKS, check_rows
from .profile_run import RESERVE_GIB
from .profile_worker import MODES

# A full scheduling window exceeds the largest #325 prefill graph.
PREFILL = plan.Case("Load", ap.PW_BUDGET, 1, 1, 1)
DECODE = plan.Case("Decode", 128, 8, 32, 32)
# A separate, untimed first decode position for the Python router. No IDs
# from the graph profiler or the preceding timed request stream are inferred.
DECODE_LOAD = plan.Case("DecodeLoad", DECODE.width, 2, 8, 8)
OPTIONAL = (OSError, AttributeError, IndexError, KeyError, TypeError, ValueError)


async def _probe_wave(engine, case, batch, prefix):
    # Feed identical cohorts to both profiler modes. The model still chooses
    # its own stage widths. Normal W measurements never use this barrier.
    async with arrivals(engine, case, whole_batch=case.requests > 1) as (source, submit):
        return await measure.wave(source, case, batch, 1, prefix=prefix, before_submit=submit)


async def sample_load(engine, batch, dest, case=PREFILL):
    decode = case == DECODE_LOAD
    args = (case.width,) if decode else ()
    opened = await engine.collective_rpc("w_load_start", args=args)
    data = None
    try:
        if sorted(opened) == RANKS:
            data = await _probe_wave(engine, case, batch, "expert-")
    finally:
        rows = await engine.collective_rpc("w_load_end", args=())
    measure.write(dest / ("decode_load.json" if decode else "load.json"), rows)
    return data is not None and ablation_run.legal(case, data["requests"])


async def trace(engine, label, case, batch, signature, mode="ops"):
    opened = await engine.collective_rpc("w_p12_arm", args=(label, signature, mode))
    try:
        wave = await _probe_wave(engine, case, batch, label + "-")
    finally:
        rows = await engine.collective_rpc("w_p12_finish", args=())
    gaps = check_rows(rows, "decode" if case == DECODE else "eager")
    if sorted(opened) != RANKS or not ablation_run.legal(case, wave["requests"]):
        gaps.append("incomplete")
    return dict(ranks=rows, gaps=gaps, route_verified=not gaps)


async def profile_suite(engine, folder, job, prompts):
    try:
        await _sample(engine, folder, job, prompts)
    except OPTIONAL as exc:
        print("PROFILE_REVIEW", type(exc).__name__, flush=True)


async def _sample(engine, folder, job, prompts):
    dest = folder / "profile"
    dest.mkdir()
    state = dict(captures={}, load_valid=False, issues={})

    def mark(phase):
        measure.write(dest / "progress.json", dict(state, phase=phase))
        print("PROFILE_PHASE", phase, flush=True)
        if (folder.parents[3] / "STOP").exists():
            raise measure.Stopped()

    async def collect(key, operation, *args):
        mark(key)
        try:
            return await operation(*args)
        except measure.CheckFailed as exc:
            if not ablation_run.recoverable(exc):
                raise
            state["issues"][key] = "incomplete"
        except OPTIONAL as exc:
            state["issues"][key] = type(exc).__name__
        print("PROFILE_REVIEW", key, state["issues"][key], flush=True)
        return None

    prefill = [prompts[4096][0][: PREFILL.width]]
    decode = prompts[DECODE.width][: DECODE.requests]
    state["load_valid"] = await collect("load_observation", sample_load, engine, prefill, dest)
    paired_profiles = job["topic"] == "p15"
    # Each session records only one prelude-to-coda window per rank.
    for mode in MODES if paired_profiles else ("ops",):
        for name, case, requests, signature in (
            ("decode", DECODE, decode, (8, (), 0)),
            ("prefill", PREFILL, prefill, (0, (PREFILL.width,), 1)),
        ):
            label = name if mode == "ops" else name + "_full"
            item = state["captures"][label] = dict(ranks=[], gaps=[], mode=mode)
            if shutil.disk_usage(folder).free < RESERVE_GIB * 2**30:
                item["gaps"].append("disk_reserve")
                continue
            row = await collect(label, trace, engine, label, case, requests, signature, mode)
            if row:
                item.update(row)
            else:
                item["gaps"].append(state["issues"][label])
    if paired_profiles:
        state["decode_load_valid"] = await collect(
            "decode_load", sample_load, engine, decode[: DECODE_LOAD.requests], dest, DECODE_LOAD
        )
    mark("done")
