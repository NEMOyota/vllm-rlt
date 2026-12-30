"""P13 untimed samples, only after the last benchmark and repeat check."""

from __future__ import annotations

import shutil

from . import ablation_plan as ap
from . import ablation_run, measure, plan
from .p12_run import RANKS, check_rows
from .profile_run import RESERVE_GIB

# One full scheduling window beyond the largest PR1 graph. This is the
# only window in which we collect routing IDs through the eager router.
PREFILL = plan.Case("Load", ap.PW_BUDGET, 1, 1, 1)
DECODE = plan.Case("Decode", 128, 8, 32, 32)


async def sample_load(engine, batch, dest):
    opened = await engine.collective_rpc("w_load_start", args=())
    try:
        data = await measure.wave(engine, PREFILL, batch, 1, prefix="expert-")
    finally:
        rows = await engine.collective_rpc("w_load_end", args=())
    measure.write(dest / "load.json", rows)
    return sorted(opened) == RANKS and ablation_run.legal(PREFILL, data["requests"])


async def trace(engine, label, case, batch, signature):
    opened = await engine.collective_rpc("w_p12_arm", args=(label, signature))
    try:
        wave = await measure.wave(engine, case, batch, 1, prefix=label + "-")
    finally:
        rows = await engine.collective_rpc("w_p12_finish", args=())
    gaps = check_rows(rows, "decode" if case == DECODE else "eager")
    if sorted(opened) != RANKS or not ablation_run.legal(case, wave["requests"]):
        gaps.append("incomplete")
    return dict(ranks=rows, gaps=gaps, route_verified=not gaps)


async def profile_suite(engine, folder, job, prompts):
    try:
        await _sample(engine, folder, prompts)
    except (OSError, AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        # Worker and engine errors still propagate. A missing optional field or
        # unavailable export must not discard the four frozen measurements.
        print("PROFILE_REVIEW", type(exc).__name__, flush=True)


async def _sample(engine, folder, prompts):
    dest = folder / "profile"
    dest.mkdir()
    state = dict(captures={}, load_valid=False)

    def mark(phase):
        measure.write(dest / "progress.json", dict(state, phase=phase))
        print("PROFILE_PHASE", phase, flush=True)
        if (folder.parents[3] / "STOP").exists():
            raise measure.Stopped()

    batch = [prompts[4096][0][: PREFILL.width]]
    mark("load_observation")
    try:
        state["load_valid"] = await sample_load(engine, batch, dest)
    except measure.CheckFailed as exc:
        if not ablation_run.recoverable(exc):
            raise
    # Profile two bounded windows, never all generated tokens. Keep both
    # the actual cohort size and interleaved work in the per-rank traces.
    for label, case, requests, signature in (
        ("decode", DECODE, prompts[DECODE.width][: DECODE.requests], (8, (), 0)),
        ("prefill", PREFILL, batch, (0, (PREFILL.width,), 1)),
    ):
        mark(label)
        item = state["captures"][label] = dict(ranks=[], gaps=[])
        if shutil.disk_usage(folder).free < RESERVE_GIB * 2**30:
            item["gaps"].append("disk_reserve")
            continue
        try:
            item.update(await trace(engine, label, case, requests, signature))
        except measure.CheckFailed as exc:
            if not ablation_run.recoverable(exc):
                raise
            item["gaps"].append("incomplete")
    mark("done")
