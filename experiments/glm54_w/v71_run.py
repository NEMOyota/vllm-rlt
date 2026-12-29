"""Separate untimed, single-prefill windows for the four controlled shapes."""

from __future__ import annotations

import shutil
from dataclasses import replace

from . import ablation_plan as ap
from . import ablation_run as run
from . import measure, route_report
from .arrivals import arrivals
from .profile_run import RESERVE_GIB


async def capture(engine, case, batch, label):
    """Keep the original cohort gate, but stop at the first token, before Decode."""
    opened = await engine.collective_rpc("w_trace_open", args=(label,))
    if any(isinstance(r, str) for r in opened):
        return dict(gaps=["start_" + next(r for r in opened if isinstance(r, str))])
    try:
        async with arrivals(engine, case) as (source, gate):
            wave = await measure.wave(
                source, replace(case, cap=1), batch, 1, prefix=label + "-", before_submit=gate
            )
    finally:
        closed = await engine.collective_rpc("w_trace_close", args=())
    errors = []
    ranks = list(range(8))
    if sorted(opened) != ranks or sorted(row["rank"] for row in closed) != ranks:
        errors.append("ranks")
    stages = next((row["stages"] for row in closed if row.get("rank") == 0 and "stages" in row), [])
    if [s["stage"] for s in stages] != list(measure.STAGES):
        errors.append("stages")
    if any(s["stream_ms"] is None for s in stages):
        errors.append("event_time")
    if any(r["output"] != 1 or r["preemptions"] for r in wave["requests"]):
        errors.append("completion")
    return dict(gaps=errors, stages=stages)


async def profile_suite(engine, folder, job, prompts):
    dest = folder / "profile"
    dest.mkdir()
    windows = {}

    def mark(phase):
        measure.write(dest / "progress.json", dict(phase=phase, captures=windows))
        print("PROFILE_PHASE", phase, flush=True)
        if (folder.parents[3] / "STOP").is_file():
            raise measure.Stopped()

    mark("begin")
    for arm in ap.TOPICS[job["topic"]].arms:
        spec = dict(job, arm=arm)
        path = dest / arm
        path.mkdir()
        switch = await run.begin_arm(engine, folder, path, spec)
        for case in ap.PROFILE_PROBES:
            label = f"{arm}_{case.name}_ops"
            item = windows[label] = dict(arm=arm, case=case.key, gaps=[])
            mark(label)
            if shutil.disk_usage(folder).free < RESERVE_GIB * 2**30:
                item["gaps"].append("disk_reserve")
                continue
            before = await run.observe(engine, spec, path, label + "-before")
            try:
                item.update(await capture(engine, case, ap.batch(case, prompts), label))
            except measure.CheckFailed as exc:
                if not run.recoverable(exc):
                    raise
                item["gaps"].append("completion")
                continue
            if not item.get("stages") and any(g.startswith("start_") for g in item["gaps"]):
                mark("profiler_unavailable")
                return
            after = await run.observe(engine, spec, path, label + "-after")
            if switch["residual_states"]:
                item["gaps"].append("residual_states")
            try:
                item["route_verified"] = route_report.profile_route_matches(
                    run.delta(before, after), case, arm
                )
            except (KeyError, TypeError, ValueError):
                item["route_verified"] = False
            if not item["route_verified"]:
                item["gaps"].append("route")
            mark(label + "_saved")
    mark("done")
