"""Isolated TP8 profiles. Reuse the exact Phase 3 token stream, engine and measurement code."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import time
import traceback
from dataclasses import replace
from pathlib import Path

from . import measure, plan
from .profile_worker import MODES
from .report import percentile

CASES = {c.key: c for c in plan.REQUIRED}
SERIAL = (CASES["W1-C1-N8"], CASES["W3-C1-N8"])
REFILL = CASES["W3-C16-N32"]
# A free-space reserve, not a prediction of trace volume. Raw output is private.
RESERVE_GIB = 32


def timings(metrics):
    """Only subtract ordered EngineCore monotonic timestamps, never arrival_time."""
    keys = ("queued_ts", "scheduled_ts", "first_token_ts")
    q, s, f = (getattr(metrics, key, None) for key in keys)
    if (
        any(not isinstance(t, (float, int)) or not math.isfinite(t) for t in (q, s, f))
        or not 0 < q <= s <= f
        or getattr(metrics, "num_preemptions", None) != 0
    ):
        return {}
    return dict(
        queued_ts=q,
        scheduled_ts=s,
        first_token_ts=f,
        queue_ms=1000 * (s - q),
        after_schedule_ms=1000 * (f - s),
    )


class ObservedEngine:
    """Observe the existing client stream without changing request admission or sampling."""

    def __init__(self, engine):
        self.engine = engine
        self.events = {}

    async def generate(self, *args, **kwargs):
        i = int(kwargs["request_id"].rsplit("-", 1)[1])
        record = self.events[i] = {"submit_wall_ns": time.time_ns()}
        async for output in self.engine.generate(*args, **kwargs):
            if "first_wall_ns" not in record and output.outputs[0].token_ids:
                record["first_wall_ns"] = time.time_ns()
            if output.finished:
                record["end_wall_ns"] = time.time_ns()
                record.update(timings(getattr(output, "metrics", None)))
            yield output


def cohorts(records):
    result = {}
    for lo in range(0, len(records), 8):
        group = records[lo : lo + 8]
        item = {}
        for k in ("ttft_ms", "queue_ms", "after_schedule_ms"):
            v = [row[k] for row in group if k in row]
            item[k] = (
                [round(percentile(v, p), 2) for p in (0.5, 0.95)] if len(v) == len(group) else None
            )
        item["timed"] = sum("queue_ms" in r for r in group)
        result[f"{lo}-{lo + len(group) - 1}"] = item
    return result


async def recorded_wave(engine, case, prompts, number, folder, label):
    wrapped = ObservedEngine(engine)
    wave = await measure.wave(wrapped, case, prompts, number, prefix=label + "-")
    for index, record in enumerate(wave["requests"]):
        record.update(wrapped.events.get(index, {}))
    measure.write(folder / (label + ".json"), wave)
    return wave["requests"]


async def capture(engine, case, prompts, folder, label, mode):
    """RPCs run only with no in-flight requests. Stop even if generation fails."""
    begin = await engine.collective_rpc("w_profile_begin", args=(label, mode))
    try:
        rows = await recorded_wave(engine, case, prompts, 1, folder, label)
    finally:
        end = await engine.collective_rpc("w_profile_end")
    if sorted(begin) != list(range(8)) or sorted(end) != list(range(8)):
        raise RuntimeError("incomplete_profile_rpc")
    return rows


def replay_delta(before, after):
    if not before.get("replays") or not after.get("replays"):
        return None
    return [after["replays"][s] - before["replays"][s] for s in measure.STAGES]


async def run_suite(engine, folder, arm, prompts, info, mark):
    first, _ = await measure.inventory(engine, arm, folder, "initial")
    info["runtime"] = {
        k: first[k]
        for k in (
            "topology",
            "async_scheduling",
            "async_depth",
            "mode",
            "sizes",
            "quantization",
            "dtype",
            "kv_dtype",
            "kv_tokens",
            "kv_blocks",
            "utilization",
            "prefix",
            "chunked",
            "max_len",
            "max_seqs",
            "budget",
            "attention",
        )
    }
    for case in SERIAL:
        batch = prompts[case.width]
        mark(case.name + "_warmup")
        await measure.wave(engine, case, batch, 0, prefix="profile-")
        # Both modes get the same complete, independent request at index 0.
        one = replace(case, requests=1)
        for mode in MODES:
            label = case.name + "_" + mode
            mark(label)
            if shutil.disk_usage(folder).free < RESERVE_GIB * 2**30:
                info["warnings"].append("low_space_" + label)
                continue
            before, _ = await measure.inventory(engine, arm, folder, label + "-before")
            rows = await capture(engine, one, batch, folder, label, mode)
            after, _ = await measure.inventory(engine, arm, folder, label + "-after")
            delta = replay_delta(before, after)
            (row,) = rows
            info["captures"][label] = {
                "input": row["input"],
                "output": row["output"],
                "finish": row["finish"],
                "preemptions": row["preemptions"],
                "replays": delta,
            }
            if "layouts" in info:
                from .phase3_worker import prefill_delta

                counts = prefill_delta(before, after, info["layouts"])
                info["captures"][label]["prefill"] = counts
                expected = (
                    {"prefill/128x1d0": [1] * len(measure.STAGES)} if case.name == "W1" else {}
                )
                if counts != expected:
                    info["warnings"].append("prefill_" + label)
            if row["output"] != case.cap or row["finish"] != "length" or row["preemptions"]:
                info["warnings"].append("request_" + label)
            if arm == "rlt_tp8" and delta != [case.cap - 1] * len(measure.STAGES):
                info["warnings"].append("replays_" + label)
            mark(label + "_saved")
    # No heavy profile during this separate diagnostic. Warm the complete refill path.
    mark("W3C16_warmup")
    batch = prompts[REFILL.width]
    await measure.wave(engine, REFILL, batch, 1, prefix="profile-")
    mark("W3C16_refill")
    rows = await recorded_wave(engine, REFILL, batch, 2, folder, "W3C16_refill")
    info["groups_p50_p95_ms"] = cohorts(rows)
    # Preserve every submission index for like-for-like comparisons across arms.
    # The two requests defining the median can change from one wave to the next.
    fields = ("ttft_ms", "queue_ms", "after_schedule_ms")
    info["refill_diagnostic"] = {
        "case": REFILL.key,
        "center_indices": sorted(range(len(rows)), key=lambda i: rows[i]["ttft_ms"])[
            (len(rows) - 1) // 2 : len(rows) // 2 + 1
        ],
        "by_index": {
            str(i): {k: round(r[k], 2) if k in r else None for k in fields}
            for i, r in enumerate(rows)
        },
    }
    if any("queue_ms" not in row for row in rows):
        info["warnings"].append("missing_or_preempted_engine_timestamps")
    if any(row["output"] != REFILL.cap or row["finish"] != "length" for row in rows):
        info["warnings"].append("unexpected_refill_length")


async def after_benchmark(engine, folder, arm, prompts, corpus):
    """Profile only the already-loaded arm. Keep its files out of the W snapshots."""
    dest = folder / "profile"
    dest.mkdir()
    from .ablation_plan import phase3_layouts

    info = dict(
        arm=arm,
        inputs_sha256=corpus["inputs_sha256"],
        status="RUNNING",
        captures={},
        layouts=phase3_layouts(),
        warnings=[],
    )

    def mark(phase):
        info["phase"] = phase
        measure.write(dest / "progress.json", info)
        print("PROFILE_PHASE", phase, flush=True)
        if (folder.parents[1] / "STOP").is_file():
            raise measure.Stopped()

    try:
        mark("begin")
        if shutil.disk_usage(dest).free < RESERVE_GIB * 2**30:
            info["warnings"].append("low_space")
            info["status"] = "SKIPPED"
            return
        await run_suite(engine, dest, arm, prompts, info, mark)
        info.update(status="FINISHED", phase="done")
    except measure.Stopped:
        info["status"] = "STOPPED"
        raise
    except Exception as exc:
        info.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        measure.write(dest / "progress.json", info)


async def run(folder, arm, info, mark):
    mark("plugins")
    measure.check_plugin(arm)
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.tokenizers import get_tokenizer
    from vllm.v1.engine.async_llm import AsyncLLM

    os.chdir(folder)
    mark("tokenize")
    model = os.environ["MODEL_DIR"]
    data = measure.read_sharegpt(Path(os.environ["RLT_SHAREGPT_PATH"]), plan.DIGEST)
    prompts, corpus = measure.prepare(
        get_tokenizer(model, local_files_only=True), data, plan.REQUIRED
    )
    info["inputs_sha256"] = corpus["inputs_sha256"]
    expected = json.loads((folder.parent / "reference.json").read_text())
    if expected != info["inputs_sha256"]:
        raise ValueError("phase3_input_fingerprint_mismatch")
    options = plan.options(arm)
    options["worker_extension_cls"] = "experiments.glm54_w.profile_worker.ProfileWorker"
    measure.write(folder / "options.json", options)
    mark("load")
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=model, **options))
    try:
        await run_suite(engine, folder, arm, prompts, info, mark)
    finally:
        engine.shutdown()


def main():
    folder = Path(os.environ["W_RUN"])
    arm = os.environ["W_ARM"]
    info = dict(arm=arm, captures={}, warnings=[], phase="starting", status="RUNNING")

    def mark(label):
        info["phase"] = label
        measure.write(folder / "progress.json", info)
        print("PROFILE_PHASE", label, flush=True)
        if (folder.parents[1] / "STOP").is_file():
            raise measure.Stopped()

    try:
        asyncio.run(run(folder, arm, info, mark))
    except measure.Stopped:
        info["status"] = "STOPPED"
        return 3
    except Exception as e:
        traceback.print_exc()
        info.update(status="FAIL", error_type=type(e).__name__)
        return 1
    else:
        info.update(status="FINISHED", phase="done")
        return 0
    finally:
        measure.write(folder / "progress.json", info)


if __name__ == "__main__":
    raise SystemExit(main())
