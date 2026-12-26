"""Bounded, two-pass Eager controls on the same resident native engine."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from . import probe_glm54_one_pass as probe
from .native_smoke import CheckFailed, token_hash
from .one_pass_progress import DepthProgress, atomic_json

# Four equal-length legs share one 256-token output budget. These requests
# deliberately ignore EOS. Their text is never interpreted as a quality score.
CASE = "arithmetic_en"
LEG_TOKENS = 64


def drain(engine, initial_usage: float) -> int:
    """Flush finished-request notifications and any lookahead before changing hooks."""
    core = engine.engine_core.engine_core
    scheduler = core.scheduler
    # At most the queued batches and one final finished-request notification.
    limit = core.batch_queue_size + 1
    for steps in range(limit + 1):
        if (
            engine.has_unfinished_requests()
            or scheduler.has_unfinished_requests()
            or core.deferred_step is not None
        ):
            raise CheckFailed("diagnostic_request_still_live")
        if not core.batch_queue and not scheduler.has_requests():
            if scheduler.get_kv_cache_usage() != initial_usage:
                raise CheckFailed("diagnostic_kv_not_released")
            return steps
        if steps == limit:
            break
        if engine.step():
            raise CheckFailed("diagnostic_unexpected_output_while_draining")
    raise CheckFailed("diagnostic_queue_not_drained")


def observed_timing(progress: DepthProgress, started: float, count: int) -> dict:
    if progress.tokens != count or progress.first_token is None or progress.last_token is None:
        raise CheckFailed("diagnostic_observed_token_count")
    return dict(
        engine_steps=progress.steps,
        engine_tokens=progress.tokens,
        first_token_ms=round((progress.first_token - started) * 1000, 3),
        mean_decode_ms=round((progress.last_token - progress.first_token) * 1000 / (count - 1), 3)
        if count > 1
        else None,
        get_output_s=round(progress.get_output_s, 6),
        observer_ms=round(progress.observer_s * 1000, 3),
    )


def diagnose(llm, run: Path, info: dict, settings: dict) -> None:
    """Measure the logging and worker hooks separately. Never switch to one pass."""
    progress = DepthProgress(run, "two_pass", info)
    inputs = probe.engine_inputs(llm, info, settings, progress)
    if inputs.evidence["inputs_sha256"] != settings["expected_inputs"]:
        raise CheckFailed("diagnostic_inputs_changed")
    (prompt,) = (p for c, p in zip(probe.PROMPTS, inputs.short, strict=True) if c.name == CASE)
    engine = llm.llm_engine
    usage = engine.engine_core.engine_core.scheduler.get_kv_cache_usage()
    legs: dict[str, dict] = {}
    summary: dict[str, Any] = dict(
        complete=False,
        case=CASE,
        prompt_sha256=token_hash(prompt.ids),
        ignore_eos=True,
        leg_tokens=LEG_TOKENS,
        legs=legs,
        gsm8k="NOT_RUN",
    )
    info["diagnosis"] = summary
    raw: dict[str, list[int]] = {}

    def request(name: str, ids: list[int], count: int, *, observe=False) -> list[int]:
        progress.start(
            name,
            case=CASE if name != "smoke" else "prefill_decode",
            prompt_tokens=len(ids),
            limit=count,
        )
        start = time.monotonic()
        tokens, finish = probe.generate(llm, ids, count, ignore_eos=True)
        elapsed = time.monotonic() - start
        # Include the whole synchronous request, excluding file snapshots and drain.
        row = legs[name] = dict(
            tokens=len(tokens),
            finish=finish,
            wall_s=round(elapsed, 6),
            output_sha256=token_hash(tokens),
            observer=observe,
            depth_hooks=name in ("traced", "replay"),
        )
        raw[name] = tokens
        atomic_json(run / "two_pass-diagnostic-outputs.json", raw)
        if observe:
            row.update(observed_timing(progress, start, len(tokens)))
        if name not in ("smoke", "replay"):
            row["tokens_per_s"] = round(len(tokens) / elapsed, 4)
            row["vs_native"] = probe.agreement(raw["native"], tokens)
        progress.record("generated", tokens=len(tokens), finish=finish)
        progress.start("drain", after=name)
        row["drain_steps"] = drain(engine, usage)
        progress.record("done")
        return tokens

    info["engine_observer"] = False
    request("smoke", inputs.smoke, probe.SMOKE_TOKENS)
    request("native", prompt.ids, LEG_TOKENS)
    with progress.observe(llm):
        if not info["engine_observer"]:
            raise CheckFailed("diagnostic_engine_observer_unavailable")
        request("logged", prompt.ids, LEG_TOKENS, observe=True)
        with probe.traced_depth(llm, 2, progress, summary):
            target = request("traced", prompt.ids, LEG_TOKENS, observe=True)
            # One actual prefix only. No loop over all preceding positions.
            replay = request("replay", prompt.ids + target[:-1], 1, observe=True)
            summary["last_prefix"] = dict(position=len(target) - 1, match=replay[0] == target[-1])
            summary["sampled_tokens"] = len(target) + len(replay)
        progress.record("done")
    info["engine_observer"] = False
    request("restored", prompt.ids, LEG_TOKENS)
    summary["complete"] = True
    progress.start("diagnostic_complete")
    progress.record("done")
