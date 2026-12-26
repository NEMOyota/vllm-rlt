"""Offline, single-host DP smoke test. No HTTP listener or external load balancer."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from .decode_graph import replay_delta, verify_graph_counters
from .m1_job import HYBRID_JOBS, fixed_prompt, report, verify_inventory
from .native_smoke import CheckFailed, token_hash, token_ids
from .stage_probe import REGIONS
from .worker_probe import INVENTORY_TIMEOUT_S

SOLO_TOKENS = 8
SKEW_LENGTHS = (25, 127, 129, 33)


async def all_workers(engine, method: str) -> list[dict]:
    # AsyncLLM.collective_rpc returns only the first DP replica's response.
    # This is the same all-engine utility used for weight checksums by MRv2.
    replicas = await engine.engine_core.call_utility_all_async(
        "collective_rpc", method, INVENTORY_TIMEOUT_S, (), {}
    )
    return [row for replica in replicas for row in replica]


async def snapshot(engine, run: Path, label: str) -> list[dict]:
    rows = await all_workers(engine, "glm54_graph_snapshot")
    verify_graph_counters(rows, run, label)
    return sorted(rows, key=lambda r: r["rank"])


def check_solo(before: list[dict], after: list[dict], active: int) -> dict:
    delta = replay_delta(before[0]["counts"], after[0]["counts"], 1, SOLO_TOKENS - 1)
    for start, end in zip(before, after, strict=True):
        expected = 0 if end["dp"] == active else sum(delta.values())
        if end["dummy"] - start["dummy"] != expected:
            raise CheckFailed(f"wrong_idle_replays_ep_{end['rank']}")
    return delta


async def generate(engine, label: str, rank: int, length: int, tokens: int) -> dict:
    from vllm import SamplingParams

    ids = fixed_prompt(engine.get_tokenizer(), length)
    params = SamplingParams(temperature=0, seed=0, max_tokens=tokens, ignore_eos=True)
    async for output in engine.generate(
        {"prompt_token_ids": ids}, params, request_id=label, data_parallel_rank=rank
    ):
        if output.finished:
            result = token_ids(list(output.outputs[0].token_ids))
            if len(result) != tokens:
                raise CheckFailed(f"short_output_{label}")
            return dict(dp=rank, length=length, tokens=tokens, sha256=token_hash(result))
    raise CheckFailed(f"missing_final_{label}")


async def measure(engine, run: Path, job: str, budget: int, info: dict) -> None:
    dp = HYBRID_JOBS[job]
    result = info["hybrid"] = dict(complete=False)

    def phase(name: str) -> None:
        info["phase"] = name
        report(run, job, info)

    phase("inventory")
    workers = await all_workers(engine, "glm54_inventory")
    info["verified_8_ranks"] = verify_inventory(workers, run, job, budget)
    initial = await snapshot(engine, run, "initial")
    result["dp_per_ep_rank"] = [r["dp"] for r in initial]
    phase("solo")
    result["solo"] = await generate(engine, "solo", 0, 25, SOLO_TOKENS)
    solo = await snapshot(engine, run, "solo")
    result["solo_per_stage"] = check_solo(initial, solo, 0)

    phase("skew")
    result["skew"] = await asyncio.gather(
        *(generate(engine, f"skew-{d}", d, SKEW_LENGTHS[d], 4 + d) for d in range(dp))
    )
    skew = await snapshot(engine, run, "skew")
    result["skew_per_stage"] = {
        name: sum(
            count[name] - solo[0]["counts"][n][name] for n, count in skew[0]["counts"].items()
        )
        for name in REGIONS.values()
    }

    # Reverse the idle roles after mixed traffic. Report token drift separately.
    phase("repeat")
    result["repeat"] = await generate(engine, "repeat", dp - 1, 25, SOLO_TOKENS)
    final = await snapshot(engine, run, "repeat")
    result["repeat_per_stage"] = check_solo(skew, final, dp - 1)
    result["same_output"] = result["repeat"]["sha256"] == result["solo"]["sha256"]
    result["peak_allocated_mib"] = [r["peak_allocated_mib"] for r in final]
    result["complete"] = True
    phase("shutdown")


async def run_hybrid(run: Path, job: str, config: dict, info: dict) -> None:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    args = AsyncEngineArgs(model=os.environ["MODEL_DIR"], **config)
    engine = AsyncLLM.from_engine_args(args)
    try:
        await measure(engine, run, job, config["max_num_batched_tokens"], info)
    finally:
        engine.shutdown()
