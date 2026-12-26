"""Single-load, synchronous TP8 RLT decode comparison. No online service."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

from . import probe_glm54_one_pass as probe
from .depth_diagnostic import CASE, LEG_TOKENS, observed_timing
from .native_smoke import CheckFailed, token_hash
from .one_pass_progress import DepthProgress, atomic_json
from .one_pass_tokenizer import prepare_prompt
from .one_pass_trace import drain
from .stage_probe import REGIONS
from .worker_probe import INVENTORY_TIMEOUT_S, RANKS

Counts = dict[int, dict[str, int]]


def graph_counters(
    llm, run: Path, label: str, *, eager=False, switch=False, disable_prefill=False
) -> dict:
    rows = llm.collective_rpc(
        "glm54_graph_snapshot",
        kwargs={"switch_to_eager": switch, "disable_prefill": disable_prefill},
        timeout=INVENTORY_TIMEOUT_S,
    )
    return verify_graph_counters(rows, run, label, eager=eager)


def verify_graph_counters(rows: list[dict], run: Path, label: str, *, eager=False) -> dict:
    atomic_json(run / f"graph-{label}-ranks.json", rows)
    if sorted(r["rank"] for r in rows) != RANKS:
        raise CheckFailed("missing_graph_rank")
    counts = rows[0]["counts"]
    for row in rows:
        if (
            row["mode"] != "FULL_DECODE_ONLY"
            or row["enabled"] != (not eager)
            or row["counts"] != counts
            or row["prefill_counts"] != rows[0]["prefill_counts"]
            or row["prefill_sizes"] != rows[0]["prefill_sizes"]
            or set(row["sizes"]) != set(counts)
            or not {1, 4}.issubset(counts)
            or any(set(stages) != set(REGIONS.values()) for stages in counts.values())
        ):
            raise CheckFailed(f"invalid_graph_inventory_or_replays_rank_{row['rank']}")
    return rows[0]


def snapshot(llm, run: Path, label: str, *, eager=False, switch=False) -> Counts:
    return graph_counters(llm, run, label, eager=eager, switch=switch)["counts"]


def replay_delta(before: Counts, after: Counts, size: int, expected: int) -> dict[str, int]:
    """One prefill token, then exactly one call per stage per synchronous decode."""
    if before.keys() != after.keys():
        raise CheckFailed("graph_inventory_changed")
    for bucket, stages in after.items():
        delta = {name: count - before[bucket][name] for name, count in stages.items()}
        if any(v != (expected if bucket == size else 0) for v in delta.values()):
            raise CheckFailed(f"unexpected_stage_replays_bucket_{bucket}")
    return {k: v - before[size][k] for k, v in after[size].items()}


def measure_graph(llm, run: Path, info: dict, *, include_prefill: bool = False) -> None:
    from vllm import SamplingParams

    engine = llm.llm_engine
    usage = engine.engine_core.engine_core.scheduler.get_kv_cache_usage()
    case = next(c for c in probe.PROMPTS if c.name == CASE)
    prompt = prepare_prompt(
        llm.get_tokenizer(),
        case.question,
        LEG_TOKENS,
        gsm=False,
        low_effort=True,
        max_length=engine.model_config.max_model_len,
    ).ids
    progress = DepthProgress(run, "aclgraph" if include_prefill else "graph", info)
    legs: dict[str, dict] = {}
    outputs: dict[str, list[int]] = {}
    initial = graph_counters(llm, run, "initial")
    counts = initial["counts"]
    if include_prefill and (2 not in counts or len(prompt) in initial["prefill_sizes"]):
        raise CheckFailed("incompatible_decode_control")
    summary: dict[str, Any] = dict(
        case=CASE,
        prompt_sha256=token_hash(prompt),
        prompt_tokens=len(prompt),
        output_tokens=LEG_TOKENS,
        ignore_eos=True,
        sizes=sorted(counts),
        verified_ranks=RANKS,
        legs=legs,
        complete=False,
    )
    info["decode" if include_prefill else "comparison"] = summary

    def request(name: str, count: int, *, eager=False) -> None:
        nonlocal counts
        progress.start(name, case=CASE, limit=count)
        with progress.observe(llm):
            start = time.monotonic()
            tokens, _ = probe.generate(llm, prompt, count, ignore_eos=True)
            elapsed = time.monotonic() - start
        outputs[name] = tokens
        atomic_json(run / "graph-outputs.json", outputs)
        row = legs[name] = dict(
            tokens=len(tokens),
            wall_s=round(elapsed, 6),
            tokens_per_s=round(len(tokens) / elapsed, 4),
            output_sha256=token_hash(tokens),
        )
        if info["engine_observer"]:
            row.update(observed_timing(progress, start, len(tokens)))
        drain(engine, usage)
        after = snapshot(llm, run, name, eager=eager)
        row["replays_per_rank"] = replay_delta(counts, after, 1, 0 if eager else count - 1)
        counts = after
        progress.record("done")

    request("prefill_only", 1)
    request("warmup", 2)
    for i in range(3):
        request(f"graph{i}", LEG_TOKENS)

    # Cover both an exact two-row batch and three requests padded to four rows.
    def batch_request(label: str, requests: int, bucket: int) -> None:
        nonlocal counts
        progress.start(label)
        prompts = [prompt + prompt[:i] for i in range(requests)]
        batch = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(temperature=0, seed=0, max_tokens=8, ignore_eos=True),
            use_tqdm=False,
        )
        if len(batch) != len(prompts) or any(
            not out.finished or out.prompt_token_ids != ids or len(out.outputs[0].token_ids) != 8
            for out, ids in zip(batch, prompts, strict=True)
        ):
            raise CheckFailed(f"invalid_{label}_generation")
        drain(engine, usage)
        after = graph_counters(llm, run, label)
        if after["prefill_counts"] != initial["prefill_counts"]:
            raise CheckFailed("unexpected_prefill_during_decode_control")
        summary[f"{label}_replays_per_rank"] = replay_delta(counts, after["counts"], bucket, 7)
        counts = after["counts"]
        summary[f"{label}_first_vs_single"] = probe.agreement(
            outputs["graph0"][:8], list(batch[0].outputs[0].token_ids)
        )
        progress.record("done")

    if include_prefill:
        batch_request("pair", 2, 2)
    batch_request("padded", 3, 4)
    if include_prefill:
        # The short Decode prompt misses the exact Prefill bucket. Run its A/B
        # before disabling Decode, so neither graph path ever needs re-enabling.
        from .prefill_graph import measure_prefill

        measure_prefill(llm, run, info, progress=progress)

    # Disable loop graph dispatch only after the last graph request has drained.
    # This disposable engine never returns to service.
    counts = snapshot(llm, run, "switch", eager=True, switch=True)
    request("eager_warmup", 2, eager=True)
    request("eager", LEG_TOKENS, eager=True)
    median = statistics.median(legs[f"graph{i}"]["tokens_per_s"] for i in range(3))
    summary.update(
        graph_median_tokens_per_s=median,
        wall_speedup=round(median / legs["eager"]["tokens_per_s"], 3),
        vs_graph0={
            key: probe.agreement(outputs["graph0"], outputs[key])
            for key in ("graph1", "graph2", "eager")
        },
        complete=True,
    )
    progress.start("comparison_complete")
    progress.record("done")
