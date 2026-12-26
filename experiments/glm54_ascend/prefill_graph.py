"""Isolate fresh prefill TTFT on a resident TP8 engine. Decode stays graphed."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

from .decode_graph import graph_counters, replay_delta
from .depth_diagnostic import observed_timing
from .m1_job import PREFILL_TOKENS, fixed_prompt
from .native_smoke import CheckFailed, token_hash
from .one_pass_progress import DepthProgress, atomic_json
from .one_pass_trace import drain
from .probe_glm54_one_pass import agreement, generate
from .stage_probe import REGIONS
from .worker_probe import RANKS


def measure_prefill(llm, run: Path, info: dict, *, progress: DepthProgress | None = None) -> None:
    engine = llm.llm_engine
    usage = engine.engine_core.engine_core.scheduler.get_kv_cache_usage()
    combined = progress is not None
    if progress is None:
        progress = DepthProgress(run, "prefill", info)
    prefix = "prefill_" if combined else ""
    width = PREFILL_TOKENS
    prompt = fixed_prompt(llm.get_tokenizer(), width)
    alternate = list(reversed(prompt))
    if alternate == prompt:
        raise CheckFailed("prefill_prompts_not_distinct")
    legs: dict[str, dict] = {}
    outputs: dict[str, list[int]] = {}
    summary: dict[str, Any] = dict(
        complete=False,
        prefill_tokens=width,
        verified_ranks=RANKS,
        legs=legs,
        decode_mode="FULL_DECODE_ONLY",
        ignore_eos=True,
        seed=0,
        temperature=0,
    )
    info["prefill" if combined else "comparison"] = summary
    progress.start(prefix + "inventory")
    counters = graph_counters(llm, run, prefix + "initial")
    if counters["prefill_sizes"] != [width] or set(
        counters["prefill_counts"].get(width, {})
    ) != set(REGIONS.values()):
        raise CheckFailed("missing_prefill_capture")

    def request(label: str, ids: list[int], *, expect_graph: bool) -> None:
        nonlocal counters
        progress.start(prefix + label, case="fixed_prefill", prompt_tokens=len(ids), limit=2)
        # One first token plus a decode step consuming the populated KV caches.
        with progress.observe(llm):
            start = time.monotonic()
            tokens, _ = generate(llm, ids, 2, ignore_eos=True)
            elapsed = time.monotonic() - start
        outputs[label] = tokens
        atomic_json(run / "prefill-outputs.json", outputs)
        row = legs[label] = dict(
            prompt_tokens=len(ids),
            prompt_sha256=token_hash(ids),
            output_sha256=token_hash(tokens),
            wall_s=round(elapsed, 6),
            **observed_timing(progress, start, len(tokens)),
        )
        drain(engine, usage)
        after = graph_counters(llm, run, prefix + label)
        row["prefill_per_rank"] = replay_delta(
            counters["prefill_counts"], after["prefill_counts"], width, int(expect_graph)
        )
        row["decode_per_rank"] = replay_delta(counters["counts"], after["counts"], 1, 1)
        counters = after
        progress.record("done")

    request("warmup", prompt, expect_graph=True)
    request("below", prompt[:-1], expect_graph=False)
    request("above", prompt + prompt[:1], expect_graph=False)
    for mode in ("graph", "eager"):
        if mode == "eager":
            counters = graph_counters(llm, run, prefix + "switch", disable_prefill=True)
            if counters["prefill_sizes"]:
                raise CheckFailed("prefill_dispatch_still_enabled")
            request("eager_warmup", prompt, expect_graph=False)
        for i, ids in enumerate((prompt, alternate, prompt)):
            request(f"{mode}{i}", ids, expect_graph=mode == "graph")
        summary[f"{mode}_ttft_ms"] = statistics.median(
            legs[f"{mode}{i}"]["first_token_ms"] for i in range(3)
        )

    # Report drift instead of treating matching timings as numerical evidence.
    summary["same_prompt"] = {
        mode: agreement(outputs[f"{mode}0"], outputs[f"{mode}2"]) for mode in ("graph", "eager")
    }
    summary["graph_vs_eager"] = [
        agreement(outputs[f"eager{i}"], outputs[f"graph{i}"]) for i in range(3)
    ]
    summary["ttft_speedup"] = round(summary["eager_ttft_ms"] / summary["graph_ttft_ms"], 3)
    summary["complete"] = True
    progress.start(prefix + "comparison_complete")
    progress.record("done")


def measure_buckets(llm, run: Path, info: dict) -> None:
    """One load. Pair every padded or exact shape with the same unpadded prompt."""
    from .m1_job import PREFILL_BUCKETS

    # Include page transitions, overflow, and a repeated short query after a
    # larger bucket. Keep expectations independent of the runtime selector.
    cases = (
        (25, 64),
        (64, 64),
        (65, 128),
        (127, 128),
        (128, 128),
        (129, 256),
        (255, 256),
        (256, 256),
        (257, None),
        (25, 64),
    )
    engine = llm.llm_engine
    usage = engine.engine_core.engine_core.scheduler.get_kv_cache_usage()
    progress = DepthProgress(run, "buckets", info)
    rows: list[dict] = []
    summary = info["buckets"] = dict(complete=False, sizes=list(PREFILL_BUCKETS), rows=rows)
    counters = graph_counters(llm, run, "initial")
    if tuple(counters["prefill_sizes"]) != PREFILL_BUCKETS or set(
        counters["prefill_counts"]
    ) != set(PREFILL_BUCKETS):
        raise CheckFailed("missing_prefill_buckets")
    prompts = [fixed_prompt(llm.get_tokenizer(), n) for n, _ in cases]
    outputs: dict[str, list[int]] = {}
    for mode in ("graph", "eager"):
        if mode == "eager":
            counters = graph_counters(llm, run, "switch", disable_prefill=True)
            if counters["prefill_sizes"]:
                raise CheckFailed("prefill_dispatch_still_enabled")
        for i, ((n, bucket), prompt) in enumerate(zip(cases, prompts, strict=True)):
            label = f"{mode}{i}"
            progress.start(label, case=f"prefill_{n}", limit=2)
            with progress.observe(llm):
                start = time.monotonic()
                tokens, _ = generate(llm, prompt, 2, ignore_eos=True)
                ttft = observed_timing(progress, start, len(tokens))["first_token_ms"]
            outputs[label] = tokens
            atomic_json(run / "bucket-outputs.json", outputs)
            drain(engine, usage)
            after = graph_counters(llm, run, label)
            target = bucket if mode == "graph" else None
            replay_delta(
                counters["prefill_counts"],
                after["prefill_counts"],
                target or PREFILL_BUCKETS[0],
                int(target is not None),
            )
            replay_delta(counters["counts"], after["counts"], 1, 1)
            counters = after
            if mode == "graph":
                rows.append(dict(tokens=n, bucket=bucket, graph_ttft_ms=ttft))
            else:
                rows[i].update(
                    eager_ttft_ms=ttft, agreement=agreement(outputs[f"graph{i}"], tokens)
                )
            progress.record("done")
    summary["repeat"] = {
        mode: agreement(outputs[mode + "0"], outputs[f"{mode}{len(cases) - 1}"])
        for mode in ("graph", "eager")
    }
    summary["complete"] = True
