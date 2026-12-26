"""Paired offline throughput measurements. Raw timings never leave the run directory."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

from .check_sharegpt import read_sharegpt
from .hybrid import all_workers
from .m1_job import RLT_JOBS, report, verify_inventory
from .native_smoke import CheckFailed, token_ids
from .one_pass_progress import atomic_json
from .w_plan import CASES, CORPUS_SIZE, MAX_MODEL_LEN, REPEATS, WARMUPS, Case
from .w_report import aggregate, wave_metrics
from .worker_probe import RANKS


def prepare(tokenizer, rows: list[dict]) -> tuple[dict, dict]:
    """Freeze the first human turn even for records starting with an assistant."""
    if len(rows) != CORPUS_SIZE:
        raise CheckFailed("expected_256_sharegpt_rows")
    natural = []
    for row in rows:
        text = next((t["value"] for t in row["conversations"] if t["from"] == "human"), None)
        if not text:
            raise CheckFailed("sharegpt_missing_human")
        natural.append(token_ids(tokenizer.encode(text, add_special_tokens=False)))
    lengths = list(map(len, natural))
    prompts: dict[int | None, list[list[int]]] = {None: natural}
    # Fixed rows start at the corresponding turn and continue into the next
    # turn, wrapping at the end of the file. No padding tokens or resampling.
    stream = [token for prompt in natural for token in prompt]
    for case in CASES:
        if case.width is None:
            if max(lengths) + case.cap > MAX_MODEL_LEN:
                raise CheckFailed("sharegpt_context_overflow")
            continue
        if case.width not in prompts:
            count = max(c.requests for c in CASES if c.width == case.width)
            source = stream * (2 + case.width // len(stream))
            offset = 0
            fixed = prompts[case.width] = []
            for length in lengths[:count]:
                fixed.append(source[offset : offset + case.width])
                offset += length
    manifest = hashlib.sha256()
    for case in CASES:
        payload = [case.key, case.cap, case.ignore_eos, prompts[case.width][: case.requests]]
        manifest.update(json.dumps(payload, separators=(",", ":")).encode())
    return prompts, dict(
        inputs_sha256=manifest.hexdigest(),
        rows=len(rows),
        min_tokens=min(lengths),
        max_tokens=max(lengths),
    )


async def request(engine, prompt: list[int], params, label: str, rank: int | None) -> dict:
    """Measure at the AsyncLLM stream boundary. Exclude the client slot wait."""
    first = None
    count = 0
    result = None
    start = time.perf_counter()
    last = start
    async for output in engine.generate(
        {"prompt_token_ids": prompt}, params, request_id=label, data_parallel_rank=rank
    ):
        now = time.perf_counter()
        (choice,) = output.outputs
        if choice.token_ids:
            last = now
            if first is None:
                first = now
            count += len(choice.token_ids)  # DELTA, including coalesced outputs.
        if output.finished:
            if (
                first is None
                or count > params.max_tokens
                or choice.finish_reason not in ("length", "stop")
                or (params.ignore_eos and choice.finish_reason != "length")
                or (choice.finish_reason == "length" and count != params.max_tokens)
            ):
                raise CheckFailed("invalid_w_completion")
            result = dict(
                input=len(prompt),
                output=count,
                finish=choice.finish_reason,
                dp=rank,
                ttft_ms=(first - start) * 1000,
                tpot_ms=(last - first) * 1000 / (count - 1) if count > 1 and last > first else None,
                e2e_ms=(now - start) * 1000,
                preemptions=getattr(output.metrics, "num_preemptions", None),
            )
    if result is None:
        raise CheckFailed("missing_w_final")
    return result


async def wave(engine, case: Case, prompts: list[list[int]], dp: int, number: int) -> dict:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(
        temperature=0,
        seed=0,
        max_tokens=case.cap,
        ignore_eos=case.ignore_eos,
        output_kind=RequestOutputKind.DELTA,
        detokenize=False,
    )
    # Fixed admission order with continuous refill. The request index fixes
    # routing, so the two arms never use different load-balancer heuristics.
    slots = asyncio.Semaphore(case.concurrency)
    count = WARMUPS if number == 0 else case.requests
    records: list[dict] = [{} for _ in range(count)]

    async def submit(index: int) -> None:
        async with slots:
            key = f"{case.key}-{number}-{index}"
            rank = index % dp if dp > 1 else None
            records[index] = await request(engine, prompts[index], params, key, rank)

    started = time.perf_counter()
    try:
        async with asyncio.TaskGroup() as group:
            for i in range(count):
                group.create_task(submit(i))
    except ExceptionGroup as exc:
        error = exc.exceptions[0]
        code = str(error) if isinstance(error, CheckFailed) else type(error).__name__
        completed = sum(bool(r) for r in records)
        raise CheckFailed(
            f"{code}_completed_{completed}_failed_{len(exc.exceptions)}_expected_{count}"
        ) from exc
    elapsed = time.perf_counter() - started
    return dict(case=case.key, wave=number, wall_s=elapsed, requests=records)


async def status(engine, config: dict) -> list[dict]:
    rows = sorted(await all_workers(engine, "glm54_w_status"), key=lambda row: row["rank"])
    if [row["rank"] for row in rows] != RANKS:
        raise CheckFailed("missing_w_status_rank")
    graph = config["compilation_config"]
    for row in rows:
        if (
            row["mode"] != graph["cudagraph_mode"]
            or row["max_seqs"] != config["max_num_seqs"]
            or row["max_len"] != config["max_model_len"]
            or not row["sizes"]
            or row["attention"] != rows[0]["attention"]
            or row["sizes"] != rows[0]["sizes"]
        ):
            raise CheckFailed(f"unexpected_w_runtime_rank_{row['rank']}")
    return rows


def kv_by_dp(workers: list[dict], snapshots: list[dict]) -> list[dict]:
    """Count a TP-shared logical pool once per DP replica, in DP rank order."""
    pools: dict[int, dict] = {}
    for worker in workers:
        dp = worker["dp_tp"][0] if "dp_tp" in worker else 0
        snapshot = snapshots[worker["rank"]]  # status() sorts and verifies EP ranks.
        pool = dict(
            blocks=worker["kv_blocks"],
            tokens=snapshot["kv_tokens"],
            max_concurrency=snapshot["kv_max_concurrency"],
            utilization=worker["utilization"],
        )
        if pools.setdefault(dp, pool) != pool:
            raise CheckFailed(f"inconsistent_kv_capacity_dp_{dp}")
    return [pools[dp] for dp in sorted(pools)]


async def measure(engine, run: Path, job: str, config: dict, info: dict, prompts: dict) -> None:
    info["phase"] = "inventory"
    report(run, job, info)
    workers = await all_workers(engine, "glm54_inventory")
    info["verified_8_ranks"] = verify_inventory(workers, run, job, config["max_num_batched_tokens"])
    initial = await status(engine, config)
    info["kv_by_dp"] = kv_by_dp(workers, initial)
    info["runtime"] = {
        k: initial[0][k] for k in ("mode", "sizes", "attention", "max_len", "max_seqs")
    }
    info["phase"] = "execute"
    info["cases"] = {}
    dp = config["data_parallel_size"]
    with (run / f"{job}-waves.jsonl").open("x") as log:
        for case in CASES:
            metrics = []
            for number in range(REPEATS + 1):
                info["progress"] = dict(case=case.key, wave=number, warmup=number == 0)
                report(run, job, info)
                data = await wave(engine, case, prompts[case.width], dp, number)
                log.write(json.dumps(data, allow_nan=False) + "\n")
                log.flush()
                if number:
                    metrics.append(wave_metrics(data))
            info["cases"][case.key] = aggregate(metrics)
            report(run, job, info)
    final = await status(engine, config)
    atomic_json(run / f"{job}-device.json", dict(before=initial, after=final))
    info["peak_allocated_mib"] = [r["peak_allocated_mib"] for r in final]
    if job in RLT_JOBS:
        deltas = [
            b["stage_replays"] - a["stage_replays"] for a, b in zip(initial, final, strict=True)
        ]
        info["stage_replays"] = deltas
        if min(deltas) <= 0:
            raise CheckFailed("no_w_stage_replays")
    info["phase"] = "shutdown"
    report(run, job, info)


async def run_series(run: Path, job: str, config: dict, info: dict) -> None:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.tokenizers import get_tokenizer
    from vllm.v1.engine.async_llm import AsyncLLM

    info["phase"] = "tokenizer"
    report(run, job, info)
    model = os.environ["MODEL_DIR"]
    rows = read_sharegpt(Path(os.environ["RLT_SHAREGPT_PATH"]), os.environ["RLT_SHAREGPT_SHA256"])
    prompts, manifest = prepare(get_tokenizer(model, local_files_only=True), rows)
    info["corpus"] = manifest
    reference = run / "w-inputs.json"
    if reference.exists() and json.loads(reference.read_bytes()) != manifest:
        raise CheckFailed("w_input_order_or_tokenization_changed")
    atomic_json(reference, manifest)
    info["phase"] = "load"
    report(run, job, info)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=model, **config))
    try:
        await measure(engine, run, job, config, info, prompts)
    finally:
        engine.shutdown()
