"""Measure full-depth TP8 asynchronously. One engine load per arm."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .check_sharegpt import read_sharegpt
from .plan import BUDGET, CORPUS_SIZE, DIGEST, MAX_MODEL_LEN, PLANS, STAGE_IDS, WARMUPS, Case
from .report import aggregate, stream_stats, stream_summary, wave_metrics, work_hash

# Limit an individual wave, never the cumulative time of valid prior waves.
WAVE_TIMEOUT_S = 12 * 3600


class CheckFailed(RuntimeError):
    pass


class Stopped(Exception):
    pass


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def token_ids(value: Any) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or not all(type(i) is int and i >= 0 for i in value)
    ):
        raise CheckFailed("invalid_token_ids")
    return value


def prepare(tokenizer, rows: list[dict], cases) -> tuple[dict, dict]:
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
    for case in cases:
        if case.width is None:
            if max(lengths) + case.cap > MAX_MODEL_LEN:
                raise CheckFailed("sharegpt_context_overflow")
            continue
        if case.width not in prompts:
            count = max(c.requests for c in cases if c.width == case.width)
            source = stream * (2 + case.width // len(stream))
            offset = 0
            fixed = prompts[case.width] = []
            for length in lengths[:count]:
                fixed.append(source[offset : offset + case.width])
                offset += length
    manifest = hashlib.sha256()
    for case in cases:
        payload = [case.key, case.cap, case.ignore_eos, prompts[case.width][: case.requests]]
        manifest.update(json.dumps(payload, separators=(",", ":")).encode())
    return prompts, dict(
        inputs_sha256=manifest.hexdigest(),
        rows=len(rows),
        min_tokens=min(lengths),
        max_tokens=max(lengths),
    )


async def request(engine, prompt: list[int], params, label: str, gaps: list[float]) -> dict:
    """Measure at the AsyncLLM stream boundary. Exclude the client slot wait."""
    first = None
    count = coalesced = 0
    result = None
    start = time.perf_counter()
    last = start
    async for output in engine.generate(
        {"prompt_token_ids": prompt}, params, request_id=label, data_parallel_rank=None
    ):
        now = time.perf_counter()
        (choice,) = output.outputs
        if choice.token_ids:
            if first is None:
                first = now
            else:
                gaps.append((now - last) * 1000)
            last = now
            coalesced += int(len(choice.token_ids) > 1)
            count += len(choice.token_ids)  # DELTA, including coalesced outputs.
        if output.finished:
            if (
                first is None
                or count > params.max_tokens
                or choice.finish_reason not in ("length", "stop")
            ):
                raise CheckFailed("invalid_w_completion")
            result = dict(
                input=len(prompt),
                output=count,
                finish=choice.finish_reason,
                dp=None,
                coalesced=coalesced,
                ttft_ms=(first - start) * 1000,
                tpot_ms=(last - first) * 1000 / (count - 1) if count > 1 and last > first else None,
                e2e_ms=(now - start) * 1000,
                preemptions=getattr(getattr(output, "metrics", None), "num_preemptions", None),
            )
    if result is None:
        raise CheckFailed("missing_w_final")
    return result


async def wave(
    engine,
    case: Case,
    prompts: list[list[int]],
    number: int,
    *,
    prefix="",
) -> dict:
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
    # Both arms use the same admission order with continuous refill.
    slots = asyncio.Semaphore(case.concurrency)
    count = WARMUPS if number == 0 else case.requests
    gaps: list[float] = []
    records: list[dict] = [{} for _ in range(count)]

    async def submit(index: int) -> None:
        async with slots:
            key = f"{prefix}{case.key}-{number}-{index}"
            records[index] = await request(engine, prompts[index], params, key, gaps)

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
    # No sorting, disk I/O or extra device calls in the timed region.
    intervals = stream_stats(gaps, sum(r["coalesced"] for r in records))
    return dict(case=case.key, wave=number, wall_s=elapsed, requests=records, intervals=intervals)


STAGES = tuple(f"{op}{depth}" if op == "core" else op for op, depth in STAGE_IDS)


def validate(rows, arm, max_seqs=32, *, strict_replays=True, utilization=0.96):
    if sorted(r["rank"] for r in rows) != list(range(8)):
        raise CheckFailed("missing_or_duplicate_rank")
    rlt = arm == "rlt_tp8"
    per_rank = {"rank", "peak_mib", "backend_evidence"}
    if not strict_replays:
        per_rank.add("replays")
    expected = "vllm_rlt.models.glm_loop.npu_model." if rlt else "vllm_ascend.models.glm54."
    for row in rows:
        rank = row["rank"]
        if (
            row["topology"] != [8, 8, 1]
            or not row["async_scheduling"]
            or row["async_depth"] < 2
            or row["runner"] != ("LoopNPUModelRunner" if rlt else "NPUModelRunner")
            or not row["backbone"].startswith(expected)
            or row["rlt"] != rlt
            or row["max_len"] != MAX_MODEL_LEN
            or row["max_seqs"] != max_seqs
            or row["budget"] != BUDGET
            or not row["chunked"]
            or row["prefix"]
            or row["kv_dtype"] != "int8"
            or row["quantization"] != "ascend"
            or row["dtype"] != "torch.bfloat16"
            or row["mode"] != "FULL_DECODE_ONLY"
            or not row["sizes"]
            or row["override"] is not None
            or row["fixed_bytes"] is not None
            or row["utilization"] != utilization
            or min(row["kv_blocks"], row["kv_tokens"]) <= 0
            or (rlt and strict_replays and set(row["replays"] or {}) != set(STAGES))
        ):
            raise CheckFailed(f"unexpected_runtime_rank_{rank}")
        if any(row[k] != rows[0][k] for k in row if k not in per_rank):
            raise CheckFailed(f"inconsistent_tp_rank_{rank}")
    return rows[0]


async def inventory(engine, arm, folder, label, *, utilization=0.96):
    replicas = await engine.engine_core.call_utility_all_async(
        "collective_rpc", "w_snapshot", 120, (), {}
    )
    rows = sorted([r for replica in replicas for r in replica], key=lambda r: r["rank"])
    write(folder / (label + "-ranks.json"), rows)
    row = validate(rows, arm, strict_replays=False, utilization=utilization)
    counts = row.get("replays")
    if arm == "rlt_tp8" and (
        not isinstance(counts, dict)
        or any(type(counts.get(s)) is not int for s in STAGES)
        or any(r.get("replays") != counts for r in rows)
    ):
        # The raw per-rank snapshots remain on disk. Never claim a common count.
        row["replays"] = None
    for key in ("prefill", "piecewise", "chunk_settings"):
        values = [(r.get("backend_evidence") or {}).get(key) for r in rows]
        row[key] = values[0] if all(v == values[0] for v in values) else None
    return row, [r["peak_mib"] for r in rows]


async def collect(engine, folder, arm, plan, prompts, info, mark):
    cases, repeats = PLANS[plan]
    mark("inventory")
    first, peaks = await inventory(engine, arm, folder, "initial")
    info.update(
        runtime={
            k: first[k]
            for k in (
                "topology",
                "mode",
                "sizes",
                "async_scheduling",
                "async_depth",
                "max_len",
                "max_seqs",
                "budget",
                "chunked",
                "prefix",
                "kv_dtype",
                "quantization",
                "dtype",
                "attention",
            )
        },
        kv={k: first[k] for k in ("kv_blocks", "kv_tokens", "utilization")},
        runner=first["runner"],
        backbone=first["backbone"],
        ranks=8,
        peak_allocated_mib=peaks,
        cases={},
    )
    layouts = info.get("layouts")
    if layouts:
        from .phase3_worker import replay_delta, replay_keys, verified

        info["chunk_settings"] = first.get("chunk_settings")
        ranks = json.loads((folder / "initial-ranks.json").read_bytes())
        info["verified_graph_ranks"] = [r["rank"] for r in ranks if verified(r, layouts)]
        print("GRAPH_RANKS", info["verified_graph_ranks"], "AUTO_KV", info["kv"], flush=True)
    with (folder / "waves.jsonl").open("x") as log:
        for case in cases:
            metrics = []
            intervals = []
            hashes = []
            warnings = []
            for number in range(repeats + 1):
                label = case.key + ("-warmup" if number == 0 else f"-wave{number}")
                mark(label)
                async with asyncio.timeout(WAVE_TIMEOUT_S):
                    data = await wave(engine, case, prompts[case.width], number)
                log.write(json.dumps(data, allow_nan=False) + "\n")
                log.flush()
                unexpected = sum(
                    (case.ignore_eos and r["finish"] != "length")
                    or (r["finish"] == "length" and r["output"] != case.cap)
                    for r in data["requests"]
                )
                if unexpected:
                    warnings.append(f"wave{number}_unexpected_length={unexpected}")
                if number == 0:
                    before, _ = await inventory(engine, arm, folder, label)
                    continue
                intervals.append(data["intervals"])
                metrics.append(wave_metrics(data))
                hashes.append(work_hash(data))
            end, peaks = await inventory(engine, arm, folder, case.key + "-end")
            info["peak_allocated_mib"] = peaks
            result = aggregate(metrics, repeats)
            result["work_hashes"] = hashes
            result["intervals"] = stream_summary(intervals)
            if arm == "rlt_tp8":
                if before["replays"] is None or end["replays"] is None:
                    warnings.append("missing_or_inconsistent_replays")
                else:
                    delta = [end["replays"][s] - before["replays"][s] for s in STAGES]
                    result["replays"] = "/".join(str(n) for n in delta)
                    if min(delta) <= 0:
                        warnings.append("invalid_rlt_decode_counters")
            if layouts:
                for route, keys in replay_keys(layouts).items():
                    result[route] = replay_delta(before, end, route, keys)
                    if result[route] is None:
                        warnings.append(f"missing_or_inconsistent_{route}_counters")
            if warnings:
                result["warnings"] = warnings
                print("DIAGNOSTIC", case.key, *warnings, flush=True)
            info["cases"][case.key] = result
            mark(case.key + "-complete")


def check_plugin(arm):
    import torch
    from vllm import ModelRegistry
    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins

    if current_platform.device_type != "npu" or torch.npu.device_count() != 8:
        raise CheckFailed("need_eight_npus")
    load_general_plugins()
    if arm == "native_tp8":
        if "vllm_rlt" in sys.modules:
            raise CheckFailed("rlt_in_native")
        prefix = "vllm_ascend.models.glm54."
    else:
        import vllm_rlt

        if Path(vllm_rlt.__file__).resolve().parent != Path.cwd() / "vllm_rlt":
            raise CheckFailed("rlt_import_path")
        prefix = "vllm_rlt.models.glm_loop.npu_model"
    for arch in ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"):
        if not getattr(ModelRegistry.models.get(arch), "module_name", "").startswith(prefix):
            raise CheckFailed("wrong_model_registry")
    torch.set_num_threads(min(8, torch.get_num_threads()))


async def execute(folder, arm, plan, info, mark):
    mark("plugins")
    check_plugin(arm)
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.tokenizers import get_tokenizer
    from vllm.v1.engine.async_llm import AsyncLLM

    from . import plan as spec
    from . import profile_run

    os.chdir(folder)
    manifest = json.loads((folder.parents[1] / "manifest.json").read_bytes())
    config = spec.phase3_options()
    if manifest["options"] != config or manifest["product"] != spec.PRODUCT:
        raise CheckFailed("phase3_plan_changed")
    info["layouts"] = spec.phase3_layouts()
    info["piecewise_sizes"] = list(spec.PIECEWISE)
    info["scheduler_cls"] = config["scheduler_cls"]
    info.update(
        variant=spec.VARIANT, schedule_limit=spec.SCHEDULE_LIMIT, prefill_window=spec.PREFILL_WINDOW
    )
    mark("tokenize")
    model = os.environ["MODEL_DIR"]
    data = read_sharegpt(Path(os.environ["RLT_SHAREGPT_PATH"]), DIGEST)
    prompts, info["corpus"] = prepare(
        get_tokenizer(model, local_files_only=True), data, PLANS[plan][0]
    )
    reference = folder.parent / "inputs.json"
    if (arm, plan) != ("rlt_tp8", "full"):
        raise CheckFailed("phase3_rlt_only")
    write(reference, info["corpus"])
    write(folder / "options.json", config)
    mark("load")
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=model, **config))
    try:
        info["engine_loads"] = 1
        await collect(engine, folder, arm, plan, prompts, info, mark)
        # Persist every benchmark result before starting any profiler RPC. Even
        # a native crash in the profiler must not force another W run.
        write(folder / "benchmark.json", dict(info, status="PASS", phase="done"))
        print("BENCHMARK_SAVED", flush=True)
        mark("profile")
        await profile_run.after_benchmark(engine, folder, arm, prompts, info["corpus"])
    finally:
        engine.shutdown()


def main():
    folder = Path(os.environ["W_RUN"])
    arm = os.environ["W_ARM"]
    plan = os.environ["W_PLAN"]
    start = time.monotonic()
    info = dict(status="RUNNING", plan=plan, arm=arm)

    def save():
        info["elapsed_s"] = round(time.monotonic() - start, 3)
        write(folder / "progress.json", info)

    def mark(phase):
        info["phase"] = phase
        save()
        print("PHASE", phase, flush=True)
        if (folder.parents[1] / "STOP").is_file():
            raise Stopped()

    try:
        asyncio.run(execute(folder, arm, plan, info, mark))
    except Stopped:
        info.update(status="STOPPED")
        save()
        return 3
    except Exception as exc:
        traceback.print_exc()
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        info.update(
            status="FAIL",
            error_type=type(exc).__name__,
            location=f"{Path(frame.filename).name}:{frame.lineno}",
        )
        if isinstance(exc, CheckFailed):
            info["check"] = str(exc)[:180]
        save()
        return 1
    info.update(status="PASS", phase="done")
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
