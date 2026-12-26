"""Isolated process for one M1 check. Use run_m1.sh, never an online endpoint."""

from __future__ import annotations

import faulthandler
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

from .device_guard import check_idle, check_visible
from .env_fingerprint import ARCHS, npu_snapshot
from .export_feedback import valid_banks
from .native_smoke import CheckFailed, token_hash, token_ids
from .one_pass_progress import atomic_json, driver_stacks
from .w_plan import W_JOBS, engine_limits
from .worker_probe import ANCHORS, INVENTORY_TIMEOUT_S, RANKS

RLT_MODULE = "vllm_rlt.models.glm_loop.npu_model"
MODULE = "experiments.glm54_ascend"
DEPTHS = ("two_pass", "one_pass")
DEPTH_JOBS = (*DEPTHS, "paired")
PREFILL_TOKENS = 128  # One KV page on the GLM W4A8 reference configuration.
PREFILL_BUCKETS = (64, 128, 256)
HYBRID_JOBS = {"dp4": 4, "dp2": 2}
RLT_GRAPHS = ("graph", "prefill", "buckets", "aclgraph", *HYBRID_JOBS)
GRAPH_JOBS = (*RLT_GRAPHS, *W_JOBS)
RLT_JOBS = ("rlt", "lifecycle", *RLT_GRAPHS, *(j for j in W_JOBS if j.startswith("rlt_")))
MONITORED_JOBS = (*DEPTH_JOBS, *GRAPH_JOBS)


def options(job: str, budget: int) -> dict:
    dp = W_JOBS.get(job, HYBRID_JOBS.get(job, 1))
    kwargs = dict(
        tensor_parallel_size=len(RANKS) // dp,
        data_parallel_size=dp,
        enable_expert_parallel=True,
        dtype="bfloat16",
        quantization="ascend",
        kv_cache_dtype="int8",
        block_size=128,
        gpu_memory_utilization=0.96,
        max_model_len=4096,
        max_num_batched_tokens=budget,
        max_num_seqs=4,
        enforce_eager=job not in GRAPH_JOBS,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        language_model_only=True,
        async_scheduling=job not in ("lifecycle", *GRAPH_JOBS),
        generation_config="vllm",
        seed=0,
        worker_extension_cls=f"{MODULE}.stage_probe.WorkerProbe",
    )
    if job in RLT_JOBS:
        kwargs["worker_cls"] = "vllm_rlt.worker.npu_worker.LoopNPUWorker"
        kwargs["scheduler_cls"] = (
            "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
            if job == "rlt"
            else "vllm_rlt.core.scheduler.LoopScheduler"
        )
    if job in W_JOBS:
        # Leave both block count and KV bytes to vLLM's memory profiler.
        kwargs.update(engine_limits(dp))
    else:
        # Keep the original small pool for reproducible correctness probes.
        kwargs["num_gpu_blocks_override"] = 128
        if job in GRAPH_JOBS:
            kwargs["compilation_config"] = dict(
                cudagraph_mode="FULL_DECODE_ONLY", decode_cudagraph_capture_request_sizes=[1, 2, 4]
            )
    if job in ("prefill", "aclgraph"):
        kwargs["additional_config"] = {"rlt_ascend_prefill_tokens": PREFILL_TOKENS}
    if job == "buckets":
        kwargs["additional_config"] = {"rlt_ascend_prefill_buckets": list(PREFILL_BUCKETS)}
    if job in HYBRID_JOBS or job in W_JOBS:
        kwargs.update(data_parallel_size_local=dp, distributed_executor_backend="mp")
    return kwargs


def report(run: Path, job: str, info: dict):
    atomic_json(run / f"{job}.json", info)


def check_plugin(job: str):
    from vllm import ModelRegistry
    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins

    if current_platform.device_type != "npu":
        raise CheckFailed("not_npu")
    import torch

    if getattr(torch, "npu").device_count() != len(RANKS):
        raise CheckFailed("need_eight_npus")
    load_general_plugins()
    if job == "native" or job in DEPTH_JOBS or (job in W_JOBS and job not in RLT_JOBS):
        if "vllm_rlt" in sys.modules or any(
            not getattr(ModelRegistry.models[name], "module_name", "").startswith(
                "vllm_ascend.models.glm54."
            )
            for name in ARCHS
        ):
            raise CheckFailed("not_native")
    else:
        from vllm_ascend.worker.worker import NPUWorker

        from vllm_rlt.models.glm_loop import npu_model
        from vllm_rlt.worker.npu_worker import LoopNPUWorker

        if (
            any(
                getattr(ModelRegistry.models[name], "module_name", "") != RLT_MODULE
                for name in ARCHS
            )
            or not issubclass(LoopNPUWorker, NPUWorker)
            or not npu_model.LoopGlmForCausalLM.rlt_loop_ops
        ):
            raise CheckFailed("rlt_registration")


def inventory(llm, run: Path, job: str, budget: int):
    records = llm.collective_rpc("glm54_inventory", timeout=INVENTORY_TIMEOUT_S)
    return verify_inventory(records, run, job, budget)


def verify_inventory(records: list[dict], run: Path, job: str, budget: int):
    (run / f"{job}-ranks.json").write_text(json.dumps(records))
    if sorted(r["rank"] for r in records) != RANKS:
        raise CheckFailed("missing_worker_inventory")
    config = options(job, budget)
    fixed_blocks = config.get("num_gpu_blocks_override")
    dp = config["data_parallel_size"]
    tp = config["tensor_parallel_size"]
    if dp > 1 and sorted(r["dp_tp"] for r in records) != [
        [d, t] for d in range(dp) for t in range(tp)
    ]:
        raise CheckFailed("missing_dp_tp_lane")
    rlt = job in RLT_JOBS
    for row in records:
        if (
            not valid_banks(row)
            or row["tp_ep_dp"] != [tp, len(RANKS), dp]
            or (fixed_blocks is not None and row["kv_blocks"] != fixed_blocks)
            or row["batch_budget"] != budget
            or row["async_scheduling"] != config["async_scheduling"]
            or not row["expert_parallel"]
            or row["disable_hma"] is not False
            or row["prefix_caching"]
            or not row["chunked_prefill"]
            or row["eager"] != config["enforce_eager"]
            or row["quantization"] != "ascend"
            or row["dtype"] != "torch.bfloat16"
            or row["anchor_tensors"] != [f"({budget}, 2048) torch.int32 npu"]
            or row["anchor_writers"] != list(ANCHORS)
            or row["distinct_storage"] != len(ANCHORS)
            or row["bad_alias_slots"]
            or not row["later_skip"]
            or not row["rope_cleared"]
            or row["rlt_imported"] != rlt
        ):
            raise CheckFailed(f"wrong_worker_config_rank_{row['rank']}")
        expected = RLT_MODULE + "." if rlt else "vllm_ascend.models.glm54."
        if not all(row[key].startswith(expected) for key in ("outer", "lm", "backbone")):
            raise CheckFailed(f"wrong_model_class_rank_{row['rank']}")
        if rlt and (
            not row["model_state"].endswith(".LoopGlmAscendModelState")
            or not row["runner"].endswith(".LoopNPUModelRunner")
        ):
            raise CheckFailed("missing_loop_model_state")
    verified = {
        k: records[0][k]
        for k in (
            "backbone",
            "runner",
            "model_state",
            "tp_ep_dp",
            "kv_blocks",
            "kv_dtype",
            "async_depth",
            "anchor_writers",
            "anchor_tensors",
        )
    }
    if len({row["kv_blocks"] for row in records}) > 1:
        # Independent DP replicas may differ. The W report lists each one.
        del verified["kv_blocks"]
    return verified


def fixed_prompt(tokenizer, n: int) -> list[int]:
    # Direct IDs keep both sides on exact lengths regardless of tokenization.
    ids = token_ids(
        tokenizer.encode("Loop 计算与注意力。The next integer is 42. ", add_special_tokens=False)
    )
    return (ids * (n // len(ids) + 1))[:n]


def run_cases(llm, run: Path, job: str, budget: int, info: dict) -> None:
    from vllm import SamplingParams

    from .check_glm54_stages import LENGTHS, compare_rank

    labels = ("native0", "native1", "native2") if job == "native" else ("rlt", "poison")
    params = SamplingParams(temperature=0, seed=0, max_tokens=2, ignore_eos=True)
    for n in LENGTHS:
        root = run / str(n)
        prompt = fixed_prompt(llm.get_tokenizer(), n)
        for label in labels:
            info["current"] = [label, n]
            report(run, job, info)
            dest = root / label
            dest.mkdir(parents=True)
            llm.collective_rpc("glm54_start", args=(label == "poison", n), timeout=120)
            (output,) = llm.generate({"prompt_token_ids": prompt}, params, use_tqdm=False)
            ranks = llm.collective_rpc("glm54_finish", args=(str(dest),), timeout=300)
            if sorted(ranks) != RANKS:
                raise CheckFailed("missing_stage_rank")
            (choice,) = output.outputs
            generated = token_ids(list(choice.token_ids))
            if (
                output.prompt_token_ids != prompt
                or len(generated) != 2
                or not output.finished
                or choice.finish_reason != "length"
            ):
                raise CheckFailed("invalid_generation")
            ids = {"input": token_hash(prompt), "output": token_hash(generated)}
            (dest / "tokens.json").write_text(json.dumps(ids))
            matches = ids == json.loads((root / "native0/tokens.json").read_text())
            info["matched_tokens"] = matches
            summary = info.setdefault("worst", {}).setdefault(
                "native_repeats" if job == "native" else label, {}
            )
            for rank in RANKS:
                try:
                    compare_rank(root, label, rank, n, budget, summary)
                except CheckFailed:
                    info["failed_rank"] = rank
                    raise
            if not matches:
                raise CheckFailed("greedy_or_prompt_mismatch")
            info.setdefault("checked", {}).setdefault(label, []).append(n)
    info.pop("current")


def run_job(run: Path, job: str, settings: dict, info: dict) -> None:
    check_idle(npu_snapshot(run, f"{job}-before"), exclusive=os.getenv("GLM54_EXCLUSIVE") == "1")
    check_visible(os.getenv("ASCEND_RT_VISIBLE_DEVICES", ""))
    check_plugin(job)
    if job == "L0":
        return
    if job == "L1":
        from vllm_rlt.models.glm_loop import npu_model

        from .toy import compare

        for groups, rows in ((1, 1), (7, 129)):
            compare(npu_model, device="npu", groups=groups, rows=rows, width=2048)
        info.update(synthetic_rows=[1, 129], anchors=[1, 7])
        return

    import torch
    from vllm import LLM

    torch.set_num_threads(min(8, torch.get_num_threads()))
    budget = settings["budget"]
    config = options(job, budget)
    if job in W_JOBS:
        import asyncio

        from .w_series import run_series

        asyncio.run(run_series(run, job, config, info))
        return
    if job in DEPTH_JOBS:
        from .probe_glm54_one_pass import preflight

        info["phase"] = "tokenizer"
        report(run, job, info)
        info["tokenizer"] = preflight(run, job, settings, config["max_model_len"])
    info["phase"] = "load"
    report(run, job, info)
    if job in HYBRID_JOBS:
        import asyncio

        from .hybrid import run_hybrid

        # LLM's offline frontend rejects internal DP. AsyncLLM runs the
        # same local engines and load balancer as serving, without HTTP.
        asyncio.run(run_hybrid(run, job, config, info))
        return
    llm = LLM(model=os.environ["MODEL_DIR"], **config)
    try:
        info["phase"] = "inventory"
        if job in MONITORED_JOBS:
            report(run, job, info)
        info["verified_8_ranks"] = inventory(llm, run, job, budget)
        info["phase"] = "execute"
        report(run, job, info)
        if job in ("native", "rlt"):
            run_cases(llm, run, job, budget, info)
        if job == "lifecycle":
            from .check_glm54_lifecycle import check_lifecycle

            check_lifecycle(llm, info)
        if job in ("graph", "aclgraph"):
            from .decode_graph import measure_graph

            measure_graph(llm, run, info, include_prefill=job == "aclgraph")
        elif job == "buckets":
            from .prefill_graph import measure_buckets

            measure_buckets(llm, run, info)
        elif job == "prefill":
            from .prefill_graph import measure_prefill

            measure_prefill(llm, run, info)
        elif job == "paired":
            from .probe_glm54_one_pass import measure_pair

            measure_pair(llm, run, info, settings)
        elif settings.get("diagnostic"):
            from .depth_diagnostic import diagnose

            diagnose(llm, run, info, settings)
        elif job in DEPTH_JOBS:
            from .probe_glm54_one_pass import measure

            measure(llm, run, job, info, settings)
        if job in MONITORED_JOBS:
            info["phase"] = "shutdown"
            report(run, job, info)
    finally:
        llm.llm_engine.engine_core.shutdown()


def main():
    run, job = Path(sys.argv[1]), sys.argv[2]
    settings = json.loads((run / "settings.json").read_text())
    info: dict = {"phase": "plugins", "status": "FAIL"}
    try:
        periodic = job in DEPTHS and not settings.get("diagnostic")
        if settings.get("diagnostic") or job == "paired":
            expected = "paired" if settings.get("direct") else "two_pass"
            if job != expected or not settings.get("exploratory"):
                raise CheckFailed("unexpected_diagnostic_job")
            plog = run / f"{job}-ascend"
            plog.mkdir(mode=0o700)
            os.environ["ASCEND_PROCESS_LOG_PATH"] = str(plog)
            info.update(fatal_handler=faulthandler.is_enabled(), periodic_stacks=False)
        with driver_stacks(run, job) if periodic else nullcontext():
            if job in MONITORED_JOBS:
                info["status"] = "RUNNING"
                report(run, job, info)
            run_job(run, job, settings, info)
        info.update(status="PASS", phase="done")
    except Exception as exc:
        info["error"] = str(exc) if isinstance(exc, CheckFailed) else type(exc).__name__
        raise
    finally:
        if info["status"] == "RUNNING":
            info["status"] = "FAIL"
        report(run, job, info)


if __name__ == "__main__":
    main()
