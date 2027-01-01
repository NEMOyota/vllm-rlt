"""Offline DP traffic with per-worker graph and topology evidence. No HTTP frontend."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

from .node import MODEL, ROOT, RPC, save

TP, DP = 8, 2
SIZES = (1, 2, 4, 8, 16, 32)
STAGES = ("prelude", "core0", "core1", "coda")
SOLO = 8
CHUNK = 2048
# Request tuples are (DP rank, input tokens, new tokens).
CASES = (
    ("solo", 0, [(0, 25, SOLO)]),
    ("balanced", None, [(0, 128, SOLO), (1, 128, SOLO)]),
    ("skew", None, [(0, 127, 5), (0, 128, 7), (0, 129, 9), (1, 33, 12)]),
    ("tail", None, [(0, 25, SOLO), (1, CHUNK + 1, 5)]),
    ("reverse", 1, [(1, 25, SOLO)]),
    ("repeat", 0, [(0, 25, SOLO)]),
)


def options(head, node, *, arm="C"):
    """One configuration for smoke and snapshot. Never import the plugin in Native."""
    config = dict(
        model=str(MODEL),
        worker_extension_cls="experiments.glm54_hybrid.engine.Probe",
        tensor_parallel_size=TP,
        data_parallel_size=DP,
        data_parallel_size_local=1,
        data_parallel_address=head,
        data_parallel_rpc_port=RPC,
        enable_expert_parallel=True,
        data_parallel_backend="mp",
        distributed_executor_backend="mp",
        async_scheduling=True,
        enforce_eager=False,
        quantization="ascend",
        dtype="bfloat16",
        kv_cache_dtype="int8",
        block_size=128,
        gpu_memory_utilization=0.96,
        max_num_batched_tokens=CHUNK,
        max_num_seqs=max(SIZES),
        max_model_len=4224,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        language_model_only=True,
        generation_config="vllm",
        seed=0,
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY", decode_cudagraph_capture_request_sizes=list(SIZES)
        ),
    )
    if arm != "N":
        from vllm_rlt.config import ASYNC_LOOP_SCHEDULER, NPU_LOOP_WORKER

        config.update(worker_cls=NPU_LOOP_WORKER, scheduler_cls=ASYNC_LOOP_SCHEDULER)
    if arm == "B":
        config.update(data_parallel_size=1)
        for name in ("data_parallel_address", "data_parallel_rpc_port", "data_parallel_size_local"):
            del config[name]
    elif node:
        # Setting this even to zero on the leader opts into external load balancing.
        config["data_parallel_start_rank"] = node
    return config


class TailProbe:
    """Observe live Prelude spans without reading tensors or changing dispatch."""

    def __init__(self):
        self.seen = self.graphed = 0

    def __call__(self, _model, _inputs):
        from vllm_rlt.worker.loop_execution import loop_execution

        step = loop_execution.get()
        if step is None or step.op.value != "prelude" or step.is_dp_dummy:
            return
        for span in step.ordered_spans:
            if span.prefill and span.token_start == CHUNK and span.token_count == 1:
                self.seen += 1
                self.graphed += getattr(step.cudagraph_mode_override, "name", None) in (
                    "FULL",
                    "PIECEWISE",
                )


class Probe:
    def pr3_snapshot(self):
        import torch
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        from vllm_rlt.worker.parallel_graph import LoopDPCudaGraphProxy

        runner = self.model_runner
        manager = runner._loop_cudagraph_manager
        cfg = self.vllm_config
        cache = runner.kv_cache_config
        tokens, _ = get_kv_cache_capacity(cfg, cache)
        tp, dp, ep = get_tp_group(), get_dp_group(), get_ep_group()
        outer = runner.get_model()
        model = getattr(outer, "language_model", outer).model
        if (
            not Path(sys.modules[type(model).__module__].__file__)
            .resolve()
            .is_relative_to(ROOT / "vllm_rlt")
        ):
            raise RuntimeError("wrong model source")
        if not hasattr(self, "_p17_tail"):
            self._p17_tail = TailProbe()
            model.register_forward_pre_hook(self._p17_tail)
        counts = {stage: [0, 0, 0] for stage in STAGES}
        for (op, depth, _), entry in manager.stage_graphs.items():
            key = f"core{depth}" if op.value == "core" else op.value
            counts[key][0] += entry.replays
            counts[key][1] += entry.dummy_replays
            counts[key][2] += entry.live_rows
        return dict(
            rank=ep.rank_in_group,
            dp=dp.rank_in_group,
            tp=tp.rank_in_group,
            topology=[tp.world_size, dp.world_size, ep.world_size],
            node=int(os.environ["PR3_NODE"]),
            worker=type(self).__name__,
            runner=type(runner).__name__,
            state=type(runner.model_state).__name__,
            backbone=type(model).__name__,
            proxy=isinstance(runner.cudagraph_manager, LoopDPCudaGraphProxy),
            mode=manager.mode.name,
            sizes=sorted(manager.full_decode_sizes),
            graphs=len(manager.stage_graphs),
            async_scheduling=cfg.scheduler_config.async_scheduling,
            kv_blocks=cache.num_blocks,
            kv_tokens=tokens,
            kv_dtype=cfg.cache_config.cache_dtype,
            utilization=cfg.cache_config.gpu_memory_utilization,
            automatic=cfg.cache_config.num_gpu_blocks_override is None
            and getattr(cfg.cache_config, "kv_cache_memory_bytes", None) is None,
            peak_mib=int(torch.npu.max_memory_allocated() // 2**20),
            counts=counts,
            tail_seen=self._p17_tail.seen,
            tail_graphed=self._p17_tail.graphed,
        )


def validate(rows):
    if sorted(r["rank"] for r in rows) != list(range(TP * DP)) or {
        (r["dp"], r["tp"]) for r in rows
    } != {(d, t) for d in range(DP) for t in range(TP)}:
        raise RuntimeError("incomplete EP or TP/DP inventory")
    expected = dict(
        topology=[TP, DP, TP * DP],
        worker="LoopNPUWorker",
        runner="LoopNPUModelRunner",
        state="LoopGlmAscendModelState",
        backbone="LoopGlmModel",
        proxy=True,
        mode="FULL_DECODE_ONLY",
        sizes=list(SIZES),
        graphs=len(STAGES) * len(SIZES),
        async_scheduling=True,
        kv_dtype="int8",
        utilization=0.96,
        automatic=True,
    )
    for row in rows:
        bad = [key for key, value in expected.items() if row[key] != value]
        if bad or row["node"] != row["dp"] or row["kv_blocks"] <= 0:
            raise RuntimeError(f"worker {row['rank']} invalid fields={bad} or placement/KV")


async def snapshot(engine, name):
    replies = await engine.engine_core.call_utility_all_async(
        "collective_rpc", "pr3_snapshot", 120, (), {}
    )
    rows = sorted((r for replica in replies for r in replica), key=lambda r: r["rank"])
    save(f"{name}.json", rows)
    validate(rows)
    return rows


def deltas(before, after, active):
    """Counts are [all replays, idle replays, live rows] per stage and TP lane."""
    lanes = {}
    issues = []
    for old, new in zip(before, after, strict=True):
        rank, dp = new["rank"], new["dp"]
        if (old["rank"], old["dp"], old["tp"]) != (rank, dp, new["tp"]):
            raise RuntimeError("rank mapping changed")
        counts = {
            s: [a - b for a, b in zip(new["counts"][s], old["counts"][s], strict=True)]
            for s in STAGES
        }
        if counts != lanes.setdefault(dp, counts):
            issues.append(f"tp_disagreement_{rank}")
        if active is not None:
            n = SOLO - 1
            expected = (
                [[n, 0, n]] * 4
                if dp == active
                else [[n, n, 0], [0, 0, 0], [2 * n, 2 * n, 0], [n, n, 0]]
            )
            if list(counts.values()) != expected:
                issues.append(f"solo_replays_{rank}")
    # Core depth is local, while each EP participant must execute the same
    # number of physical Core forwards, including idle joins.
    physical = {
        (c["prelude"][0], c["core0"][0] + c["core1"][0], c["coda"][0]) for c in lanes.values()
    }
    if len(physical) != 1:
        issues.append("ep_replay_disagreement")
    if active is None and any(not c["coda"][2] for c in lanes.values()):
        issues.append("no_live_decode_on_replica")
    return dict(by_dp=lanes, issues=issues)


async def generate(engine, request, dp, length, budget):
    from vllm import SamplingParams

    seed = engine.get_tokenizer().encode(
        "Explain why ice floats on water. ", add_special_tokens=False
    )
    seed = getattr(seed, "ids", seed)
    ids = (list(seed) * (length // len(seed) + 1))[:length]
    params = SamplingParams(temperature=0, seed=0, ignore_eos=True, max_tokens=budget)
    start = time.monotonic()
    first_ms = None
    async for out in engine.generate(
        {"prompt_token_ids": ids}, params, request_id=request, data_parallel_rank=dp
    ):
        if first_ms is None and out.outputs and len(out.outputs[0].token_ids):
            first_ms = round((time.monotonic() - start) * 1000, 2)
        if out.finished:
            result = list(out.outputs[0].token_ids)
            if len(result) != budget:
                raise RuntimeError(f"incomplete generation: {request}")
            return dict(
                dp=dp,
                prompt=length,
                tokens=len(result),
                first_ms=first_ms,
                elapsed_ms=round((time.monotonic() - start) * 1000, 2),
                digest=hashlib.sha256(json.dumps(result).encode()).hexdigest(),
            )
    raise RuntimeError(f"missing final response: {request}")


async def measure(config):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    report = dict(status="INCOMPLETE", revision=os.environ["PR3_SHA"], cases={})
    start = time.monotonic()
    save("feedback.json", report)
    save("progress.json", {"phase": "load"})

    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**config))
    try:
        save("progress.json", {"phase": "inventory"})
        old = await snapshot(engine, "initial")
        report.update(
            load_s=round(time.monotonic() - start, 2),
            ranks=len(old),
            kv_dtype=old[0]["kv_dtype"],
            utilization=old[0]["utilization"],
            automatic=old[0]["automatic"],
            topology=old[0]["topology"],
            graphs_per_rank=old[0]["graphs"],
            kv_blocks=[r["kv_blocks"] for r in old],
            kv_tokens=[r["kv_tokens"] for r in old],
        )
        save("feedback.json", report)
        for name, active, requests in CASES:
            save("progress.json", {"phase": "measure", "case": name})
            print("BEGIN", name, flush=True)
            outputs = await asyncio.gather(
                *(generate(engine, f"{name}-{i}", *req) for i, req in enumerate(requests))
            )
            new = await snapshot(engine, name)
            case = dict(outputs=outputs, **deltas(old, new, active))
            if name == "tail":
                observed = [
                    b["rank"]
                    for a, b in zip(old, new, strict=True)
                    if b["tail_seen"] - a["tail_seen"] == 1
                ]
                case["tail_ranks"] = observed
                if observed != [r["rank"] for r in new if r["dp"] == 1]:
                    case["issues"].append("tail_not_observed_on_dp1")
                if any(
                    a["tail_graphed"] != b["tail_graphed"] for a, b in zip(old, new, strict=True)
                ):
                    case["issues"].append("prefill_tail_used_graph")
            report["cases"][name] = case
            old = new
            save("feedback.json", report)
            print("END", name, "issues", case["issues"], flush=True)

        def digest(name, index=0):
            return report["cases"][name]["outputs"][index]["digest"]

        # Greedy drift is diagnostic. Always finish the remaining cases.
        report["same_solo_output"] = digest("solo") == digest("reverse")
        report["same_dp0_repeat"] = digest("solo") == digest("repeat")
        report["same_balanced"] = digest("balanced") == digest("balanced", 1)
        report["peak_allocated_mib"] = [r["peak_mib"] for r in old]
        report["status"] = (
            "REVIEW" if any(c["issues"] for c in report["cases"].values()) else "COLLECTED"
        )
    finally:
        try:
            save("feedback.json", report)
            save("progress.json", {"phase": "shutdown", "completed": len(report["cases"])})
        finally:
            engine.shutdown()
        save("progress.json", {"phase": "closed", "completed": len(report["cases"])})
    print("HYBRID=" + report["status"], "RANKS=16 SESSION_LOADS=1")


def serve_peer(config, node):
    from vllm.entrypoints.cli.serve import run_headless

    save("progress.json", {"phase": "headless", "node": node})
    run_headless(
        Namespace(
            **config,
            api_server_count=0,
            reasoning_parser_plugin=None,
            headless_client_handshake_address=None,
        )
    )


def main(head, node):
    os.environ["PR3_NODE"] = str(node)
    config = options(head, node)
    if node:
        serve_peer(config, node)
    else:
        asyncio.run(measure(config))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
