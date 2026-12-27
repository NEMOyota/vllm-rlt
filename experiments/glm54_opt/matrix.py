"""Points, explicit control settings and pinned branch test selection."""

from __future__ import annotations

from dataclasses import dataclass

GLM = "tests/plugin/test_glm_loop_ascend.py"
ROOT = "tests/plugin/"
DEFAULT_SIZES = (1, 2, 4, 8, 16, 32)
TENSOR_ONLY = {"anchors", "cdb", "pd"}
CONTROLS = {"prefill", "continuation", "hidden", "prefix", "chunk", "moe", "kv"}
CONFIG = {
    "prefill": {"rlt_ascend_prefill_buckets": [64, 128, 256]},
    "continuation": {
        "rlt_ascend_prefill_tokens": 2048,
        "rlt_ascend_prefill_chunks": [[2048, 2048]],
    },
    "hidden": {"rlt_ascend_link_stages": True},
    "prefix": {"rlt_ascend_prefix_caching": True},
    "moe": {"multistream_overlap_shared_expert": True},
    "draft": {"rlt_ascend_probe_depths": True},
    "depth": {"rlt_ascend_probe_depths": True},
}
SCHEDULERS = {
    "chunk": "chunk_scheduler.GlmChunkScheduler",
    "kv": "kv_admission.GlmKvAdmissionScheduler",
    "draft": "probe_scheduler.GlmProbeScheduler",
    "depth": "probe_scheduler.GlmProbeScheduler",
}
TESTS = {
    "prepared": [ROOT + "test_cuda_graph_metadata.py", "-k", "mixed_batch or prepared_hit"],
    "anchors": [GLM, "-k", "retained or poison or eviction"],
    "prefill": [GLM, "-k", "prefill"],
    "decode": [ROOT + "test_decode_buckets.py", GLM, "-k", "bucket or graph_stage_replay"],
    "continuation": [GLM, "-k", "prefill or chunk or continuation"],
    "chunk": [ROOT + "test_glm_chunks.py"],
    "hidden": [GLM, "-k", "linked or link_guard or graph_stage_replay"],
    "prefix": [ROOT + "test_glm_prefix.py", GLM, "-k", "prefix or cache_commit or cancel_before"],
    "cdb": [ROOT + "test_glm_core_pair.py"],
    "moe": [ROOT + "test_glm_moe_overlap.py", GLM, "-k", "overlap or stream"],
    "kv": [
        ROOT + "test_glm_kv_admission.py",
        ROOT + "test_ascend_adaptation.py",
        "-k",
        "admission or headroom",
    ],
    "draft": [
        ROOT + "test_glm_draft.py",
        ROOT + "test_glm_probes.py",
        GLM,
        "-k",
        "glm_draft or glm_probes or probe or shallow",
    ],
    "depth": [ROOT + "test_glm_dynamic_depth.py", ROOT + "test_glm_probes.py"],
    "pd": [ROOT + "test_glm_pd_transfer.py"],
}


def tensor_command(topic: str, npu: bool) -> list[str]:
    device = "npu:0" if npu else "cpu"
    if topic == "pd":
        return [
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={8 if npu else 2}",
            "--module",
            "benchmarks.glm_pd_transfer",
            "--backend",
            "hccl" if npu else "gloo",
        ]
    module = {"anchors": "glm_anchor_reuse", "cdb": "glm_core_pair"}[topic]
    return ["-m", "benchmarks." + module, "--device", device]


def engine_options(topic: str, *, control=False, sizes=DEFAULT_SIZES, headroom_mib=0) -> dict:
    if topic not in TESTS or topic in TENSOR_ONLY or (control and topic not in CONTROLS):
        raise ValueError("No such engine arm")
    if not sizes or min(sizes) < 1 or tuple(sizes) != tuple(sorted(set(sizes))) or sizes[-1] != 32:
        raise ValueError("Use ascending unique decode capacities ending at 32")
    if tuple(sizes) != DEFAULT_SIZES and topic != "decode":
        raise ValueError("Only the decode arm accepts custom graph sizes")
    if headroom_mib < 0 or (headroom_mib and (control or topic != "kv")):
        raise ValueError("Headroom applies only to the active KV arm")
    additional = {} if control else CONFIG.get(topic, {}).copy()
    if headroom_mib:
        additional["rlt_ascend_kv_headroom_bytes"] = headroom_mib * 1024**2
    options = dict(
        tensor_parallel_size=8,
        data_parallel_size=1,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        async_scheduling=True,
        enforce_eager=False,
        quantization="ascend",
        dtype="bfloat16",
        kv_cache_dtype="int8",
        block_size=128,
        gpu_memory_utilization=0.96,
        max_num_batched_tokens=2048,
        enable_chunked_prefill=True,
        enable_prefix_caching=topic == "prefix" and not control,
        language_model_only=True,
        generation_config="vllm",
        seed=0,
        max_num_seqs=32,
        max_model_len=4224,
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY", decode_cudagraph_capture_request_sizes=list(sizes)
        ),
        additional_config=additional,
        worker_cls="vllm_rlt.worker.npu_worker.LoopNPUWorker",
        worker_extension_cls="glm54_opt.worker.OptWorker",
        scheduler_cls="vllm_rlt.core.async_scheduler.LoopAsyncScheduler",
    )
    if topic in SCHEDULERS and not control:
        options["scheduler_cls"] = "vllm_rlt.models.glm_loop." + SCHEDULERS[topic]
    if topic == "kv":
        options["scheduler_reserve_full_isl"] = True
    return options


@dataclass(frozen=True)
class Point:
    name: str
    lengths: tuple[int, ...]
    output: int
    salt: str | None = None
    suffix: int = 0


def points(topic: str) -> list[Point]:
    if topic == "prefix":
        return [
            Point("cold", (385,), 8, "same"),
            Point("warm", (385,), 8, "same", 1),
            Point("isolated", (385,), 8, "other", 1),
            Point("repeat", (385,), 8, "same"),
        ]
    if topic in ("prefill", "continuation"):
        lengths = (
            [25, 64, 65, 127, 128, 129, 255, 256, 257, 25]
            if topic == "prefill"
            else [2047, 2048, 2049, 4095, 4096, 4097, 4096]
        )
        return [Point(f"q{n}-{i}", (n,), 2) for i, n in enumerate(lengths)]
    if topic == "kv":
        return [Point("long8", (4096,) * 8, 16), Point("long32", (4096,) * 32, 16)]
    if topic == "chunk":
        return [
            Point("mixed", (128,) * 8 + (4096,) * 4, 32),
            Point("interleaved", (64, 4096, 128, 2048) * 4, 32),
        ]
    if topic in ("draft", "depth"):
        return []
    widths = [1, 3, 5, 7, 13, 17, 29, 32, 1] if topic == "decode" else [1, 3, 8, 32, 1]
    return [Point(f"c{c}-{i}", (128,) * c, 16) for i, c in enumerate(widths)]


def prompt(length: int, lane: int = 0, suffix: int = 0) -> list[int]:
    """Stable text-token probes, independent of tokenizer and private corpora."""
    ids = [256 + (i * 17 + lane * 113) % 3000 for i in range(length)]
    ids[-1] += suffix
    return ids
