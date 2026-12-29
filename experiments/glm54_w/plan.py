"""PR1 full W plan. Only the candidate is loaded. Both references are local archives."""

from __future__ import annotations

import os
from dataclasses import dataclass

PRODUCT = "2bbb58310fc8a9d37903711d7f3384216979d20b"
CORE_TREE = "b16413570cb76ad9b03016a3108eb89e2dd3a9af"  # upstream df36e14
ARM = "rlt_tp8"
PAGE = 128
BUDGET = 2048
# Preserve P11's engine allocation ceiling on both machines.
VARIANT = os.environ.get("W_PHASE3_VARIANT", "A")
SCHEDULE_LIMIT = {"A": BUDGET, "D": 1536}[VARIANT]
PREFILL_WINDOW = 8192
PIECEWISE = (128, 256, 512, 1024) + ((SCHEDULE_LIMIT,) if VARIANT == "D" else ())
STAGE_IDS = (("prelude", 0), ("core", 0), ("core", 1), ("coda", 0))
WARMUPS = 8
CORPUS_SIZE = 256
DIGEST = "75c3b3c80cc9d37e550ffc7f0efe183f6c07a43128fb5a08b9a57889fb79667f"
SIZES = [1, 2, 4, 8, 16, 32]


@dataclass(frozen=True)
class Case:
    name: str
    width: int | None
    cap: int
    concurrency: int
    requests: int

    @property
    def key(self) -> str:
        return f"{self.name}-C{self.concurrency}-N{self.requests}"

    @property
    def ignore_eos(self) -> bool:
        return self.width is not None


REQUIRED = (
    Case("W1", 128, 128, 1, 8),
    Case("W1", 128, 128, 1, 64),
    Case("W2", 128, 128, 32, 64),
    Case("W3", 4096, 128, 1, 8),
    Case("W3", 4096, 128, 1, 64),
    Case("W3", 4096, 128, 4, 8),
    Case("W3", 4096, 128, 16, 32),
    Case("W4", 4096, 128, 32, 64),
    Case("W5", 1024, 512, 8, 32),
    Case("W5", 1024, 512, 8, 64),
    Case("W6", None, 512, 8, 64),
    Case("W6", None, 512, 8, CORPUS_SIZE),
    Case("W7", None, 512, 32, 64),
    Case("W7", None, 512, 32, CORPUS_SIZE),
)

MAX_MODEL_LEN = max((c.width or 0) + c.cap for c in REQUIRED)
PLANS = {"full": (REQUIRED, 3)}


def phase3_layouts():
    """One page per packed row on average. Leave two live tokens per other prompt."""
    singles = [(n, 1, 0) for n in (64, 128, 256, 512, 1024)]
    packed = [(n * PAGE, n, 0, min(2 * PAGE, n * PAGE - 2 * (n - 1))) for n in (2, 4, 8)]
    return sorted(singles + packed)


def layout_key(layout):
    tokens, requests, decodes = layout[:3]
    return f"prefill/{tokens}x{requests}d{decodes}"


def piecewise_key(width):
    return f"prefill/{width}xPW"


def phase3_options():
    """Run a single P11 configuration without capturing other arms."""
    layouts = phase3_layouts()
    return dict(
        tensor_parallel_size=8,
        data_parallel_size=1,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        async_scheduling=True,
        enforce_eager=False,
        quantization="ascend",
        dtype="bfloat16",
        kv_cache_dtype="int8",
        block_size=PAGE,
        gpu_memory_utilization=0.96,
        max_num_batched_tokens=BUDGET,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        language_model_only=True,
        generation_config="vllm",
        seed=0,
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY", decode_cudagraph_capture_request_sizes=SIZES.copy()
        ),
        max_num_seqs=max(SIZES),
        max_model_len=MAX_MODEL_LEN,
        worker_cls="vllm_rlt.worker.npu_worker.LoopNPUWorker",
        scheduler_cls=(
            "experiments.glm54_w.fixed_window.MidGraphScheduler"
            if VARIANT == "D"
            else "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
        ),
        worker_extension_cls="experiments.glm54_w.phase3_worker.Phase3Worker",
        additional_config={
            "rlt_ascend_prefill_buckets": [r[0] for r in layouts if r[1] == 1],
            "rlt_ascend_prefill_layouts": [list(r) for r in layouts if r[1] > 1],
            "rlt_ascend_prefill_row_padding": True,
            "rlt_ascend_piecewise_sizes": list(PIECEWISE),
        },
    )
