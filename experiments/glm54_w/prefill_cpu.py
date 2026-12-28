"""Run with pytest against the unpacked product and its vLLM dependency on CPU."""

from types import SimpleNamespace as NS

import pytest
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.platforms import current_platform
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm_rlt.worker.ascend_prefill import PrefillPlan, capture_plan

from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import measure
from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

pytest_plugins = ("tests.plugin.conftest",)


@pytest.mark.parametrize("topic", (*ap.V3, "phase3"))
def test_options(topic):
    opts = ap.phase3_options() if topic == "phase3" else ap.engine_options(topic, "resident")
    args = AsyncEngineArgs(model="unused", **opts)
    assert args.async_scheduling and args.tensor_parallel_size == 8
    assert args.gpu_memory_utilization == 0.96
    assert args.num_gpu_blocks_override is None and args.kv_cache_memory_bytes is None
    worker = "Phase3Worker" if topic == "phase3" else "MemoryWorker"
    assert resolve_obj_by_qualname(opts["worker_extension_cls"]).__name__ == worker
    assert args.max_num_batched_tokens == 2048
    assert resolve_obj_by_qualname(opts["scheduler_cls"]) is LoopAsyncScheduler


@pytest.mark.parametrize(
    "topic,key",
    [(t, k) for t in ap.V3 for k in ap.TOPICS[t].cases]
    + [("phase3", k) for k, target in ap.TARGETS.items() if target[1] != 16],
)
def test_stage_coverage(topic, key, scheduler_config_factory, monkeypatch):
    config, kv = scheduler_config_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=NS(
            model_type="glm_loop_text",
            loop_prelude_layers=26,
            loop_layers=28,
            loop_cycles=2,
            loop_coda_layers=24,
            loop_swa_window=128,
            index_topk=2048,
        ),
        async_scheduling=True,
        max_model_len=4224,
        max_num_batched_tokens=2048,
        max_num_seqs=32,
        num_kv_blocks=832,
        block_size=128,
    )
    config.scheduler_config.enable_chunked_prefill = True
    config.parallel_config.tensor_parallel_size = 8
    config.parallel_config.data_parallel_size = 1
    opts = ap.phase3_options() if topic == "phase3" else ap.engine_options(topic, "resident")
    config.additional_config = opts["additional_config"]
    monkeypatch.setattr(current_platform, "device_type", "npu")
    scheduler = LoopAsyncScheduler(config, kv, None, 128)
    assert scheduler._core_fcfs
    runner = NS(model_config=config.model_config, block_tables=NS(block_sizes=[128]))
    buckets, pages = capture_plan(config, runner)
    plan = PrefillPlan(buckets)
    if topic == "phase3":
        assert len(buckets) == 15
        assert all(b.requests < 16 for b in buckets)
    case = ap.CASES[key]
    prompts = ap.batch(case, {n: [[j] * n for j in range(64)] for n in (128, 1024, 4096)})
    target = ap.TARGETS[key]
    starters = case.requests - ap.followers(case)
    submitted, pending, hits = [], [], set()
    for _ in range(2000):
        while len(submitted) < case.requests and len(scheduler._request_states) < case.concurrency:
            i = len(submitted)
            if i >= starters and min(r.num_output_tokens for r in submitted[:starters]) < 4:
                break
            req = request(str(i), prompt=prompts[i], max_tokens=8)
            scheduler.add_request(req)
            submitted.append(req)
        if scheduler.has_requests() and scheduler.should_schedule() and len(pending) < 2:
            step = scheduler.schedule()
            pending.append(step)
            bucket, _ = plan.resolve(step.spans, pages)
            if bucket and (bucket.tokens, bucket.requests, bucket.decodes) == target:
                stage = step.op.value
                hits.add(stage + str(step.spans[0].depth) if stage == "core" else stage)
        if pending and (
            len(pending) == 2 or not scheduler.should_schedule() or not pending[0].spans
        ):
            complete(scheduler, pending.pop(0))
        if len(submitted) == case.requests and not pending and not scheduler.has_requests():
            break
    assert len(submitted) == case.requests and all(r.num_output_tokens == 8 for r in submitted)
    # Async lookahead can schedule the new prompt alone at Prelude, then
    # coalesce it with ongoing streams in both Core passes and Coda.
    expected = measure.STAGES[1:] if ap.followers(case) else measure.STAGES
    assert set(expected) <= hits, (key, hits)
