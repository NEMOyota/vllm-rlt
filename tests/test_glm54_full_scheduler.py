"""Exercise the exact Phase 3 scheduler class with vLLM on CPU."""

from types import SimpleNamespace as NS

import pytest
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.platforms import current_platform
from vllm.utils.import_utils import resolve_obj_by_qualname

from experiments.glm54_w import plan
from tests.plugin._scheduler_helpers import complete, request

pytest_plugins = ("tests.plugin.conftest",)


@pytest.mark.parametrize("rows,width", [(1, 4096), (16, 128), (16, 4096), (32, 4096)])
def test_full_scheduler(rows, width, scheduler_config_factory, monkeypatch, tmp_path):
    args = AsyncEngineArgs(model=str(tmp_path), **plan.phase3_options())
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
        async_scheduling=args.async_scheduling,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        num_kv_blocks=832,
        block_size=args.block_size,
    )
    config.scheduler_config.enable_chunked_prefill = True
    config.parallel_config.tensor_parallel_size = args.tensor_parallel_size
    config.parallel_config.data_parallel_size = args.data_parallel_size
    config.additional_config = args.additional_config
    monkeypatch.setattr(current_platform, "device_type", "npu")
    scheduler_cls = resolve_obj_by_qualname(args.scheduler_cls)
    scheduler = scheduler_cls(config, kv, None, args.block_size)
    assert scheduler._core_fcfs and scheduler.prefill_window == 8192
    assert scheduler.max_num_batched_tokens == 2048
    assert scheduler.max_num_scheduled_tokens == scheduler.prefill_chunk_size == plan.SCHEDULE_LIMIT
    items = [request(str(i), prompt=[1] * width, max_tokens=3) for i in range(rows)]
    for item in items:
        scheduler.add_request(item)
    pending, chunks = [], []
    for _ in range(4000):
        if scheduler.has_requests() and scheduler.should_schedule() and len(pending) < 2:
            step = scheduler.schedule()
            assert step.total_num_scheduled_tokens <= plan.SCHEDULE_LIMIT
            pending.append(step)
            if step.spans and step.op.value == "prelude":
                chunks.append(sum(s.token_count for s in step.spans if s.prefill))
        if pending and (
            len(pending) == 2 or not scheduler.should_schedule() or not pending[0].spans
        ):
            complete(scheduler, pending.pop(0))
        if not pending and not scheduler.has_requests():
            break
    assert all(r.num_output_tokens == 3 for r in items)
    assert sum(chunks) == width * rows
    assert max(chunks) == plan.SCHEDULE_LIMIT
    if rows == 1:
        assert [n for n in chunks if n] == (
            [1536, 1536, 1024] if plan.VARIANT == "D" else [2048, 2048]
        )
