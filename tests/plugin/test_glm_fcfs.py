"""Use the actual scheduler, async receipts and KV reservations on CPU."""

from types import SimpleNamespace as NS

import pytest

from tests.plugin._scheduler_helpers import PRE, aborted, complete, request, seed
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.models.glm_loop.fcfs import GlmFcfsScheduler, mixed_prefill_limit


@pytest.fixture
def make(scheduler_config_factory):
    def build(cls=GlmFcfsScheduler, **kwargs):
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
            max_model_len=128,
            max_num_batched_tokens=16,
            max_num_seqs=8,
            num_kv_blocks=128,
            **kwargs,
        )
        config.scheduler_config.enable_chunked_prefill = True
        config.parallel_config.data_parallel_size = 1
        config.parallel_config.tensor_parallel_size = 8
        return cls(config, kv, None, 4)

    return build


@pytest.mark.parametrize(
    ("budget", "cycles", "block", "limit"),
    [(2048, 2, 128, 1024), (2000, 2, 128, 896), (2048, 3, 128, 640), (4, 2, 4, 4), (3, 2, 4, 3)],
)
def test_whole_page_mixed_capacity(budget, cycles, block, limit):
    assert mixed_prefill_limit(budget, cycles, block) == limit


def test_opt_in_preserves_shared_scheduler(make):
    with pytest.raises(ValueError, match="async FCFS"):
        make(policy="priority")
    before = make(LoopAsyncScheduler)
    scheduler = make()
    assert scheduler.layout.prefer_running_core and scheduler._core_fcfs
    assert not before._core_fcfs and not make(LoopAsyncScheduler).layout.prefer_running_core
    assert scheduler._prefill_capacity() == before._prefill_capacity()
    assert scheduler.mixed_budget_hits == 0
    assert scheduler.prefill_chunk_size == before.prefill_chunk_size == 16


def test_mixed_budget_keeps_decode_and_never_resizes_existing_spans(make):
    scheduler = make()
    seed(scheduler, "stream", PRE, decode=True, max_tokens=12)
    scheduler.add_request(request("prompt", prompt=[1] * 37))
    first = scheduler.schedule()
    assert [(s.request_id, s.token_count) for s in first.spans] == [("stream", 1), ("prompt", 8)]
    assert scheduler._prefill_capacity() == 8
    assert scheduler.mixed_budget_hits > 0
    scheduler.finish_requests(["stream"], aborted())
    complete(scheduler, first)
    # The abort removes pressure but must not resize an admitted 8-token span.
    hits = scheduler.mixed_budget_hits
    assert scheduler._prefill_capacity() > 8
    assert scheduler.mixed_budget_hits == hits
    prompt = [(first.op, s.token_start, s.token_count) for s in first.spans if s.prefill]
    for _ in range(80):
        if not scheduler.has_requests():
            break
        output = scheduler.schedule()
        prompt.extend(
            (output.op, s.token_start, s.token_count)
            for s in output.spans
            if s.request_id == "prompt" and s.prefill
        )
        complete(scheduler, output)
    assert not scheduler.has_requests()
    chunks = [(start, width) for op, start, width in prompt if op == PRE]
    assert chunks[0] == (0, 8) and (8, 16) in chunks
    assert sum(n for _, n in chunks) == 37
    assert [n for _, start, n in prompt if start == 0] == [8] * 4


def test_cold_start_and_user_threshold_survive(make):
    for kwargs, expected in [({}, 16), ({"long_prefill_token_threshold": 6}, 6)]:
        scheduler = make(**kwargs)
        scheduler.add_request(request("a", prompt=[1] * 40))
        first = scheduler.schedule()
        assert first.spans[0].token_count == expected
        complete(scheduler, first)
        # No emitted token yet. Respect the base prefill window.
        assert (
            scheduler._prefill_capacity() == super(GlmFcfsScheduler, scheduler)._prefill_capacity()
        )


def test_two_inflight_receipts_and_continuous_refill(make):
    scheduler = make()
    waiting = list(range(14))
    pending = []
    finished = []
    inputs = {}
    for _ in range(500):
        while waiting and len(scheduler._request_states) < 4:
            i = waiting.pop(0)
            req = request(str(i), prompt=[i + 1] * (5 + i % 4 * 9), max_tokens=5)
            scheduler.add_request(req)
            inputs[req.request_id] = req
        if scheduler.has_requests() and scheduler.should_schedule() and len(pending) < 2:
            pending.append(scheduler.schedule())
        if pending and (
            len(pending) == 2 or not scheduler.should_schedule() or not pending[0].spans
        ):
            complete(scheduler, pending.pop(0))
            finished = [r.request_id for r in inputs.values() if r.is_finished()]
        if not waiting and not scheduler.has_requests() and not pending:
            break
    assert len(finished) == len(inputs) == 14
    assert all(r.num_output_tokens == 5 for r in inputs.values())
    assert not scheduler._submissions_by_output_id and not scheduler._request_states
