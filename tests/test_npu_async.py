"""NPU event ownership and device-token lookahead preserve eager execution."""

import json
import os

import pytest
import torch

from tests.test_ascend import make_npu_model
from vllm_rlt import CacheConfig, ExecutionConfig, ExitConfig, SamplingParams, SchedulerConfig
from vllm_rlt.core.scheduler import ScheduledRequest, Scheduler, SchedulerOutput
from vllm_rlt.device import resolve_device
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.request import Request, RequestPhase


def test_fixed_depth_decode_keeps_each_loop_schedulable():
    scheduler = Scheduler(SchedulerConfig(), None, total_ut_steps=4, exit_mode="ouro_delayed")
    request = Request("a", [1], SamplingParams(min_loops=1, max_loops=4))
    request.phase = RequestPhase.RECURRENT
    scheduler.requests["a"] = request
    for depth in range(4):
        assert request.phase == RequestPhase.RECURRENT
        item = ScheduledRequest(request, depth=depth, phase=RequestPhase.RECURRENT)
        assert scheduler._planned_loop_count([item]) == 1
        scheduler.update_after_submission(SchedulerOutput(RequestPhase.RECURRENT, [item], 1))
        assert request.loops_done == depth + 1
    assert request.phase == RequestPhase.CODA


def make_engine(model, asynchronous, multi_stream):
    return StageEngine(
        model,
        attention_backend="ascend_eager",
        cache_config=CacheConfig(num_blocks=128, block_size=16, incremental_allocation=True),
        scheduler_config=SchedulerConfig(
            max_num_seqs=3, max_num_batched_tokens=128, prefill_chunk_size=128
        ),
        execution_config=ExecutionConfig(
            async_scheduling=asynchronous,
            multi_stream=multi_stream,
            static_buffers=False,
            pad_to_power_of_two=False,
            use_uva=False,
            cuda_graphs=False,
        ),
        exit_config=ExitConfig("ouro_delayed" if asynchronous else "ouro"),
    )


def drain(engine, step=None):
    step = engine.step if step is None else step
    got = {}
    for _ in range(300):
        for output in step():
            if output.finished:
                got[output.request_id] = (
                    output.token_ids,
                    output.exit_depths,
                    output.finish_reason,
                )
        if not engine.has_unfinished_requests():
            assert engine.cache_manager.num_used_blocks == 0
            return got
    pytest.fail("NPU async engine did not drain")


@pytest.mark.npu
@pytest.mark.parametrize("multi_stream", [False, True])
@torch.inference_mode()
def test_async_npu_matches_sync_without_device_barriers(monkeypatch, multi_stream):
    resolve_device("npu")
    torch.npu.set_device(0)
    model = make_npu_model(torch.device("npu:0"))
    prompts = [[3, 5, 7] * 7, [2, 11, 17], [13, 19] * 9]
    params = SamplingParams(max_tokens=4, min_loops=4, max_loops=4, ignore_eos=True)
    reference = None
    for asynchronous in (False, True):
        engine = make_engine(model, asynchronous, multi_stream)
        try:
            for repeat in range(2):
                for i, prompt in enumerate(prompts):
                    engine.add_request(str(i), prompt, params)
                with monkeypatch.context() as patch:

                    def forbidden(*args, **kwargs):
                        pytest.fail("submission called device-wide synchronize")

                    patch.setattr(torch.npu, "synchronize", forbidden)
                    actual = drain(engine)
                assert all(depths == [4] * 4 for _, depths, _ in actual.values())
                if reference is None:
                    reference = actual
                else:
                    assert actual == reference
        finally:
            engine.close()


@pytest.mark.npu
@torch.inference_mode()
def test_npu_delayed_delivery_consumes_device_token_before_host_result():
    resolve_device("npu")
    torch.npu.set_device(0)
    model = make_npu_model(torch.device("npu:0"))
    engine = make_engine(model, True, False)
    try:
        _check_delayed_delivery(engine, "npu")
    finally:
        engine.close()


@torch.inference_mode()
def test_delayed_delivery_per_loop_contract_on_cpu():
    from tests.test_async_pipeline import make_engine as make_cpu_engine

    engine = make_cpu_engine()
    try:
        _check_delayed_delivery(engine, "cpu")
    finally:
        engine.close()


def _check_delayed_delivery(engine, device_type):
    params = SamplingParams(max_tokens=3, min_loops=4, max_loops=4, ignore_eos=True)

    trace_path = os.getenv("RLT_PHASE2_DELAYED_TRACE")
    step_index = 0
    ticket = None

    def record(action, **details):
        if not trace_path:
            return
        batch = engine.last_schedule
        pending = engine._pending_coda
        current_event = ticket.event if ticket is not None else None
        state = dict(
            step=step_index,
            action=action,
            phase=batch.phase.value if batch is not None and batch.phase is not None else None,
            loop_count=batch.loop_count if batch is not None else None,
            loops_done=request.loops_done,
            generated_token_ids=list(request.generated_token_ids),
            pending_coda=len(pending),
            first_ticket_pending=any(t is ticket for t in pending),
            held_event_installed=current_event is held,
            event_ready=current_event.query() if current_event is not None else None,
            held_event_sync_attempts=held.sync_attempts,
            **details,
        )
        with open(trace_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(state) + "\n")

    class HeldEvent:
        sync_attempts = 0

        def query(self):
            return False

        def synchronize(self):
            self.sync_attempts += 1
            record("unexpected_host_wait")
            pytest.fail("host delivery was required before the next device input")

    def step():
        nonlocal step_index
        step_index += 1
        result = engine.step()
        record("step")
        return result

    held = HeldEvent()
    engine.add_request("a", [3, 7, 11], params)
    request = engine.scheduler.requests["a"]
    step()
    step()
    ticket = engine._pending_coda[0]
    real_event = ticket.event
    ticket.event = held
    try:
        record("hold_host_delivery")
        assert request.generated_token_ids == []
        step()
        assert engine.last_schedule.phase == RequestPhase.PRELUDE
        assert request.loops_done == 0 and request.generated_token_ids == []
        for depth in range(1, 5):
            step()
            assert engine.last_schedule.phase == RequestPhase.RECURRENT
            assert engine.last_schedule.loop_count == 1
            assert request.loops_done == depth
            assert request.generated_token_ids == []
        assert request.phase == RequestPhase.CODA
        assert ticket.device_values.device.type == device_type
    finally:
        ticket.event = real_event
        record("restore_host_delivery")
    tokens, depths, reason = drain(engine, step)["a"]
    record("finished", exit_depths=depths, finish_reason=reason)
    assert len(tokens) == 3 and reason == "length"
    assert depths == [4, 4, 4]


@pytest.mark.npu
@torch.inference_mode()
def test_npu_cancel_reuse_rejects_late_coda_and_eos_stops():
    resolve_device("npu")
    torch.npu.set_device(0)
    model = make_npu_model(torch.device("npu:0"))
    params = SamplingParams(max_tokens=3, min_loops=4, max_loops=4, ignore_eos=True)
    expected_engine = make_engine(model, False, False)
    expected_engine.add_request("cancel", [13, 17, 19], params)
    expected_engine.add_request("keep", [3, 7, 11], params)
    expected = drain(expected_engine)
    expected_engine.close()
    engine = make_engine(model, True, True)
    try:
        engine.add_request("cancel", [2, 5] * 9, params)
        engine.add_request("keep", [3, 7, 11], params)
        engine.step()
        engine.step()
        engine.abort_request("cancel")
        engine.add_request("cancel", [13, 17, 19], params)
        assert drain(engine) == expected
        eos = model.config.eos_token_id
        engine.model_runner.sampler.sample_batch = lambda logits, options, generators: (
            logits.new_full((len(options),), eos, dtype=torch.long)
        )
        engine.add_request("eos", [3, 7], SamplingParams(max_tokens=4, min_loops=4, max_loops=4))
        assert drain(engine)["eos"] == ([eos], [4], "stop")
    finally:
        engine.close()


@pytest.mark.npu
def test_npu_batched_greedy_preserves_ties_and_padding():
    from vllm_rlt.worker.ascend_model_runner import AscendSampler

    device = resolve_device("npu:0")
    logits = torch.zeros((3, 49152), dtype=torch.bfloat16)
    logits[0, 1] = 3
    logits[0, 40000] = 3
    logits[1, 0] = 4
    logits[1, -1] = 4
    logits[2, 0] = 9
    logits = logits.to(device)
    params = (SamplingParams(), SamplingParams())
    actual = AscendSampler().sample_batch(logits, params, (None, None))
    expected = torch.stack([row.argmax() for row in logits[:2]])
    assert actual.cpu().tolist() == [1, 0]
    assert torch.equal(actual, expected)


@pytest.mark.npu
@torch.inference_mode()
def test_npu_hidden_gather_keeps_cross_stream_sources_alive():
    from types import SimpleNamespace

    from vllm_rlt.worker.model_runner import ModelRunner

    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    producer = torch.npu.Stream(device=device)
    consumer = torch.npu.Stream(device=device)
    blocker = torch.npu.Stream(device=device)
    with torch.npu.stream(producer):
        source = torch.full((64,), 7.0, dtype=torch.bfloat16, device=device)
    producer.synchronize()
    with torch.npu.stream(consumer):
        warm = torch.stack([source])
    consumer.synchronize()
    del warm
    pointer = source.data_ptr()
    request = SimpleNamespace(request_id="a", hidden_state=source)
    batch = SimpleNamespace(spans=[SimpleNamespace(request=request)])
    matrix = torch.ones((16384, 16384), dtype=torch.bfloat16, device=device)
    product = torch.empty_like(matrix)
    blocker.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(blocker):
        for _ in range(4):
            torch.mm(matrix, matrix, out=product)
        gate = torch.npu.Event()
        gate.record(blocker)
    consumer.wait_event(gate)
    runner = SimpleNamespace(events={})
    try:
        with torch.npu.stream(consumer):
            ModelRunner._wait_for_requests(runner, batch, consumer)
            actual = ModelRunner._gather(runner, [request], None, 1)
        request.hidden_state = None
        del source
        poisoned = []
        with torch.npu.stream(producer):
            for _ in range(32):
                value = torch.empty((64,), dtype=torch.bfloat16, device=device)
                value.fill_(99.0)
                poisoned.append(value)
        assert not gate.query(), "consumer delay expired before the source reuse check"
        assert all(value.data_ptr() != pointer for value in poisoned)
        producer.synchronize()
        consumer.synchronize()
        assert actual.cpu().tolist() == [[7.0] * 64]
    finally:
        producer.synchronize()
        consumer.synchronize()
        blocker.synchronize()
