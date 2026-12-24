"""Borrow only the latest single-group FULL decode frame from MRv2."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("vllm")

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution


@pytest.fixture
def continuation():
    return make_continuation(tp=2, coordinated=True)


def make_continuation(*, tp, coordinated, dp=1, width=4):
    r = _make_runner()
    r._loop_states = {}
    r._draft_states = {}
    r._trace_steps = r._prefill_pipeline = r._coda_tail_moe = False
    r._pending_loop_output = None
    r.model = SimpleNamespace(rlt_loop_ops=True)
    r.model_state = SimpleNamespace(supports_direct_core_replay=True)
    r.observability_config = SimpleNamespace(cudagraph_metrics=False)
    r.ubatch_runner = r.aux_output_connector = None
    r.kv_connector, r.ec_connector = NO_OP_KV_CONNECTOR, NO_OP_EC_CONNECTOR
    r.uses_inputs_embeds = r.use_aux_hidden_state_outputs = False
    r.req_states = SimpleNamespace(req_id_to_index={"a": 1, "b": 0}, num_computed_tokens_np=[21, 9])
    r.parallel_config = SimpleNamespace(
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        distributed_executor_backend="uni" if tp == 1 else "mp",
    )
    r.vllm_config = SimpleNamespace(parallel_config=r.parallel_config)
    graphs = r._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.full_decode_sizes = (1, width)
    builder = r._loop_input_builder
    builder.tp_graph_padding = coordinated
    builder.configure_core_replay(r)
    batch = builder.prepared_batch = PreparedBatch(
        row_keys=(("a", 1, 9, 1, False), ("b", 0, 21, 1, False)),
        descriptor=BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 2, 1),
        input_batch=SimpleNamespace(req_ids=["a", "b"], num_tokens_after_padding=width),
        attn_metadata={},
        packed_state=Mock(),
        decode_slots_prepared=True,
    )
    r.execute_model_state = SimpleNamespace(
        input_batch=batch.input_batch,
        attn_metadata=batch.attn_metadata,
        slot_mappings_by_layer={},
        aux_hidden_states=None,
        ec_connector_output=None,
        dp_sync_state=None,
        num_spec_tokens_to_schedule=0,
    )
    spans = LoopSpan("a", 9, 1, 0), LoopSpan("b", 21, 1, 0)
    out = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    reqs = out.scheduled_cached_reqs
    reqs.req_ids = ["a", "b"]
    reqs.num_computed_tokens = [9, 21]
    reqs.new_block_ids = [None, None]
    publish_frame(r, spans)
    return r, out, LoopExecution(out.op, spans, {}, {}, graphs)


def publish_frame(r, spans, *, single_group=True, force_uniform=False):
    builder = r._loop_input_builder
    previous = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, r._loop_cudagraph_manager)
    previous.prepared_batch = batch = builder.prepared_batch
    if force_uniform:
        # A uniform local batch alone cannot authorize cross-rank reuse.
        previous.is_uniform_decode = True
    else:
        state = SimpleNamespace(num_tokens=len(spans), has_prefill=False)
        batch.descriptor = builder._pad_graph_inputs(
            r, previous, state, batch.descriptor, batch.row_keys
        )
    builder.update_replay_frame(r, previous, single_group=single_group, forward_args=((), {}))


def bind(r, out, step):
    r._update_loop_requests(out)
    return r._loop_input_builder.try_bind_core_replay(
        r, step, out, single_group=True, forward_args=((), {})
    )


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("width", [2, 4])
def test_native_dispatch_reuses_full_frame_without_executor_permission(tp, width):
    r, out, step = make_continuation(tp=tp, coordinated=tp > 1, width=width)
    batch = r._loop_input_builder.prepared_batch
    assert batch.descriptor.num_tokens == width
    assert batch.replay_frame is not None
    r._submit_forward = Mock()
    r._replay_core = Mock()
    for depth in range(2):
        out.spans = tuple(replace(s, depth=depth) for s in step.spans)
        assert r.execute_model(out, None) is None
        assert r.sample_tokens(None).req_ids == ["a", "b"]
        bound = r._replay_core.call_args.args[0]
        assert bound.prepared_batch is batch
        assert bound.ordered_spans == out.spans
        assert bound.cudagraph_mode_override is CUDAGraphMode.FULL
        assert bound.num_tokens_after_padding == (width if width > 2 else None)
    assert r._replay_core.call_count == 2
    r._submit_forward.assert_not_called()


def assert_miss(r, output, step):
    assert not bind(r, output, step)
    assert step.prepared_batch is None and step.ordered_spans == ()
    batch = r._loop_input_builder.prepared_batch
    assert batch is None or batch.replay_frame is None


@pytest.mark.parametrize(
    "tp,dp,coordinated", [(1, 2, False), (2, 2, True), (2, 1, False), (4, 1, False)]
)
def test_local_full_hit_cannot_authorize_replay(tp, dp, coordinated):
    r, out, step = make_continuation(tp=tp, dp=dp, coordinated=coordinated, width=2)
    batch = r._loop_input_builder.prepared_batch
    assert batch.replay_frame is None
    publish_frame(r, step.spans, force_uniform=True)
    assert batch.replay_frame is None
    assert_miss(r, out, step)
    assert not r._loop_input_builder._supports_core_replay


@pytest.mark.parametrize("change", ["dp", "lost_coordination"])
def test_topology_change_rejects_saved_and_new_frames(continuation, change):
    r, out, step = continuation
    builder = r._loop_input_builder
    assert builder.prepared_batch.replay_frame is not None
    if change == "dp":
        r.parallel_config.data_parallel_size = 2
    else:
        builder.tp_graph_padding = False
    assert_miss(r, out, step)
    publish_frame(r, step.spans, force_uniform=True)
    assert builder.prepared_batch.replay_frame is None

    # Restoring eligibility must not resurrect a frame after a miss.
    r.parallel_config.data_parallel_size = 1
    builder.tp_graph_padding = True
    assert_miss(r, out, step)
    publish_frame(r, step.spans)
    assert bind(r, out, step)


@pytest.mark.parametrize(
    "field,value",
    [
        ("scheduled_new_reqs", [object()]),
        ("finished_req_ids", {"other"}),
        ("preempted_req_ids", {"a"}),
        ("discarded_states", {"a": (9,)}),
        ("kv_cache_block_copies", [object()]),
        ("new_block_ids_to_zero", [18]),
    ],
)
def test_request_and_kv_deltas_unpack_once(continuation, field, value):
    r, out, step = continuation
    state = r._loop_input_builder.prepared_batch.packed_state
    setattr(out, field, value)
    assert_miss(r, out, step)
    r._update_loop_requests(out)
    state.unpack.assert_called_once_with()
    assert r._loop_input_builder.prepared_batch is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("free_encoder_mm_hashes", ["image"]),
        ("scheduled_encoder_inputs", {"a": [0]}),
        ("encoder_input_updates", {"a": {0: None}}),
        ("pending_structured_output_tokens", True),
        ("scheduled_spec_decode_tokens", {"a": [21]}),
        ("op", None),
        ("num_scheduled_tokens", {"a": 2, "b": 1}),
        ("num_scheduled_tokens", {"b": 1, "a": 1}),
    ],
)
def test_step_updates_cannot_bypass_mrv2(continuation, field, value):
    r, out, step = continuation
    setattr(out, field, value)
    assert_miss(r, out, step)


@pytest.mark.parametrize(
    "field,value",
    [
        ("new_token_ids", [[17], [18]]),
        ("new_block_ids", [([1],), None]),
        ("new_block_ids", [None]),
        ("num_computed_tokens", [10, 21]),
        ("num_computed_tokens", [9]),
        ("req_ids", ["b", "a"]),
    ],
)
def test_cached_requests_match_the_frame(continuation, field, value):
    r, out, step = continuation
    setattr(out.scheduled_cached_reqs, field, value)
    assert_miss(r, out, step)


@pytest.mark.parametrize(
    "changes",
    [
        {"sample": True},
        {"prefill": True},
        {"depth": 1},
        {"last_core": True},
        {"token_start": 11},
        {"token_count": 2},
        {"exit_threshold": 0.5},
        {"draft_coda": True},
        {"propose_draft": True},
        {"block_start": 0},
        {"input_token": 0},
    ],
)
def test_only_direct_single_token_decode_can_continue(continuation, changes):
    r, out, step = continuation
    step.spans = replace(step.spans[0], **changes), step.spans[1]
    assert_miss(r, out, step)


@pytest.mark.parametrize(
    "field,value",
    [
        ("op", LoopOp.CODA),
        ("op", LoopOp.PRELUDE),
        ("explicit_positions", True),
        ("packed_core", True),
        ("merged_core", True),
        ("compact_core", True),
        ("cudagraph_manager", None),
    ],
)
def test_non_core_or_non_direct_group(continuation, field, value):
    r, out, step = continuation
    setattr(step, field, value)
    assert_miss(r, out, step)


@pytest.mark.parametrize(
    "change",
    [
        "slot",
        "row",
        "cpu",
        "width",
        "mode",
        "metadata",
        "mapping",
        "metadata-replaced",
        "input-width",
        "eager",
        "unpacked",
    ],
)
def test_frame_still_matches_mrv2(continuation, change):
    r, out, step = continuation
    batch = r._loop_input_builder.prepared_batch
    if change == "slot":
        r.req_states.req_id_to_index["a"] = 0
    elif change == "row":
        step.spans = step.spans[::-1]
    elif change == "cpu":
        r.req_states.num_computed_tokens_np[1] += 1
    elif change == "width":
        step.cudagraph_manager.full_decode_sizes = (2,)
    elif change == "mode":
        step.cudagraph_manager.mode = CUDAGraphMode.PIECEWISE
    elif change == "metadata":
        batch.attn_metadata = None
    elif change == "mapping":
        batch.replay_frame = None
    elif change == "metadata-replaced":
        batch.attn_metadata = {}
    elif change == "input-width":
        batch.input_batch.num_tokens_after_padding = 2
    elif change == "eager":
        batch.descriptor = replace(batch.descriptor, cg_mode=CUDAGraphMode.NONE)
    elif change == "unpacked":
        batch.unpack_state()
    assert_miss(r, out, step)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_state", object()),
        ("model_state", SimpleNamespace(supports_direct_core_replay=False)),
        ("ubatch_runner", object()),
        ("uses_inputs_embeds", True),
        ("use_aux_hidden_state_outputs", True),
        ("aux_output_connector", object()),
        ("kv_connector", object()),
        ("ec_connector", object()),
        ("observability_config", SimpleNamespace(cudagraph_metrics=True)),
    ],
)
def test_static_incompatibility_prevents_publication(continuation, field, value):
    r, out, step = continuation
    setattr(r, field, value)
    r._loop_input_builder.configure_core_replay(r)
    publish_frame(r, step.spans)
    assert r._loop_input_builder.prepared_batch.replay_frame is None
    assert not bind(r, out, step)


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_batch", object()),
        ("attn_metadata", {}),
        ("slot_mappings_by_layer", None),
        ("aux_hidden_states", []),
        ("ec_connector_output", object()),
        ("dp_sync_state", object()),
        ("num_spec_tokens_to_schedule", 1),
    ],
)
def test_mrv2_side_effects_discard_the_previous_frame(continuation, field, value):
    r, out, step = continuation
    setattr(r.execute_model_state, field, value)
    publish_frame(r, step.spans)
    assert r._loop_input_builder.prepared_batch.replay_frame is None
    assert not bind(r, out, step)


def test_split_dispatch_cannot_borrow_or_publish(continuation):
    r, out, step = continuation
    r._submit_forward = Mock(return_value=None)
    r._replay_core = Mock()
    out.spans = step.spans[0], replace(step.spans[1], depth=1)
    assert r.execute_model(out) is None
    assert r._submit_forward.call_count == 2
    r._replay_core.assert_not_called()
    publish_frame(r, step.spans, single_group=False)
    assert r._loop_input_builder.prepared_batch.replay_frame is None


@pytest.mark.parametrize("args,kwargs", [((object(),), {}), ((), {"is_profile": True})])
def test_extra_forward_arguments_require_mrv2(continuation, args, kwargs):
    r, out, step = continuation
    r._submit_forward = Mock(return_value="mrv2")
    r._replay_core = Mock()
    assert r._execute_loop_group(step, out, args, kwargs, single_group=True) == "mrv2"
    r._replay_core.assert_not_called()
    assert r._loop_input_builder.prepared_batch.replay_frame is None


def test_failed_continuation_must_stop_the_rank(continuation):
    r, out, step = continuation
    r._submit_forward = Mock()
    r._replay_core = Mock(side_effect=RuntimeError("lost graph"))
    with pytest.raises(SystemExit, match="TP graph replay failed.*lost graph"):
        r._execute_loop_group(step, out, (None,), {}, single_group=True)
    r._submit_forward.assert_not_called()
    assert loop_execution.get() is None
