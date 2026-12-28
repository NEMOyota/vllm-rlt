"""Offline checks for the bounded FULL prefill dispatch and rebinding contract."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.config import LoopRuntimeConfig, PrefillCapacity
from vllm_rlt.core.loop_types import LoopOp, LoopSpan


def test_capacities_select_auto_and_preserve_existing_launch_files():
    parse = LoopRuntimeConfig.from_additional_config
    assert parse({}) == parse({"rlt_prefill_backend": "piecewise"})
    assert not parse({}).prefill_capacities
    sizes = {"rlt_prefill_capacities": [[128, 2], [64, 1]]}
    assert parse(sizes).prefill_capacities == (PrefillCapacity(64, 1), PrefillCapacity(128, 2))
    assert parse(sizes) == parse({"rlt_prefill_backend": "auto", **sizes})


@pytest.mark.parametrize(
    "conf",
    [
        {"rlt_prefill_backend": "auto"},
        {"rlt_prefill_backend": "piecewise", "rlt_prefill_capacities": [[128, 2]]},
        {"rlt_prefill_backend": "full"},
        {"rlt_prefill_capacities": []},
        {"rlt_prefill_capacities": [[128, 0]]},
        {"rlt_prefill_backend": "auto", "rlt_prefill_capacities": [[128, 2], [128, 1]]},
        {"rlt_prefill_backend": "auto", "rlt_prefill_capacities": [[2, 3]]},
        {"rlt_prefill_backend": "auto", "rlt_prefill_capacities": [[128, True]]},
        {
            "rlt_prefill_backend": "auto",
            "rlt_prefill_capacities": [[128, 2]],
            "rlt_captured_prefill_capacities": [[1, 128]],
        },
    ],
)
def test_bad_capacity_config(conf):
    with pytest.raises(ValueError):
        LoopRuntimeConfig.from_additional_config(conf)


def _split_config(pieces):
    return SimpleNamespace(
        additional_config={
            "rlt_prefill_capacities": [[64, 1], [128, 2], [192, 2], [256, 2]],
        },
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2, 4],
            prefill_cudagraph_capture_token_sizes=pieces,
            max_cudagraph_capture_size=512,
            max_decode_cudagraph_capture_tokens=128,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=512),
        model_config=SimpleNamespace(max_model_len=512),
    )


@pytest.mark.parametrize("pieces", [(64, 192, 520), ()])
def test_split_capacity_requires_compatible_fallback(monkeypatch, pieces):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    monkeypatch.setattr(torch.cuda, "Stream", object)
    with pytest.raises(ValueError, match="Incompatible capacity"):
        LoopCudaGraphManager(_split_config(pieces), CUDAGraphMode.FULL_AND_PIECEWISE)


def test_auto_vote_rejects_different_piecewise_grids(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import parallel_graph as pg
    from vllm_rlt.worker.prefill import PrefillPolicy

    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        vllm_config=SimpleNamespace(kv_transfer_config=None),
        device="cpu",
    )
    monkeypatch.setattr(pg, "_tp_graph_error", lambda _: None)
    monkeypatch.setattr(pg, "get_tp_group", lambda: SimpleNamespace(cpu_group="cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 6))

    def gather(votes, local, group):
        assert local.piecewise_sizes == (64, 136, 264)
        votes[:] = [local, replace(local, piecewise_sizes=(64, 128, 256))]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="rank 1 differs from rank 0"):
        provider = SimpleNamespace(policy=PrefillPolicy(), validate=lambda *_: ())
        pg.validate_capacity_prefill(
            runner,
            SimpleNamespace(supports_piecewise=True, capacity_prefill=lambda: provider),
            (PrefillCapacity(128, 2), PrefillCapacity(256, 2)),
            piecewise_sizes=(64, 136, 264),
        )


def test_opt_in_prefill_preserves_default_and_invalidates_profile_plans(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = _split_config((64, 136, 192, 264))
    mode = CUDAGraphMode.FULL_AND_PIECEWISE
    manager = LoopCudaGraphManager(config, mode)
    assert not manager.captured_prefill_capacities
    manager.prefill_plans[PrefillCapacity(64, 1)] = object()
    manager.prefill_provider = object()
    manager.captured_prefill_capacities = manager.requested_prefill_capacities
    manager.discard_profile_captures()
    assert not manager.prefill_plans
    assert manager.prefill_provider is None and not manager.captured_prefill_capacities
    with pytest.raises(ValueError, match="Incompatible capacity"):
        LoopCudaGraphManager(config, CUDAGraphMode.PIECEWISE)
    config.additional_config["rlt_self_speculation"] = True
    with pytest.raises(ValueError, match="Incompatible capacity"):
        LoopCudaGraphManager(config, mode)
    config.additional_config = {}
    assert not LoopCudaGraphManager(config, mode).requested_prefill_capacities


def test_prefill_policy_has_no_model_or_tensor_dependency():
    from vllm_rlt.worker.prefill import PrefillPolicy

    small, large = PrefillCapacity(64, 1), PrefillCapacity(128, 3)

    def choose(tokens, requests, piecewise=None, ratio=2):
        return PrefillPolicy(ratio).select(
            (small, large), tokens=tokens, requests=requests, piecewise_size=piecewise
        )

    assert choose(32, 1) == small
    assert choose(31, 1) is None
    assert choose(31, 1, ratio=3) == small
    assert choose(64, 2) == large
    assert choose(100, 3, 128) == large
    assert choose(100, 3, 112) is None
    assert choose(100, 4) is None
    with pytest.raises(ValueError, match="max_padding_ratio"):
        PrefillPolicy(0)
    with pytest.raises(ValueError, match="prefer_smaller_piecewise"):
        PrefillPolicy(prefer_smaller_piecewise=1)


def _native_prefill_runner(config):
    """Use MRv2's real input buffers, Ouro adapter and FlashAttention metadata on CPU."""
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionBackend,
        FlashAttentionMetadataBuilder,
    )
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.models.ouro.model import _OuroModelState

    runner = _make_runner()
    runner.device = torch.device("cpu")
    runner.parallel_config = config.parallel_config = SimpleNamespace(
        tensor_parallel_size=2,
        data_parallel_size=1,
        world_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=False,
    )
    config.lora_config = config.kv_transfer_config = config.speculative_config = None
    runner.vllm_config = config
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = runner.fast_prefill = None
    runner._decode_pipeline = False
    runner.dcp_size = 1
    runner.model_state = object.__new__(_OuroModelState)
    runner.model_state.model_config = config.model_config
    runner.model_state.mm_prefix_ranges = None
    # Only this test opts in. Production Ouro doesn't advertise TP graph padding.
    runner.model_state.supports_tp_graph_padding = lambda _: True
    runner.input_buffers = InputBuffers(3, 65, runner.device)
    tables = (torch.zeros((3, 4), dtype=torch.int32),)
    slots = torch.zeros((1, 65), dtype=torch.int64)
    runner.block_tables = SimpleNamespace(
        input_block_tables=tables,
        slot_mappings=slots,
        cp_size=1,
        get_dummy_block_tables=lambda n: tables,
        get_dummy_slot_mappings=lambda n: slots,
    )
    runner._base_prepare_attn = lambda _: (tables, slots)
    # Skip CUDA-specific initialization and scheduling, keeping the real builder.
    fa = object.__new__(FlashAttentionMetadataBuilder)
    fa.aot_schedule = fa.use_full_cuda_graph = False
    fa.aot_sliding_window = fa.rswa_window = None
    fa.dcp_world_size = 1
    fa.model_config = config.model_config
    group = AttentionGroup(FlashAttentionBackend, ["att"], object(), 0, metadata_builders=[fa])
    runner.attn_groups = [[group]]
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[group])
    return runner


def test_another_model_can_capture_and_bind_nonuniform_resumed_prefill(monkeypatch):
    """Exercise startup validation, capture, input preparation and native metadata reuse."""
    from contextlib import nullcontext

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import cuda_graph as cg
    from vllm_rlt.worker import parallel_graph as pg
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
    from vllm_rlt.worker.prefill import PrefillPolicy

    calls = []
    bucket = PrefillCapacity(65, 3)
    mode = CUDAGraphMode.FULL
    config = _split_config((64, 136))
    config.additional_config = {"rlt_prefill_capacities": [[65, 3]]}
    runner = _native_prefill_runner(config)

    class Plan:
        def __init__(self, metadata):
            self.metadata = metadata

        def persistent_storage(self):
            return set()

        def capture_scope(self, model):
            calls.append("capture")
            return nullcontext()

        def bind(self, batch, tables, slots, groups, cache, *, build):
            assert groups is runner.attn_groups and cache is runner.kv_cache_config
            calls.append("bind")
            return build()

    class Provider:
        policy = PrefillPolicy(max_padding_ratio=3, prefer_smaller_piecewise=False)

        def validate(self, runner, capacities):
            assert capacities == (bucket,)
            calls.append("validate")
            return ()

        def supports_batch(self, spans):
            return True

        def create_plan(self, runner, capacity, metadata):
            assert capacity == bucket
            assert metadata["att"].query_start_loc.tolist() == [0, 21, 43, 65]
            assert metadata["att"].max_query_len == bucket.tokens
            return Plan(metadata)

    class Capture(cg.LoopGraphCapture):
        def capacity_prefill(self):
            return Provider()

    def model(**kwargs):
        step = loop_execution.get()
        assert step.prefill_capacity == bucket
        assert step.cudagraph_mode_override is mode
        assert [s.token_count for s in step.spans] == [21, 22, 22]
        calls.append(step.op)

    def gather(votes, local, group):
        assert local.policy == Provider.policy
        votes[:] = [local, local]

    monkeypatch.setattr(torch.cuda, "Stream", object)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 6))
    monkeypatch.setattr(pg, "get_tp_group", lambda: SimpleNamespace(cpu_group="cpu"))
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(cg, "set_forward_context", lambda *_a, **_kw: nullcontext())
    assert cg.LoopGraphCapture().capacity_prefill() is None
    graphs = cg.LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    runner.model = model
    runner.get_model = lambda: model
    runner._loop_cudagraph_manager = graphs
    capture = Capture()
    graphs.prefill_provider = pg.validate_capacity_prefill(
        runner, capture, graphs.requested_prefill_capacities, graphs.prefill_sizes
    )
    assert graphs._warm_shape(
        runner, capture, LoopLayout(1, False, False, False), 3, 65, True, (1,), capacity=bucket
    )
    assert calls == ["validate", "capture", LoopOp.CORE]
    graphs.captured_prefill_capacities = graphs.requested_prefill_capacities
    graphs.piecewise_sizes = graphs.prefill_sizes
    # The default policy rejects 65 for 30 tokens and prefers PIECEWISE 64.
    assert graphs.select_prefill((LoopSpan("a", 7, 30, 0, prefill=True),), 30) == bucket
    assert graphs.select_prefill((LoopSpan("a", 7, 21, 0, prefill=True),), 21) is None
    builder = runner._loop_input_builder
    builder.tp_graph_padding = True
    # Resumed, uneven queries with a larger live maximum than any dummy row.
    batch = InputBatch.make_dummy(3, 65, runner.input_buffers)
    batch.num_tokens = 51
    batch.num_scheduled_tokens[:] = [8, 11, 32]
    batch.query_start_loc_np[:] = [0, 8, 19, 51]
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.num_computed_tokens_np[:] = 7
    batch.seq_lens.copy_(torch.from_numpy(batch.num_scheduled_tokens) + 7)
    batch.seq_lens_cpu_upper_bound.copy_(batch.seq_lens)
    batch.is_prefilling_np[:] = True
    batch.has_prefill = True
    runner.req_states = SimpleNamespace(num_computed_tokens_np=batch.num_computed_tokens_np)
    runner._base_prepare_inputs = lambda *_: batch
    state = SimpleNamespace(
        num_tokens=batch.num_tokens,
        has_prefill=True,
        req_ids=batch.req_ids,
        num_scheduled_tokens=batch.num_scheduled_tokens,
        idx_mapping_np=batch.idx_mapping_np,
        is_prefilling_np=batch.is_prefilling_np,
        num_draft_tokens_np=None,
    )
    spans = tuple(
        LoopSpan(key, 7, int(n), 0, prefill=True)
        for key, n in zip(batch.req_ids, batch.num_scheduled_tokens, strict=True)
    )
    step = LoopExecution(LoopOp.PRELUDE, spans[::-1], {}, {}, graphs)
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, batch.num_tokens, None)
    # TP chooses a shared capacity before MRv2 resolves this rank's rows.
    for field, value in (
        ("has_prefill", False),
        ("is_prefilling_np", [True, False, True]),
        ("num_scheduled_tokens", [7, 12, 32]),
    ):
        bad = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, graphs)
        local = SimpleNamespace(**{**vars(state), field: value})
        with pytest.raises(SystemExit, match="incompatible local rows"):
            builder._prepare_input_layout(runner, bad, local, desc, 0)
        assert bad.prefill_capacity == bucket
    token = loop_execution.set(step)
    try:
        assert batch.max_query_len is None
        assert builder.prepare_inputs(runner, None, state, desc, 0) is batch
        assert step.prefill_capacity == bucket and step.ordered_spans == spans
        tables, slots = builder.prepare_attn(runner, batch)

        def bind():
            return runner.model_state.prepare_attn(
                batch, desc.cg_mode, tables, slots, runner.attn_groups, runner.kv_cache_config
            )

        metadata = bind()
        assert metadata is bind() and metadata is not graphs.prefill_plans[bucket].metadata
        assert calls == ["validate", "capture", LoopOp.CORE, "bind"]
        assert metadata["att"].num_actual_tokens == bucket.tokens
        assert metadata["att"].max_query_len == bucket.tokens
        assert metadata["att"].query_start_loc.tolist() == [0, 8, 19, 51]
        assert metadata["att"].seq_lens.tolist() == [15, 18, 39]
        # Recapturing the same capacity still changes the owning plan.
        step.prepared_batch.graph_cache = object()
        graphs.prefill_plans[bucket] = Plan(graphs.prefill_plans[bucket].metadata)
        assert bind() is not metadata and calls.count("bind") == 2
        assert step.prepared_batch.graph_cache is None
        step.prepared_batch.attn_inputs = (tables, slots.clone())
        with pytest.raises(SystemExit, match="frame"):
            bind()
        step.prepared_batch.attn_inputs = (tables, slots)
        graphs.discard_profile_captures()
        with pytest.raises(SystemExit, match="Missing prefill plan"):
            bind()
    finally:
        loop_execution.reset(token)
