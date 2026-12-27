"""CPU contracts for the Ascend GLM adapter. No torch-npu or CUDA GLM imports."""

from __future__ import annotations

import importlib
import sys
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from tests.reference import glm54_ascend as toy
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution


def rope(positions, frequency, axes, dtype):
    if positions.dim() == 1:
        positions = positions.expand(3, -1)
    angle = positions[axes].T.float() * frequency
    return angle.cos().to(dtype), angle.sin().to(dtype)


class Native(torch.nn.Module):
    """Whole-forward reference independent of span storage and RLT slot resolution."""

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is not None:
            raise ValueError("native intermediate")
        h = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        for i in self.attention_impls:
            i.position_rope = rope(positions, self.rope_frequency, self.rope_axes, h.dtype)
        p = positions[0] if positions.ndim == 2 else positions
        layout = self.loop_layout
        try:
            h = self._finish_region(*self._run_layers(p, h, None, 0, layout.start), len(p))
            begin = layout.start
            for gate in self.damp_gates:
                end = begin + layout.loop_layers
                region = self._run_layers(p, h.clone(), None, begin, end)
                h = gate(h, self._finish_region(*region, len(p)))
                begin = end
            out, res = self._run_layers(p, h, None, begin, self.end_layer)
            return self._finish_region(self.norm(out, res)[0], None, len(p))
        finally:
            for i in self.attention_impls:
                i.position_rope = None


class NativeState:
    def prepare_inputs_embeds(self, *args):
        return args

    def dummy_inputs_embeds(self, rows):
        return rows

    def prepare_attn(self, batch, mode, tables, mappings, groups, config, **kwargs):
        return {"mode": mode, **kwargs}


@pytest.fixture
def adapter(monkeypatch):
    import vllm_rlt.models.glm_loop as package

    modules = {
        "ascend_config": NS(
            get_ascend_config=lambda: NS(sparse_kv_offload_config=NS(enabled=False))
        ),
        "models.glm54.model": NS(Glm54Model=Native, Glm54ForCausalLM=Native),
        "models.glm54.loop": NS(interleaved_rope=rope),
        "models.glm54.multimodal": NS(Glm54ForConditionalGeneration=Native),
        "worker.v2.model_states.default": NS(AscendModelState=NativeState),
    }
    for name, stub in modules.items():
        monkeypatch.setitem(sys.modules, "vllm_ascend." + name, stub)
    monkeypatch.setitem(sys.modules, "vllm.models.glm_loop.nvidia.model", None)
    # Restore both the package attributes and module cache after each test.
    for name in ("npu_model", "npu_model_state"):
        path = package.__name__ + "." + name
        monkeypatch.setattr(package, name, None, raising=False)
        monkeypatch.setitem(sys.modules, path, None)
        sys.modules.pop(path)
    return importlib.import_module(package.__name__ + ".npu_model")


@pytest.mark.parametrize("device", ["npu", "cuda", None])
def test_platform_specific_lazy_registration(monkeypatch, device):
    import vllm.platforms
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.plugin import register_glm_models

    registry = {}
    monkeypatch.setattr(vllm.platforms, "current_platform", NS(device_type=device))
    monkeypatch.setattr(ModelRegistry, "register_model", registry.__setitem__)
    for _ in range(2):
        registry["GlmLoopForCausalLM"] = "native"
        register_glm_models()
        target = "npu_model" if device == "npu" else "model"
        assert registry == {
            f"GlmLoopFor{suffix}": f"vllm_rlt.models.glm_loop.{target}:LoopGlmFor{suffix}"
            for suffix in ("CausalLM", "ConditionalGeneration")
        }


@pytest.mark.parametrize(("groups", "rows"), [(1, 1), (3, 7), (7, 5)])
def test_four_stage_parity_even_with_identical_prepared_batch(adapter, groups, rows):
    toy.compare(adapter, groups=groups, rows=rows)


def test_native_delegation_and_nested_model_state(adapter, monkeypatch):
    model = toy.build(adapter)
    model.vllm_config.model_config.enforce_eager = False
    ids, positions, embeds = torch.arange(3), torch.arange(3), torch.zeros((3, 4))
    with pytest.raises(ValueError, match="native intermediate"):
        model(ids, positions, object())
    native = Mock(return_value=object())
    monkeypatch.setattr(Native, "forward", native)
    assert model(None, positions, inputs_embeds=embeds) is native.return_value
    native.assert_called_once_with(None, positions, None, embeds)
    assert model._rlt is None
    lm = adapter.LoopGlmForCausalLM()
    lm.model = model
    outer = adapter.LoopGlmForConditionalGeneration()
    outer.language_model = lm
    outer.multimodal_config = NS(language_model_only=False)
    assert lm.model_cls is adapter.LoopGlmModel
    for wrapper in (lm, outer):
        assert wrapper.get_model_state_cls() is adapter.LoopGlmAscendModelState
        assert wrapper.rlt_loop_ops
        assert wrapper(ids, positions, extra=True) is native.return_value
    with pytest.raises(ValueError, match="language-model-only"):
        outer.validate_rlt_runtime()
    outer.multimodal_config.language_model_only = True
    with pytest.raises(ValueError, match="enforce-eager"):
        outer.validate_rlt_runtime()
    model.vllm_config.model_config.enforce_eager = True
    outer.validate_rlt_runtime()
    assert model._rlt is not None


@pytest.mark.parametrize(
    "field",
    [
        "parallel_config.data_parallel_size",
        "parallel_config.pipeline_parallel_size",
        "parallel_config.prefill_context_parallel_size",
        "parallel_config.decode_context_parallel_size",
        "parallel_config.enable_dbo",
        "parallel_config.use_ubatching",
        "parallel_config.enable_eplb",
        "attention_config.hisparse_config",
        "scheduler_config.disable_hybrid_kv_cache_manager",
        "cache_config.enable_prefix_caching",
        "speculative_config",
        "kv_transfer_config",
        "lora_config",
    ],
)
def test_closed_runtime_modes(adapter, field):
    model = toy.build(adapter)
    config = model.vllm_config
    parent, _, name = field.rpartition(".")
    setattr(getattr(config, parent) if parent else config, name, 2)
    with pytest.raises(ValueError):
        model.validate_rlt_runtime()
    assert model._rlt is None


@pytest.mark.parametrize(
    "case",
    [
        "dtype",
        "width",
        "rows",
        "shared",
        "strides",
        "source",
        "gate",
        "pattern",
        "depth",
        "moe",
        "writer",
        "reader",
    ],
)
def test_invalid_geometry_and_buffer_contracts(adapter, case):
    model = toy.build(adapter)
    impls = model.attention_impls
    anchor = impls[2].topk_indices_buffer
    if case == "dtype":
        impls[2].topk_indices_buffer = anchor.long()
    elif case == "width":
        impls[2].topk_indices_buffer = anchor[:, :3]
    elif case == "rows":
        impls[2].topk_indices_buffer = anchor[:-1]
    elif case == "shared":
        impls[4].topk_indices_buffer = anchor
    elif case == "strides":
        impls[3].topk_indices_buffer = anchor.as_strided(anchor.shape, (1, 32))
    elif case == "source":
        impls[16]._cache_ref = impls[17]._cache_ref
    elif case == "gate":
        model.damp_gates.pop()
    elif case == "pattern":
        model.config.index_topk_pattern = "X" * len(model.attention_impls)
    elif case == "depth":
        model.config.loop_cycles = 3
    elif case == "writer":
        impls[2].use_index_cache = False
    elif case == "reader":
        impls[3].skip_topk = False
    elif case == "moe":
        model.compilation_config.static_all_moe_layers.reverse()
    with pytest.raises(ValueError):
        model.validate_rlt_runtime()


def test_anchor_device_and_expired_source(adapter):
    model = toy.build(adapter)
    model.device = torch.device("cpu")
    model.validate_rlt_runtime()

    model = toy.build(adapter)
    model.device = torch.device("cpu:1")
    with pytest.raises(ValueError, match="buffer at anchor 2"):
        model.validate_rlt_runtime()
    model.device = "cpu"
    model.attention_impls[model.loop_layout.first_loop_end]._cache_ref = lambda: None
    with pytest.raises(ValueError, match="window source for Core slot 2"):
        model.validate_rlt_runtime()


def test_fallback_layout_before_and_after_expansion(adapter, monkeypatch):
    from vllm_rlt.models.glm_loop.config import resolve_rlt_glm_loop_layout

    monkeypatch.setitem(sys.modules, "vllm.models.glm_loop.common.layout", None)
    config = toy.build(adapter, prelude=26, sharing=4, coda=24).config
    config.num_hidden_layers = 78
    layout = resolve_rlt_glm_loop_layout(config)
    assert (layout.physical_layers, layout.effective_layers) == (78, 106)
    assert config.num_hidden_layers == 78
    config.num_hidden_layers = 79
    with pytest.raises(ValueError, match="num_hidden_layers=78"):
        resolve_rlt_glm_loop_layout(config)

    config.loop_physical_num_hidden_layers = 78
    config.num_hidden_layers = 106
    assert resolve_rlt_glm_loop_layout(config) == layout
    config.num_hidden_layers = 107
    with pytest.raises(ValueError, match="num_hidden_layers=106"):
        resolve_rlt_glm_loop_layout(config)
    config.loop_physical_num_hidden_layers = 79
    with pytest.raises(ValueError, match="loop_physical_num_hidden_layers"):
        resolve_rlt_glm_loop_layout(config)


def chunk(model, store, key, offset, n, stop=2):
    ids = torch.arange(n) + offset
    span = LoopSpan(key, offset, n, 0)
    for op, depth in toy.STAGES[:stop]:
        toy.stage(model, op, (replace(span, depth=depth),), store, ids, ids)
    return replace(span, depth=1)


def _retained_core(model, spans, positions):
    store = {}
    keys = tuple(
        (s.request_id, slot, s.token_start, s.token_count, s.prefill)
        for slot, s in enumerate(spans)
    )
    batch = PreparedBatch(keys, NS(), NS())
    for op in (LoopOp.PRELUDE, LoopOp.CORE):
        out = toy.stage(model, op, spans, store, positions, positions, prepared=batch)
    pending = batch.packed_state
    assert not store and pending.snapshot_keys == keys
    assert set(pending.anchor_buffers) == set(model._rlt.buffers)
    assert pending.stack.data_ptr() != out.data_ptr()
    for buf in model._rlt.buffers.values():
        buf.fill_(toy.POISON)
    return batch, store, tuple(replace(span, depth=1) for span in spans)


@torch.inference_mode()
@pytest.mark.parametrize("groups", [1, 3, 7])
def test_retained_indices_skip_split_and_cat_and_survive_poison(adapter, groups):
    model = toy.build(adapter, groups=groups)
    spans = (LoopSpan("a", 4, 2, 0, prefill=True), LoopSpan("b", 17, 1, 0))
    positions = torch.tensor([4, 5, 17, 0])
    translation = NS(slots=object())
    ctx = NS(
        moe_layer_index=0,
        all_moe_layers=None,
        attn_metadata={"bank": NS(catlass_qsfa_translation=translation)},
    )
    with (
        patch("torch.Tensor.split", side_effect=AssertionError("split retained rows")),
        patch("torch.cat", side_effect=AssertionError("repacked retained rows")),
    ):
        batch, store, spans = _retained_core(model, spans, positions)
        pending = batch.packed_state
        assert len(pending.anchor_ids) == groups
        assert all(buf.shape[0] == 3 for buf in pending.anchor_buffers.values())
        toy.stage(model, LoopOp.CORE, spans, store, None, positions, prepared=batch, context=ctx)
    assert translation.slots is None
    assert torch.equal(model.gates[-1][:3], pending.hidden[:3])
    assert not model.gates[-1][3].any()
    for anchor, buf in model._rlt.buffers.items():
        expected = positions[:3, None].int() * 100 + model.columns + anchor
        assert torch.equal(buf[:3], expected)
        assert buf[3, 0] == 0 and (buf[3, 1:] == -1).all()
    toy.stage(model, LoopOp.CODA, spans, store, None, positions, prepared=batch)
    assert not store and batch.packed_state is None


def test_retained_late_anchor_error_is_atomic_and_retryable(adapter):
    model = toy.build(adapter)
    positions = torch.tensor([1, 9, 0])
    spans = (LoopSpan("a", 1, 1, 0), LoopSpan("b", 9, 1, 0))
    batch, store, spans = _retained_core(model, spans, positions)
    pending = batch.packed_state
    last = pending.anchor_ids[-1]
    original = pending.anchor_buffers[last]
    pending.anchor_buffers[last] = original.float()
    with pytest.raises(ValueError, match=f"anchor {last}"):
        toy.stage(model, LoopOp.CORE, spans, store, None, positions, prepared=batch)
    assert all((buf == toy.POISON).all() for buf in model._rlt.buffers.values())
    assert batch.packed_state is pending and not store
    pending.anchor_buffers[last] = original
    toy.stage(model, LoopOp.CORE, spans, store, None, positions, prepared=batch)
    assert torch.equal(model._rlt.buffers[last][:2], original)


@pytest.mark.parametrize("change", ["order", "slot", "padding", "store"])
def test_changed_layout_cannot_borrow_retained_indices(adapter, change):
    model = toy.build(adapter)
    spans = (LoopSpan("a", 1, 1, 0), LoopSpan("b", 9, 1, 0))
    positions = torch.tensor([1, 9])
    batch, store, spans = _retained_core(model, spans, positions)
    if change == "store":
        with pytest.raises(KeyError, match="Missing GLM-5.4 stage state"):
            toy.stage(model, LoopOp.CORE, spans, {}, None, positions, prepared=batch)
        assert set(store) == {"a", "b"} and batch.packed_state is None
        return
    if change == "order":
        spans, positions = spans[::-1], positions.flip(0)
    elif change == "slot":
        batch.row_keys = (("a", 2, 1, 1, False), batch.row_keys[1])
    else:
        positions = torch.tensor([1, 9, 0, 0])
    with patch("torch.cat", wraps=torch.cat) as cat:
        toy.stage(model, LoopOp.CORE, spans, store, None, positions, prepared=batch)
    assert cat.called and not store
    for anchor, buf in model._rlt.buffers.items():
        assert torch.equal(buf[:2, 0], positions[:2] * 100 + anchor)


def test_retained_anchor_eviction_splits_once_and_drops_cancelled_rows(adapter):
    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.model_runner import LoopModelRunner

    model = toy.build(adapter)
    spans = tuple(LoopSpan(k, i, 1, 0) for i, k in enumerate(("a", "b", "cancel", "evict")))
    batch, store, spans = _retained_core(model, spans, torch.arange(4))
    pending = batch.packed_state
    builder = LoopInputBuilder()
    builder.prepared_batch = batch
    runner = NS(_loop_states=store, _draft_states={}, _loop_input_builder=builder)
    LoopModelRunner._update_loop_requests(
        runner, NS(finished_req_ids={"cancel"}, preempted_req_ids={"evict"}, discarded_states={})
    )
    assert builder.prepared_batch is None and batch.packed_state is None
    assert set(store) == {"a", "b"}
    for key, start in (("a", 0), ("b", 1)):
        state = store[key][start]
        assert state.hidden.data_ptr() == pending.hidden[start].data_ptr()
        for anchor, rows in pending.anchor_buffers.items():
            assert state.topk[anchor].data_ptr() == rows[start].data_ptr()
    positions = torch.tensor([1, 0])
    toy.stage(model, LoopOp.CORE, (spans[1], spans[0]), store, None, positions)
    for anchor, buf in model._rlt.buffers.items():
        assert torch.equal(buf[:2, 0], positions * 100 + anchor)
    toy.stage(model, LoopOp.CODA, (spans[1], spans[0]), store, None, positions)
    assert not store


@pytest.mark.parametrize("rows", [127, 128, 129, 2047, 2048, 2049])
def test_reorder_poison_and_padding(adapter, rows):
    model = toy.build(adapter, capacity=rows + 3)
    store = {}
    a = chunk(model, store, "a", 17, rows - 1)
    b = chunk(model, store, "b", 5, 1)
    translation = NS(slots=object())
    ctx = NS(
        moe_layer_index=0,
        all_moe_layers=None,
        attn_metadata={"bank": NS(catlass_qsfa_translation=translation)},
    )
    for buf in model._rlt.buffers.values():
        buf.fill_(toy.POISON)
    positions = torch.tensor([5, *range(17, 17 + rows - 1), 0, 0, 0])
    toy.stage(model, LoopOp.CORE, (b, a), store, None, positions, context=ctx)
    assert translation.slots is None
    for anchor, buf in model._rlt.buffers.items():
        expected = positions[:rows, None].int() * 100 + model.columns + anchor
        assert torch.equal(buf[:rows], expected)
        assert torch.all(buf[rows:, 0] == 0) and torch.all(buf[rows:, 1:] == -1)
    toy.stage(model, LoopOp.CODA, (b, a), store, None, positions)
    assert store == {}


def test_interleaved_chunks_cancellation_preemption_and_reuse(adapter):
    from vllm_rlt.worker.model_runner import LoopModelRunner

    model, store = toy.build(adapter), {}
    a = chunk(model, store, "a", 0, 3)
    other = chunk(model, store, "a", 3, 1)
    chunk(model, store, "cancelled", 0, 1)
    chunk(model, store, "preempted", 0, 1)
    runner = NS(_loop_states=store, _draft_states={}, _loop_input_builder=Mock())
    LoopModelRunner._update_loop_requests(
        runner,
        NS(finished_req_ids={"cancelled"}, preempted_req_ids={"preempted"}, discarded_states={}),
    )
    assert set(store) == {"a"} and set(store["a"]) == {0, 3}
    fresh = chunk(model, store, "cancelled", 0, 2)
    for span in (other, fresh, a):
        p = torch.arange(span.token_start, span.token_end)
        toy.stage(model, LoopOp.CORE, (span,), store, None, p)
        for anchor, buf in model._rlt.buffers.items():
            assert torch.equal(buf[: len(p), 0], p * 100 + anchor)
        toy.stage(model, LoopOp.CODA, (span,), store, None, p)
    assert store == {}


def test_reject_wrong_producer_or_missing_anchor_before_consumer(adapter):
    model, store = toy.build(adapter), {}
    a = chunk(model, store, "a", 0, 2, stop=1)
    ids = torch.arange(2)
    with pytest.raises(ValueError, match="expected state"):
        toy.stage(model, LoopOp.CODA, (a,), store, None, ids)
    assert set(store) == {"a"}
    with pytest.raises(ValueError, match="uniform depth"):
        toy.stage(model, LoopOp.CORE, (a, replace(a, depth=0)), store, None, ids)
    with pytest.raises(ValueError, match="uniform depth"):
        toy.stage(model, LoopOp.CORE, (replace(a, depth=2),), store, None, ids)
    toy.stage(model, LoopOp.CORE, (replace(a, depth=0),), store, None, ids)
    with pytest.raises(ValueError, match="Duplicate"):
        toy.stage(model, LoopOp.CORE, (a, a), store, None, ids)
    missing = store["a"][0].topk.pop(2)
    with pytest.raises(KeyError, match="Top-K"):
        toy.stage(model, LoopOp.CORE, (a,), store, None, ids)
    assert len(model.ranges) == 2
    store["a"][0].topk[2] = missing[:1]
    with pytest.raises(ValueError, match="shape mismatch"):
        toy.stage(model, LoopOp.CORE, (a,), store, None, ids)


def test_stage_rope_only_binds_active_slots_and_window_sources(adapter, monkeypatch):
    model, store = toy.build(adapter, groups=3, sharing=3), {}
    run_layers = model._run_layers
    active = []

    def observe(positions, hidden, residual, first, last):
        bound = [
            i for i, impl in enumerate(model.attention_impls) if impl.position_rope is not None
        ]
        active.append(bound)
        return run_layers(positions, hidden, residual, first, last)

    monkeypatch.setattr(model, "_run_layers", observe)
    chunk(model, store, "a", 0, 2, stop=4)
    layout = model.loop_layout
    assert active == [
        list(range(layout.start)),
        list(range(layout.start, layout.first_loop_end)),
        list(range(layout.start, layout.coda_start)),
        list(range(layout.coda_start, layout.effective_layers)),
    ]
    assert all(impl.position_rope is None for impl in model.attention_impls)


@pytest.mark.parametrize("which", range(4))
def test_stage_failure_cleans_rope_and_restores_moe_cursor(adapter, which):
    model, store = toy.build(adapter), {}
    p = torch.arange(3)
    span = chunk(model, store, "a", 0, 3, stop=which)
    ctx = NS(
        moe_layer_index=91,
        all_moe_layers=model.compilation_config.static_all_moe_layers,
        attn_metadata={},
    )
    op, d = toy.STAGES[which]
    model.fail_at = (0, 2, 16, 30)[which]
    with pytest.raises(RuntimeError, match="synthetic"):
        toy.stage(model, op, (replace(span, depth=d),), store, p, p, context=ctx)
    assert ctx.moe_layer_index == 91 and loop_execution.get() is None
    assert all(i.position_rope is None for i in model.attention_impls)
    assert not store


def test_mrv2_metadata_and_dummy_embeddings(adapter):
    state = adapter.LoopGlmAscendModelState()
    batch, tables, slots = NS(num_tokens_after_padding=6), (object(), object()), object()

    def metadata(tables=tables, slots=slots, **kw):
        return state.prepare_attn(batch, "eager", tables, slots, [], None, **kw)

    assert state.prepare_inputs_embeds({}, batch, 42) == ({}, batch, 42)
    assert metadata() is not metadata()
    step = LoopExecution(LoopOp.PRELUDE, (), {}, {})
    step.prepared_batch = PreparedBatch((), NS(cg_mode="eager"), batch, (tables, slots))
    token = loop_execution.set(step)
    try:
        assert state.prepare_inputs_embeds({}, batch, 42) == ({}, batch, 42)
        first = metadata()
        step.op = LoopOp.CORE
        assert state.prepare_inputs_embeds({}, batch, 42) == 6
        state.attn_metadata = None
        assert metadata() is first and state.attn_metadata is first
        step.op = LoopOp.CODA
        assert state.prepare_inputs_embeds({}, batch, 42) == 6
        for kwargs in (
            dict(tables=(object(),)),
            dict(slots=object()),
            dict(for_capture=True),
            dict(model_specific_attn_metadata=object()),
            dict(ubatch_idx=1),
        ):
            prev = metadata()
            assert metadata(**kwargs) is not prev
            assert metadata() is not prev
    finally:
        loop_execution.reset(token)


def test_moe_cursor_uses_expanded_coda_prefixes_with_dense_gaps(adapter):
    model = toy.build(adapter, prelude=26, sharing=4, coda=24)
    # Layer 0, alternate Core slots and the first two Coda layers are dense.
    indices = [1, *range(26, 54, 2), *range(26, 54, 2), 84, 102]
    layers = [f"language_model.model.layers.{i}.mlp.experts" for i in indices]
    offsets = adapter._moe_offsets(model.loop_layout, layers)
    assert [offsets[i] for i in (0, 26, 54, 82, 84, 85)] == [0, 1, 15, 29, 29, 30]
    with pytest.raises(ValueError, match="MoE"):
        adapter._moe_offsets(model.loop_layout, [*layers[:-2], "model.layers.56.mlp"])


@pytest.fixture
def stage_graphs(adapter, monkeypatch):
    """Record the stage tensor programs with CPU FX in place of the ACL driver."""
    from contextlib import nullcontext

    from torch.fx.experimental.proxy_tensor import make_fx
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import npu_graph as graph

    class SFA:
        pass

    class Indexer:
        pass

    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.sfa_v1", NS(AscendSFABackend=SFA))
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.attention.indexer", NS(AscendSFAIndexerBackend=Indexer)
    )
    model = toy.build(adapter, capacity=2049)
    config = model.vllm_config
    config.model_config.max_model_len = 4096
    config.model_config.enforce_eager = False
    config.model_config.enable_sleep_mode = False
    config.model_config.dtype = torch.float32
    config.parallel_config.tensor_parallel_size = 1
    config.scheduler_config.max_num_seqs = 4
    config.compilation_config = NS(
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_cudagraph_capture_request_sizes=[1, 4],
        max_decode_cudagraph_capture_tokens=4,
        max_cudagraph_capture_size=4,
    )
    state = adapter.LoopGlmAscendModelState()
    state.prepare_dummy_inputs = lambda n, t: {"positions": torch.zeros(3, t, dtype=torch.long)}
    runner = NS(
        device="cpu",
        model_config=config.model_config,
        parallel_config=config.parallel_config,
        uses_inputs_embeds=False,
        pcp_manager=None,
        dcp_size=1,
        dp_size=1,
        ubatch_runner=None,
        get_model=lambda: NS(language_model=NS(model=model)),
        model_state=state,
        input_buffers=None,
        attn_groups=[[NS(backend=SFA)], [NS(backend=Indexer)]],
        kv_cache_config=None,
        prepare_dummy_attn=lambda batch: ((), None),
    )

    def dummy(*, num_tokens, num_reqs, max_query_len, **kwargs):
        import numpy as np

        ids = torch.zeros(num_tokens, dtype=torch.long)
        return NS(
            input_ids=ids,
            positions=ids.clone(),
            is_padding=ids.bool(),
            num_reqs=num_reqs,
            max_query_len=max_query_len,
            has_prefill=False,
            prefill_len_np=np.zeros(num_reqs, dtype=np.int32),
            num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
            seq_lens_np=np.zeros(num_reqs, dtype=np.int32),
            is_prefilling_np=np.zeros(num_reqs, dtype=bool),
        )

    def context(metadata, *args, **kwargs):
        return override_forward_context(
            NS(attn_metadata=metadata, all_moe_layers=None, moe_layer_index=0)
        )

    npu = Mock()
    npu.graph.return_value = nullcontext()
    monkeypatch.setattr(graph, "_torch_npu", lambda: npu)
    monkeypatch.setattr(graph, "AscendInputBatch", NS(make_dummy=dummy))
    monkeypatch.setattr(graph, "build_slot_mappings_by_layer", lambda *args: {})
    monkeypatch.setattr(graph, "_EXTRA_CTX", NS(capturing=False))
    monkeypatch.setattr(graph, "communicator_switch", nullcontext)
    monkeypatch.setattr(graph, "graph_capture", nullcontext)
    monkeypatch.setattr(graph, "set_current_vllm_config", nullcontext)
    monkeypatch.setattr(graph, "set_forward_context", context)
    monkeypatch.setattr(graph, "UpdatableGraph", Mock)
    monkeypatch.setattr(graph, "ContextSource", lambda metadata: metadata)
    manager = graph.LoopAscendGraphManager(config, config.compilation_config.cudagraph_mode, Mock())
    capture = manager._capture_graph

    def record(forward, *args, **kwargs):
        def trace():
            nonlocal program
            if not graph._EXTRA_CTX.capturing:
                return forward()
            program = make_fx(forward)()
            return program()

        program = None
        acl, output = capture(trace, *args, **kwargs)
        acl.replay.side_effect = lambda: output.copy_(program())
        return acl, output

    monkeypatch.setattr(manager, "_capture_graph", record)
    runner._loop_cudagraph_manager = manager
    return model, runner, manager, LoopLayout(2, True, True, False)


@pytest.mark.parametrize("embeds", [False, True])
def test_graph_stage_replay_with_rebatch_and_poison(stage_graphs, embeds):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout = stage_graphs
    runner.uses_inputs_embeds = embeds
    manager.warmup(runner, layout)
    assert len(manager.stage_graphs) == 8
    before = manager.stage_replay_stats()
    assert len(manager.capture_inventory(layout)) == 2
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    ctx = NS(attn_metadata={}, all_moe_layers=None, moe_layer_index=0)
    # Change positions, padded width and IDs. One prefill must bypass every graph.
    for start, live, padded, prefill in [
        (1, 1, 1, False),
        (12, 3, 4, False),
        (15, 1, 1, True),
        (20, 1, 1, False),
    ]:
        ids = torch.arange(start, start + padded)
        positions = torch.stack([ids + 1, ids + 2, ids + 3])
        store = {}
        keys = tuple((str(i), i, start, 1, prefill) for i in range(live))
        prepared = PreparedBatch(keys, NS(), NS())
        with override_forward_context(ctx):
            expected = model(ids, positions)
            model.ranges.clear()
            for op, depth in toy.STAGES:
                spans = tuple(
                    LoopSpan(str(i), start, 1, depth, prefill=prefill) for i in range(live)
                )
                step = LoopExecution(op, spans, store, {}, manager)
                step.ordered_spans = spans
                step.prepared_batch = prepared
                desc = builder._pad_graph_inputs(
                    runner,
                    step,
                    NS(num_tokens=live, has_prefill=prefill),
                    BatchExecutionDescriptor(CUDAGraphMode.NONE, live, live),
                    spans,
                )
                assert desc.num_tokens == padded
                assert (desc.cg_mode is CUDAGraphMode.FULL) == (not prefill)
                token = loop_execution.set(step)
                try:
                    out = (
                        model(None, positions, inputs_embeds=model.embed_input_ids(ids))
                        if embeds
                        else model(ids, positions)
                    )
                finally:
                    loop_execution.reset(token)
                if op is LoopOp.PRELUDE and not prefill:
                    prepared.unpack_state()
                    out.fill_(toy.POISON)
                if op is LoopOp.CORE and depth == 0:
                    assert not store and prepared.packed_state.snapshot_keys == keys
                    for buf in model._rlt.buffers.values():
                        buf.fill_(toy.POISON)
                    if not prefill:
                        out.fill_(toy.POISON)
                if op is LoopOp.CORE and depth == 1:
                    for anchor, buf in model._rlt.buffers.items():
                        wanted = positions[0, :live, None].int() * 100 + model.columns + anchor
                        torch.testing.assert_close(buf[:live], wanted)
                        assert (buf[live:padded, 1:] == -1).all()
            assert not store and prepared.packed_state is None
            assert len(model.ranges) == (4 if prefill else 0)
            torch.testing.assert_close(out[:live], expected[:live], rtol=0, atol=0)
    assert all(row["replays"] == 0 for row in before)
    stats = manager.stage_replay_stats()
    assert len(stats) == len(before) == 8
    for row in stats:
        counts = row["replays"], row["live_rows"], row["padding_rows"]
        assert counts == ((2, 2, 0) if row["size"] == 1 else (1, 3, 1))
    assert {row["depth"] for row in stats if row["op"] == "core"} == {0, 1}


def test_sleep_mode_rejected_before_stage_capture(stage_graphs):
    model, runner, manager, layout = stage_graphs
    runner.model_config.enable_sleep_mode = True
    assert not runner.model_state.supports_graph_padding(runner)
    with pytest.raises(ValueError, match="sleep mode"):
        manager.warmup(runner, layout)
    assert not model.ranges and manager.graph_pool is None


def test_stage_profile_disposal_and_partial_capture(monkeypatch, stage_graphs):
    from contextlib import nullcontext

    from vllm_rlt.worker import npu_graph

    model, runner, manager, layout = stage_graphs
    switch = Mock(side_effect=nullcontext)
    monkeypatch.setattr(npu_graph, "communicator_switch", switch)
    manager.warmup(runner, layout, profile_only=True)
    switch.assert_called_once_with()  # One scope covers all stages and sizes.
    assert manager.stage_graphs and not manager.capture_inventory(layout)
    manager.discard_profile_captures()
    assert not manager.stage_graphs and manager.graph_pool is None
    assert manager.stage_replay_stats() == []
    model.fail_at = model.loop_layout.first_loop_end
    with pytest.raises(RuntimeError, match="synthetic layer failure"):
        manager.warmup(runner, layout)
    assert not manager.stage_graphs and not manager.warming_up and not manager.warmed_up
    assert manager.get_padded_num_reqs(1) is None


@pytest.mark.parametrize("peer", [None, (), ("different plan",)])
def test_stage_tp_rejects_inconsistent_plan_before_capture(monkeypatch, stage_graphs, peer):
    from vllm_rlt.worker import npu_graph

    model, runner, manager, layout = stage_graphs
    runner.parallel_config.tensor_parallel_size = 8
    monkeypatch.setattr(npu_graph, "get_tp_group", lambda: NS(cpu_group="tp"))

    def gather(peers, local, *, group):
        assert group == "tp" and len(peers) == 8
        peers[:] = [local] * 7 + [peer]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    message = r"ranks \[7\]" if peer is None else "Inconsistent"
    with pytest.raises(RuntimeError, match=message):
        manager.warmup(runner, layout)
    assert not model.ranges and manager.graph_pool is None


@pytest.mark.parametrize("failure", ["admission", "allocation", "capture"])
def test_stage_tp_failure_casts_one_vote_and_never_publishes(monkeypatch, stage_graphs, failure):
    from vllm_rlt.worker import npu_graph

    model, runner, manager, layout = stage_graphs
    runner.parallel_config.tensor_parallel_size = 8
    runner.parallel_config.distributed_executor_backend = "mp"
    monkeypatch.setattr(npu_graph, "get_tp_group", lambda: NS(cpu_group="tp"))
    votes = []

    def gather(peers, local, *, group):
        assert group == "tp"
        votes.append(local)
        peers[:] = [local] * len(peers)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if failure == "admission":
        runner.attn_groups.append([NS(backend=object)])
        with pytest.raises(ValueError, match="SFA"):
            manager.warmup(runner, layout)
    elif failure == "allocation":
        npu_graph._torch_npu().graph_pool_handle.side_effect = RuntimeError("pool exhausted")
        with pytest.raises(RuntimeError, match="pool exhausted"):
            manager.warmup(runner, layout)
    else:
        model.fail_at = model.loop_layout.first_loop_end
        with pytest.raises(SystemExit, match="synthetic layer failure") as error:
            manager.warmup(runner, layout)
        assert isinstance(error.value.__cause__, RuntimeError)
    assert len(votes) == 1
    assert (votes[0] is not None) == (failure == "capture")
    assert not manager.stage_graphs and manager.graph_pool is None
    assert not manager.warming_up and not manager.warmed_up
    assert not manager.capture_inventory(layout)


def test_stage_tp_admission_and_shared_buckets(monkeypatch, stage_graphs):
    from vllm_rlt.worker import npu_graph, parallel_graph
    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout = stage_graphs
    config = runner.vllm_config = model.vllm_config
    config.kv_transfer_config = config.lora_config = config.speculative_config = None
    config.additional_config = {}
    parallel = runner.parallel_config
    parallel.tensor_parallel_size = parallel.world_size = 8
    parallel.distributed_executor_backend = "mp"
    parallel.enable_expert_parallel = True
    runner.model = model
    runner.fast_prefill = runner.speculator = None
    runner._decode_pipeline = False
    runner._loop_input_builder = LoopInputBuilder()
    runner._supports_input_layout = lambda spans: runner._loop_input_builder.supports_layout(
        runner, spans
    )
    parallel.data_parallel_size = 2
    assert runner.model_state.supports_graph_padding(runner)
    assert not parallel_graph._supports_tp_graphs(runner)
    parallel.data_parallel_size = 1
    assert parallel_graph._supports_tp_graphs(runner)

    for module in (npu_graph, parallel_graph):
        monkeypatch.setattr(module, "get_tp_group", lambda: NS(cpu_group="tp"))

    def agree(peers, local, *, group):
        assert group == "tp" and len(peers) == 8
        peers[:] = [local] * len(peers)

    monkeypatch.setattr(torch.distributed, "all_gather_object", agree)
    manager.warmup(runner, layout)
    assert manager.full_decode_sizes == (1, 4)

    # A peer missing Core 1 cannot contribute a complete bucket of size 4.
    key = (LoopOp.CORE, 1, 4)
    entry = manager.stage_graphs.pop(key)
    peer = (manager.mode, manager.capture_inventory(layout))
    manager.stage_graphs[key] = entry

    def gather(peers, local, *, group):
        agree(peers, local, group=group)
        peers[-1] = peer

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert parallel_graph.coordinate_tp_graphs(runner, manager, layout)
    assert manager.full_decode_sizes == (1,)
    peer = None
    assert parallel_graph.coordinate_tp_graphs(runner, manager, layout)
    assert not manager.full_decode_sizes


@pytest.mark.parametrize("restart", [False, True])
def test_release_before_reuse_or_new_prelude(adapter, restart):
    """Do not strand a retained Prelude when the next step changes ownership."""
    from vllm_rlt.models.glm_loop.state import prepared_for_stage

    model = toy.build(adapter)
    store = {}
    spans = (LoopSpan("first", 0, 1, 0), LoopSpan("second", 0, 1, 0))
    batch = PreparedBatch((), NS(), NS())
    pos = torch.arange(2)
    first = toy.stage(model, LoopOp.PRELUDE, spans, store, pos, pos, prepared=batch)
    assert not store and batch.packed_state is not None
    batch.keep_model_state = restart
    if restart:
        step = LoopExecution(LoopOp.PRELUDE, spans, store, {})
        step.prepared_batch = batch
        assert prepared_for_stage(step) is batch
        assert batch.packed_state is None
        assert torch.equal(store["second"][0].hidden, first[1:2])
        assert store["first"][0].source_stage == ("prelude", 0)
    else:
        toy.stage(model, LoopOp.CORE, spans, store, None, pos, prepared=batch)
        assert batch.packed_state is None
        for req in ("first", "second"):
            assert store[req][0].source_stage == ("core", 0)
            assert len(store[req][0].topk) == 7


def test_shared_glm_plan_and_variable_graph_depth(adapter, monkeypatch):
    from vllm_rlt.models.glm_loop import config
    from vllm_rlt.worker.graph_utils import graph_stages

    calls = Mock(wraps=config._find_anchor)
    monkeypatch.setattr(config, "_find_anchor", calls)
    model = toy.build(adapter, prelude=26, sharing=4, coda=24)
    model.validate_rlt_runtime()
    model.validate_rlt_runtime()
    assert calls.call_count == 1
    writers = (26, 30, 34, 38, 42, 46, 50)
    assert model._rlt.topk.cycle0_anchors == writers
    assert model._rlt.topk.cycle0_slot_anchors == tuple(a for a in writers for _ in range(4))
    layout = NS(has_prelude=True, has_coda=True, num_loops=2)
    assert graph_stages(layout) == (
        (LoopOp.PRELUDE, 0),
        (LoopOp.CORE, 0),
        (LoopOp.CORE, 1),
        (LoopOp.CODA, 0),
    )
    assert graph_stages(layout, 1) == ((LoopOp.PRELUDE, 0), (LoopOp.CORE, 0), (LoopOp.CODA, 0))


@pytest.fixture
def prefill_graphs(stage_graphs, monkeypatch):
    from vllm.forward_context import get_forward_context

    model, runner, manager, layout = stage_graphs
    model.vllm_config.additional_config = {"rlt_ascend_prefill_tokens": 128}
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.attention.attention_v1",
        NS(AscendAttentionState=NS(PrefillNoCache="fresh", ChunkedPrefill="continuation")),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.rotary_embedding", NS(update_cos_sin=Mock()))
    sfa = NS(
        num_actual_tokens=128,
        num_decode_tokens=0,
        block_table=torch.zeros(1, 1),
        slot_mapping=torch.arange(128),
    )
    metadata = {"sfa": sfa, "alias": sfa}

    def prepare(batch, *args, **kwargs):
        if batch.max_query_len > 1:
            start = int(batch.num_computed_prefill_tokens_np[0])
            assert batch.attn_state == ("continuation" if start else "fresh")
            assert batch.is_prefilling_np.tolist() == [True]
            assert batch.has_prefill and not batch.decode_graph_eligible
            assert (
                batch.prefill_len_np.tolist()
                == batch.seq_lens_np.tolist()
                == [start + batch.max_query_len]
            )
            assert not batch.is_padding.any()
            assert batch.num_reqs == 1
            torch.testing.assert_close(
                batch.positions, torch.arange(start, start + batch.max_query_len)
            )
            sfa.num_actual_tokens = batch.max_query_len
            runner.model_state.attn_metadata = metadata
        else:
            runner.model_state.attn_metadata = {}
        return runner.model_state.attn_metadata

    # Make the CPU recording consume a mutable KV page index, not just token IDs.
    native_embed = model.embed_input_ids

    def embed(ids):
        item = get_forward_context().attn_metadata.get("sfa")
        hidden = native_embed(ids)
        return hidden if item is None else hidden + item.block_table[0, 0]

    monkeypatch.setattr(model, "embed_input_ids", embed)
    monkeypatch.setattr(runner.model_state, "prepare_attn", prepare)
    return model, runner, manager, layout, metadata


def test_exact_prefill_static_replay_and_page_rebinding(prefill_graphs):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout, metadata = prefill_graphs
    manager.warmup(runner, layout)
    assert manager.exact_prefill_sizes == (128,) and len(manager.prefill_graphs) == 4
    assert len(manager.stage_graphs) == 8
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    ctx = NS(attn_metadata=metadata, all_moe_layers=None, moe_layer_index=0)
    for page, length in enumerate((128, 127, 129, 128)):
        ids = torch.arange(length) + page
        positions = torch.arange(length).expand(3, -1)
        metadata["sfa"].block_table.fill_(page)
        metadata["sfa"].num_actual_tokens = length
        store = {}
        prepared = PreparedBatch((), NS(), NS())
        with override_forward_context(ctx):
            expected = model(ids, positions)
            model.ranges.clear()
            for op, depth in toy.STAGES:
                spans = (LoopSpan(str(page), 0, length, depth, prefill=True),)
                step = LoopExecution(op, spans, store, {}, manager)
                step.ordered_spans = spans
                step.prepared_batch = prepared
                desc = builder._pad_graph_inputs(
                    runner,
                    step,
                    NS(num_tokens=length, has_prefill=True),
                    BatchExecutionDescriptor(CUDAGraphMode.NONE, length, 1),
                    spans,
                )
                assert (desc.cg_mode is CUDAGraphMode.FULL) == (length == 128)
                if length == 128:
                    assert (desc.num_reqs, desc.uniform_token_count, desc.num_tokens) == (
                        1,
                        128,
                        128,
                    )
                tok = loop_execution.set(step)
                try:
                    out = model(ids, positions)
                finally:
                    loop_execution.reset(tok)
                if op is LoopOp.CORE and depth == 0:
                    for buf in model._rlt.buffers.values():
                        buf.fill_(toy.POISON)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            assert len(model.ranges) == (0 if length == 128 else 4)
            assert not store
    assert {e.replays for e in manager.prefill_graphs.values()} == {2}
    assert not any(e.replays for e in manager.stage_graphs.values())
    metadata["sfa"].block_table = metadata["sfa"].block_table.clone()
    with pytest.raises(RuntimeError, match="block_table"):
        manager.replay_stage(
            LoopOp.PRELUDE, 0, positions, ids, metadata, live_rows=128, prefill=True
        )


def test_prefill_inventory_does_not_alias_decode(prefill_graphs, monkeypatch):
    from vllm.config import CUDAGraphMode

    from vllm_rlt.worker import parallel_graph

    model, runner, manager, layout, metadata = prefill_graphs
    model.vllm_config.additional_config["rlt_ascend_prefill_tokens"] = 4
    metadata["sfa"].num_actual_tokens = 4
    manager.warmup(runner, layout)
    local = (manager.mode, manager.capture_inventory(layout))
    assert ("prefill", 4) in local[1] and (CUDAGraphMode.FULL, 4) in local[1]
    peer = dict(local[1])
    del peer["prefill", 4]
    runner.parallel_config.tensor_parallel_size = 8
    monkeypatch.setattr(parallel_graph, "_tp_graph_ineligibility_reason", lambda _: None)
    monkeypatch.setattr(parallel_graph, "get_tp_group", lambda: NS(cpu_group="tp"))

    def gather(peers, plan, *, group):
        peers[:] = [plan] * 7 + [(manager.mode, peer)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert parallel_graph.coordinate_tp_graphs(runner, manager, layout)

    assert not manager.exact_prefill_sizes and manager.full_decode_sizes == (1, 4)
    manager.discard_profile_captures()
    assert not manager.prefill_graphs


def test_prefill_rejects_cached_mixed_and_multirow_batches():
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    graphs = NS(
        mode=CUDAGraphMode.FULL_DECODE_ONLY,
        prefill_capacity=lambda _, start=0: None if start else 128,
    )
    runner = NS(
        dp_size=1, parallel_config=NS(tensor_parallel_size=8), _loop_cudagraph_manager=graphs
    )
    for spans in (
        (LoopSpan("a", 128, 128, 0, prefill=True),),
        (LoopSpan("a", 0, 64, 0, prefill=True), LoopSpan("b", 0, 64, 0, prefill=True)),
        (LoopSpan("a", 0, 127, 0, prefill=True), LoopSpan("b", 75, 1, 0)),
    ):
        step = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, graphs)
        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 128, len(spans))
        assert (
            builder._pad_graph_inputs(
                runner, step, NS(num_tokens=128, has_prefill=True), desc, spans
            )
            is desc
        )
        assert step.cudagraph_mode_override is CUDAGraphMode.NONE


def test_prefill_capacity_selection_and_live_state(prefill_graphs):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout, metadata = prefill_graphs
    config = model.vllm_config
    runner.block_tables = NS(block_sizes=[128, 128])
    config.additional_config = {"rlt_ascend_prefill_buckets": [128, 64, 64, 256]}
    manager.warmup(runner, layout)
    assert manager.exact_prefill_sizes == (64, 128, 256)
    assert [manager.prefill_capacity(n) for n in (1, 25, 64, 65, 127, 128, 129, 255, 256, 257)] == [
        None,
        64,
        64,
        128,
        128,
        128,
        256,
        256,
        256,
        None,
    ]
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    ctx = NS(attn_metadata=metadata, all_moe_layers=None, moe_layer_index=0)
    for page, (n, cap) in enumerate(
        ((25, 64), (65, 128), (128, 128), (129, 256), (256, 256), (25, 64))
    ):
        pos = torch.arange(cap).expand(3, -1)
        ids = torch.arange(cap) + page
        metadata["sfa"].block_table.fill_(page)
        metadata["sfa"].num_actual_tokens = cap
        store = {}
        with override_forward_context(ctx):
            expected = model(ids[:n], pos[:, :n])
            for op, depth in toy.STAGES:
                spans = (LoopSpan("q", 0, n, depth, prefill=True),)
                step = LoopExecution(op, spans, store, {}, manager)
                step.ordered_spans = spans
                desc = builder._pad_graph_inputs(
                    runner,
                    step,
                    NS(num_tokens=n, has_prefill=True),
                    BatchExecutionDescriptor(CUDAGraphMode.NONE, n, 1),
                    spans,
                )
                assert (desc.cg_mode, desc.num_tokens, desc.num_reqs, desc.max_query_len) == (
                    CUDAGraphMode.FULL,
                    cap,
                    1,
                    cap,
                )
                assert step.prefill_bucket == cap
                tok = loop_execution.set(step)
                try:
                    out = model(ids, pos)
                finally:
                    loop_execution.reset(tok)
                if op is not LoopOp.CODA:
                    assert store["q"][0].hidden.shape[0] == n
                if op is LoopOp.CORE and depth == 0:
                    for buf in model._rlt.buffers.values():
                        buf.fill_(toy.POISON)
            torch.testing.assert_close(out[:n], expected, rtol=0, atol=0)
            assert not store
    assert {e.replays for e in manager.prefill_graphs.values()} == {2}
    assert all(row["replays"] == 2 for row in manager.stage_replay_stats(prefill=True))
    manager.prefill_page_sizes = (64, 128)
    manager.exact_prefill_sizes = (128,)
    assert manager.prefill_capacity(64) is None  # Cannot touch a new page.
    manager.discard_profile_captures()
    assert manager.prefill_capacity(127) is None


def test_padded_prefill_separates_sampling_and_cache_from_attention(adapter):
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    state = adapter.LoopGlmAscendModelState()

    def check(n, capacity):
        offsets = torch.tensor([0, n], dtype=torch.int32)
        slots = torch.arange(capacity).expand(3, -1).clone()
        batch = NS(
            num_tokens=n,
            num_reqs_after_padding=1,
            num_tokens_after_padding=capacity,
            query_start_loc=offsets,
            seq_lens=offsets[1:],
            seq_lens_np=offsets[1:].numpy(),
            logits_indices=offsets[1:] - 1,
        )
        view = state._prefill_view(batch, slots)
        assert view.query_start_loc.tolist() == [0, capacity]
        assert view.seq_lens.tolist() == [capacity]
        assert view.num_tokens == view.max_query_len == capacity
        assert batch.query_start_loc.tolist() == [0, n] and batch.seq_lens.item() == n
        assert batch.logits_indices.item() == n - 1 and batch.num_tokens == n
        assert torch.all(slots[:, :n] == torch.arange(n))
        assert torch.all(slots[:, n:] == PAD_SLOT_ID)
        return view.query_start_loc

    first = check(128, 128)
    assert check(25, 128).data_ptr() == first.data_ptr()
    assert check(129, 256).data_ptr() != first.data_ptr()


@pytest.mark.parametrize("buckets", [[], [128, True], [0], [1], [2.0], 128, "128"])
def test_invalid_prefill_buckets(buckets):
    from vllm_rlt.config import LoopRuntimeConfig

    with pytest.raises(ValueError, match="prefill_buckets"):
        LoopRuntimeConfig.from_additional_config({"rlt_ascend_prefill_buckets": buckets})


def test_incompatible_prefill_settings(prefill_graphs):
    model, runner, manager, layout, _ = prefill_graphs
    model.vllm_config.additional_config["rlt_ascend_prefill_buckets"] = [256]
    with pytest.raises(ValueError, match="either"):
        manager.warmup(runner, layout)
    del model.vllm_config.additional_config["rlt_ascend_prefill_tokens"]
    model.vllm_config.additional_config["rlt_ascend_prefill_buckets"] = [2050]
    with pytest.raises(ValueError, match="limit"):
        manager.warmup(runner, layout)


def test_continuation_preserves_history_and_refuses_padded_suffix(adapter):
    state = adapter.LoopGlmAscendModelState()
    batch = NS(
        num_tokens=128,
        num_tokens_after_padding=128,
        num_reqs_after_padding=1,
        query_start_loc=torch.tensor([0, 128]),
        seq_lens_np=[256],
    )
    slots = torch.arange(128).view(1, -1)
    first = state._prefill_view(batch, slots)
    batch.seq_lens_np = [384]
    second = state._prefill_view(batch, slots)
    assert first.seq_lens.item() == 256 and second.seq_lens.item() == 384
    assert first.query_start_loc.tolist() == second.query_start_loc.tolist() == [0, 128]
    assert first.num_scheduled_tokens.tolist() == [128]
    assert first.seq_lens.data_ptr() != second.seq_lens.data_ptr()
    batch.num_tokens = 127
    with pytest.raises(ValueError, match="history"):
        state._prefill_view(batch, slots)


def test_chunk_graph_separates_equal_widths_and_replays_absolute_positions(prefill_graphs):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout, metadata = prefill_graphs
    model.vllm_config.scheduler_config.enable_chunked_prefill = True
    model.vllm_config.additional_config["rlt_ascend_prefill_chunks"] = [[128, 128], [256, 128]]
    manager.warmup(runner, layout)
    inventory = manager.capture_inventory(layout)
    assert all(("chunk", start, 128) in inventory for start in (128, 256))
    assert manager.prefill_capacity(127, start=128) is None
    assert manager.prefill_capacity(128, start=129) is None
    assert manager.prefill_capacity(128, start=128) == 128
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    ctx = NS(attn_metadata=metadata, all_moe_layers=None, moe_layer_index=0)
    for start in (0, 128, 256, 384, 128):
        ids = torch.arange(128) + start
        pos = torch.stack((ids, ids, ids))
        metadata["sfa"].block_table.fill_(start // 128)
        store = {}
        with override_forward_context(ctx):
            expected = model(ids, pos)
            model.ranges.clear()
            for op, depth in toy.STAGES:
                spans = (LoopSpan("a", start, 128, depth, prefill=True),)
                step = LoopExecution(op, spans, store, {}, manager)
                step.ordered_spans = spans
                desc = builder._pad_graph_inputs(
                    runner,
                    step,
                    NS(num_tokens=128, has_prefill=True),
                    BatchExecutionDescriptor(CUDAGraphMode.NONE, 128, 1),
                    spans,
                )
                assert (desc.cg_mode is CUDAGraphMode.FULL) == (start != 384)
                t = loop_execution.set(step)
                try:
                    out = model(ids, pos)
                finally:
                    loop_execution.reset(t)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            assert not store and len(model.ranges) == (4 if start == 384 else 0)
    assert all(r["replays"] == 2 for r in manager.stage_replay_stats(start=128))
    assert all(r["replays"] == 1 for r in manager.stage_replay_stats(start=256))
    assert len(manager.stage_replay_stats(start=128)) == 4
    manager.discard_profile_captures()
    assert not manager.chunk_graphs and not manager.chunk_shapes


@pytest.mark.parametrize("chunks", [[], [128], [[0, 128]], [[10, 1]], [[True, 128]], [[5, 6, 7]]])
def test_invalid_continuation_config(chunks):
    from vllm_rlt.config import LoopRuntimeConfig

    with pytest.raises(ValueError, match="prefill_chunks"):
        LoopRuntimeConfig.from_additional_config({"rlt_ascend_prefill_chunks": chunks})


def test_long_prompt_chunk_shape_limits(prefill_graphs):
    model, runner, manager, layout, _ = prefill_graphs
    cfg = model.vllm_config
    cfg.scheduler_config.enable_chunked_prefill = True
    cfg.additional_config = {
        "rlt_ascend_prefill_tokens": 2048,
        "rlt_ascend_prefill_chunks": [[2048, 2048]],
    }
    manager.warmup(runner, layout)
    assert manager.prefill_capacity(2048) == manager.prefill_capacity(2048, start=2048) == 2048
    assert manager.prefill_capacity(2047, start=2048) is None
    assert manager.prefill_capacity(2048, start=2047) is None
    assert manager.prefill_capacity(2049, start=2048) is None
    assert len(manager.chunk_graphs[2048]) == 4
    manager.discard_profile_captures()
    cfg.additional_config["rlt_ascend_prefill_chunks"] = [[2048, 2049]]
    with pytest.raises(ValueError, match="limits"):
        manager.warmup(runner, layout)
    assert not manager.chunk_shapes
