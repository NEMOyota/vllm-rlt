"""CPU contracts for the Ascend GLM adapter. No torch-npu or CUDA GLM imports."""

from __future__ import annotations

import importlib
import sys
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from experiments.glm54_ascend import toy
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

    def dummy_inputs_embeds(self, rows, input_ids=None):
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


def test_ascend_hybrid_runtime_options(adapter):
    model = toy.build(adapter)
    config = model.vllm_config
    config.device_config = NS(device_type="npu")
    config.parallel_config.data_parallel_size = 4
    config.parallel_config.tensor_parallel_size = 2
    config.parallel_config.enable_expert_parallel = False
    with pytest.raises(ValueError, match="expert parallelism"):
        model.validate_rlt_runtime()
    config.parallel_config.enable_expert_parallel = True
    for key in ("rlt_ascend_prefill_tokens", "rlt_ascend_prefill_buckets"):
        config.additional_config = {key: 128 if key.endswith("tokens") else [128]}
        with pytest.raises(ValueError, match="prefill graphs"):
            model.validate_rlt_runtime()
    config.additional_config = {}
    model.validate_rlt_runtime()
    assert model._rlt is not None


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


def chunk(model, store, key, offset, n, stop=2):
    ids = torch.arange(n) + offset
    span = LoopSpan(key, offset, n, 0)
    for op, depth in toy.STAGES[:stop]:
        toy.stage(model, op, (replace(span, depth=depth),), store, ids, ids)
    return replace(span, depth=1)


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
    batch, tables, slots = (
        NS(num_tokens_after_padding=6, has_prefill=False),
        (object(), object()),
        object(),
    )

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


@torch.inference_mode()
def test_trace_all_window_reads_and_sampled_logits(adapter, tmp_path):
    """Exercise the real capture and comparison plumbing with 106 synthetic slots."""
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model

    from experiments.glm54_ascend.check_glm54_stages import compare_rank
    from experiments.glm54_ascend.stage_probe import StageProbe

    model = toy.build(adapter, prelude=26, sharing=4, coda=24, width=2048, capacity=3)
    # build() returns a fresh class. Use the actual vLLM Eager dispatch, which
    # bypasses nn.Module forward hooks on the backbone.
    type(model).__call__ = DeepseekV2Model.__call__
    model.vocab_size = 4
    outer = NS(model=model, compute_logits=lambda h: h)
    original = outer.compute_logits
    store = {}
    for label in ("native0", "native1", "native2", "rlt", "poison"):
        probe = StageProbe(outer, label == "poison", length=4)
        probe.install()
        for start, count in ((0, 3), (3, 1), (4, 1)):
            positions = torch.arange(start, start + count)
            ids = positions + 1
            ctx = NS(
                moe_layer_index=0,
                all_moe_layers=model.compilation_config.static_all_moe_layers,
                attn_metadata={"layers.26.attn": NS(num_actual_tokens=count)},
            )
            if label.startswith("native"):
                with override_forward_context(ctx):
                    output = model(ids, positions)
            else:
                for op, depth in toy.STAGES:
                    span = LoopSpan("test", start, count, depth)
                    output = toy.stage(model, op, (span,), store, ids, positions, context=ctx)
                    if op is LoopOp.CORE and depth == 0 and label == "poison":
                        assert all((b[:count] == toy.POISON).all() for b in probe.buffers.values())
            # Include an unused prefill logit and padded rows.
            outer.compute_logits(torch.stack((output[-1], torch.zeros(4))))
        folder = tmp_path / label
        folder.mkdir()
        probe.finish(folder / "0.pt")
        assert outer.compute_logits is original and not store
        assert list(probe.logits) == [3, 4]
        stats = {}
        compare_rank(tmp_path, label, 0, 4, 3, stats)
        if label != "native0":
            assert stats["logits"] == {"cos": 1.0, "max_abs": 0.0, "rel_l2": 0.0}
            assert all(stats[f"anchor{a}"] == 0 for a in probe.buffers)


def test_poison_check_precedes_window_kernel(adapter):
    from experiments.glm54_ascend.stage_probe import StageProbe

    model = toy.build(adapter, prelude=26, sharing=4, coda=24)
    probe = StageProbe(NS(model=model), True, 1)
    kernel = Mock()
    buf = probe.buffers[26]
    probe.chunks.append({"topk": {26: buf[:1].clone()}, "reads": []})
    buf.fill_(toy.POISON)
    with pytest.raises(RuntimeError, match="unsafe Top-K"):
        probe.consume(54, model.attention_impls[54]._cache_ref(), kernel)
    kernel.assert_not_called()


def test_moe_cursor_uses_expanded_coda_prefixes_with_dense_gaps(adapter):
    model = toy.build(adapter, prelude=26, sharing=4, coda=24)
    # Layer 0, alternate Core slots and the first two Coda layers are dense.
    indices = [1, *range(26, 54, 2), *range(26, 54, 2), 84, 102]
    layers = [f"language_model.model.layers.{i}.mlp.experts" for i in indices]
    offsets = adapter._moe_offsets(model.loop_layout, layers)
    assert [offsets[i] for i in (0, 26, 54, 82, 84, 85)] == [0, 1, 15, 29, 29, 30]
    with pytest.raises(ValueError, match="MoE"):
        adapter._moe_offsets(model.loop_layout, [*layers[:-2], "model.layers.56.mlp"])


@pytest.mark.parametrize("skip_preemption", [False, True])
def test_lifecycle_probe_drives_real_scheduler_and_span_cleanup(
    adapter, scheduler_factory, skip_preemption
):
    from experiments.glm54_ascend.check_glm54_lifecycle import check_lifecycle
    from experiments.glm54_ascend.native_smoke import CheckFailed
    from experiments.glm54_ascend.stage_probe import WorkerProbe
    from tests.plugin._scheduler_helpers import aborted, complete, request
    from vllm_rlt.worker.model_runner import LoopModelRunner

    model = toy.build(adapter, capacity=2048)
    model.config.model_type = "glm_loop_text"
    scheduler = scheduler_factory(
        text_config=model.config,
        sliding_window=128,
        block_size=128,
        max_num_batched_tokens=2048,
        max_model_len=4096,
        num_kv_blocks=128,
    )
    live, requests, store = {}, {}, {}
    builder = NS(prepared_batch=None, clear_prepared_batch=lambda: None)
    runner = NS(
        _loop_input_builder=builder,
        _loop_states=store,
        _draft_states={},
        req_states=NS(req_id_to_index=live),
    )

    def add(name, prompt, params):
        req = request(name, prompt=prompt["prompt_token_ids"], max_tokens=params.max_tokens)
        scheduler.add_request(req)
        requests[name] = req
        return name

    def step():
        plan = scheduler.schedule()
        LoopModelRunner._update_loop_requests(runner, plan)
        for rid in plan.finished_req_ids:
            live.pop(rid, None)
        if plan.spans:
            parts = []
            for span in plan.spans:
                live[span.request_id] = True
                parts.append(torch.arange(span.token_start, span.token_end))
            pos = torch.cat(parts)
            toy.stage(model, plan.op, tuple(plan.spans), store, pos, pos)
        complete(scheduler, plan)
        return [
            NS(
                request_id=s.request_id,
                finished=True,
                outputs=[NS(token_ids=requests[s.request_id].output_token_ids)],
            )
            for s in plan.spans
            if s.sample and requests[s.request_id].is_finished()
        ]

    def rpc(name, timeout):
        assert name == "glm54_pending"
        return [WorkerProbe.glm54_pending(NS(rank=i, model_runner=runner)) for i in range(8)]

    engine = NS(
        engine_core=NS(engine_core=NS(scheduler=scheduler)),
        vllm_config=NS(scheduler_config=NS(async_scheduling=False)),
        add_request=add,
        step=step,
        has_unfinished_requests=scheduler.has_unfinished_requests,
        abort_request=lambda ids: scheduler.finish_requests(ids, aborted()),
        reset_prefix_cache=(lambda **kw: True) if skip_preemption else scheduler.reset_prefix_cache,
    )
    llm = NS(
        llm_engine=engine,
        get_tokenizer=lambda: NS(encode=lambda *a, **kw: [1, 2]),
        collective_rpc=rpc,
    )
    info = {}
    if skip_preemption:
        with pytest.raises(CheckFailed, match="missing_preemption_evidence"):
            check_lifecycle(llm, info)
    else:
        check_lifecycle(llm, info)
        assert info["preemptions"] == 1 and info["cancel_after_core0"] == "PASS"
        assert not live and not store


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
    model = toy.build(adapter, capacity=129)
    config = model.vllm_config
    config.model_config.enforce_eager = False
    config.model_config.dtype = torch.float32
    config.model_config.max_model_len = 4096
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
        prepared = PreparedBatch((), NS(), NS())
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
    assert all(
        e.replays == (2 if size == 1 else 1) for (_, _, size), e in manager.stage_graphs.items()
    )


def test_stage_profile_disposal_and_partial_capture(stage_graphs):
    model, runner, manager, layout = stage_graphs
    manager.warmup(runner, layout, profile_only=True)
    assert manager.stage_graphs and not manager.capture_inventory(layout)
    manager.discard_profile_captures()
    assert not manager.stage_graphs and manager.graph_pool is None
    model.fail_at = model.loop_layout.first_loop_end
    with pytest.raises(RuntimeError, match="synthetic layer failure"):
        manager.warmup(runner, layout)
    assert not manager.stage_graphs and not manager.warming_up and not manager.warmed_up
    assert manager.get_padded_num_reqs(1) is None


def test_stage_tp_collective_order_and_inventory(monkeypatch, stage_graphs):
    from vllm_rlt.worker import npu_graph, parallel_graph

    model, runner, manager, layout = stage_graphs
    runner.parallel_config.tensor_parallel_size = 8
    for module in (npu_graph, parallel_graph):
        monkeypatch.setattr(module, "get_tp_group", lambda: NS(cpu_group="tp"))

    def gather(peers, local, *, group):
        assert group == "tp" and len(peers) == 8
        peers[:] = [local] * 7 + [None]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="capture plans"):
        manager.warmup(runner, layout)
    assert not model.ranges
    runner.attn_groups.append([NS(backend=object)])
    with pytest.raises(ValueError, match="SFA"):
        manager.warmup(runner, layout)
    runner.attn_groups.pop()
    runner.parallel_config.tensor_parallel_size = 1
    manager.warmup(runner, layout)
    del manager.stage_graphs[LoopOp.CORE, 1, 4]
    assert len(manager.capture_inventory(layout)) == 1
    runner.parallel_config.tensor_parallel_size = 8
    monkeypatch.setattr(parallel_graph, "_supports_tp_graphs", lambda runner: True)
    assert parallel_graph.coordinate_tp_graphs(runner, manager, layout)
    assert not manager.full_decode_sizes


@pytest.fixture
def prefill_graphs(stage_graphs, monkeypatch):
    from vllm.forward_context import get_forward_context

    model, runner, manager, layout = stage_graphs
    model.vllm_config.additional_config = {"rlt_ascend_prefill_tokens": 128}
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.attention.attention_v1",
        NS(AscendAttentionState=NS(PrefillNoCache="fresh")),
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
            assert batch.attn_state == "fresh" and batch.is_prefilling_np.tolist() == [True]
            assert batch.has_prefill and not batch.decode_graph_eligible
            assert batch.prefill_len_np.tolist() == [batch.max_query_len]
            assert not batch.is_padding.any()
            assert batch.num_reqs == 1
            torch.testing.assert_close(batch.positions, torch.arange(batch.max_query_len))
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
        manager.replay_stage(LoopOp.PRELUDE, 0, positions, ids, metadata, prefill=True)


def test_prefill_inventory_does_not_alias_decode(prefill_graphs):
    from vllm.config import CUDAGraphMode

    from vllm_rlt.worker.parallel_graph import _intersect_inventories

    model, runner, manager, layout, metadata = prefill_graphs
    model.vllm_config.additional_config["rlt_ascend_prefill_tokens"] = 4
    metadata["sfa"].num_actual_tokens = 4
    manager.warmup(runner, layout)
    local = (manager.mode, manager.capture_inventory(layout))
    assert ("prefill", 4) in local[1] and (CUDAGraphMode.FULL, 4) in local[1]
    peer = dict(local[1])
    del peer["prefill", 4]
    _intersect_inventories(manager, local, [local] * 7 + [(manager.mode, peer)])
    assert not manager.exact_prefill_sizes and manager.full_decode_sizes == (1, 4)
    manager.discard_profile_captures()
    assert not manager.prefill_graphs


def test_prefill_rejects_cached_mixed_and_multirow_batches():
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    graphs = NS(mode=CUDAGraphMode.FULL_DECODE_ONLY, exact_prefill_sizes=(128,))
    runner = NS(parallel_config=NS(tensor_parallel_size=8), _loop_cudagraph_manager=graphs)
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
    runner.block_tables = NS(block_sizes=[128, 64])
    config.additional_config = {"rlt_ascend_prefill_buckets": [128, 64, 64]}
    manager.warmup(runner, layout)
    assert manager.exact_prefill_sizes == (64, 128)
    assert [manager.prefill_capacity(n) for n in (1, 25, 64, 65, 128, 129)] == [
        None,
        64,
        64,
        128,
        128,
        None,
    ]
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    ctx = NS(attn_metadata=metadata, all_moe_layers=None, moe_layer_index=0)
    for page, (n, cap) in enumerate(((25, 64), (65, 128), (128, 128), (25, 64))):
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
                assert step.prefill_bucket == (cap if cap > n else None)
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
    with pytest.raises(ValueError, match="limit"):
        manager.warmup(runner, layout)


@pytest.mark.parametrize(("tp", "dp"), [(2, 4), (4, 2), (1, 8)])
def test_ep_graph_inventory_across_replicas_and_idle_forward(stage_graphs, monkeypatch, tp, dp):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    from vllm_rlt.worker import npu_graph, parallel_graph

    model, runner, manager, layout = stage_graphs
    model.vllm_config.device_config = NS(device_type="npu")
    runner.vllm_config = model.vllm_config
    runner.fast_prefill = None
    runner._supports_input_layout = lambda spans: True
    runner.vllm_config.additional_config = {}
    runner.vllm_config.lora_config = runner.vllm_config.kv_transfer_config = None
    runner.vllm_config.speculative_config = None
    pc = runner.parallel_config
    pc.tensor_parallel_size = pc.world_size = tp
    pc.data_parallel_size = dp
    pc.enable_expert_parallel = True
    ep = NS(world_size=tp * dp, cpu_group="ep")
    for module in (parallel_graph, npu_graph):
        monkeypatch.setattr(module, "get_ep_group", lambda: ep)
    monkeypatch.setattr(parallel_graph, "get_dp_group", lambda: NS(cpu_group="dp"))

    def gather(plans, local, group):
        assert len(plans) == tp * dp
        plans[:] = [local] * len(plans)
        if len(local) == 2:
            assert group == ("ep" if tp > 1 else "dp")
            mode, entries = local
            other = dict(entries)
            del other[CUDAGraphMode.FULL, 4]
            plans[-1] = mode, other
        else:
            assert group == "ep"

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    manager.warmup(runner, layout)
    assert parallel_graph.coordinate_dp_graphs(runner, manager, layout)
    assert manager.full_decode_sizes == (1,)
    assert manager.get_padded_num_reqs(3) is None
    store = {"live": {5: object()}}
    ctx = NS(attn_metadata={}, all_moe_layers=None, moe_layer_index=0)
    with override_forward_context(ctx):
        for replay in (False, True):
            for op, depth in toy.STAGES:
                step = LoopExecution(op, (), store, {}, manager)
                step.is_dp_dummy = True
                step.dp_dummy_depth = depth
                step.is_uniform_decode = replay
                step.cudagraph_mode_override = CUDAGraphMode.FULL if replay else CUDAGraphMode.NONE
                live = store["live"][5]
                token = loop_execution.set(step)
                try:
                    out = model(
                        torch.zeros(1, dtype=torch.long), torch.zeros(3, 1, dtype=torch.long)
                    )
                finally:
                    loop_execution.reset(token)
                assert out.shape == (1, model.hidden_size) and store == {"live": {5: live}}
    assert all(
        e.replays == e.dummy_replays == int(size == 1)
        for (_, _, size), e in manager.stage_graphs.items()
    )


def test_dp_full_inputs_and_metadata_are_scoped_to_one_step(adapter, monkeypatch):
    from vllm.config import CUDAGraphMode

    from vllm_rlt.worker.model_runner import LoopModelRunner

    state = adapter.LoopGlmAscendModelState()
    state.vllm_config = NS(parallel_config=NS(data_parallel_size=4))
    pos = torch.zeros(3, 4)
    monkeypatch.setattr(NativeState, "prepare_inputs", lambda *_: {"positions": pos}, raising=False)
    embeds = torch.ones(4, 8)
    monkeypatch.setattr(NativeState, "dummy_inputs_embeds", lambda *_: embeds)
    batch = NS(num_tokens_after_padding=4, has_prefill=False)
    runner = NS(
        _loop_input_builder=Mock(),
        _loop_states={},
        _draft_states={},
        _loop_cudagraph_manager=Mock(),
    )
    seen = []

    def dummy():
        step = loop_execution.get()
        seen.append(step)
        assert step.is_dp_dummy and step.op is LoopOp.PRELUDE
        meta = state.prepare_attn(batch, CUDAGraphMode.FULL, (), None, [], None, for_capture=True)
        state.dummy_inputs_embeds(4)
        state.prepare_inputs(batch, NS())
        assert step.dp_full_attn[1] is meta and step.dp_full_extra_inputs["positions"] is pos
        assert step.dp_full_extra_inputs["inputs_embeds"] is embeds
        assert torch.count_nonzero(embeds) == 0
        assert step.is_uniform_decode
        raise RuntimeError("dummy stop")

    with pytest.raises(RuntimeError, match="dummy stop"):
        LoopModelRunner.execute_dp_dummy_batch(runner, LoopOp.PRELUDE, run_dummy=dummy)
    assert loop_execution.get() is None
    assert seen[0].dp_full_attn is None and seen[0].dp_full_extra_inputs is None
