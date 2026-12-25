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
