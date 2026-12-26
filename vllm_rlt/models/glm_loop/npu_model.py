"""RLT stages for the native vLLM-Ascend GLM-5.4 text backbone."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.utils import extract_layer_index
from vllm.sequence import IntermediateTensors
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.models.glm54.loop import interleaved_rope
from vllm_ascend.models.glm54.model import Glm54ForCausalLM, Glm54Model
from vllm_ascend.models.glm54.multimodal import Glm54ForConditionalGeneration

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.glm_loop.config import (
    GlmLoopStageConfig,
    GlmLoopTopkPlan,
    resolve_boundary_topk_anchors,
    resolve_glm_loop_stage_config,
)
from vllm_rlt.models.glm_loop.npu_model_state import LoopGlmAscendModelState
from vllm_rlt.models.glm_loop.state import (
    GlmLoopBatchState,
    fill_empty_topk,
    pop_and_pack_stage_states,
    store_stage_states,
)
from vllm_rlt.parallel import uses_ascend_ep, validate_dp_parallel_config
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
from vllm_rlt.worker.npu_graph import AscendStagePlan, LoopAscendGraphManager


@dataclass(frozen=True, slots=True)
class _Runtime:
    stages: GlmLoopStageConfig
    topk: GlmLoopTopkPlan
    buffers: dict[int, torch.Tensor]
    moe_offsets: tuple[int, ...]


def _check_config(config: Any) -> None:
    mode = getattr(getattr(config, "compilation_config", None), "cudagraph_mode", None)
    if not config.model_config.enforce_eager and mode is not CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("GLM-5.4 on RLT Ascend requires --enforce-eager or FULL_DECODE_ONLY")
    parallel = config.parallel_config
    if parallel.data_parallel_size > 1:
        if not uses_ascend_ep(config):
            raise ValueError("GLM-5.4 Ascend data_parallel_size > 1 requires expert parallelism")
        validate_dp_parallel_config(parallel)
        options = getattr(config, "additional_config", None) or {}
        if "rlt_ascend_prefill_buckets" in options or "rlt_ascend_prefill_tokens" in options:
            raise ValueError("Ascend prefill graphs currently require DP=1")
        # Native idle batches join a fine-grained LM head on every forward.
        # Staged execution samples only on Coda.
        fine_tp = getattr(get_ascend_config(), "finegrained_tp_config", None)
        if getattr(fine_tp, "lmhead_tensor_parallel_size", 1) > 1:
            raise ValueError("Ascend staged DP does not support fine-grained LM head TP")
    for name in (
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel, name) != 1:
            raise ValueError(f"GLM-5.4 on RLT Ascend requires {name}=1")
    for name in ("enable_dbo", "use_ubatching", "enable_eplb"):
        if getattr(parallel, name, False):
            raise ValueError(f"GLM-5.4 on RLT Ascend does not support {name}")
    for name in ("speculative_config", "kv_transfer_config", "lora_config"):
        if getattr(config, name, None) is not None:
            raise ValueError(f"GLM-5.4 on RLT Ascend does not support {name}")
    if config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("GLM-5.4 requires the hybrid KV cache manager")
    if config.cache_config.enable_prefix_caching:
        raise ValueError("GLM-5.4 on RLT Ascend requires --no-enable-prefix-caching")
    if getattr(config.attention_config, "hisparse_config", None) is not None:
        raise ValueError("GLM-5.4 on RLT Ascend does not support HiSparse")
    if get_ascend_config().sparse_kv_offload_config.enabled:
        raise ValueError("GLM-5.4 on RLT Ascend does not support sparse KV offload")


def _moe_offsets(layout: Any, registered: list[str]) -> tuple[int, ...]:
    """Count actual expert calls before each slot, including reused physical experts."""
    indices = [extract_layer_index(name) for name in registered]
    experts = set(indices)
    calls = 0
    offsets = []
    for slot in range(layout.effective_layers):
        offsets.append(calls)
        # Only later cycles reuse an earlier MLP. Native Coda layers are
        # constructed with their expanded slot prefixes, even though those
        # weights are loaded from lower, physical checkpoint indices.
        shared = layout.first_loop_end <= slot < layout.coda_start
        owner = layout.physical_layer(slot) if shared else slot
        if owner in experts:
            if calls >= len(indices) or indices[calls] != owner:
                raise ValueError(f"Unexpected GLM-5.4 MoE call order at slot {slot}")
            calls += 1
    if calls != len(indices):
        raise ValueError("Unexpected extra entries in GLM-5.4 MoE call order")
    return tuple(offsets)


def _bind_anchors(
    model: Glm54Model, cfg: GlmLoopStageConfig, plan: GlmLoopTopkPlan
) -> dict[int, torch.Tensor]:
    impls = model.attention_impls
    capacity = model.vllm_config.scheduler_config.max_num_batched_tokens
    buffers: dict[int, torch.Tensor] = {}
    storage: set[int] = set()
    for anchor in plan.all_boundary_anchors:
        owner = impls[anchor]
        if owner.skip_topk or not owner.has_indexer or not owner.use_index_cache:
            raise ValueError(f"GLM-5.4 anchor {anchor} cannot refresh its shared indices")
        buf = getattr(owner, "topk_indices_buffer", None)
        if (
            not isinstance(buf, torch.Tensor)
            or buf.dtype != torch.int32
            or buf.ndim != 2
            or buf.shape[1] != cfg.index_topk
            or buf.shape[0] < capacity
            or not buf.is_contiguous()
            or buf.device.type != model.device
        ):
            raise ValueError(f"Invalid GLM-5.4 Top-K buffer at anchor {anchor}")
        ptr = buf.untyped_storage().data_ptr()
        if ptr in storage:
            raise ValueError(f"GLM-5.4 anchor {anchor} aliases another anchor")
        storage.add(ptr)
        buffers[anchor] = buf

    pattern = model.config.index_topk_pattern
    for slot in range(cfg.first_cycle_start, cfg.first_loop_end):
        anchor = pattern.rfind("F", 0, slot + 1)
        buf = buffers[anchor]
        first = impls[slot]
        later = impls[slot + cfg.loop_layers]
        # The later implementation delegates to its physical source. Merely
        # checking buffer identity misses swaps within a shared indexer group.
        if (
            first.skip_topk != (slot != anchor)
            or not later.skip_topk
            or later.has_indexer
            or later._cache_ref()._source_ref().impl is not first
        ):
            raise ValueError(f"Invalid GLM-5.4 indexer or window source for Core slot {slot}")
        for impl in (first, later):
            other = getattr(impl, "topk_indices_buffer", None)
            if other is not buf and (
                not isinstance(other, torch.Tensor)
                or other.device != buf.device
                or other.dtype != buf.dtype
                or other.shape != buf.shape
                or other.stride() != buf.stride()
                or other.data_ptr() != buf.data_ptr()
            ):
                raise ValueError(f"Core slot {slot} does not share Top-K anchor {anchor}")
    return buffers


class LoopGlmModel(Glm54Model):
    """Execute one half-open slot range per forward, retaining the native layers."""

    _rlt: _Runtime | None = None

    def validate_rlt_runtime(self) -> None:
        if self._rlt is not None:
            return
        _check_config(self.vllm_config)
        cfg = resolve_glm_loop_stage_config(self.config)
        layout = self.loop_layout
        if (
            cfg.cycles != 2
            or layout.start != cfg.first_cycle_start
            or layout.first_loop_end != cfg.first_loop_end
            or layout.coda_start != cfg.first_coda_slot
            or self.end_layer != cfg.effective_layers
            or len(self.attention_impls) != cfg.effective_layers
            or len(self.damp_gates) != cfg.cycles
            or self.aux_hidden_state_layers
        ):
            raise ValueError("Expected a two-cycle GLM-5.4 backbone with one gate per Core")
        pattern = self.config.index_topk_pattern
        plan = resolve_boundary_topk_anchors(cfg, pattern)
        if set(pattern) - {"F", "S"} or "F" in pattern[cfg.first_loop_end : cfg.first_coda_slot]:
            raise ValueError("Invalid GLM-5.4 indexer pattern for shared Core slots")
        self._rlt = _Runtime(
            cfg,
            plan,
            _bind_anchors(self, cfg, plan),
            _moe_offsets(layout, self.compilation_config.static_all_moe_layers),
        )

    def decode_graph_plan(self) -> AscendStagePlan:
        self.validate_rlt_runtime()
        assert self._rlt is not None
        return AscendStagePlan(
            self.hidden_size,
            self._run_region,
            (self._rlt.stages, self._rlt.topk.all_boundary_anchors, self._rlt.moe_offsets),
        )

    def _run_region(
        self,
        op: LoopOp,
        depth: int,
        positions: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Pure stage boundary shared by Eager and capture. No request bookkeeping."""
        runtime = self._rlt
        assert runtime is not None
        start, end = runtime.stages.slot_range_for_op(op, depth)
        if op is LoopOp.PRELUDE and hidden.ndim == 1:
            hidden = self.embed_input_ids(hidden)
        ctx = get_forward_context() if is_forward_context_available() else None
        previous = ctx.moe_layer_index if ctx is not None else 0
        try:
            if ctx is not None and ctx.all_moe_layers is not None:
                ctx.moe_layer_index = runtime.moe_offsets[start]
            if self.rope_frequency is not None:
                rope = interleaved_rope(
                    positions, self.rope_frequency, self.rope_axes, hidden.dtype
                )
                for impl in self.attention_impls:
                    impl.position_rope = rope
            pos = positions[0] if positions.ndim == 2 else positions
            # Native decoder layers can mutate the residual stream. Preserve
            # the original inputs for DampGate, which computes its own beta.
            core = op is LoopOp.CORE
            output, residual = self._run_layers(
                pos, hidden.clone() if core else hidden, None, start, end
            )
            if op is LoopOp.CODA:
                output = self.norm(output) if residual is None else self.norm(output, residual)[0]
                residual = None
            output = self._finish_region(output, residual, pos.shape[0])
            return self.damp_gates[depth](hidden, output) if core else output
        finally:
            if ctx is not None:
                ctx.moe_layer_index = previous
            for impl in self.attention_impls:
                impl.position_rope = None

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        step = loop_execution.get()
        if step is None:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
        if intermediate_tensors is not None:
            raise ValueError("GLM-5.4 RLT stages do not accept pipeline intermediates")
        if self._rlt is None:
            self.validate_rlt_runtime()
        runtime = self._rlt
        assert runtime is not None
        spans = step.ordered_spans
        if step.is_dp_dummy:
            if spans or step.spans or self.vllm_config.parallel_config.data_parallel_size <= 1:
                raise ValueError("Expected an empty Ascend DP dummy")
            # Only Core has depth-specific graph keys. Coda consumes the
            # last Core state but has just one capture, like Prelude.
            depth = step.dp_dummy_depth if step.op is LoopOp.CORE else 0
        elif spans:
            depth = spans[0].depth if step.op is LoopOp.CORE else 0
        else:
            raise ValueError("GLM-5.4 Ascend requires live ordered spans")
        if step.op is LoopOp.CORE and (
            not 0 <= depth < runtime.stages.cycles or any(s.depth != depth for s in spans)
        ):
            raise ValueError("GLM-5.4 CORE requires a valid uniform depth")
        if len(spans) > 1 and len({(s.request_id, s.token_start) for s in spans}) != len(spans):
            raise ValueError("Duplicate GLM-5.4 stage span")
        rows = positions.shape[-1]
        if (
            rows > self.vllm_config.scheduler_config.max_num_batched_tokens
            or sum(span.token_count for span in spans) > rows
        ):
            raise ValueError("GLM-5.4 stage row count exceeds input or Top-K capacity")
        if step.op is LoopOp.PRELUDE:
            hidden = input_ids if inputs_embeds is None else inputs_embeds
            if hidden is None:
                raise ValueError("GLM-5.4 Prelude needs token IDs or embeddings")
        elif step.is_dp_dummy:
            # Participate in the same TP/EP collectives on MRv2's all-PAD
            # slots. No request state or live Top-K history belongs to this step.
            for anchor in runtime.topk.anchors_consumed_by_stage(step.op, depth):
                fill_empty_topk(runtime.buffers[anchor], 0, rows)
            hidden = torch.zeros(
                (rows, self.hidden_size),
                device=positions.device,
                dtype=self.vllm_config.model_config.dtype,
            )
        elif step.op in (LoopOp.CORE, LoopOp.CODA):
            hidden = _restore(step, depth, rows, runtime)
        else:
            raise ValueError(f"Unsupported GLM-5.4 stage {step.op}")
        replay = step.cudagraph_mode_override is CUDAGraphMode.FULL
        if replay:
            manager = step.cudagraph_manager
            if not isinstance(manager, LoopAscendGraphManager) or step.is_uniform_decode is None:
                raise RuntimeError("Invalid GLM Ascend FULL stage dispatch")
            output = manager.replay_stage(
                step.op,
                depth,
                positions,
                hidden,
                get_forward_context().attn_metadata,
                prefill=not step.is_uniform_decode,
                dummy=step.is_dp_dummy,
            )
        else:
            output = self._run_region(step.op, depth, positions, hidden)
        if step.op is not LoopOp.CODA and not step.is_dp_dummy:
            _save(step, depth, output, runtime, from_graph=replay)
        return output


def _save(
    step: LoopExecution,
    depth: int,
    hidden: torch.Tensor,
    runtime: _Runtime,
    *,
    from_graph: bool = False,
) -> None:
    anchors = runtime.topk.anchors_for_next_stage(step.op, depth, runtime.stages.cycles)
    source = (step.op.value, depth)
    prepared = step.prepared_batch
    if not anchors and prepared is not None and prepared.keep_model_state:
        prepared.packed_state = GlmLoopBatchState(
            hidden.unsqueeze(0),
            None,
            step.ordered_spans,
            step.states_by_request,
            runtime.buffers,
            (),
            source_stage=source,
            from_graph=from_graph,
        )
        return
    # Always snapshot live Top-K rows before returning from Core[0], even
    # when the next step will use exactly the same PreparedBatch.
    store_stage_states(
        step.states_by_request,
        step.ordered_spans,
        hidden,
        None,
        runtime.buffers,
        anchors,
        clone=from_graph,
        source_stage=source,
    )


def _restore(step: LoopExecution, depth: int, rows: int, runtime: _Runtime) -> torch.Tensor:
    previous = runtime.stages.cycles if step.op is LoopOp.CODA else depth
    source = (LoopOp.CORE.value, previous - 1) if previous else (LoopOp.PRELUDE.value, 0)
    anchors = runtime.topk.anchors_consumed_by_stage(step.op, depth)
    prepared = step.prepared_batch
    if prepared is not None and prepared.packed_state is not None:
        packed = prepared.packed_state
        if (
            isinstance(packed, GlmLoopBatchState)
            and not anchors
            and packed.source_stage == source
            and packed.matches_spans(step.ordered_spans)
            and packed.hidden.shape[0] == rows
        ):
            prepared.packed_state = None
            return packed.hidden
        prepared.unpack_state()
    hidden, _ = pop_and_pack_stage_states(
        step.states_by_request,
        step.ordered_spans,
        rows,
        runtime.buffers,
        anchors,
        expect_beta=False,
        expected_source_stage=source,
    )
    if anchors and is_forward_context_available():
        # CATLASS translation keys use tensor identity. Restoring logical rows
        # in place changes the generation without changing that identity.
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            for item in metadata.values():
                translation = getattr(item, "catlass_qsfa_translation", None)
                if translation is not None:
                    translation.slots = None
    return hidden


class LoopGlmForCausalLM(Glm54ForCausalLM):
    model_cls = LoopGlmModel
    rlt_loop_ops = True

    def validate_rlt_runtime(self) -> None:
        self.model.validate_rlt_runtime()

    @classmethod
    def get_model_state_cls(cls) -> type[LoopGlmAscendModelState]:
        return LoopGlmAscendModelState


class LoopGlmForConditionalGeneration(Glm54ForConditionalGeneration):
    """Native wrapper constructs the nested LM through the model registry."""

    rlt_loop_ops = True

    def validate_rlt_runtime(self) -> None:
        if not self.multimodal_config.language_model_only:
            raise ValueError("GLM-5.4 on RLT Ascend requires --language-model-only")
        if not isinstance(self.language_model.model, LoopGlmModel):
            raise ValueError("GLM-5.4 nested LM was not registered with the RLT adapter")
        self.language_model.validate_rlt_runtime()

    @classmethod
    def get_model_state_cls(cls) -> type[LoopGlmAscendModelState]:
        return LoopGlmAscendModelState
