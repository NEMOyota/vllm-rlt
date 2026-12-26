"""MRv2 metadata and embedding callbacks for staged Ascend GLM execution."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm_ascend.worker.v2.model_states.default import AscendModelState

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.worker.loop_execution import loop_execution, prepare_cached_attn_metadata
from vllm_rlt.worker.npu_graph import AscendStagePlan

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


class LoopGlmAscendModelState(AscendModelState):
    """Leave MRoPE and both attention banks under the native runner's ownership."""

    supports_tp_ep_graph_padding = True

    def _prefill_view(self, batch: AscendInputBatch, slots: torch.Tensor) -> AscendInputBatch:
        """Give SFA a fixed causal suffix without advancing the live request.

        TND requires the last query offset to equal the physical token count.
        Keep offsets private to the bucket. Never change the offsets MRv2 uses
        for writing slots, computing positions, or sampling the last live row.
        """
        capacity = batch.num_tokens_after_padding
        if batch.num_reqs_after_padding != 1 or slots.shape[1] != capacity:
            raise ValueError("Expected one fresh Ascend prefill with bucket-sized slots")
        if not hasattr(self, "_bucket_lengths"):
            self._bucket_lengths: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if capacity not in self._bucket_lengths:
            offsets = torch.tensor([0, capacity], dtype=torch.int32)
            self._bucket_lengths[capacity] = offsets, offsets.to(batch.query_start_loc.device)
        cpu, device = self._bucket_lengths[capacity]
        view = copy(batch)
        view.num_tokens = view.max_query_len = capacity
        view.query_start_loc, view.query_start_loc_np = device, cpu.numpy()
        view.seq_lens, view.seq_lens_cpu_upper_bound = device[1:], cpu[1:]
        view.seq_lens_np = view.num_scheduled_tokens = view.prefill_len_np = cpu[1:].numpy()
        if capacity > batch.num_tokens:
            slots[:, batch.num_tokens :].fill_(PAD_SLOT_ID)
        return view

    def supports_tp_graph_padding(self, runner: Any) -> bool:
        return runner.parallel_config.data_parallel_size == 1 and self._supports_sfa(runner)

    def supports_dp_graph_padding(self, runner: Any) -> bool:
        parallel = runner.parallel_config
        return (
            parallel.data_parallel_size > 1
            and parallel.enable_expert_parallel
            and parallel.world_size == parallel.tensor_parallel_size
            and self._supports_sfa(runner)
        )

    @staticmethod
    def _supports_sfa(runner: Any) -> bool:
        # SFA consumes persistent device tensors. Unlike Ouro's FIA backend,
        # it has no per-launch host length task to rebind.
        from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
        from vllm_ascend.attention.sfa_v1 import AscendSFABackend

        backends = {g.backend for groups in runner.attn_groups for g in groups}
        return (
            runner.pcp_manager is None
            and runner.dcp_size == 1
            and runner.ubatch_runner is None
            and bool(backends)
            and all(issubclass(b, (AscendSFABackend, AscendSFAIndexerBackend)) for b in backends)
        )

    def create_loop_graph_capture(
        self, runner: Any, *, has_prefill_shapes: bool
    ) -> AscendStagePlan:
        if has_prefill_shapes or not (
            self.supports_tp_graph_padding(runner) or self.supports_dp_graph_padding(runner)
        ):
            raise ValueError("GLM Ascend stage graphs require decode-only SFA attention")
        outer = runner.get_model()
        return getattr(outer, "language_model", outer).model.decode_graph_plan()

    def dummy_inputs_embeds(
        self, num_tokens: int, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        # MRv2 bypasses prepare_inputs_embeds on idle replicas. Prelude
        # must replay with the same embedding layout as its live peers.
        embeds = super().dummy_inputs_embeds(num_tokens, input_ids)
        step = loop_execution.get()
        if step is not None and step.is_dp_dummy:
            # The native scratch buffer may still contain the previous
            # request's embeddings. Idle Prelude has no live input rows.
            if step.op is LoopOp.PRELUDE:
                embeds.zero_()
            if step.dp_full_attn is not None:
                step.dp_full_extra_inputs = {"inputs_embeds": embeds}
        return embeds

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: AscendInputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        step = loop_execution.get()
        if step is not None and step.op is not LoopOp.PRELUDE:
            return self.dummy_inputs_embeds(input_batch.num_tokens_after_padding)
        embeds = super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)
        if step is not None and step.dp_full_attn is not None:
            step.dp_full_extra_inputs = {"inputs_embeds": embeds}
        return embeds

    def prepare_inputs(
        self, input_batch: AscendInputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        inputs = super().prepare_inputs(input_batch, req_states)
        step = loop_execution.get()
        if step is not None and step.dp_full_attn is not None:
            # Preserve MRv2's MRoPE axes through the FULL dispatch proxy.
            step.dp_full_extra_inputs = {**(step.dp_full_extra_inputs or {}), **inputs}
        return inputs

    def prepare_attn(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        native = super().prepare_attn
        step = loop_execution.get()
        if step is not None and step.is_dp_dummy:
            # Dummy requests bypass LoopInputBuilder in MRv2.
            step.cudagraph_mode_override = cudagraph_mode
            step.is_uniform_decode = cudagraph_mode is CUDAGraphMode.FULL
            step.num_tokens_after_padding = input_batch.num_tokens_after_padding

        def build(mode: CUDAGraphMode) -> dict[str, Any]:
            batch = input_batch
            if (for_capture and input_batch.has_prefill) or (
                step is not None and step.prefill_bucket is not None
            ):
                batch = self._prefill_view(input_batch, slot_mappings)
            return native(
                batch,
                mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )

        self.attn_metadata = prepare_cached_attn_metadata(
            step,
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
            build=build,
        )
        if (
            step is not None
            and cudagraph_mode is CUDAGraphMode.FULL
            and self.vllm_config.parallel_config.data_parallel_size > 1
        ):
            step.dp_full_attn = (input_batch, self.attn_metadata, slot_mappings)
        return self.attn_metadata
