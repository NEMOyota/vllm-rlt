"""MRv2 metadata and embedding callbacks for staged Ascend GLM execution."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm_ascend.worker.v2.model_states.default import AscendModelState

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.worker.loop_execution import loop_execution
from vllm_rlt.worker.npu_graph import AscendStagePlan, LoopAscendModelStateMixin

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


class LoopGlmAscendModelState(LoopAscendModelStateMixin, AscendModelState):
    """Leave MRoPE and both attention banks under the native runner's ownership."""

    def _prefill_view(self, batch: AscendInputBatch, slots: torch.Tensor) -> AscendInputBatch:
        """Give SFA a fixed causal suffix without advancing the live request.

        TND requires the last query offset to equal the physical token count.
        Keep offsets private to the bucket. Never change the offsets MRv2 uses
        for writing slots, computing positions, or sampling the last live row.
        """
        capacity = batch.num_tokens_after_padding
        if batch.num_reqs_after_padding != 1 or slots.shape[1] != capacity:
            raise ValueError("Expected one Ascend prefill with bucket-sized slots")
        # Query offsets count only this chunk. Sequence lengths include history.
        # Both arrays have stable addresses for the exact captured position.
        start = int(batch.seq_lens_np[0]) - batch.num_tokens
        step = loop_execution.get()
        if (
            start < 0
            or (start and batch.num_tokens != capacity)
            or (
                step is not None
                and step.prefill_bucket is not None
                and step.spans[0].token_start != start
            )
        ):
            raise ValueError("Ascend prefill history disagrees with captured chunk")
        key = start, capacity
        if not hasattr(self, "_bucket_lengths"):
            self._bucket_lengths: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        if key not in self._bucket_lengths:
            lengths = torch.tensor([0, capacity, start + capacity], dtype=torch.int32)
            self._bucket_lengths[key] = lengths, lengths.to(batch.query_start_loc.device)
        cpu, device = self._bucket_lengths[key]
        view = copy(batch)
        view.num_tokens = view.max_query_len = capacity
        view.query_start_loc, view.query_start_loc_np = device[:2], cpu[:2].numpy()
        view.seq_lens, view.seq_lens_cpu_upper_bound = device[2:], cpu[2:]
        view.num_scheduled_tokens = cpu[1:2].numpy()
        view.seq_lens_np = view.prefill_len_np = cpu[2:].numpy()
        if capacity > batch.num_tokens:
            slots[:, batch.num_tokens :].fill_(PAD_SLOT_ID)
        return view

    def supports_graph_padding(self, runner: Any) -> bool:
        # SFA consumes persistent device tensors. Unlike Ouro's FIA backend,
        # it has no per-launch host length task to rebind.
        from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
        from vllm_ascend.attention.sfa_v1 import AscendSFABackend

        backends = {g.backend for groups in runner.attn_groups for g in groups}
        return (
            not runner.model_config.enable_sleep_mode
            and runner.pcp_manager is None
            and runner.dcp_size == 1
            and runner.ubatch_runner is None
            and bool(backends)
            and all(issubclass(b, (AscendSFABackend, AscendSFAIndexerBackend)) for b in backends)
        )

    def create_loop_graph_capture(
        self, runner: Any, *, has_prefill_shapes: bool
    ) -> AscendStagePlan:
        if has_prefill_shapes or not self.supports_graph_padding(runner):
            raise ValueError(
                "GLM Ascend stage graphs require decode-only SFA attention with sleep mode disabled"
            )
        outer = runner.get_model()
        return getattr(outer, "language_model", outer).model.decode_graph_plan()

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: AscendInputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        step = loop_execution.get()
        if step is not None and step.op is not LoopOp.PRELUDE:
            return self.dummy_inputs_embeds(input_batch.num_tokens_after_padding)
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)
