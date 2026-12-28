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
        requests = batch.num_reqs_after_padding
        padding = capacity - batch.num_tokens
        if padding < 0 or requests < 1 or slots.shape[1] != capacity:
            raise ValueError("Expected an Ascend prefill with bucket-sized slots")
        if not hasattr(self, "_bucket_lengths"):
            self._bucket_lengths: dict[tuple[int, int], torch.Tensor] = {}
        key = capacity, requests
        if key not in self._bucket_lengths:
            # Single-request lengths are constant, including the causal suffix.
            # Initialize them only once instead of launching copies on each step.
            storage = batch.query_start_loc.new_empty(2 * requests + 1)
            storage[requests : requests + 1].fill_(capacity)
            if requests == 1:
                storage[:1].zero_()
                storage[-1:].fill_(capacity)
            self._bucket_lengths[key] = storage
        storage = self._bucket_lengths[key]
        view = copy(batch)
        view.num_tokens = capacity
        view.query_start_loc = storage[: requests + 1]
        view.seq_lens = storage[requests + 1 :]
        # One bucket can replay different prompt splits and decode contexts.
        # Bind the native device lengths directly, without a host round trip.
        if requests > 1:
            view.query_start_loc[:-1].copy_(batch.query_start_loc[:-1])
            view.seq_lens.copy_(batch.seq_lens[:requests])
            if padding:
                view.seq_lens[-1:].add_(padding)
        step = loop_execution.get()
        if step is not None and step.prefill_bucket is not None:
            view.max_query_len = step.prefill_bucket.max_query_len
        if padding:
            view.query_start_loc_np = batch.query_start_loc_np.copy()
            view.query_start_loc_np[-1] = capacity
            view.seq_lens_np = batch.seq_lens_np[:requests].copy()
            view.seq_lens_np[-1] += padding
            view.seq_lens_cpu_upper_bound = batch.seq_lens_cpu_upper_bound.clone()
            view.seq_lens_cpu_upper_bound[-1] += padding
            view.num_scheduled_tokens = batch.num_scheduled_tokens.copy()
            view.num_scheduled_tokens[-1] += padding
            view.prefill_len_np = batch.prefill_len_np.copy()
            view.prefill_len_np[-1] += padding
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
                "GLM Ascend stage graphs require SFA, native decode-only mode and no sleep mode"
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
