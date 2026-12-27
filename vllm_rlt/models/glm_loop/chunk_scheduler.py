"""Opt-in page-aligned prefill limits for the async GLM loop scheduler."""

from __future__ import annotations

from typing import Any

from vllm.v1.request import RequestStatus

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.models.glm_loop.config import is_glm_loop_text_config


def prefill_budget(max_tokens: int, slots: int, decoding: int, page: int) -> int:
    """Shrink the entry budget with decode occupancy, keeping at least one page."""
    if decoding < 0 or min(max_tokens, slots, page) < 1:
        raise ValueError("Invalid GLM prefill budget inputs")
    if not decoding or max_tokens <= page:
        return max_tokens
    available = max(0, slots - decoding)
    pages = max(1, max_tokens * available // (slots * page))
    return min(max_tokens, pages * page)


class GlmChunkScheduler(LoopAsyncScheduler):
    """Limit newly admitted prefill work. Keep the base window and commit protocol."""

    def __init__(
        self,
        vllm_config: Any,
        kv_cache_config: Any,
        structured_output_manager: Any,
        block_size: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        config = vllm_config.scheduler_config
        if not (
            config.async_scheduling
            and config.enable_chunked_prefill
            and is_glm_loop_text_config(vllm_config.model_config.hf_text_config)
        ):
            raise ValueError("GlmChunkScheduler requires async GLM with chunked prefill")
        super().__init__(
            vllm_config, kv_cache_config, structured_output_manager, block_size, *args, **kwargs
        )
        self._prefill_page = block_size
        self.prefill_budget_counts: dict[int, int] = {}

    def _prefill_capacity(self) -> int:
        # Account for in-flight work before reducing the new-admission budget.
        # A running request with a sampled token has finished its prompt. Count
        # it even if its next Core or Coda has already been submitted.
        capacity = super()._prefill_capacity()
        if not capacity:
            return 0
        decoding = sum(
            state.request.status == RequestStatus.RUNNING and state.request.num_output_tokens > 0
            for state in self._request_states.values()
        )
        limit = prefill_budget(
            self.max_num_scheduled_tokens, self.max_num_seqs, decoding, self._prefill_page
        )
        counts = self.prefill_budget_counts
        counts[limit] = counts.get(limit, 0) + 1
        # The base scheduler still clips individual entries to prefill_chunk_size.
        return min(capacity, limit)
