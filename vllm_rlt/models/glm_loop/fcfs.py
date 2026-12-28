"""Optional running-first scheduling for fixed-depth GLM serving."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from vllm.v1.request import RequestStatus

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.models.glm_loop.config import is_glm_loop_text_config


def mixed_prefill_limit(tokens: int, cycles: int, page_size: int) -> int:
    """Bound new prompt work across repeated Core passes, in whole KV pages."""
    if min(tokens, cycles, page_size) < 1:
        raise ValueError("Expected positive batch, cycle and KV block sizes")
    pages = max(1, tokens // (cycles * page_size))
    return min(tokens, pages * page_size)


class GlmFcfsScheduler(LoopAsyncScheduler):
    """Keep running requests first and shorten new chunks during streaming.

    The base scheduler owns ordering, aging, reservations, cancellation and
    receipts. The limit applies to new Prelude work only. A previously admitted
    span retains its original row count throughout both Core passes and Coda.
    """

    def __init__(
        self,
        vllm_config: Any,
        kv_cache_config: Any,
        structured_output_manager: Any,
        block_size: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        scheduler = vllm_config.scheduler_config
        if not (
            scheduler.async_scheduling
            and scheduler.enable_chunked_prefill
            and scheduler.policy == "fcfs"
            and is_glm_loop_text_config(vllm_config.model_config.hf_text_config)
            and vllm_config.parallel_config.data_parallel_size == 1
        ):
            raise ValueError("GlmFcfsScheduler needs async FCFS, chunked prefill and GLM DP1")
        super().__init__(
            vllm_config, kv_cache_config, structured_output_manager, block_size, *args, **kwargs
        )
        self.layout = replace(self.layout, prefer_running_core=True)
        self._core_fcfs = self.layout.prefer_running_core
        self.mixed_prefill_limit = mixed_prefill_limit(
            self.max_num_scheduled_tokens, self.layout.num_loops, block_size
        )
        self.mixed_budget_hits = 0

    def _prefill_capacity(self) -> int:
        available = super()._prefill_capacity()
        if available <= self.mixed_prefill_limit or not self._num_running_requests():
            return available
        # Include a stream whose next Core is already in flight. A preempted
        # request rebuilding its prompt does not count as a live decoder.
        for state in self._request_states.values():
            req = state.request
            if (
                req.status == RequestStatus.RUNNING
                and req.num_output_tokens
                and req.num_computed_tokens >= req.num_prompt_tokens
            ):
                self.mixed_budget_hits += 1
                return self.mixed_prefill_limit
        return available
