"""Offline GLM depth probes, with one depth per entire KV history."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.core.state import _RequestState, _SpanProgress
from vllm_rlt.models.glm_loop.config import is_glm_loop_text_config


class GlmProbeScheduler(LoopAsyncScheduler):
    """Allow explicit one- and two-pass requests in a dedicated text engine.

    Each request owns completely independent KV. Changing depth requires a
    fresh request with the full committed prefix. No adaptive gate is assumed.
    """

    def __init__(self, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        cfg = vllm_config
        if not (
            cfg.scheduler_config.async_scheduling
            and is_glm_loop_text_config(cfg.model_config.hf_text_config)
            and not cfg.cache_config.enable_prefix_caching
            and cfg.kv_transfer_config is None
            and cfg.speculative_config is None
        ):
            raise ValueError("GLM probes need async, private KV without prefix caching or transfer")
        super().__init__(cfg, *args, **kwargs)
        if not self.options.ascend_probe_depths or self.layout.num_loops != 2:
            raise ValueError("Opt into rlt_ascend_probe_depths on a two-cycle GLM")
        self.layout = replace(self.layout, variable_depth=True)
        # Coda restore validates one producer depth per execution group.
        self._unified_coda = False

    def _plan_entry_span(
        self, state: _RequestState, budget: int, start: int, pending: _SpanProgress | None
    ) -> _SpanProgress | None:
        span = super()._plan_entry_span(state, budget, start, pending)
        if span is not None and span.prefill:
            # Base decode already honors target_loops. Match prefill, chunked
            # continuations and preemption recomputes to that same depth.
            span.depth_limit, _ = self._decode_limits(state.request)
        return span
