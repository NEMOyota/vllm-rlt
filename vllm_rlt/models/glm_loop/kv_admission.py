"""Optional full-input admission for the GLM hybrid KV pool."""

from __future__ import annotations

from typing import Any

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.models.glm_loop.config import is_glm_loop_text_config


class GlmKvAdmissionScheduler(LoopAsyncScheduler):
    """Use the existing full-fit reservation check for newly admitted GLM prompts."""

    def __init__(self, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        cfg = vllm_config.scheduler_config
        if not (
            cfg.async_scheduling
            and cfg.enable_chunked_prefill
            and is_glm_loop_text_config(vllm_config.model_config.hf_text_config)
        ):
            raise ValueError("GLM KV admission requires async GLM with chunked prefill")
        super().__init__(vllm_config, *args, **kwargs)
        self._reserve_full_input = cfg.scheduler_reserve_full_isl
