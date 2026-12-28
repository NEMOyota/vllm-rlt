"""Loop layout for GLM-5.4 checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.models.glm_loop.config import resolve_rlt_glm_loop_layout

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def glm_loop_layout(model_config: ModelConfig) -> LoopLayout:
    from vllm.platforms import current_platform

    glm_layout = resolve_rlt_glm_loop_layout(model_config.hf_text_config)
    return LoopLayout(
        num_loops=glm_layout.cycles,
        has_prelude=glm_layout.prelude_layers > 0,
        has_coda=glm_layout.coda_layers > 0,
        variable_depth=False,
        # Reuse the scheduler's running-first FCFS path on Ascend. The
        # scheduler independently excludes priority scheduling.
        prefer_running_core=current_platform.device_type == "npu",
    )
