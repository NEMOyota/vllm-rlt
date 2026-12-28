"""TP8/DP1-only switch for #308's GLM layout policy on the unmodified #315 scheduler."""

import json
import os
from dataclasses import replace
from pathlib import Path

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.models.glm_loop.config import is_glm_loop_text_config


class Reference(LoopAsyncScheduler):
    prefer_running = False

    def __init__(self, vllm_config, *args, **kwargs):
        super().__init__(vllm_config, *args, **kwargs)
        if (
            not is_glm_loop_text_config(vllm_config.model_config.hf_text_config)
            or vllm_config.parallel_config.data_parallel_size != 1
            or self._priority_policy
        ):
            raise ValueError("This comparison requires GLM-5.4, DP1 and FCFS")
        # In ff603f6 the ready queue consults this cached flag, initialized once
        # from LoopLayout. Change both before any requests reach the engine.
        self.layout = replace(self.layout, prefer_running_core=self.prefer_running)
        self._core_fcfs = self.layout.prefer_running_core and not self._priority_policy
        path = Path(os.environ["W_RUN"]) / "policy.json"
        path.write_text(
            json.dumps(
                dict(prefer_running_core=self.layout.prefer_running_core, core_fcfs=self._core_fcfs)
            )
        )


class RunningFirst(Reference):
    prefer_running = True
