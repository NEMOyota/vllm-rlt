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
        self._write_policy(self.prefer_running, Path(os.environ["W_RUN"]))

    def _write_policy(self, enabled, folder):
        # In ff603f6 the ready queue consults this cached flag as well as the layout.
        self.layout = replace(self.layout, prefer_running_core=enabled)
        self._core_fcfs = self.layout.prefer_running_core and not self._priority_policy
        (folder / "policy.json").write_text(
            json.dumps(
                dict(prefer_running_core=self.layout.prefer_running_core, core_fcfs=self._core_fcfs)
            )
        )


class RunningFirst(Reference):
    prefer_running = True


class Resident(Reference):
    """The scheduler lives in EngineCore, outside the worker RPC group."""

    def set_pause_state(self, pause_state):
        # AsyncLLM's wait-mode pause drains the batch queue before resume.
        # The private run directory is shared with the client. No per-step polling.
        if pause_state.name == "UNPAUSED":
            root = Path(os.environ["W_RUN"])
            command = root / "next_policy.json"
            if command.is_file():
                arm = json.loads(command.read_text())["arm"]
                if (
                    arm not in ("control", "active")
                    or self.has_requests()
                    or self._submissions_by_output_id
                ):
                    raise RuntimeError("unsafe_fcfs_transition")
                self._write_policy(arm == "active", root / arm)
                command.unlink()
        super().set_pause_state(pause_state)
