"""Switch one isolated EngineCore between the GLM policy and dispatch controls."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

from vllm_rlt.models.glm_loop.fcfs import GlmFcfsScheduler

from vllm_rlt.worker.multiproc_executor import GlmAscendMultiprocExecutor

from . import ablation_plan as ap
from .measure import write


class StreamExecutor(GlmAscendMultiprocExecutor):
    """The executor and scheduler belong to the same local EngineCore process."""

    enabled = False
    fused = 0

    def can_fuse_step(self, step, non_block):
        if not self.enabled or not super().can_fuse_step(step, non_block):
            return False
        StreamExecutor.fused += 1
        return True


class StreamScheduler(GlmFcfsScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.root = Path(os.environ["W_RUN"])
        self.limit = self.mixed_prefill_limit
        arm = json.loads((self.root / "job.json").read_bytes())["arm"]
        self.folder = None
        if arm != "resident":
            self._switch(arm, self.root)

    def _switch(self, arm, folder):
        if arm not in ap.TOPICS["stream"].arms:
            raise ValueError(f"Unknown policy {arm}")
        self.folder = folder
        self.layout = replace(self.layout, prefer_running_core=arm != "control")
        self._core_fcfs = self.layout.prefer_running_core
        self.mixed_prefill_limit = (
            self.limit if arm in ("limited", "combined") else self.prefill_window
        )
        self.mixed_budget_hits = 0
        StreamExecutor.enabled = arm == "combined"
        StreamExecutor.fused = 0
        self._record()

    def _record(self):
        if self.folder is not None:
            write(
                self.folder / "policy.json",
                dict(
                    prefer_running_core=self.layout.prefer_running_core,
                    core_fcfs=self._core_fcfs,
                    limit=self.mixed_prefill_limit
                    if self.mixed_prefill_limit == self.limit
                    else None,
                    budget_hits=self.mixed_budget_hits,
                    combine=StreamExecutor.enabled,
                    fused_steps=StreamExecutor.fused,
                ),
            )

    def set_pause_state(self, pause_state):
        # No per-step file access. Only consume commands at a drained boundary.
        if pause_state.name == "UNPAUSED":
            command = self.root / "next_policy.json"
            if command.is_file():
                if self.has_requests() or self._submissions_by_output_id:
                    raise RuntimeError("unsafe_stream_transition")
                arm = json.loads(command.read_bytes())["arm"]
                self._switch(arm, self.root / arm)
                command.unlink()
        else:
            self._record()
        super().set_pause_state(pause_state)
