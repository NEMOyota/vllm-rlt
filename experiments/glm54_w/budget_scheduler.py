"""Experiment-only scheduler limits for the resident V9 comparison."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

from . import ablation_plan as ap
from .measure import write


class BudgetScheduler(LoopAsyncScheduler):
    """Keep the engine's allocation ceiling fixed. Change only drained scheduling state."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._root = Path(os.environ["W_RUN"])
        self._arm = None
        self._widths = Counter()
        self._startup_limit = self.max_num_scheduled_tokens
        self._startup_chunk = self.prefill_chunk_size
        self._startup_window = self.prefill_window

    def _switch(self, arm):
        if self.has_requests() or self._submissions_by_output_id or self._num_active_prefill_spans:
            raise RuntimeError("Cannot switch token budget with in-flight requests")
        limit = ap.BUDGET_ARMS[arm].scheduled_tokens
        if limit > self._startup_limit:
            raise ValueError("Requested scheduling budget exceeds the engine limit")
        # LoopBatchBuilder reads this limit on every schedule(). Mirror the
        # scheduler's derived defaults while respecting explicit window overrides.
        self.max_num_scheduled_tokens = limit
        self.prefill_chunk_size = min(self._startup_chunk, limit)
        self.prefill_window = self.options.prefill_window or (
            self._startup_window * limit // self._startup_limit
        )
        self._prefill_window_blocked = False
        self._widths.clear()
        self._arm = arm

    def schedule(self, throttle_prefills=False):
        output = super().schedule(throttle_prefills)
        if output.total_num_scheduled_tokens:
            self._widths[output.total_num_scheduled_tokens] += 1
        return output

    def set_pause_state(self, pause_state):
        # The client waits for drain before publishing the next arm. File
        # access occurs only between waves, never on the timed dispatch path.
        if pause_state.name == "UNPAUSED":
            command = self._root / "next_policy.json"
            if command.is_file():
                self._switch(json.loads(command.read_bytes())["arm"])
                command.unlink()
        elif self._arm is not None:
            write(
                self._root / self._arm / "policy.json",
                dict(
                    arm=self._arm,
                    engine_limit=self.max_num_batched_tokens,
                    budget=self.max_num_scheduled_tokens,
                    chunk=self.prefill_chunk_size,
                    window=self.prefill_window,
                    widths=dict(self._widths),
                ),
            )
        super().set_pause_state(pause_state)
