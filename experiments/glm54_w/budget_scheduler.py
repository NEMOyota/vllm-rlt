"""Experiment-only scheduler limits for resident budget and admission comparisons."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from vllm.v1.request import RequestStatus

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.core.loop_types import LoopOp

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
        self._configure(arm)
        self._prefill_window_blocked = False
        self._widths.clear()
        self._arm = arm

    def _configure(self, arm):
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

    def schedule(self, throttle_prefills=False):
        output = super().schedule(throttle_prefills)
        if output.total_num_scheduled_tokens:
            self._widths[output.total_num_scheduled_tokens] += 1
        return output

    def _policy_stats(self):
        return {}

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
                    **self._policy_stats(),
                ),
            )
        super().set_pause_state(pause_state)


class WindowScheduler(BudgetScheduler):
    """Hold the in-flight Core window constant across drained arm switches."""

    arms = ap.P11_ARMS

    def _configure(self, arm):
        limit = self.arms[arm].scheduled_tokens
        if not 0 < limit <= self._startup_limit or self._adaptive_prefill:
            raise ValueError("Expected fixed chunks within the engine ceiling")
        if ap.P11_WINDOW < limit * self.layout.num_loops:
            raise ValueError("In-flight window too small for the selected chunk")
        self.max_num_scheduled_tokens = self.prefill_chunk_size = limit
        self.prefill_window = ap.P11_WINDOW


class ProfileWindowScheduler(WindowScheduler):
    arms = ap.P12_ARMS


# Reuse the occupancy policy from b60b246 without importing its older GLM backend.
def prefill_budget(max_tokens: int, slots: int, decoding: int, page: int) -> int:
    """Shrink the entry budget with decode occupancy, keeping at least one page."""
    if decoding < 0 or min(max_tokens, slots, page) < 1:
        raise ValueError("Invalid GLM prefill budget inputs")
    if not decoding or max_tokens <= page:
        return max_tokens
    available = max(0, slots - decoding)
    pages = max(1, max_tokens * available // (slots * page))
    return min(max_tokens, pages * page)


class AdaptiveScheduler(BudgetScheduler):
    """P10 retains the startup window, graph inventory and total token budget."""

    def __init__(
        self, vllm_config, kv_cache_config, structured_output_manager, block_size, *args, **kwargs
    ):
        super().__init__(
            vllm_config, kv_cache_config, structured_output_manager, block_size, *args, **kwargs
        )
        self._page = block_size
        self._decode_aware = False
        self._caps = Counter()
        self._at_limit = 0

    def _configure(self, arm):
        # These are the two fields read by upstream LoopScheduler.schedule.
        # Restore the initial per-request cap too: A and D do not recompute it.
        policy = ap.P10_ARMS[arm]
        self._adaptive_prefill = policy.threshold > 0
        self._prefill_threshold = policy.threshold or self._startup_limit
        self.prefill_chunk_size = self._prefill_threshold
        self._decode_aware = policy.decode_aware
        self._caps.clear()
        self._at_limit = 0

    def _prefill_capacity(self):
        available = super()._prefill_capacity()
        self._entry_cap = self._startup_limit
        if not self._decode_aware or not available:
            return available
        # Restrict new Prelude admissions only. Preserve existing Core/Coda spans.
        decoding = sum(
            state.request.status == RequestStatus.RUNNING and state.request.num_output_tokens > 0
            for state in self._request_states.values()
        )
        limit = prefill_budget(self._startup_limit, self.max_num_seqs, decoding, self._page)
        if limit < available:
            self._entry_cap = limit
        return min(available, limit)

    def schedule(self, throttle_prefills=False):
        output = super().schedule(throttle_prefills)
        if output.op == LoopOp.PRELUDE:
            chunks = [s.token_count for s in output.spans if s.prefill]
            if chunks:
                # Count actual Prefill dispatches, excluding policy calls on Decode-only steps.
                cap = self._entry_cap if self._decode_aware else self.prefill_chunk_size
                self._caps[cap] += 1
                admitted = sum(chunks) if self._decode_aware else max(chunks)
                self._at_limit += int(cap < self._startup_limit and admitted == cap)
        return output

    def _policy_stats(self):
        return dict(
            adaptive=self._adaptive_prefill,
            threshold=self._prefill_threshold,
            decode_aware=self._decode_aware,
            page=self._page,
            caps=dict(self._caps),
            at_limit=self._at_limit,
        )
