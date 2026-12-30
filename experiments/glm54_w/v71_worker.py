"""Rank-zero diagnostics, enabled only after both timed suites have drained."""

from __future__ import annotations

import time
from functools import wraps

from .profile_worker import ProfileWorker
from .v3_memory import MemoryWorker


def timed_groups(execute, events, npu):
    """Record on the current stream. Read events once, outside the entire wave."""

    @wraps(execute)
    def timed(step, *args, **kwargs):
        stage = step.op.value
        if stage == "core":
            stage += str(step.spans[0].depth)
        try:
            start = npu.Event(enable_timing=True)
            stop = npu.Event(enable_timing=True)
            start.record()
        except (RuntimeError, AttributeError, TypeError):
            start = None
        begin = time.perf_counter()
        result = execute(step, *args, **kwargs)
        host_ms = (time.perf_counter() - begin) * 1000
        if start is not None:
            try:
                stop.record()
            except (RuntimeError, AttributeError, TypeError):
                start = None
        events.append((stage, host_ms, (start, stop) if start is not None else None))
        return result

    return timed


class TraceWorker(MemoryWorker, ProfileWorker):
    """Use the same Level1 profiler and offline export format as the #315 run."""

    def w_trace_open(self, label):
        if self.rank:
            return self.rank
        import torch

        try:
            self.w_profile_begin(label, "ops")
        except Exception as exc:
            # An unavailable profiler must not invalidate collected benchmark waves.
            return type(exc).__name__
        self._trace_events = []
        self._trace_original = self.model_runner._execute_loop_group
        self.model_runner._execute_loop_group = timed_groups(
            self._trace_original, self._trace_events, torch.npu
        )
        return self.rank

    def w_trace_close(self):
        if self.rank:
            return {"rank": self.rank}
        import torch

        self.model_runner._execute_loop_group = self._trace_original
        del self._trace_original
        try:
            torch.npu.synchronize()
        finally:
            self.w_profile_end()
        rows = event_rows(self._trace_events)
        del self._trace_events
        return dict(rank=0, stages=rows)


def event_rows(events):
    """Read per-group durations after a single drain at the end of the window."""
    rows = []
    for stage, host_ms, pair in events:
        stream_ms = None
        if pair is not None:
            try:
                stream_ms = round(pair[0].elapsed_time(pair[1]), 3)
            except (AttributeError, RuntimeError, TypeError):
                pass
        rows.append(dict(stage=stage, host_ms=round(host_ms, 3), stream_ms=stream_ms))
    return rows
