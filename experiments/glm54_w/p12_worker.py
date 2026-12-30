"""One bounded, post-benchmark Level1 trace per rank and selected case."""

from __future__ import annotations

import os
from pathlib import Path

from .ablation_worker import _piecewise
from .measure import STAGES
from .profile_worker import MODES, make_profiler
from .v3_memory import MemoryWorker
from .v71_worker import event_rows, timed_groups

# A stage may be interleaved with another group in the asynchronous pipeline.
# Never collect an unbounded Decode tail if the selected chunk is interrupted.
MAX_GROUPS = 4 * len(STAGES)


def shape(spans):
    prompt = [s for s in spans if s.prefill]
    return (
        len(spans) - len(prompt),
        tuple(sorted(s.token_count for s in prompt)),
        sum(s.token_start == 0 for s in prompt),
    )


def route(step):
    if _piecewise(step):
        live = sum(s.token_count for s in step.spans)
        return f"{step.num_tokens_after_padding or live}xPW"
    if step.prefill_bucket is not None:
        return "full"
    # Uniform rows can still fall back to eager when no graph is available.
    mode = getattr(step.cudagraph_mode_override, "name", None)
    return "decode" if step.is_uniform_decode and mode == "FULL" else "eager"


class TraceWindow:
    """Observe one prompt chunk across the four real execution groups.

    The wrapper is installed on a drained worker only during an untimed probe.
    Its selection uses CPU metadata. A profiler fault never skips a model call.
    """

    def __init__(self, execute, npu, rank, label, signature, mode="ops"):
        self.execute = execute
        self.npu = npu
        self.rank = rank
        self.mode = mode
        self.label = f"{label}_r{rank}_{mode}"
        self.signature = signature
        self.events = []
        self.groups = []
        self.gaps = []
        self.session = None
        self.target = None
        self.timed = timed_groups(execute, self.events, npu)

    def matches(self, step):
        return shape(step.spans) == self.signature

    def _start(self, spans):
        first = next((s for s in spans if s.prefill), spans[0])
        self.target = (first.request_id, first.token_start)
        try:
            self.npu.synchronize()
            path = Path(os.environ["W_RUN"]) / "traces" / self.label
            self.session = make_profiler(path, self.mode, rank=self.rank)
            self.session.start()
        except Exception as exc:
            self.gaps.append("start_" + type(exc).__name__)
            self.stop()

    def stop(self):
        session, self.session = self.session, None
        if session is not None:
            try:
                try:
                    self.npu.synchronize()
                finally:
                    session.stop()
            except Exception as exc:
                self.gaps.append("stop_" + type(exc).__name__)

    def __call__(self, step, *args, **kwargs):
        spans = step.spans
        if self.target is None and step.op.value == "prelude" and self.matches(step):
            self._start(spans)
        if self.session is None:
            return self.execute(step, *args, **kwargs)

        # Do not intercept model or collective failures.
        result = self.timed(step, *args, **kwargs)
        target = any((s.request_id, s.token_start) == self.target for s in spans)
        self.groups.append(
            dict(
                target=target,
                route=route(step),
                spans=[(s.prefill, s.token_start, s.token_count) for s in spans],
            )
        )
        if target and step.op.value == "coda":
            self.stop()
        elif len(self.groups) >= MAX_GROUPS:
            self.gaps.append("window_limit")
            self.stop()
        return result

    def finish(self):
        self.stop()
        events = event_rows(self.events)
        stages = [dict(row, **group) for row, group in zip(events, self.groups)]
        if [r["stage"] for r in stages if r["target"]] != list(STAGES):
            self.gaps.append("missing_chunk_stages")
        if any(s["stream_ms"] is None for s in stages):
            self.gaps.append("event_time")
        return dict(rank=self.rank, gaps=self.gaps, stages=stages)


class WindowTraceWorker(MemoryWorker):
    window_cls = TraceWindow

    def w_p12_arm(self, label, signature, mode="ops"):
        import torch

        if (
            mode not in MODES
            or not label.isidentifier()
            or getattr(self, "_p12_window", None) is not None
        ):
            raise ValueError("invalid_trace_window")
        runner = self.model_runner
        d, q, fresh = signature
        window = self.window_cls(
            runner._execute_loop_group, torch.npu, self.rank, label, (d, tuple(q), fresh), mode
        )
        self._p12_window = window
        runner._execute_loop_group = window
        return self.rank

    def w_p12_finish(self):
        window = self._p12_window
        self.model_runner._execute_loop_group = window.execute
        del self._p12_window
        return window.finish()
