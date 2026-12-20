"""Engine-process event markers for the isolated profiler service only."""
import json
import os
import time
from pathlib import Path

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.worker.multiproc_executor import StripedLoopMultiprocExecutor as Executor

_events = {}
_dir = Path(os.environ.get("QUAL_DATA", "."))


def _row(out):
    spans = getattr(out, "spans", ())
    if len(spans) == 1 and "p4trace" in spans[0].request_id:
        return spans[0]


def _mark(rid, name, start, **extra):
    _events.setdefault(rid, []).append((name, start, time.time_ns(), time.monotonic_ns(), extra))


def _step(x, s):
    return [x.op.value, s.token_start, s.token_count, s.depth, s.prefill, s.sample]


_original = Executor.execute_model


def _execute(self, scheduler_output, non_block=False):
    s = _row(scheduler_output)
    if s is None:
        return _original(self, scheduler_output, non_block)
    begin = time.time_ns()
    result = _original(self, scheduler_output, non_block)
    _mark(s.request_id, "mp_submit", begin, step=_step(scheduler_output, s), async_rpc=non_block)
    return result


if not getattr(Executor.execute_model, "_pr4_probe", False):
    _execute._pr4_probe = True
    Executor.execute_model = _execute


class Async(LoopAsyncScheduler):
    def schedule(self, *args, **kwargs):
        start = time.time_ns()
        plan = super().schedule(*args, **kwargs)
        s = _row(plan)
        if s is not None:
            r = self._request_states[s.request_id].request
            _mark(s.request_id, "schedule", start, step=_step(plan, s),
                  committed=r.num_output_tokens, pending=r.num_output_placeholders)
        return plan

    def _commit_tokens(self, request, tokens, *args, **kwargs):
        begin = time.time_ns()
        result = super()._commit_tokens(request, tokens, *args, **kwargs)
        if "p4trace" in request.request_id:
            _mark(request.request_id, "commit", begin, count=request.num_output_tokens,
                  pending=request.num_output_placeholders, finished=request.is_finished())
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        # Receipt denotes consumption by the scheduler, not arrival on the network.
        begin = time.time_ns()
        s = _row(scheduler_output)
        result = super().update_from_output(scheduler_output, model_runner_output)
        if s is not None:
            rid = s.request_id
            seq = _events.get(rid, ())
            last = bool(seq and seq[-1][0] == "commit" and seq[-1][4]["finished"])
            _mark(rid, "consume", begin, step=_step(scheduler_output, s))
            if last:
                with (_dir / ("clock-" + Path(rid).name + ".json")).open("x") as f:
                    json.dump(dict(rid=rid, pid=os.getpid(), events=_events.pop(rid)), f)
        return result
