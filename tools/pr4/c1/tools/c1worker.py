"""Diagnostic-only worker extension. Keep the original model runner and MP path."""
import time

import torch
from qualified_worker import Worker as Observer
from vllm_rlt.worker.gpu_worker import LoopWorker

_original = LoopWorker.execute_loop_step


def _label(self, scheduler_output):
    spans = scheduler_output.spans
    if len(spans) != 1 or "p4trace" not in spans[0].request_id:
        return _original(self, scheduler_output)
    s = spans[0]
    label = f"pr4/{self.rank}/{scheduler_output.op.value}/{s.token_start}/{s.token_count}/{s.depth}/{int(s.prefill)}/{time.time_ns()}"
    with torch.profiler.record_function(label):
        return _original(self, scheduler_output)


if not getattr(LoopWorker.execute_loop_step, "_pr4_probe", False):
    _label._pr4_probe = True
    LoopWorker.execute_loop_step = _label


class Worker(Observer):
    pass
