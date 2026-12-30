"""Fresh profiler sessions in the actual worker. Export later outside daemon workers."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from .worker import PerformanceWorker

MODES = ("ops", "full")


def make_profiler(folder: Path, mode: str, *, rank: int = 0):
    import torch_npu.profiler as npu

    if mode not in MODES:
        raise ValueError(mode)
    folder.mkdir(parents=True, exist_ok=False)
    handler = npu.tensorboard_trace_handler(str(folder), worker_name=f"r{rank}", analyse_flag=False)
    if not callable(handler):
        raise RuntimeError("trace_handler_unavailable")
    full = mode == "full"
    # Keep the device collection level identical. The three flags, not the CANN
    # level or with_modules, distinguish the two developer-guide profiles.
    return npu.profile(
        activities=[npu.ProfilerActivity.CPU, npu.ProfilerActivity.NPU],
        on_trace_ready=handler,
        record_shapes=full,
        profile_memory=full,
        with_stack=full,
        with_modules=False,
        with_flops=False,
        experimental_config=npu._ExperimentalConfig(
            profiler_level=npu.ProfilerLevel.Level1,
            aic_metrics=npu.AiCMetrics.PipeUtilization,
            export_type=npu.ExportType.Text,
            data_simplification=False,
        ),
    )


class ProfileWorker(PerformanceWorker):
    """Do not override Worker.profile or its cached wrapper."""

    def w_profile_begin(self, label, mode):
        if self.rank != 0:
            return self.rank
        import torch

        if getattr(self, "_w_active", None) is not None:
            raise RuntimeError("profile_already_active")
        if not label.isidentifier():
            raise ValueError("invalid_trace_label")
        torch.npu.synchronize()
        folder = Path(os.environ["W_RUN"]) / "traces" / label
        session = make_profiler(folder, mode)
        self._w_active = (threading.get_ident(), session)
        try:
            session.start()
        except BaseException:
            self.w_profile_end()
            raise
        return self.rank

    def w_profile_end(self):
        if self.rank != 0:
            return self.rank
        if getattr(self, "_w_active", None) is None:
            return self.rank
        owner, session = self._w_active
        if owner != threading.get_ident():
            raise RuntimeError("profile_thread_changed")
        session.stop()
        self._w_active = None
        return self.rank


def probe():
    """Use two fresh sessions, in one process on one NPU, without vLLM or weights."""
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    x = torch.ones((256, 256), dtype=torch.float16, device="npu:0")

    def workload():
        for _ in range(4):
            torch.mm(x, x).relu()
        torch.npu.synchronize()

    workload()
    worker = ProfileWorker()
    worker.rank = 0
    for mode in MODES:
        started = time.monotonic()
        worker.w_profile_begin("probe_" + mode, mode)
        try:
            workload()
        finally:
            worker.w_profile_end()
        print("SAVED", mode, "elapsed_s", round(time.monotonic() - started, 3), flush=True)


if __name__ == "__main__":
    probe()
