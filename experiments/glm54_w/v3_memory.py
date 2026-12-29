"""V3 capture and replay memory evidence. No allocations or RPCs on the timed path."""

from __future__ import annotations

import json
import os
import re
from functools import wraps
from pathlib import Path

from . import ablation_plan as ap
from . import measure, npu_inventory, plan
from .ablation_worker import AblationWorker

MIB = 1 << 20
SAMPLE_S = 2
OOM = re.compile(
    r"OutOfMemoryError|(?:NPU|device) out of memory|ACL_ERROR_RT_MEMORY_ALLOCATION", re.I
)


def record(worker, phase, *, graph_bytes=None):
    """Persist rank-local snapshots even if engine construction never returns."""
    import torch

    try:
        folder = Path(os.environ["W_RUN"])
        if phase == "replay" and (folder / "benchmark.json").exists():
            return  # The timed benchmark ended. Exclude later profiler allocations.
        npu = torch.npu
        free, total = npu.mem_get_info(worker.device)
        row = dict(phase=phase, free=free, total=total, graph_bytes=graph_bytes)
        if phase == "captured":
            manager = worker.model_runner._loop_cudagraph_manager
            row.update(
                decode=len(manager.stage_graphs),
                piecewise=len(getattr(manager, "piecewise_graphs", {})),
                prefill=len(getattr(manager, "prefill_graphs", {})),
                unlinked=len(getattr(manager, "unlinked_graphs", None) or {}),
            )
        try:
            stats = npu.memory_stats()
            row.update(
                retries=stats.get("num_alloc_retries"),
                ooms=stats.get("num_ooms"),
                peak_reserved=stats.get("reserved_bytes.all.peak"),
            )
        except (AttributeError, RuntimeError, TypeError):
            pass
        path = folder / f"memory-rank{worker.rank}.jsonl"
        with path.open("a") as f:
            print(json.dumps(row), file=f)
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        # Capture and device errors must retain their original exception.
        return


class CaptureMemory:
    def init_worker_extension(self):
        """Observe the final capture only. Exclude disposable KV profiling graphs."""
        runner = getattr(self, "model_runner", None)
        capture = getattr(runner, "capture_model", None)
        if not callable(capture):
            return

        @wraps(capture)
        def observed(*args, **kwargs):
            if kwargs.get("profile_only", False):
                return capture(*args, **kwargs)
            record(self, "before")
            size = capture(*args, **kwargs)
            record(self, "captured", graph_bytes=size)
            return size

        runner.capture_model = observed

    def w_snapshot(self):
        # Already called at the start and end of each arm, outside the timers.
        snapshot = super().w_snapshot()
        record(self, "replay")
        return snapshot


class MemoryWorker(CaptureMemory, AblationWorker):
    """V3 switches capture masks between arms within one session."""


def rank_records(path):
    rows = []
    if path.is_file():
        with path.open() as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    break  # A worker can die mid-write.
    return rows


def profile_hbm(folder):
    """Compute profiler board peaks from samples after the benchmark checkpoint."""
    rows = [
        row["hbm_mib"]
        for row in rank_records(folder / "heartbeat.jsonl")
        if row.get("profiling") and len(row.get("hbm_mib", ())) == npu_inventory.DEVICE_COUNT
    ]
    peak = [max(samples) for samples in zip(*rows)]
    return dict(
        samples=len(rows),
        sampled_peak_mib=peak or None,
        sampled_min_free_mib=npu_inventory.HBM_CAPACITY_MIB - max(peak) if peak else None,
    )


def summarize(folder, job, *, layouts=None):
    """Keep device free bytes separate from board HBM and allocator peaks."""
    ranks = range(npu_inventory.DEVICE_COUNT)
    paired = job.get("topic") == "reuse"
    piecewise = job.get("topic") == "piecewise"
    if paired:
        layouts = ()
    if layouts is None:
        topic, arm = job["topic"], job["arm"]
        start = ap.TOPICS[topic].resident_start if arm == "resident" else arm
        layouts = ap.layouts(topic, start)
    stages = len(measure.STAGES)
    expected = [stages * len(plan.SIZES), stages * len(layouts)]
    rows = [rank_records(folder / f"memory-rank{i}.jsonl") for i in ranks]
    captured = [next((r for r in reversed(rs) if r["phase"] == "captured"), {}) for rs in rows]
    verified = sum(
        [r.get("decode"), r.get("prefill")] == expected
        and (not paired or r.get("unlinked") == expected[0])
        and (not piecewise or r.get("piecewise") == stages)
        for r in captured
    )
    before = [next((r for r in reversed(rs) if r["phase"] == "before"), {}) for rs in rows]
    peaks = job.get("sampled_peak_mib") or []
    board = None
    if len(peaks) == len(ranks) and all(0 < p <= npu_inventory.HBM_CAPACITY_MIB for p in peaks):
        card = peaks.index(max(peaks))
        board = dict(card=card, free_mib=npu_inventory.HBM_CAPACITY_MIB - peaks[card])
    events = [(r["free"], i, r["phase"]) for i, rs in enumerate(rows) for r in rs]
    tightest = None
    if events:
        free, rank, phase = min(events)
        tightest = dict(rank=rank, phase=phase, free_mib=free // MIB)
    all_rows = [r for rs in rows for r in rs]
    oom = any(r.get("ooms") for r in all_rows) or job.get("error_type") == "OutOfMemoryError"
    # A later profiler error may set the process exit without invalidating the W run.
    finished = job.get("exit") == 0 or (folder / "benchmark.json").is_file()
    if not finished and not oom and (folder / "engine.log").is_file():
        with (folder / "engine.log").open(errors="replace") as f:
            oom = any(OOM.search(line) for line in f)
    retries = [i for i, rs in enumerate(rows) if any(r.get("retries") for r in rs)]
    complete = (
        verified == len(ranks)
        and board is not None
        and finished
        and job.get("release") == "PASS"
        and all({"before", "captured", "replay"} <= {r["phase"] for r in rs} for rs in rows)
    )
    status = "NO_OOM_OBSERVED" if complete else "REVIEW"
    if retries:
        status = "ALLOC_RETRY"
    if oom:
        status = "OOM"

    def mib(value):
        return round(value / MIB, 1) if value is not None else None

    return dict(
        status=status,
        expected_decode_prefill=expected,
        **({"expected_unlinked": expected[0]} if paired else {}),
        **({"expected_piecewise_stages": stages} if piecewise else {}),
        verified_ranks=verified,
        unfinished_capture_ranks=[i for i in ranks if before[i] and not captured[i]],
        graph_mib=[mib(r.get("graph_bytes")) for r in captured],
        before_free_mib=[mib(r.get("free")) for r in before],
        captured_free_mib=[mib(r.get("free")) for r in captured],
        peak_reserved_mib=[
            mib(max((r["peak_reserved"] for r in rs if r.get("peak_reserved")), default=None))
            for rs in rows
        ],
        sampled_board_min=board,
        sampled_device_min=tightest,
        retry_ranks=retries if any(r.get("retries") is not None for r in all_rows) else None,
    )
