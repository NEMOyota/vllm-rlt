"""V3 capture and replay memory evidence. No allocations or RPCs on the timed path."""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

from . import ablation_plan as ap
from . import measure, npu_inventory, plan
from .ablation_worker import AblationWorker

MIB = 1 << 20
SAMPLE_S = 2
# Observed minima on 113, (free after capture, free during replay). Advisory only.
CAPTURE_REPLAY_MIB = {"P9": (1700.1, 894), "P10": (1734.4, 934)}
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
                piecewise_keys=sorted(
                    f"{op.value}/{depth}/{width}"
                    for op, depth, width in getattr(manager, "piecewise_graphs", {})
                ),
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


@contextmanager
def _piecewise_capture(worker, runner):
    """Sample between completed four-stage recordings, outside device graphs."""
    manager = getattr(runner, "_loop_cudagraph_manager", None)
    original = getattr(manager, "_capture_stages", None)
    if not callable(original) or not hasattr(manager, "piecewise_graphs"):
        yield
        return

    @wraps(original)
    def observed(runner, plan, stages, bucket, hidden, breakable=False):
        if breakable:
            record(worker, f"pw_before/{bucket.tokens}")
        result = original(runner, plan, stages, bucket, hidden, breakable)
        if breakable:
            record(worker, f"pw_after/{bucket.tokens}")
        return result

    local = "_capture_stages" in vars(manager)
    manager._capture_stages = observed
    try:
        yield
    finally:
        if local:
            manager._capture_stages = original
        else:
            del manager._capture_stages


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
            with _piecewise_capture(self, runner):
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
    """Observe memory outside capture and between timed waves."""

    def w_observe(self, topic, control):
        row = super().w_observe(topic, control)
        if topic in ap.PIECEWISE_TOPICS:
            import torch

            try:
                row["free_mib"] = int(torch.npu.mem_get_info(self.device)[0]) // MIB
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                pass
        return row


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


def capture_headroom(folder):
    """Diagnose pressure before the first wave, without a new collective or memory cap."""
    ranks = range(npu_inventory.DEVICE_COUNT)
    try:
        samples = [
            next(
                (
                    row
                    for row in reversed(rank_records(folder / f"memory-rank{i}.jsonl"))
                    if row["phase"] == "captured"
                ),
                None,
            )
            for i in ranks
        ]
        if not all(samples):
            return {"status": "INCOMPLETE"}
        free = min(row["free"] for row in samples) // MIB
        previous_draw = max(start - low for start, low in CAPTURE_REPLAY_MIB.values())
        retries = [i for i, row in enumerate(samples) if row.get("retries")]
        return dict(
            status="PRESSURE" if retries or free < previous_draw else "OBSERVED",
            captured_min_mib=free,
            prior_draw_mib=round(previous_draw, 1),
            retry_ranks=retries,
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "INCOMPLETE"}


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
    piecewise = job.get("topic") in (*ap.PIECEWISE_TOPICS, *ap.MOE_TOPICS)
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
    pw_keys = ap.piecewise_inventory(job["topic"]) if piecewise else set()
    verified = sum(
        [r.get("decode"), r.get("prefill")] == expected
        and (not paired or r.get("unlinked") == expected[0])
        and (not piecewise or set(r.get("piecewise_keys", ())) == pw_keys)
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

    extra = {}
    if piecewise:
        extra["expected_piecewise_stages"] = len(pw_keys)
        # All sizes share a memory pool. Values include earlier captures.
        margins = extra["pw_capture_free_mib"] = {}
        for width in ap.capture_sizes(job["topic"]):
            item = margins[str(width)] = {}
            for phase in ("before", "after"):
                values = [
                    next(
                        (r["free"] for r in reversed(rs) if r["phase"] == f"pw_{phase}/{width}"),
                        None,
                    )
                    for rs in rows
                ]
                item[phase] = [mib(v) for v in values]
                item[phase + "_min"] = mib(min(values)) if None not in values else None
    return dict(
        status=status,
        expected_decode_prefill=expected,
        **({"expected_unlinked": expected[0]} if paired else {}),
        **extra,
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
