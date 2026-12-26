"""Operation agreement for data-parallel loop steps."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch

from vllm_rlt.core.loop_types import LoopOp


def uses_ascend_ep(config: Any) -> bool:
    """The Ascend stage runner can synchronize a TP replica as one DP voter."""
    parallel = getattr(config, "parallel_config", None)
    return (
        getattr(getattr(config, "device_config", None), "device_type", None) == "npu"
        and getattr(parallel, "enable_expert_parallel", False)
        and getattr(parallel, "data_parallel_size", 1) > 1
    )


def validate_dp_parallel_config(parallel: Any) -> None:
    """Reject DP-incompatible parallel modes before engine/worker startup."""
    if parallel is None or getattr(parallel, "data_parallel_size", 1) <= 1:
        return
    unsupported: list[str] = []
    if getattr(parallel, "enable_fault_tolerance", False):
        unsupported.append("enable_fault_tolerance")
    if getattr(parallel, "enable_elastic_ep", False):
        unsupported.append("enable_elastic_ep")
    if getattr(parallel, "enable_dbo", False):
        unsupported.append("enable_dbo")
    if (getattr(parallel, "ubatch_size", None) or 0) > 1:
        unsupported.append("ubatch_size > 1")
    if getattr(parallel, "data_parallel_external_lb", False):
        unsupported.append("data_parallel_external_lb")
    if getattr(parallel, "data_parallel_hybrid_lb", False):
        unsupported.append("data_parallel_hybrid_lb")
    if getattr(parallel, "prefill_context_parallel_size", 1) != 1:
        unsupported.append("prefill_context_parallel_size > 1")
    if getattr(parallel, "decode_context_parallel_size", 1) != 1:
        unsupported.append("decode_context_parallel_size > 1")
    if unsupported:
        raise ValueError("vLLM-RLT DP stage lockstep does not support " + ", ".join(unsupported))


@dataclass(frozen=True, slots=True)
class DummyLoopStep:
    op: LoopOp
    rows: int

    def __post_init__(self) -> None:
        if self.rows < 1:
            raise ValueError("a dummy loop step requires at least one row")


def choose_op(proposals: Iterable[tuple[LoopOp, int]]) -> LoopOp | None:
    """Choose among rank proposals, breaking ties in Prelude/Core/Coda order."""
    counts = dict.fromkeys(LoopOp, 0)
    for op, rows in proposals:
        if rows < 0:
            raise ValueError("a rank proposal cannot have a negative row count")
        counts[op] += rows
    chosen = max(counts, key=counts.__getitem__)
    return chosen if counts[chosen] else None


def dummy_for_idle_rank(
    op: LoopOp | None, ready_rows: int, padded_rows: int
) -> DummyLoopStep | None:
    """Describe the agreed op on a rank that has no rows for it."""
    if op is None or ready_rows:
        return None
    return DummyLoopStep(op, padded_rows)


def _default_dp_cpu_all_reduce(tensor: torch.Tensor) -> None:
    from vllm.distributed.parallel_state import get_dp_group
    from vllm.v1.worker.dp_utils import should_skip_dp_coordination

    if should_skip_dp_coordination():
        return
    get_dp_group().cpu_all_reduce_(tensor)


class DPStageCoordinator:
    """Coordinate a single global `LoopOp` across DP ranks via a CPU collective.

    Each engine (one TP replica) votes once. The two halves of the
    buffer hold aged and preferred work. A model that cannot mix Core
    passes uses a separate slot per depth in each half. The default
    retains the six integers and cross-depth behavior of the CUDA path.

    An active rank enters `negotiate_op()` from `LoopScheduler.schedule()`.
    If the agreed `chosen_op` leaves this rank with zero runnable spans, the
    scheduler records `pending_dummy_op = chosen_op` and returns an empty
    `LoopSchedulerOutput`; `DPEngineCoreProc` then calls `execute_dummy_batch()`,
    which consumes `pending_dummy_op` without issuing a second collective.
    An idle rank that skipped `schedule()` calls `take_or_negotiate_dummy_op()`
    directly from `execute_dummy_batch()`, participating with all-zero votes.
    """

    def __init__(
        self,
        dp_rank: int,
        dp_size: int,
        *,
        all_reduce_fn: Callable[[torch.Tensor], None] | None = None,
        core_depths: int = 1,
    ) -> None:
        if dp_size < 2:
            raise ValueError(f"DPStageCoordinator requires dp_size >= 2, got {dp_size}")
        if not 0 <= dp_rank < dp_size:
            raise ValueError(f"dp_rank {dp_rank} out of range for dp_size {dp_size}")
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self._all_reduce = all_reduce_fn or _default_dp_cpu_all_reduce
        if core_depths < 1:
            raise ValueError("DP lockstep requires at least one Core depth")
        self.core_depths = core_depths
        self.chosen_depth = 0
        self._stages = (
            (LoopOp.PRELUDE, 0),
            *((LoopOp.CORE, i) for i in range(core_depths)),
            (LoopOp.CODA, 0),
        )
        self._index = {stage: i for i, stage in enumerate(self._stages)}
        self._vote_buf = torch.zeros(2 * len(self._stages), dtype=torch.int32, device="cpu")
        self._pending_dummy_op: LoopOp | None = None

    @property
    def pending_dummy_op(self) -> LoopOp | None:
        return self._pending_dummy_op

    def set_all_reduce(self, all_reduce_fn: Callable[[torch.Tensor], None]) -> None:
        """Bind the CPU all-reduce transport (e.g. `DPEngineCoreProc.dp_group`)."""
        self._all_reduce = all_reduce_fn

    def negotiate_op(
        self,
        preferred_op: LoopOp | None,
        weight: int,
        *,
        aged_op: LoopOp | None = None,
        aged_weight: int = 0,
        core_depth: int = 0,
    ) -> LoopOp | None:
        if weight < 0 or aged_weight < 0:
            raise ValueError("DP stage proposal weights must be non-negative")
        buf = self._vote_buf
        buf.zero_()
        width = len(self._stages)
        for offset, op, rows in ((0, aged_op, aged_weight), (width, preferred_op, weight)):
            if op is not None and rows:
                depth = core_depth if op is LoopOp.CORE else 0
                buf[offset + self._index[op, depth]] = rows
        self._all_reduce(buf)
        counts = buf.tolist()
        votes = counts[:width] if any(counts[:width]) else counts[width:]
        winner = max(range(width), key=votes.__getitem__)
        chosen, self.chosen_depth = self._stages[winner]
        return chosen if votes[winner] else None

    def accepts(self, chosen: LoopOp, op: LoopOp, depth: int) -> bool:
        return op is chosen and (
            op is not LoopOp.CORE or self.core_depths == 1 or depth == self.chosen_depth
        )

    def set_pending_dummy_op(self, op: LoopOp) -> None:
        if self._pending_dummy_op is not None:
            raise RuntimeError(
                f"DPStageCoordinator already has pending dummy op {self._pending_dummy_op!r} "
                f"before setting {op!r}"
            )
        self._pending_dummy_op = op

    def clear_pending_dummy_op(self) -> None:
        self._pending_dummy_op = None

    def take_or_negotiate_dummy_op(self) -> LoopOp | None:
        if self._pending_dummy_op is not None:
            op = self._pending_dummy_op
            self._pending_dummy_op = None
            return op
        return self.negotiate_op(None, 0)
