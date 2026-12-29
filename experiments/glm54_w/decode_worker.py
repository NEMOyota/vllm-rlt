"""Count completed #315 stage executions on the host and switch only the TP mask."""

from __future__ import annotations

from collections import Counter
from functools import wraps

from . import ablation_plan as ap
from . import measure
from .v3_memory import MemoryWorker


def _stage(op, depth):
    return f"core{depth}" if op.value == "core" else op.value


def observe_groups(execute, counts):
    """Exclude mixed groups and one-token prefill tails even on the eager path."""

    @wraps(execute)
    def observed(step, *args, **kwargs):
        result = execute(step, *args, **kwargs)
        try:
            spans = step.spans
            stage = _stage(step.op, spans[0].depth)
            if all(not s.prefill and s.token_count == 1 for s in spans):
                width = len(spans)
                # The pinned GLM model replays only for FULL. Cross-check against
                # entry.replays separately, including exact and padded widths.
                mode = getattr(step.cudagraph_mode_override, "name", None)
                if mode == "FULL":
                    target = step.num_tokens_after_padding or width
                elif mode in (None, "NONE"):
                    target = 0
                else:
                    counts["observer_gap"] += 1
                    return result
                counts[f"width/{stage}/{width}/{target}"] += 1
            else:
                counts[f"other/{stage}"] += 1
        except (AttributeError, TypeError, IndexError):
            counts["observer_gap"] += 1
        return result

    return observed


class DecodeWorker(MemoryWorker):
    def w_begin_arm(self, topic, arm, sizes):
        import torch

        torch.npu.synchronize()
        row = super().w_begin_arm(topic, arm)
        runner = self.model_runner
        graphs = runner._loop_cudagraph_manager
        if not hasattr(self, "_decode_pool"):
            self._decode_pool = tuple(graphs.full_decode_sizes)
            self._decode_counts = Counter()
            runner._execute_loop_group = observe_groups(
                runner._execute_loop_group, self._decode_counts
            )
        # Only use sizes coordinated at initial capture. Do not rebuild the
        # graph table, rebind static tensors or change the model's KV budget.
        available = self._decode_pool
        selected = tuple(sizes)
        if (
            not selected
            or selected != tuple(n for n in available if n in selected)
            or available != ap.DECODE_POOL
            or any(
                {_stage(op, d) for op, d, w in graphs.stage_graphs if w == n} != set(measure.STAGES)
                for n in available
            )
        ):
            raise RuntimeError("incomplete_decode_inventory")
        graphs.full_decode_sizes = selected
        graphs.sizes = frozenset(selected)
        row["allowed"] = dict(
            pool=list(available), sizes=list(selected), graphs=len(graphs.stage_graphs)
        )
        return row

    def w_observe(self, topic, control):
        row = super().w_observe(topic, control)
        if "counts" in row:
            counts = row["counts"]
            counts.update(self._decode_counts)
            table = self.model_runner._loop_cudagraph_manager.stage_graphs
            for (op, depth, width), entry in table.items():
                counts[f"bucket/{_stage(op, depth)}/{width}"] = entry.replays
        return row
