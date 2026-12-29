"""One optimized engine. Only take snapshots between waves, never hook forward()."""

from __future__ import annotations

from . import ablation_plan as ap
from . import measure, plan
from .profile_worker import ProfileWorker
from .v3_memory import CaptureMemory


class Phase3Worker(CaptureMemory, ProfileWorker):
    def w_snapshot(self):
        snapshot = super().w_snapshot()
        proof = snapshot.get("backend_evidence")
        if proof is None:
            return snapshot
        try:
            from vllm_rlt.core.loop_types import LoopLayout

            runner = self.model_runner
            manager = runner._loop_cudagraph_manager
            layout = LoopLayout.from_model_config(runner.model_config)
            proof.update(
                policy=str(runner.vllm_config.scheduler_config.policy),
                prefer_running_core=layout.prefer_running_core,
                prefill_graphs=len(manager.prefill_graphs),
                layouts=sorted(
                    [b.tokens, b.requests, b.decodes, b.query_limit]
                    for b in manager.prefill_buckets
                ),
            )
            counts = {}
            for row in manager.stage_replay_stats(prefill=True):
                key = ap.layout_key((row["size"], row["requests"], row["decodes"]))
                stage = row["op"]
                if stage == "core":
                    stage += str(row["depth"])
                counts.setdefault(key, {})[stage] = row["replays"]
            proof["prefill"] = counts
        except (AttributeError, KeyError, ValueError, TypeError, ImportError) as exc:
            proof["counter_gap"] = type(exc).__name__
        return snapshot


def verified(row, layouts):
    proof = row.get("backend_evidence") or {}
    expected = [list(r[:3]) + [r[3] if len(r) == 4 else None] for r in layouts]
    return (
        row["sizes"] == plan.SIZES
        and row["mode"]
        == proof.get("graph_config")
        == proof.get("model_mode")
        == "FULL_DECODE_ONLY"
        and proof.get("dispatch") == ["NONE"] * 4
        and proof.get("graphs") == len(measure.STAGES) * len(plan.SIZES)
        and proof.get("prefill_graphs") == len(measure.STAGES) * len(layouts)
        and proof.get("layouts") == expected
        and proof.get("policy") == "fcfs"
        and proof.get("prefer_running_core") is True
    )


def prefill_delta(before, after, layouts):
    """A zero vector is valid for an ineligible batch. A missing counter is unknown."""
    result = {}
    for layout in layouts:
        key = ap.layout_key(layout[:3])
        try:
            start = before["prefill"][key]
            end = after["prefill"][key]
            delta = [end[s] - start[s] for s in measure.STAGES]
        except (KeyError, TypeError):
            return None
        if any(type(n) is not int or n < 0 for n in delta):
            return None
        if any(delta):
            result[key] = delta
    return result
