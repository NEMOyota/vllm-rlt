"""Take comparable rank snapshots between waves, outside timed forward passes."""

from __future__ import annotations

from . import measure, plan
from .memory import CaptureMemory
from .profile_worker import ProfileWorker


def counters(rows, *, piecewise=False):
    """Index counters by logical width and stage, never by a backend segment ID."""
    result = {}
    for row in rows:
        if piecewise:
            key = plan.piecewise_key(row["size"])
        else:
            key = plan.layout_key((row["size"], row["requests"], row["decodes"]))
        stage = row["op"]
        if stage == "core":
            stage += str(row["depth"])
        stages = result.setdefault(key, {})
        if stage in stages or type(row["replays"]) is not int or row["replays"] < 0:
            raise ValueError("invalid_replay_counter")
        stages[stage] = row["replays"]
    return result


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
            scheduler = runner.vllm_config.scheduler_config
            segments = manager.piecewise_replay_stats()
            proof.update(
                policy=str(scheduler.policy),
                prefer_running_core=layout.prefer_running_core,
                chunk_settings={
                    name: getattr(scheduler, name, None)
                    for name in (
                        "long_prefill_token_threshold",
                        "long_prefill_token_threshold_adaptive",
                    )
                },
                prefill_graphs=len(manager.prefill_graphs),
                layouts=sorted(
                    [b.tokens, b.requests, b.decodes, b.query_limit]
                    for b in manager.prefill_buckets
                ),
                padded_layouts=sorted(
                    plan.layout_key((b.tokens, b.requests, b.decodes))
                    for b in manager.prefill_buckets
                    if b.pad_rows
                ),
                piecewise_sizes=list(manager.piecewise_sizes),
                piecewise_graphs=len(segments),
                attention_breaks=all(r["breaks"] > 0 and r["segments"] > 0 for r in segments),
                prefill=counters(manager.stage_replay_stats(prefill=True)),
                piecewise=counters(segments, piecewise=True),
            )
        except (AttributeError, KeyError, ValueError, TypeError, ImportError) as exc:
            proof["counter_gap"] = type(exc).__name__
        return snapshot


def replay_keys(layouts):
    return {
        "prefill": [plan.layout_key(r) for r in layouts],
        "piecewise": [plan.piecewise_key(n) for n in plan.PIECEWISE],
    }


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
        and proof.get("padded_layouts")
        == sorted(plan.layout_key(r) for r in layouts if r[1] > 1 and not r[2])
        and proof.get("piecewise_sizes") == list(plan.PIECEWISE)
        and proof.get("piecewise_graphs") == len(measure.STAGES) * len(plan.PIECEWISE)
        and proof.get("attention_breaks") is True
        and proof.get("policy") == "fcfs"
        and proof.get("prefer_running_core") is True
        and all(
            replay_delta(proof, proof, route, keys) == {}
            for route, keys in replay_keys(layouts).items()
        )
    )


def replay_delta(before, after, route, keys):
    """Zero means no replay. Unavailable, inconsistent or reset counters are unknown."""
    result = {}
    for key in keys:
        try:
            start = before[route][key]
            end = after[route][key]
            delta = [end[s] - start[s] for s in measure.STAGES]
        except (KeyError, TypeError):
            return None
        if any(type(n) is not int or n < 0 for n in delta):
            return None
        if any(delta):
            result[key] = delta
    return result
