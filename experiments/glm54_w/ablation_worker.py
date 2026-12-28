"""Between-wave, per-rank observations. Never synchronize or read device values per token."""

from __future__ import annotations

from collections import Counter

from .worker import PerformanceWorker


def _observe(topic, counts):
    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.worker.loop_execution import loop_execution

    def record(module, inputs, output):
        step = loop_execution.get()
        if step is None:
            return
        if topic == "chunk" and step.op is LoopOp.PRELUDE:
            for span in step.ordered_spans:
                if span.prefill:
                    counts[f"chunk/{span.token_count}"] += 1
        if topic == "anchors" and step.op is LoopOp.CORE:
            pending = getattr(step.prepared_batch, "packed_state", None)
            if getattr(pending, "snapshot_keys", None) is not None:
                counts[f"snapshot/{len(pending.anchor_ids)}"] += 1

    return record


def _graph_counts(manager, topic):
    result = Counter()
    for (op, depth, width), entry in manager.stage_graphs.items():
        stage = f"core{depth}" if op.value == "core" else op.value
        result["decode/" + stage] += entry.replays
        if stage == "prelude" and hasattr(entry, "live_rows"):
            result["live"] += entry.live_rows
            result["padding"] += width * entry.replays - entry.live_rows
        if topic == "hidden":
            result["linked"] += int(entry.feeds_next)
            if stage != "prelude":
                result["consumer_replays"] += entry.replays
                result["input_copies"] += entry.input_copies
    if topic in ("short", "long"):
        tables = {"first": manager.prefill_graphs}
        if topic == "long":
            tables["suffix"] = manager.chunk_graphs.get(2048, {})
        for kind, table in tables.items():
            for (op, depth, width), entry in table.items():
                stage = f"core{depth}" if op.value == "core" else op.value
                result[f"{kind}/{width}/{stage}"] += entry.replays
    return result


class AblationWorker(PerformanceWorker):
    def w_observe(self, topic, control):
        # A missing optional counter must not fail the collective or discard the run.
        try:
            runner = self.model_runner
            manager = runner._loop_cudagraph_manager
            outer = runner.get_model()
            model = getattr(outer, "language_model", outer).model
            counters = _graph_counts(manager, topic)
            extra = {}
            if topic == "prepared" and not control:
                builder = runner._loop_input_builder
                for key in ("prepared_builds", "prepared_hits", "prepared_promotions"):
                    counters[key] = getattr(builder, key)
            if topic in ("chunk", "anchors"):
                if not hasattr(self, "_ablation_counts"):
                    self._ablation_counts = Counter()
                    model.register_forward_hook(_observe(topic, self._ablation_counts))
                counters.update(self._ablation_counts)
            if topic == "moe":
                extra["overlap"] = model.moe_overlap_report()
            if topic == "buckets":
                report = manager.decode_bucket_report()
                extra["widths"] = {str(k): v for k, v in report["width_counts"].items()}
            return dict(rank=self.rank, counts=dict(counters), **extra)
        except (AttributeError, KeyError, IndexError, ValueError, TypeError) as e:
            return dict(rank=self.rank, error=type(e).__name__)
