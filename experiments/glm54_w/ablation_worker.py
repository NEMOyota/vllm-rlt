"""Between-wave, per-rank observations. Never synchronize or read device values per token."""

from __future__ import annotations

import os
from collections import Counter
from functools import wraps

from . import ablation_plan as ap
from .worker import PerformanceWorker


def _piecewise(step):
    return getattr(getattr(step, "cudagraph_mode_override", None), "name", None) == "PIECEWISE"


def _prefill_route(step, spans, counts, *, detail=False, blocked=None, mark_tails=False):
    """Observe actual per-stage splits, including eager fallbacks. No device reads."""
    decodes = sum(not s.prefill for s in spans)
    if decodes == len(spans):
        return
    size = sum(s.token_count for s in spans)
    stage = step.op.value
    if stage == "core":
        stage += str(spans[0].depth)
    bucket = step.prefill_bucket
    if bucket is not None:
        reason = "exact" if bucket.tokens == size else "padded"
        if detail and len(spans) < bucket.requests:
            reason = "row_padded"
    elif _piecewise(step):
        reason = "piecewise"
    elif blocked:
        reason = blocked
    elif step.cudagraph_manager is None:
        reason = "forced_eager"
    else:
        manager = step.cudagraph_manager
        planned, reason = manager.prefill_plan.resolve(step.spans, manager.prefill_page_sizes)
        if planned is not None:
            reason = "dispatch"
    if detail:
        # Preserve exact CPU query lengths locally, never request IDs or token content.
        queries = ",".join(str(s.token_count) for s in spans if s.prefill)
        fresh = sum(s.prefill and s.token_start == 0 for s in spans)
        layout = f"{bucket.tokens}x{bucket.requests}d{bucket.decodes}" if bucket else "-"
        if reason == "piecewise":
            layout = f"{step.num_tokens_after_padding or size}xPW"
        key = f"shape/{stage}/{reason}/{decodes}/{queries}/{fresh}/{layout}"
        if mark_tails and any(
            s.prefill and s.token_count == 1 and s.token_start > 0 for s in spans
        ):
            key += "/tail"
        counts[key] += 1
    else:
        counts[f"route/{stage}/{size}x{len(spans)}d{decodes}/{reason}"] += 1


def _prelude_counts(step, spans, counts):
    prompts = sum(s.prefill for s in spans)
    if prompts:
        kind = "mixed" if prompts < len(spans) else ("batch" if prompts > 1 else "single")
        path = "graph" if step.prefill_bucket is not None else "eager"
        if _piecewise(step):
            path = "piecewise"
        counts[f"steps/{kind}/{path}"] += 1
        counts[f"requests/{kind}/{path}"] += prompts


def _observe_groups(runner, topic, counts):
    """Install once after capture. vLLM can bypass nn.Module forward hooks."""
    from vllm_rlt.worker.input_batch import _direct_group_ineligibility_reason

    execute = runner._execute_loop_group
    previous_core_rows = None

    @wraps(execute)
    def observed(step, *args, **kwargs):
        nonlocal previous_core_rows
        # Keep all engine errors outside the optional diagnostics handler.
        result = execute(step, *args, **kwargs)
        if topic in ap.V5:
            # Only keep Python row keys between consecutive Core calls. A match
            # does not prove that skipping MRv2 would be safe.
            previous, previous_core_rows = previous_core_rows, None
            try:
                if step.is_uniform_decode and step.op.value == "core":
                    batch = step.prepared_batch
                    keys = batch.row_keys if batch is not None else None
                    if step.spans[0].depth == 0 and keys is not None:
                        bound = (
                            getattr(batch, "packed_state", None) is not None
                            and getattr(batch, "attn_metadata", None) is not None
                        )
                        previous_core_rows = (keys, bound)
                    elif step.spans[0].depth == 1:
                        counts["core1/decode"] += 1
                        if previous is not None and keys == previous[0]:
                            counts["core1/equal_rows"] += 1
                            if keys is previous[0]:
                                counts["core1/reused_keys"] += 1
                                if previous[1]:
                                    counts["core1/bound"] += 1
            except (AttributeError, TypeError, IndexError):
                counts["core1/gap"] += 1
        try:
            if not step.is_uniform_decode:
                spans = step.ordered_spans or step.spans
                if any(s.prefill for s in spans):
                    blocked = None
                    if step.cudagraph_manager is not None and step.prefill_bucket is None:
                        blocked = (
                            _direct_group_ineligibility_reason(step)
                            if runner._loop_input_builder.tp_graph_padding
                            else "tp_padding_disabled"
                        )
                    _prefill_route(
                        step,
                        spans,
                        counts,
                        detail=topic in ap.DETAILED,
                        blocked=blocked,
                        mark_tails=topic in ap.MIXED_PW_TOPICS,
                    )
                    if step.op.value == "prelude":
                        _prelude_counts(step, spans, counts)
        except Exception as exc:
            counts["route_gap"] += 1
            counts["route_error/" + type(exc).__name__] += 1
        return result

    runner._execute_loop_group = observed


def _observe(topic, counts):
    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.worker.loop_execution import loop_execution

    def record(module, inputs, output):
        step = loop_execution.get()
        if step is None:
            return
        if topic in ap.GRAPH_TOPICS and step.op is LoopOp.PRELUDE:
            _prelude_counts(step, step.ordered_spans or step.spans, counts)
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
        if topic in ("hidden", "reuse"):
            result["linked"] += int(entry.feeds_next)
            if stage != "prelude":
                result["consumer_replays"] += entry.replays
                result["input_copies"] += entry.input_copies
                if topic == "reuse":
                    result["direct/" + stage] += entry.replays - entry.input_copies
    if topic in ap.GRAPH_TOPICS:
        for item in manager.stage_replay_stats(prefill=True):
            key = ap.layout_key((item["size"], item["requests"], item["decodes"]))
            stage = "core" + str(item["depth"]) if item["op"] == "core" else item["op"]
            result[f"{key}/{stage}"] += item["replays"]
            if stage == "prelude":
                result[f"{key}/live"] += item["live_rows"]
                result[f"{key}/padding"] += item["padding_rows"]
    if topic in ap.PIECEWISE_TOPICS:
        for (op, depth, width), entry in manager.piecewise_graphs.items():
            stage = f"core{depth}" if op.value == "core" else op.value
            key = ap.piecewise_key(width)
            result[f"{key}/{stage}"] += entry.replays
            if stage == "prelude":
                result[f"{key}/live"] += entry.live_rows
                result[f"{key}/padding"] += width * entry.replays - entry.live_rows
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
    def w_begin_arm(self, topic, arm):
        """Called only with generation paused and all requests drained."""
        import torch

        runner = self.model_runner
        if runner._pending_loop_output is not None:
            raise RuntimeError("undrained_loop_output")
        runner._loop_input_builder.clear_prepared_batch()
        residual = sum(
            bool(v)
            for states in (runner._loop_states, runner._draft_states)
            for v in states.values()
        )
        runner._loop_states.clear()
        runner._draft_states.clear()
        reset_peak = getattr(torch.npu, "reset_peak_memory_stats", None)
        if reset_peak is not None:
            reset_peak()

        allowed = {}
        if topic in ap.GRAPH_TOPICS:
            graphs = runner._loop_cudagraph_manager
            if not hasattr(self, "_w_layouts"):
                self._w_layouts = graphs.prefill_buckets
            if topic in ap.PIECEWISE_TOPICS:
                # Preserve the coordinated FULL inventory, page policy and graph pool.
                if topic in ap.WINDOW_TOPICS:
                    # PR1 has native mixed/tail support. It no longer has a scope toggle.
                    allowed["piecewise_scope"] = "mixed_with_tails"
                elif topic in ap.MIXED_PW_TOPICS or hasattr(graphs, "piecewise_scope"):
                    from vllm_rlt.worker.ascend_piecewise import PiecewiseScope

                    graphs.piecewise_scope = PiecewiseScope(ap.pw_scope(topic, arm))
                    allowed["piecewise_scope"] = graphs.piecewise_scope.value
                if not hasattr(self, "_w_pw_sizes"):
                    self._w_pw_sizes = graphs.piecewise_sizes
                graphs.piecewise_sizes = tuple(
                    n for n in self._w_pw_sizes if n in ap.pw_sizes(topic, arm)
                )
                if topic in ap.WINDOW_TOPICS:
                    if graphs.piecewise_sizes != ap.pw_sizes(topic, arm):
                        raise RuntimeError("Capture missing a requested width")
                    graphs.sizes = frozenset((*graphs.full_decode_sizes, *graphs.piecewise_sizes))
                allowed["piecewise_sizes"] = list(graphs.piecewise_sizes)
                allowed["breaks_segments"] = {
                    f"{op.value}/{depth}/{size}": [g.breaks, g.segments]
                    for (op, depth, size), g in graphs.piecewise_graphs.items()
                }
                allowed["limits"] = [b.max_query_len for b in graphs.prefill_buckets]
                allowed["row_padding"] = (
                    topic in ap.WINDOW_TOPICS or graphs.prefill_plan.allow_multi_padding
                ) and any(b.pad_rows for b in graphs.prefill_buckets)
            elif topic in (*ap.V3, *ap.CAPACITY_TOPICS):
                # Rebuild the index only after drain. Never widen the TP intersection.
                wanted = {row[:3] for row in ap.layouts(topic, arm)}
                selected = tuple(
                    b for b in self._w_layouts if (b.tokens, b.requests, b.decodes) in wanted
                )
                if topic == "pure":
                    from vllm_rlt.worker.ascend_prefill import PrefillPlan

                    graphs.prefill_plan = PrefillPlan(selected, allow_multi_padding=arm == "padded")
                    allowed["multi_padding"] = graphs.prefill_plan.allow_multi_padding
                    allowed["row_padding"] = graphs.prefill_plan.allow_multi_padding and any(
                        b.pad_rows for b in selected
                    )
                elif topic in ap.V5:
                    from vllm_rlt.worker.ascend_prefill import PrefillPlan

                    graphs.prefill_plan = PrefillPlan(selected, allow_row_padding=arm == "padded")
                    allowed["row_padding"] = arm == "padded" and any(b.pad_rows for b in selected)
                else:
                    graphs.prefill_buckets = selected
                allowed["limits"] = [b.max_query_len for b in graphs.prefill_buckets]
            elif arm == "control":
                graphs.prefill_buckets = tuple(
                    b for b in self._w_layouts if topic == "mixed" and not b.decodes
                )
            else:
                graphs.prefill_buckets = self._w_layouts
            allowed["layouts"] = [[b.tokens, b.requests, b.decodes] for b in graphs.prefill_buckets]
        if topic in ("short", "long"):
            graphs = runner._loop_cudagraph_manager
            # Snapshot the TP intersection once. Only mask dispatch, never
            # rebuild a graph, change a static binding or widen that intersection.
            if not hasattr(self, "_w_prefill_plan"):
                self._w_prefill_plan = (
                    graphs.exact_prefill_sizes,
                    graphs.chunk_shapes if topic == "long" else frozenset(),
                )
            sizes, chunks = self._w_prefill_plan
            graphs.exact_prefill_sizes = () if arm == "control" else sizes
            if topic == "long":
                graphs.chunk_shapes = chunks if arm == "continuation" else frozenset()
            allowed = dict(
                first=list(graphs.exact_prefill_sizes),
                suffix=sorted(getattr(graphs, "chunk_shapes", ())),
            )
        return dict(
            rank=self.rank,
            pid=os.getpid(),
            arm=arm,
            allowed=allowed,
            residual_states=residual,
            peak_reset=reset_peak is not None,
        )

    def w_observe(self, topic, control):
        # A missing optional counter must not fail the collective or discard the run.
        try:
            runner = self.model_runner
            manager = runner._loop_cudagraph_manager
            counters = _graph_counts(manager, topic)
            extra = {}
            if topic in ap.ROUTE_TOPICS:
                from vllm_rlt.core.loop_types import LoopLayout

                layout = LoopLayout.from_model_config(runner.model_config)
                extra["policy"] = {
                    "prefer_running_core": layout.prefer_running_core,
                    "policy": str(runner.vllm_config.scheduler_config.policy),
                }
                if topic in ap.DETAILED:
                    extra["layouts"] = sorted(
                        [b.tokens, b.requests, b.decodes, b.query_limit]
                        for b in manager.prefill_buckets
                    )
            else:
                outer = runner.get_model()
                model = getattr(outer, "language_model", outer).model
            if (topic == "prepared" and not control) or topic == "reuse":
                builder = runner._loop_input_builder
                for key in ("prepared_builds", "prepared_hits", "prepared_promotions"):
                    counters[key] = getattr(builder, key)
            if topic == "reuse":
                stats = model._rlt.anchor_stats
                counters.update(
                    anchor_saved=stats.saved,
                    anchor_restored=stats.restored,
                    anchor_fallback=stats.fallback,
                )
            if topic in ("chunk", "anchors", *ap.GRAPH_TOPICS):
                if not hasattr(self, "_ablation_counts"):
                    counts = Counter()
                    if topic in ap.ROUTE_TOPICS:
                        _observe_groups(runner, topic, counts)
                    else:
                        model.register_forward_hook(_observe(topic, counts))
                    self._ablation_counts = counts
                counters.update(self._ablation_counts)
            if topic == "moe":
                extra["overlap"] = model.moe_overlap_report()
            if topic == "buckets":
                report = manager.decode_bucket_report()
                extra["widths"] = {str(k): v for k, v in report["width_counts"].items()}
            return dict(rank=self.rank, counts=dict(counters), **extra)
        except (AttributeError, KeyError, IndexError, ValueError, TypeError, ImportError) as e:
            return dict(rank=self.rank, error=type(e).__name__)
