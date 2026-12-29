"""One set of GLM weights, two graph address layouts, four cumulative treatments."""

from __future__ import annotations

from dataclasses import replace

from . import ablation_plan as ap
from .ablation_worker import AblationWorker
from .v3_memory import CaptureMemory


def anchor_probe(buffers, *, linked):
    """Exercise the real state bridge on private rows shaped like each SFA writer."""
    import torch

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models.glm_loop.state import restore_stage, save_stage
    from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch

    # Include a padded row and repeat with eviction and a different consumer order.
    spans = tuple(LoopSpan(str(i), i, 1, 0) for i in range(3))
    keys = tuple((s.request_id, i, i, 1, False) for i, s in enumerate(spans))
    anchors = tuple(sorted(buffers))
    device = buffers[anchors[0]].device
    expected = {}
    for i, key in enumerate(anchors):
        t = buffers[key]
        rows = torch.arange(4 * t.shape[1], dtype=t.dtype, device="cpu").reshape(4, -1)
        expected[key] = rows + i * rows.numel()
    mismatches = []
    for evict in (False, True):
        source = {k: t.to(device, copy=True) for k, t in expected.items()}
        hidden = torch.arange(4, dtype=torch.float32, device="cpu").reshape(1, 4, 1)
        stack = hidden.to(device, copy=True)
        store = {}
        batch = PreparedBatch(keys, None, None)
        writer = LoopExecution(LoopOp.CORE, spans, store, {})
        writer.ordered_spans = spans
        save_stage(
            writer,
            batch,
            stack,
            None,
            source,
            anchors,
            source_stage=("core", 0),
            from_graph=True,
            snapshot_anchors=True,
            link_graph_output=linked,
        )
        for t in source.values():
            t.fill_(999999)
        order = [2, 0, 1] if evict else [0, 1, 2]
        if evict:
            batch.unpack_state()
            stack.fill_(999999)
        next_spans = tuple(replace(spans[i], depth=1) for i in order)
        reader = LoopExecution(LoopOp.CORE, next_spans, store, {})
        reader.ordered_spans = next_spans
        out, _ = restore_stage(
            reader, batch, 4, source, anchors, expected_source_stage=("core", 0), expect_beta=False
        )
        wrong = int(not torch.equal(out[0, :3].cpu(), hidden[0, order]))
        for k, t in source.items():
            result = t.cpu()
            wrong += int(not torch.equal(result[:3], expected[k][order]))
            wrong += int(result[3, 0] != 0 or not (result[3, 1:] == -1).all())
        mismatches.append(wrong + int(bool(store) or batch.packed_state is not None))
    return dict(groups=len(anchors), packed=mismatches[0], reordered=mismatches[1])


class ReuseWorker(CaptureMemory, AblationWorker):
    def init_worker_extension(self):
        super().init_worker_extension()
        # Address bindings are immutable after capture. Include both tables
        # in device profiling and in the final capture, never in a timed wave.
        self.model_runner._loop_cudagraph_manager.unlinked_graphs = {}

    def w_begin_arm(self, topic, arm):
        import torch

        torch.npu.synchronize()
        row = super().w_begin_arm(topic, arm)
        flags = ap.reuse_flags(arm)
        runner = self.model_runner
        manager = runner._loop_cudagraph_manager
        if not hasattr(self, "_reuse_linked"):
            self._reuse_linked = manager.stage_graphs
        ordinary = manager.unlinked_graphs
        if not ordinary or ordinary.keys() != self._reuse_linked.keys():
            raise RuntimeError("incomplete_paired_decode_capture")
        outer = runner.get_model()
        model = getattr(outer, "language_model", outer).model
        model.validate_rlt_runtime()
        builder = runner._loop_input_builder
        builder.promote_lookahead = flags["rlt_ascend_reuse_inputs"]
        model.reuse_anchors = flags["rlt_ascend_reuse_anchors"]
        linked = flags["rlt_ascend_link_stages"]
        manager.stage_graphs = self._reuse_linked if linked else ordinary
        edges = sorted(
            (op.value, depth, size)
            for (op, depth, size), entry in manager.stage_graphs.items()
            if entry.feeds_next
        )
        row["allowed"] = dict(
            inputs=builder.promote_lookahead,
            anchors=model.reuse_anchors,
            linked=manager.stage_graphs is self._reuse_linked,
            edges=edges,
            groups=len(model._rlt.buffers),
            sizes=list(manager.full_decode_sizes),
            graphs=len(manager.stage_graphs),
        )
        if model.reuse_anchors:
            try:
                with torch.inference_mode():
                    row["probe"] = anchor_probe(model._rlt.buffers, linked=linked)
            except (ValueError, TypeError, IndexError, AttributeError, KeyError) as exc:
                row["probe"] = dict(error=type(exc).__name__)
        return row
