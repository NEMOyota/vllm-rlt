"""Isolated reorder test and a real Core 0 to Core 1 poison test."""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import patch

from .worker import PerformanceWorker

ANCHORS = (26, 30, 34, 38, 42, 46, 50)
POISON = 999999


def require(value, message):
    if not value:
        raise RuntimeError(message)


def check_reorder(buffers):
    import torch

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models.glm_loop.state import restore_stage, save_stage
    from vllm_rlt.worker.loop_execution import LoopExecution

    spans = tuple(LoopSpan(str(i), 0, 1, 0) for i in range(3))
    buf = {a: buffers[a].new_full((4, buffers[a].shape[1]), POISON) for a in ANCHORS}
    for a, t in buf.items():
        for i in range(3):
            t[i].fill_(a + i)
    hidden = torch.arange(4, device=buf[26].device, dtype=torch.float32).view(1, 4, 1)
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    step.ordered_spans = spans
    source = (LoopOp.CORE.value, 0)
    save_stage(step, None, hidden, None, buf, ANCHORS, source_stage=source, from_graph=True)
    hidden.fill_(-1)
    for t in buf.values():
        t.fill_(POISON)
    step.ordered_spans = (spans[2], spans[0], spans[1])
    stack, _ = restore_stage(
        step, None, 4, buf, ANCHORS, expected_source_stage=source, expect_beta=False
    )
    require(
        not step.states_by_request and stack.flatten().cpu().tolist() == [2, 0, 1, 0], "reorder"
    )
    for a, t in buf.items():
        rows = t.cpu()
        require(
            all(rows[i].eq(a + j).all() for i, j in enumerate((2, 0, 1)))
            and rows[3, 0] == 0
            and rows[3, 1:].eq(-1).all(),
            f"reorder_anchor_{a}",
        )


class AnchorAudit:
    def __init__(self, rank, buffers):
        self.rank = rank
        self.buffers = buffers
        self.pending = {}
        self.saved = self.restored = self.padded = self.decode = 0
        self.hooks = ExitStack()

    def install(self, adapter):
        save, restore = adapter.save_stage, adapter.restore_stage

        def observe_save(step, *args, **kw):
            save(step, *args, **kw)
            if kw["source_stage"] == ("core", 0):
                self.poison(step)

        def observe_restore(step, *args, **kw):
            value = restore(step, *args, **kw)
            if kw["expected_source_stage"] == ("core", 0):
                self.verify(step, value[0].shape[1])
            return value

        with self.hooks as stack:
            stack.enter_context(patch.object(adapter, "save_stage", observe_save))
            stack.enter_context(patch.object(adapter, "restore_stage", observe_restore))
            self.hooks = stack.pop_all()

    def poison(self, step):
        import torch

        n = sum(s.token_count for s in step.ordered_spans)
        for a in ANCHORS:
            live = self.buffers[a][:n]
            original = live.to("cpu", copy=True)
            require(not original.eq(POISON).any(), f"rank{self.rank}_stale_{a}")
            live.fill_(POISON)
            require(live.cpu().eq(POISON).all(), f"rank{self.rank}_poison_{a}")
            offset = 0
            for s in step.ordered_spans:
                key = (s.request_id, s.token_start, a)
                saved = step.states_by_request[s.request_id][s.token_start]
                rows = original[offset : offset + s.token_count]
                require(
                    key not in self.pending
                    and saved.topk
                    and a in saved.topk
                    and torch.equal(saved.topk[a].cpu(), rows),
                    f"rank{self.rank}_snapshot_{a}",
                )
                self.pending[key] = rows
                offset += s.token_count
        self.saved += n

    def verify(self, step, width):
        import torch

        n = sum(s.token_count for s in step.ordered_spans)
        for a in ANCHORS:
            rows = self.buffers[a][:width].cpu()
            offset = 0
            for s in step.ordered_spans:
                expected = self.pending.pop((s.request_id, s.token_start, a))
                require(
                    torch.equal(rows[offset : offset + s.token_count], expected),
                    f"rank{self.rank}_restore_{a}",
                )
                offset += s.token_count
            if n < width:
                require(
                    rows[n:, 0].eq(0).all() and rows[n:, 1:].eq(-1).all(),
                    f"rank{self.rank}_padding_{a}",
                )
        self.restored += n
        if all(not s.prefill for s in step.ordered_spans):
            self.padded += width - n
            self.decode += n

    def close(self):
        self.hooks.close()
        return dict(
            saved=self.saved,
            restored=self.restored,
            decode=self.decode,
            padded=self.padded,
            pending=len(self.pending),
        )


def buffers(worker):
    outer = worker.model_runner.get_model()
    return getattr(outer, "language_model", outer).model._rlt.buffers


class FunctionalWorker(PerformanceWorker):
    def start_poison(self):
        from vllm_rlt.models.glm_loop import npu_model

        self._phase1_probe = AnchorAudit(self.rank, buffers(self))
        self._phase1_probe.install(npu_model)
        return self.rank

    def stage_snapshot(self, initial=False, finish=False, eager=False):
        runner = self.model_runner
        builder = runner._loop_input_builder
        row = self.w_snapshot()
        if finish:
            row["audit"] = self._phase1_probe.close()
            del self._phase1_probe
        if initial:
            buf = buffers(self)
            require(tuple(sorted(buf)) == ANCHORS, f"rank{self.rank}_writers")
            check_reorder(buf)
            row.update(
                anchors=list(ANCHORS), reorder="PASS", state=type(runner.model_state).__name__
            )
        if eager:
            builder.clear_prepared_batch()
            builder.tp_graph_padding = False
        pending = builder.prepared_batch
        row.update(
            enabled=builder.tp_graph_padding,
            live=len(runner.req_states.req_id_to_index),
            packed=pending is not None and pending.packed_state is not None,
            states=sum(map(len, runner._loop_states.values())),
            counts={
                f"{size}/{op.value}{depth if op.value == 'core' else ''}": entry.replays
                for (op, depth, size), entry in runner._loop_cudagraph_manager.stage_graphs.items()
            },
        )
        return row
