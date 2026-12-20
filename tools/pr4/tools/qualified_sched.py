"""Test-only admission gate. Don't change the scheduler's batch or graph decisions."""

import json
import os
import time
from pathlib import Path

from vllm.v1.core.sched.interface import PauseState

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.core.scheduler import LoopScheduler

ROOT = Path(os.environ["QUAL_DATA"])
GATE = ROOT / "admission.pause"


def record(event, **fields):
    with (ROOT / "scheduler.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(event=event, ts=time.monotonic_ns(), **fields)) + "\n")


from dispatch_probe import DispatchProbe

class Observer(DispatchProbe):
    trace_event = staticmethod(record)
    def _reserve_batch(self, builder, op, candidate, failed):
        result = super()._reserve_batch(builder, op, candidate, failed)
        if getattr(candidate, "atomic_share", False):
            record("sharing", chosen=bool(result[0]), rows=[(w.request_id,w.token_count) for w in candidate.batch_work])
        return result

    def schedule(self, *args, **kwargs):
        if GATE.is_file():
            # Acknowledge only arrivals, never forge the request's execution state.
            incoming = list(self._request_states)
            if getattr(self, "_qids", None) != incoming:
                self._qids = incoming
                ack = ROOT / "ack.new"
                ack.write_text(json.dumps(incoming))
                ack.replace(ROOT / "ack.json")
                record("present", req=incoming)
            saved = self.pause_state
            self.set_pause_state(PauseState.PAUSED_ALL)
            try:
                return super().schedule(*args, **kwargs)
            finally:
                self.set_pause_state(saved)
        self._qids = None
        out = super().schedule(*args, **kwargs)
        if out.spans:
            desc = [
                (
                    s.request_id,
                    s.token_start,
                    s.token_count,
                    s.depth,
                    s.prefill,
                    s.last_core,
                    s.chunk_id,
                )
                for s in out.spans
            ]
            record("schedule", op=out.op.value, spans=desc)
            for s in out.spans:
                st=self._request_states[s.request_id]
                r=st.request
                if not s.prefill and s.token_start==r.num_prompt_tokens:
                    record("first", req=s.request_id, op=out.op.value, count=r.num_output_tokens, pending=r.num_output_placeholders, depth=s.depth)
            if os.environ.get("RLT_CASE") in ("shape", "matched", "main"):
                record(
                    "block_use",
                    tables={
                        s.request_id: self._kv_cache_manager.get_block_ids(s.request_id)
                        for s in out.spans
                    },
                )
        return out

    def finish_requests(self, request_ids, finished_status):
        ids = (
            (request_ids,)
            if isinstance(request_ids, str)
            else tuple(self._request_states)
            if request_ids is None
            else tuple(request_ids)
        )
        observed = {}
        for rid in ids:
            if "v2cancels04" not in rid or "ABORT" not in finished_status.name:
                continue
            state = self._request_states.get(rid)
            record(
                "abort_notification",
                req=rid,
                present=state is not None,
                finished=state.request.is_finished() if state is not None else None,
            )
            if state is not None:
                observed[rid] = dict(
                    req=rid,
                    status=finished_status.name,
                    pending=state.num_in_flight_spans,
                    placeholders=state.request.num_output_placeholders,
                    blocks=self._kv_cache_manager.get_block_ids(rid),
                )
        # EngineCore deliberately puts aborts on two queues. Only requests
        # returned as newly finished are accepted cancellations.
        result = super().finish_requests(ids, finished_status)
        for req in result:
            if req.request_id in observed:
                record("abort", **observed[req.request_id])
                (ROOT / "cancel-observed").touch()
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        for s in scheduler_output.spans:
            if "v2cancels04" in s.request_id:
                record(
                    "receipt",
                    req=s.request_id,
                    op=scheduler_output.op.value,
                    pos=s.token_start,
                    sample=s.sample,
                )
        result = super().update_from_output(scheduler_output, model_runner_output)
        for batch in result.values():
            for out in batch.outputs:
                if "v2cancels04" in out.request_id and out.new_token_ids:
                    record("emit", req=out.request_id, tokens=list(out.new_token_ids))
        return result

    def _preempt_request(self, state):
        req = state.request
        before = list(req.all_token_ids)
        prev = req.num_preemptions
        blocks = self._kv_cache_manager.get_block_ids(req.request_id)
        pending = state.num_in_flight_spans
        result = super()._preempt_request(state)
        record(
            "preempt",
            req=req.request_id,
            pending=pending,
            emitted=req.num_output_tokens,
            history=before,
            preserved=before == list(req.all_token_ids),
            increment=req.num_preemptions - prev,
            blocks=blocks,
            remaining=self._kv_cache_manager.get_block_ids(req.request_id),
        )
        return result

    def _release_finished_request(self, state, *, was_admitted):
        req = state.request
        present = req.is_finished() and req.request_id in self._request_states
        blocks = self._kv_cache_manager.get_block_ids(req.request_id) if present else None
        pending = state.num_in_flight_spans
        result = super()._release_finished_request(state, was_admitted=was_admitted)
        if present:
            if "v2cancels04" in req.request_id and req.request_id not in self._request_states:
                (ROOT / "victim-released").touch()
            record(
                "release" if req.request_id not in self._request_states else "defer",
                req=req.request_id,
                pending=pending,
                status=req.status.name,
                emitted=req.num_output_tokens,
                placeholders=req.num_output_placeholders,
                inflight=state.num_in_flight_spans,
                outstanding=len(self._request_states),
                blocks=blocks,
                remaining=self._kv_cache_manager.get_block_ids(req.request_id),
            )
        return result


class Sync(Observer, LoopScheduler):
    pass


class Async(Observer, LoopAsyncScheduler):
    pass
