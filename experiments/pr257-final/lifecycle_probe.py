"""Read-only observation at the scheduler's real eviction boundary."""

import json
import os
import time
from pathlib import Path

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.core.scheduler import LoopScheduler


class Capture:
    def _preempt_request(self, state):
        req = state.request
        row = dict(
            ts=time.monotonic_ns(),
            request=req.request_id,
            ids=list(req.all_token_ids),
            computed=req.num_computed_tokens,
            emitted=req.num_output_tokens,
            prior_preemptions=req.num_preemptions,
            inflight=state.num_in_flight_spans,
            blocks=self._kv_cache_manager.get_block_ids(req.request_id),
            spans=[
                (work.token_start, work.token_count, work.next_depth)
                for work in state.spans.values()
            ],
        )
        result = super()._preempt_request(state)
        row["after_computed"] = req.num_computed_tokens
        row["after_preemptions"] = req.num_preemptions
        row["after_status"] = req.status.name
        row["history_preserved"] = row["ids"] == list(req.all_token_ids)
        with (Path(os.environ["QUAL_DATA"]) / "natural-preempt.jsonl").open("a") as log:
            print(json.dumps(row), file=log)
        return result


class Sync(Capture, LoopScheduler):
    pass


class Async(Capture, LoopAsyncScheduler):
    pass


class ReceiptAudit(Async):
    """Correlate abort, submitted steps and late receipts in the scheduler process."""

    def _record(self, event, **fields):
        row = dict(event=event, ns=time.monotonic_ns(), **fields)
        with (Path(os.environ["QUAL_DATA"]) / "receipts.jsonl").open("a") as f:
            print(json.dumps(row), file=f)

    def schedule(self, *args, **kwargs):
        out = super().schedule(*args, **kwargs)
        if out.spans:
            self._record(
                "submit",
                output=id(out),
                op=out.op.value,
                spans=[(s.request_id, s.token_start, s.depth, s.prefill) for s in out.spans],
            )
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        if scheduler_output.spans:
            self._record("receipt", output=id(scheduler_output))
        return super().update_from_output(scheduler_output, model_runner_output)

    def finish_requests(self, request_ids, finished_status):
        ids = (
            (request_ids,)
            if isinstance(request_ids, str)
            else (tuple(self._request_states) if request_ids is None else tuple(request_ids))
        )
        for rid in ids:
            state = self._request_states.get(rid)
            if state is not None:
                self._record(
                    "finish",
                    request=rid,
                    status=str(finished_status),
                    inflight=state.num_in_flight_spans,
                    blocks=self._kv_cache_manager.get_block_ids(rid),
                )
        return super().finish_requests(ids, finished_status)

    def _release_finished_request(self, state):
        rid = state.request.request_id
        inflight = state.num_in_flight_spans
        present = rid in self._request_states
        result = super()._release_finished_request(state)
        if present and rid not in self._request_states:
            self._record("release", request=rid, inflight=inflight)
        return result
