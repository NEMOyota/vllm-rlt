"""Dedicated lifetime service only. Observation of real replies and public scheduler cancellation."""

import json
import os
import time
from pathlib import Path

from vllm.v1.request import RequestStatus

from vllm_rlt.core.pd_nixl import InklingNixlScheduler


def event(role, label, **details):
    path = Path(os.environ["PD_LIFE_DIR"])
    record = dict(t=time.monotonic_ns(), role=role, action=label, **details)
    with (path / (role + "-events.jsonl")).open("a") as out:
        print(json.dumps(record, separators=(",", ":")), file=out)
    return record["t"]


class AuditScheduler(InklingNixlScheduler):
    """Run unaltered production methods. Inject only at explicit cancellation/deadline triggers."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.trace_role = "P" if self._producer else "D"
        self.diagnostic = {}
        self.attempted = set()
        self.first = set()
        self.assigned = set()
        self.root = Path(os.environ["PD_LIFE_DIR"])

    def track(self, rid, action, **fields):
        state = self._request_states.get(rid)
        receive = self._receives.get(rid)
        blocks = self._kv_cache_manager.get_block_ids(rid) if state else ()
        return event(
            self.trace_role,
            action,
            rid=rid,
            case=self.diagnostic.get(rid),
            status=state.request.status.name if state else None,
            admitted=self.has_request(rid),
            sources=len(self._sending),
            pending=len(self._receives),
            physical=sorted(set(x for group in blocks for x in group if x)),
            pages=sorted(receive.pages) if receive and receive.pages else [],
            leased=rid in self._sending,
            **fields,
        )

    def add_request(self, request):
        rid = request.request_id
        label = (
            (self.root / "scenario").read_text().strip()
            if (self.root / "scenario").exists()
            else "start"
        )
        self.diagnostic[rid] = label
        value = super().add_request(request)
        self.track(rid, "add")
        return value

    def _commit_tokens(self, request, *a, **kw):
        result = super()._commit_tokens(request, *a, **kw)
        if request.request_id in self._sending:
            self.track(request.request_id, "publish")
        return result

    def _release_finished_request(self, state, *, was_admitted):
        rid = state.request.request_id
        observe = state.request.is_finished() or rid in self._receives
        if observe:
            self.track(rid, "release_attempt", was_admitted=was_admitted)
        result = super()._release_finished_request(state, was_admitted=was_admitted)
        if observe:
            self.track(rid, "retained" if rid in self._request_states else "freed")
        return result

    def finish_requests(self, request_ids, finished_status):
        ended = super().finish_requests(request_ids, finished_status)
        for req in ended:
            self.track(req.request_id, "accepted", reason=finished_status.name)
        return ended

    def _reject_receive(self, state, message):
        self.track(state.request.request_id, "reject", reason=message)
        return super()._reject_receive(state, message)

    def schedule(self, *a, **kw):
        step = super().schedule(*a, **kw)
        for rid, receive in self._receives.items():
            if receive.pages and rid not in self.assigned:
                self.assigned.add(rid)
                self.track(rid, "dest")
        for block in step.scheduled_new_reqs:
            if block.req_id not in self.first:
                self.first.add(block.req_id)
                self.track(block.req_id, "first", position=block.num_computed_tokens)
        return step

    def update_from_output(self, scheduler_output, model_runner_output):
        # A marker is emitted only AFTER the pinned library itself returned PROC.
        # The next driver poll still needs to show PROC after an accepted abort.
        reply = model_runner_output.kv_connector_output
        if reply is not None:
            for rid in sorted(
                set(reply.finished_sending or ()) | set(reply.finished_recving or ())
            ):
                self.track(rid, "receipt", failed=rid in (reply.failed_recving or ()))
        out = super().update_from_output(scheduler_output, model_runner_output)
        if self._producer or not self._receives:
            return out
        for rid, rec in list(self._receives.items()):
            label = self.diagnostic.get(rid, "")
            if (
                not rec.pages
                or rid in self.attempted
                or label not in ("abort-0", "abort-1", "abort-2", "expire-0")
            ):
                continue
            if not (self.root / (label + ".proc")).exists():
                continue
            self.attempted.add(rid)
            if label.startswith("abort-"):
                self.finish_requests([rid], RequestStatus.FINISHED_ABORTED)
            else:
                rec.deadline = time.monotonic() - 0.0001
                self.track(rid, "controlled_deadline")
        return out


class TimingWrapper:
    """Forward NIXL calls, observing returned state, never delaying or rewriting it."""

    def __init__(self, inner, owner):
        self.inner = inner
        self.owner = owner
        self.root = Path(os.environ["PD_LIFE_DIR"])
        self.by_handle = {}
        self.injected = set()
        self.marked = set()

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def make_prepped_xfer(self, *a, **kw):
        case = (self.root / "scenario").read_text().strip()
        if case == "setup-0" and case not in self.injected:
            self.injected.add(case)
            event("worker", "controlled_setup_error", case=case)
            raise RuntimeError("dedicated pre-submit test: no DMA posted")
        return self.inner.make_prepped_xfer(*a, **kw)

    def transfer(self, handle, *a, **kw):
        case = (self.root / "scenario").read_text().strip()
        t = time.monotonic_ns()
        ret = self.inner.transfer(handle, *a, **kw)
        self.by_handle[handle] = case
        event("worker", "posted", case=case, handle=str(handle), start=t)
        return ret

    def check_xfer_state(self, handle):
        t = time.monotonic_ns()
        state = self.inner.check_xfer_state(handle)
        case = self.by_handle.get(handle, "other")
        if (
            state != "PROC"
            or case not in self.marked
            or case.startswith(("abort-", "http-", "expire-"))
        ):
            rid = next(
                (
                    rid
                    for rid, handles in self.owner._recving_transfers.items()
                    if handle in handles
                ),
                None,
            )
            event("worker", "poll", case=case, handle=str(handle), state=state, start=t, rid=rid)
            if state == "PROC" and case not in self.marked:
                self.marked.add(case)
                (self.root / (case + ".proc")).touch()
        return state
