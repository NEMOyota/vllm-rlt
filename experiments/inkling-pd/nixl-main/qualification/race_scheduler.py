"""Two arrivals are gated BEFORE allocation. No READ or notification is delayed."""

import time

from vllm.v1.request import RequestStatus
from vllm_rlt.core.pd_nixl import InklingNixlScheduler

from hooks import event, folder, marker
from quality import read


class RaceScheduler(InklingNixlScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.role = "P" if self._producer else "D"
        self.issued = set()
        self.which = {}
        self.first = set()
        self.dispatch = 0
        self.idle = True
        self.initial = self.available()
        self.arrival = {}
        original = self._kv_cache_manager.free

        def free(request):
            rid = request.request_id
            blocks = self.pages(rid)
            out = original(request)
            event(self.role, "free", rid=rid, pages=blocks, free=self.available())
            return out

        self._kv_cache_manager.free = free

    def available(self):
        return self._kv_cache_manager.block_pool.get_num_free_blocks()

    def pages(self, rid):
        return sorted(
            {
                i
                for group in self._kv_cache_manager.get_block_ids(rid)
                for i in group
                if i
            }
        )

    def add_request(self, request):
        super().add_request(request)
        rid = request.request_id
        self.idle = False
        if rid in self._receives:
            src = request.kv_transfer_params["remote_request_id"]
            mode = read(folder() / "targets.json").get(src, "ordinary")
            self.which[rid] = (mode, src)
            self.arrival[rid] = time.monotonic()
            event("D", "received", rid=rid, source=src, mode=mode)
        else:
            event(self.role, "add", rid=rid)

    def _commit_tokens(self, request, *a, **kw):
        value = super()._commit_tokens(request, *a, **kw)
        rid = request.request_id
        if rid in self._sending:
            event("P", "publish", rid=rid, pages=self.pages(rid))
        return value

    def _admit_transfers(self):
        waiting = [k for k, v in self._receives.items() if not v.pages]
        # Only group the two diagnostic arrivals. No production request is in flight.
        if (
            len(waiting) == len(self._receives) == 1
            and self.which[waiting[0]][0] in ("scheduler", "http", "sibling")
            and time.monotonic() - self.arrival[waiting[0]] < 2
        ):
            return
        return super()._admit_transfers()

    def schedule(self, *a, **kw):
        t0 = time.monotonic_ns()
        step = super().schedule(*a, **kw)
        self.dispatch += 1
        meta = step.kv_connector_metadata
        if meta and not self._producer:
            for rid, data in meta.reqs_to_recv.items():
                if data.awaiting_kvs:
                    event(
                        "D",
                        "destination",
                        rid=rid,
                        t0=t0,
                        batch=self.dispatch,
                        pages=sorted(self._receives[rid].pages),
                    )
        for entry in step.scheduled_new_reqs:
            if entry.req_id not in self.first:
                self.first.add(entry.req_id)
                event(
                    self.role,
                    "first",
                    rid=entry.req_id,
                    position=entry.num_computed_tokens,
                )
        return step

    def finish_requests(self, request_ids, finished_status):
        done = super().finish_requests(request_ids, finished_status)
        for req in done:
            rid = req.request_id
            reserved = rid in self._receives and bool(self._receives[rid].pages)
            event(
                self.role,
                "accepted",
                rid=rid,
                reason=finished_status.name,
                reserved=reserved,
                pages=self.pages(rid) if reserved else [],
            )
        return done

    def update_from_output(self, scheduler_output, model_runner_output):
        step, output = scheduler_output, model_runner_output
        reply = output.kv_connector_output
        if reply:
            for rid in set(reply.finished_sending or ()) | set(
                reply.finished_recving or ()
            ):
                event(
                    self.role,
                    "receipt",
                    rid=rid,
                    failed=rid in (reply.failed_recving or ()),
                )
        value = super().update_from_output(step, output)
        for rid in list(self._receives):
            if (
                self.which[rid][0] == "scheduler"
                and rid not in self.issued
                and self._receives[rid].pages
                and marker(rid).exists()
            ):
                self.issued.add(rid)
                event("D", "inject", rid=rid)
                self.finish_requests([rid], RequestStatus.FINISHED_ABORTED)
        if not self.idle and not (
            self._receives or self._sending or self._request_states
        ):
            event(
                self.role,
                "settled",
                initial=self.initial,
                free=self.available(),
                pending=len(self._receives) + len(self._sending),
                requests=len(self._request_states),
            )
            self.idle = True
        return value
