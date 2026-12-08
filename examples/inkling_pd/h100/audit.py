import json
import os
from pathlib import Path

from native_events import install_worker, log
from vllm_rlt.core.pd import ticket_for
from vllm_rlt.core.pd_nixl import InklingNixlScheduler


class AuditScheduler(InklingNixlScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.generations = {}
        self.leases = {}
        self.track = os.getenv("RLT_QUAL_TRACK_PAGES") == "1"
        if self.track:
            pool = self._kv_cache_manager.block_pool
            alloc = pool.get_new_blocks
            def allocate(*a, **kw):
                blocks = alloc(*a, **kw)
                for b in blocks:
                    self.generations[b.block_id] = self.generations.get(b.block_id, 0) + 1
                    if any(b.block_id in held for held in self.leases.values()):
                        raise AssertionError("leased block reallocated")
                return blocks
            pool.get_new_blocks = allocate
            free = pool.free_blocks
            def release_blocks(blocks):
                blocks=list(blocks)
                for b in blocks:
                    if b.block_id and b.ref_cnt==1 and any(b.block_id in held for held in self.leases.values()):
                        raise AssertionError("last reference to live transfer page released")
                return free(blocks)
            pool.free_blocks=release_blocks

    def capture_lease(self,rid,ids):
        pool=self._kv_cache_manager.block_pool
        held={i:self.generations.get(i,0) for i in ids if i>0}
        if not held or any(g<=0 or pool.blocks[i].ref_cnt<1 for i,g in held.items()):
            raise AssertionError("invalid transfer lease")
        self.leases[rid]=held
        log("acquire",rid=rid,blocks=held)

    def _commit_tokens(self,request,*args,**kwargs):
        result=super()._commit_tokens(request,*args,**kwargs)
        rid=request.request_id
        if self.track and rid in self._sending and rid not in self.leases:
            self.capture_lease(rid,{i for group in self._kv_cache_manager.get_block_ids(rid) for i in group})
        return result

    def _admit_transfers(self):
        result=super()._admit_transfers()
        if self.track:
            for rid,receive in self._receives.items():
                if receive.pages and rid not in self.leases: self.capture_lease(rid,receive.pages)
        return result

    def add_request(self, request):
        result = super().add_request(request)
        log("request", rid=request.request_id, ticket=ticket_for(request))
        return result

    def finish_requests(self, request_ids, *a, **kw):
        ids = [request_ids] if isinstance(request_ids, str) else list(request_ids or ())
        finished=super().finish_requests(ids if request_ids is not None else None, *a, **kw)
        for request in finished:
            log("finish_request", rid=request.request_id,status=request.status.name)
        return finished

    def schedule(self, *a, **kw):
        out = super().schedule(*a, **kw)
        for req in out.scheduled_new_reqs:
            rid = req.req_id
            log("admit", rid=rid)
            if self.track:
                pool = self._kv_cache_manager.block_pool
                ids = {i for group in req.block_ids for i in group if i > 0}
                lease = {i:[self.generations.get(i, 0), pool.blocks[i].ref_cnt] for i in ids}
                log("lease", rid=rid, blocks=lease)
                if self.role == "decode":
                    root = Path(os.environ["RLT_PD_ROOT"])
                    (root / "admitted-lease.json").write_text(json.dumps(dict(rid=rid, blocks=lease)))
        return out

    def _release_finished_request(self, state):
        rid = state.request.request_id
        before = rid in self._request_states
        super()._release_finished_request(state)
        if before and rid not in self._request_states:
            log("released", rid=rid)

    def update_from_output(self, scheduler_output, model_runner_output):
        reply = model_runner_output.kv_connector_output
        if reply:
            for kind in ("finished_recving","finished_sending","failed_recving"):
                for rid in getattr(reply,kind,None) or ():
                    log(kind,rid=rid)
                    if self.track and kind in ("finished_recving","finished_sending"):
                        held=self.leases.pop(rid,None)
                        if held is None:
                            log("late_completion",rid=rid)
                        elif any(self.generations[i]!=g for i,g in held.items()):
                            raise AssertionError("block generation changed during transfer")
                        else:
                            log("retire",rid=rid,blocks=held)
        return super().update_from_output(scheduler_output,model_runner_output)
