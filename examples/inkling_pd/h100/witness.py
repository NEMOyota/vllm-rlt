"""Isolated, loopback-only qualification worker extension. Disabled for timing runs."""

import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from vllm.distributed import get_tensor_model_parallel_rank

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.pd import CacheHandoff
from vllm_rlt.worker.pd import exchange


def untouched_bytes(runner, groups):
    """Hash every byte outside the destination pages of one isolated native READ."""
    cache=runner.kv_caches_by_layer
    native=runner._inkling_transfer.kv_connector.connector_worker
    addresses=native.kv_caches_base_addr[native.engine_id][native.tp_rank]
    starts=np.cumsum([0,*native.region_num_blocks[:-1]]).tolist()
    stores={}
    targets={}
    regions=set()
    for group_id,(group,ids) in enumerate(zip(runner.kv_cache_config.transfer_groups,groups,strict=True)):
        for name,spec in group.kv_cache_specs.items():
            view=cache[name]
            backing=view.untyped_storage()
            key=str(backing.data_ptr())
            if key not in stores:
                stores[key]=torch.empty(0,dtype=torch.uint8,device=view.device).set_(backing)
            region,=[r for r in native._group_region_indices[group_id]
                      if addresses[r]==view.data_ptr() and native.block_len_per_layer[r]==spec.page_size_bytes
                      and native.block_stride_per_layer[r]==view.stride(0)*view.element_size()]
            regions.add(region)
            for block in ids:
                if block==0: continue
                if not 0<block<native.region_num_blocks[region]: raise ValueError("target outside region")
                pos=(view.storage_offset()+block*view.stride(0))*view.element_size()
                descriptor=starts[region]+block
                location=[key,pos,spec.page_size_bytes]
                if descriptor in targets and targets[descriptor]!=location:
                    raise ValueError("inconsistent descriptor alias")
                targets[descriptor]=location
    if regions!=set(range(len(addresses))) or set(stores)!={str(t.untyped_storage().data_ptr()) for t in cache.values()}:
        raise ValueError("unaccounted native region or storage")
    details={}
    for key,raw in stores.items():
        spans=sorted((pos,pos+n) for k,pos,n in targets.values() if k==key)
        digest=hashlib.sha256()
        cursor=count=0
        for begin,end in [*spans,(raw.numel(),raw.numel())]:
            if not cursor<=begin<=end<=raw.numel(): raise ValueError("overlapping or out-of-bounds targets")
            if cursor<begin:
                for chunk in raw[cursor:begin].split(8<<20): digest.update(chunk.cpu().numpy())
                count+=begin-cursor
            cursor=end
        details[key]=dict(total=raw.numel(),bytes=count,sha256=digest.hexdigest())
    return dict(stores=details,targets={str(k):v for k,v in targets.items()},
                bytes=sum(r["bytes"] for r in details.values()))


class Observer:
    def start_audit(self, detail=False):
        from audit import install_worker
        self._qual_stack = ExitStack()
        worker = self.model_runner._inkling_transfer.kv_connector.connector_worker
        self._qual_handles=install_worker(self._qual_stack, worker, detail)
        return {"native_worker": type(worker).__name__, "api": type(worker.nixl_wrapper).__name__,
                "role": os.environ["RLT_PD_ROLE"]}

    def qualification_resources(self):
        r=self.model_runner
        kv=r.kv_cache_config
        cfg=r.vllm_config.cache_config
        # Hybrid allocation records can all describe the same entire backing.
        stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                  for t in r.kv_caches_by_layer.values() if t.device == r.device}
        return dict(role=os.environ["RLT_PD_ROLE"],blocks=kv.num_blocks,
                    configured_bytes=cfg.kv_cache_memory_bytes,extensible=cfg.enable_extensible_kv_cache,
                    memory_fraction=cfg.gpu_memory_utilization,
                    groups=[dict(names=list(g.layer_names),block_size=g.block_size,page_bytes=g.page_size_bytes,
                                 manager=g.manager_cls.__name__) for g in kv.kv_cache_groups],
                    backing_sizes=sorted(stores.values()), allocated_bytes=sum(stores.values()))

    def fixed_history(self,label,histories,focus=None):
        import re
        from probe_worker import digest
        if label=="off":
            self._fixed.close()
            return
        r=self.model_runner
        sampler=r.sampler
        cls=type(sampler)
        fn=cls.__call__
        role=os.environ["RLT_PD_ROLE"]
        path=Path(os.environ["RLT_QUAL_OUTPUT"])/f"fixed-{label}-{role}.jsonl"
        capture = None
        if os.getenv("RLT_ROUND4_CAPTURE") == "1":
            from round4_capture import Capture
            capture = Capture(path.parent, label, role, len(histories) - 1 if focus is None else focus)
        committed = {}
        original_group = r._execute_loop_group
        def record_spans(step, *args, **kwargs):
            # Ordinary CODA sampling happens after _execute_loop_group returns.
            committed.clear()
            committed.update({s.request_id:s.token_end-1 for s in step.spans if s.sample})
            if capture is not None:
                with capture.observe_group(r,step):
                    return original_group(step,*args,**kwargs)
            return original_group(step,*args,**kwargs)
        def sample(obj,logits,batch,*args,**kw):
            output=fn(obj,logits,batch,*args,**kw)
            if obj is sampler:
                positions=batch.positions[batch.logits_indices].tolist()
                with path.open("a") as f:
                    for i,(rid,pos) in enumerate(zip(batch.req_ids,positions,strict=True)):
                        if rid not in committed: continue
                        if pos != committed[rid]: raise ValueError("sampler and committed span disagree")
                        match=re.search(r"qualhist(\d+)end",rid)
                        if not match: raise ValueError("unidentified concurrent sampler row")
                        j=int(match[1])
                        if not 127<=pos<159: raise ValueError("unexpected sampler position")
                        natural=int(output.sampled_token_ids[i,0])
                        value=histories[j][pos-127]
                        if capture is not None:
                            capture.sampler(j, pos, i, logits, batch)
                        print(json.dumps(dict(row=j,position=pos,role=role,rid=rid,batch=list(batch.req_ids),
                                              physical=batch.num_tokens_after_padding,sha=digest(logits[i]),
                                              sampled=natural,forced=value)),file=f)
                        output.sampled_token_ids[i,0]=value
            return output
        self._fixed=ExitStack()
        self._fixed.enter_context(patch.object(r,"_execute_loop_group",record_spans))
        self._fixed.enter_context(patch.object(cls,"__call__",sample))

    def resource_snapshot(self):
        w=self.model_runner._inkling_transfer.kv_connector.connector_worker
        return dict(handles=len(self._qual_handles),recving=len(w._recving_transfers),
                    metadata=len(w._recving_metadata),sending=len(w._reqs_to_send),
                    pending_notifications=len(w._pending_recv_notifs))

    def registered_regions(self):
        runner = self.model_runner
        worker = runner._inkling_transfer.kv_connector.connector_worker
        return dict(
            views=len(runner.kv_caches_by_layer),
            region_count=worker.num_regions,
            group_regions=worker._group_region_indices,
            group_layers=[g.layer_names for g in runner.kv_cache_config.transfer_groups],
            host_staging=worker.use_host_buffer,
        )

    def round4_registration(self):
        worker = self.model_runner._inkling_transfer.kv_connector.connector_worker
        payload = worker.xfer_handshake_metadata
        with worker._handshake_lock:
            peers = {k:len(v) for k,v in worker._remote_agents.items()}
            pending = len(worker._handshake_futures)
        return dict(engine=worker.engine_id, peers=peers, pending_handshakes=pending,
                    ready_callbacks=worker._ready_requests.qsize(),
                    reported_epochs=dict(worker._remote_registration_generations),
                    registration_sha=hashlib.sha256(payload.agent_metadata_bytes).hexdigest(),
                    resources=self.resource_snapshot())

    def observe(self, label, length=0, history=None, arm=None):
        if label == "off":
            self._witness_hooks.close()
            return
        if label not in {"ref", "src", "dst"}:
            raise ValueError("unknown witness")
        runner = self.model_runner
        root = Path(os.environ["RLT_PD_ROOT"])
        rank = get_tensor_model_parallel_rank()
        hooks = self._witness_hooks = ExitStack()
        contexts = runner.vllm_config.compilation_config.static_forward_context
        owners = {}
        for group_id, cache_group in enumerate(runner.kv_cache_config.transfer_groups):
            for name in cache_group.layer_names:
                view = runner.kv_caches_by_layer[name]
                ranges = None
                if ".conv_state" in name:
                    conv = contexts[name]
                    if (conv.prefix != name or conv.head_size != view.shape[-1]
                            or conv.num_kv_heads != view.shape[1]):
                        raise ValueError(f"conv owner/view mismatch: {name}")
                    ranges = conv.stream_ranges
                owners[name] = dict(group=group_id, head_shape=[view.shape[1], view.shape[3]],
                                    ranges=ranges)
        (root / label / f"owners-{rank}.json").write_text(json.dumps(owners))
        group = runner._execute_loop_group

        receipt = {}
        canary = label == "dst" and os.environ.get("RLT_QUAL_CANARY") == "1"
        if canary:
            connector = runner._inkling_transfer
            native_step = connector.no_forward

            def before_read(plan):
                for rid, meta in plan.kv_connector_metadata.reqs_to_recv.items():
                    if receipt or meta.remote is None:
                        raise AssertionError("expected one isolated READ")
                    receipt.update(
                        request=rid, local=meta.local_block_ids, remote=meta.remote.block_ids
                    )
                    receipt["before"] = untouched_bytes(runner, receipt["local"])
                result = native_step(plan)
                reply = result.kv_connector_output
                if reply and receipt.get("request") in (reply.finished_recving or ()):
                    if receipt["request"] in (reply.failed_recving or ()):
                        raise RuntimeError("native READ failed")
                    from qualification_cases import entries
                    timeline=[r for r in entries(Path(os.environ["RLT_QUAL_OUTPUT"]))
                              if r.get("rid")==receipt["request"] and r["role"]=="decode"]
                    handles={r["transfer"] for r in timeline if r["event"]=="submit"}
                    done={r["transfer"] for r in timeline if r["event"]=="state" and r["state"]=="DONE"}
                    if os.environ.get("RLT_QUAL_SESSION")=="1" and (not handles or handles!=done or self._qual_handles):
                        raise RuntimeError("ACK without matching completed native handles")
                    receipt["done"] = True
                return result

            hooks.enter_context(patch.object(connector, "no_forward", before_read))

        def capture(step, output, args, kwargs):
            spans = [dict(request=s.request_id, depth=s.depth, prefill=s.prefill,
                          start=s.token_start, end=s.token_end) for s in step.spans]
            with (root / label / f"spans-{rank}.jsonl").open("a") as f:
                print(json.dumps(dict(op=step.op.name, spans=spans)), file=f)
            if label == "dst" and step.op == LoopOp.PRELUDE:
                for req in output.scheduled_new_reqs:
                    if req.num_computed_tokens != length:
                        raise AssertionError("decode began at an incorrect frontier")
                    if canary:
                        receipt["after"] = untouched_bytes(runner, receipt["local"])
                        changed = [
                            (p, d)
                            for src, dst in zip(receipt["remote"], receipt["local"], strict=True)
                            for p, d in zip(reversed(src), reversed(dst))
                            if p > 0 and d > 0 and p != d
                        ]
                        receipt["remapped_page_pairs"] = changed
                        (Path(os.environ["RLT_QUAL_OUTPUT"]) / f"canary-{rank}.json").write_text(
                            json.dumps(receipt)
                        )
                        if not changed or receipt["before"] != receipt["after"]:
                            raise AssertionError(
                                "missing physical remap or non-target bytes changed"
                            )
                    (root / label / f"blocks-{rank}.json").write_text(
                        json.dumps(dict(request=req.req_id, blocks=req.block_ids)))
                    from probe_worker import physical
                    receipt["tables"] = req.block_ids
                    physical(runner, req.block_ids, length, root / label / "physical.json")
                    exchange(runner, CacheHandoff(label, "pages", length, req.block_ids, True))
            if arm and label == "dst" and receipt.get("tables"):
                from probe_worker import run_group
                result = run_group(runner,step,output,args,kwargs,group,receipt,receipt["tables"],arm,root / label)
            else:
                result = group(step, output, args, kwargs)
            if label != "dst" and step.op == LoopOp.CODA:
                for span in step.spans:
                    if span.prefill and span.token_end == length:
                        slot = runner.req_states.req_id_to_index[span.request_id]
                        blocks = tuple(
                            t.gpu[slot, :].tolist() for t in runner.block_tables.block_tables
                        )
                        (root / label / f"blocks-{rank}.json").write_text(
                            json.dumps(dict(request=span.request_id, blocks=blocks)))
                        if label == "src":
                            from probe_worker import physical
                            physical(runner, blocks,length,root / label / "physical.json")
                        exchange(runner, CacheHandoff(label, "pages", length, blocks, True))
            return result

        hooks.enter_context(patch.object(runner, "_execute_loop_group", capture))
        sampler = runner.sampler
        cls = type(sampler)
        original = cls.__call__

        def sample(obj, logits, batch, *args, **kwargs):
            result = original(obj, logits, batch, *args, **kwargs)
            if obj is sampler:
                for i, pos in enumerate(batch.positions[batch.logits_indices].tolist()):
                    t = pos - length + 1
                    if t >= 0:
                        np.save(
                            root / label / f"logits-{rank}-{pos}.npy",
                            logits[i].detach().float().cpu().numpy(),
                        )
                        if history is not None:
                            result.sampled_token_ids[i, 0] = history[t]
            return result

        hooks.enter_context(patch.object(cls, "__call__", sample))

    def gate_ack(self, label):
        """Withhold rank zero's *real* completed READ acknowledgement in this lab only."""
        from copy import copy

        from vllm.v1.outputs import KVConnectorOutput

        root = Path(os.environ["RLT_PD_ROOT"])
        rank = get_tensor_model_parallel_rank()
        if label == "off":
            if rank == 0:
                self._ack_hooks.close()
                if self._held_acks:
                    raise RuntimeError("held NIXL acknowledgements remain")
            return
        if label not in {"cancel", "timeout"}:
            raise ValueError("invalid gate")
        if rank != 0:
            return
        connector = self.model_runner._inkling_transfer
        original = connector.no_forward
        self._held_acks = set()

        def controlled(plan):
            out = original(plan)
            reply = out.kv_connector_output
            if (root / f"{label}.release").exists():
                if self._held_acks:
                    out = copy(out)
                    reply = copy(reply) if reply is not None else KVConnectorOutput()
                    reply.finished_recving = (reply.finished_recving or set()) | self._held_acks
                    out.kv_connector_output = reply
                    self._held_acks.clear()
                return out
            if reply and reply.finished_recving:
                self._held_acks.update(reply.finished_recving)
                reply.finished_recving = None
                (root / f"{label}.held").touch()
            return out

        hooks = self._ack_hooks = ExitStack()
        hooks.enter_context(patch.object(connector, "no_forward", controlled))
        model_forward = self.model_runner._execute_loop_group

        def observe_admission(*args, **kwargs):
            if not (root / f"{label}.release").exists():
                (root / f"{label}.early").touch()
            return model_forward(*args, **kwargs)

        hooks.enter_context(
            patch.object(self.model_runner, "_execute_loop_group", observe_admission)
        )
