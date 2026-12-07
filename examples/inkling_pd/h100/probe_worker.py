"""Isolated synchronous D-worker perturbation and physical page witnesses."""
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from history_probe import history_variant
from native_events import log


def raw_bytes(t):
    flat=t.detach().reshape(-1)
    packed=torch.empty(flat.numel(),dtype=flat.dtype,device="cpu")
    packed.copy_(flat)
    return packed.view(torch.uint8).numpy()


def digest(t):
    return hashlib.sha256(raw_bytes(t)).hexdigest()


def physical(runner, tables, length, path):
    worker = runner._inkling_transfer.kv_connector.connector_worker
    capacities = worker.region_num_blocks
    starts = [sum(capacities[:i]) for i in range(len(capacities))]
    entries = {}
    for i, (group, table) in enumerate(zip(runner.kv_cache_config.transfer_groups,tables,strict=True)):
        window = group.sliding_window_reach
        first = max(0,length-window) if window else 0
        for slot, name in enumerate(group.layer_names):
            view = runner.kv_caches_by_layer[name]
            spec = group.kv_cache_specs[name]
            addresses = worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank]
            region, = [r for r in worker._group_region_indices[i] if addresses[r]==view.data_ptr()
                       and worker.block_len_per_layer[r]==spec.page_size_bytes
                       and worker.block_stride_per_layer[r]==view.stride(0)*view.element_size()]
            backing = view.untyped_storage()
            raw = torch.empty(0,dtype=torch.uint8,device=view.device).set_(backing)
            for page in range(first//group.block_size,(length-1)//group.block_size+1):
                block = int(table[page])
                if not 0 < block < capacities[region]:
                    raise ValueError("missing physical block")
                begin = (view.storage_offset()+block*view.stride(0))*view.element_size()
                n = spec.page_size_bytes
                data = raw.narrow(0,begin,n)
                key = f"{i}/{slot}/{page}"
                entries[key] = dict(id=starts[region]+block,region=region,block=block,
                                    offset=begin,bytes=n,sha=digest(data))
    path.write_text(json.dumps(entries))


def run_group(runner, step, output, args, kwargs, original, receipt, tables, arm, root):
    spans=list(step.spans)
    if not spans or spans[0].token_start != 513:
        return original(step,output,args,kwargs)
    rid=receipt["request"]
    if (not receipt.get("done") or any(s.request_id!=rid or s.token_start!=513 or s.token_end!=514 for s in spans)
            or runner.vllm_config.scheduler_config.max_num_seqs != 1):
        raise RuntimeError("perturbation requires completed isolated READ")
    lease=json.loads((Path(os.environ["RLT_PD_ROOT"])/"admitted-lease.json").read_text())
    if lease["rid"]!=rid:
        raise RuntimeError("admission lease mismatch")
    owners=runner.vllm_config.compilation_config.static_forward_context
    observations=[]
    def tap(fn,name):
        def hook(*a,**kw):
            val=fn(*a,**kw)
            tensors=val if isinstance(val,(tuple,list)) else (val,)
            for z in tensors:
                if torch.is_tensor(z):
                    shaped=z.detach().cpu().contiguous()
                    value=digest(shaped)
                    folder=root/"operator-bits"
                    folder.mkdir(exist_ok=True)
                    target=folder/(value+".bin")
                    if not target.exists(): target.write_bytes(raw_bytes(shaped).tobytes())
                    observations.append((name+f"/{list(z.shape)}/{z.dtype}",value))
            return val
        return hook
    touched=[]
    changed=0
    with ExitStack() as stack:
        import sys
        for modname, module in list(sys.modules.items()):
            if not modname.startswith(("vllm.models.inkling2.","vllm_rlt.models.inkling2.")):
                continue
            prologue=vars(module).get("attention_prologue") if module is not None else None
            if callable(prologue) and getattr(prologue,"__module__","").endswith("ops.sconv"):
                stack.enter_context(patch.object(module,"attention_prologue",tap(prologue,"KV/attention_prologue")))
        model=runner.get_model().model
        for index,layer in enumerate(model.layers):
            for stream in ("attn_sconv","mlp_sconv"):
                module=getattr(layer,stream,None)
                for method in ("forward","conv_mix","all_reduce_mix"):
                    if module is not None and hasattr(module,method):
                        stack.enter_context(patch.object(module,method,tap(getattr(module,method),f"{index}/{stream}/{method}")))
        for g,group in enumerate(runner.kv_cache_config.transfer_groups):
            for name in group.layer_names:
                if ".conv_state" not in name:
                    continue
                owner=owners[name]
                first=max(0,513-group.sliding_window_reach)
                rows=[(int(tables[g][p//group.block_size]),p%group.block_size) for p in range(first,513)]
                blocks={b for b,_ in rows}
                if not all(lease["blocks"].get(str(b),[0,0])[0]>0 and lease["blocks"][str(b)][1]==1 for b in blocks):
                    raise RuntimeError("page generation or exclusivity not established")
                view=runner.kv_caches_by_layer[name]
                # Perturb an output stream in the negative control, observable at conv_mix.
                channel=owner.stream_ranges[2][0]
                if any(sum(int(b in table) for table in tables)!=1 for b in blocks):
                    raise RuntimeError("physical block aliases another live cache group")
                coords=[view[b,:,pos,:].clone() for b,pos in rows]
                stack.enter_context(history_variant(view,rows,blocks,owner.stream_ranges,arm,control_channel=channel))
                changed += sum(int((v.view(torch.int16)!=view[b,:,pos,:].view(torch.int16)).sum())
                               for v,(b,pos) in zip(coords,rows,strict=True))
                touched.append(name)
        if len(touched)!=48:
            raise ValueError("incomplete Short Conv coverage")
        result=original(step,output,args,kwargs)
    if lease!=json.loads((Path(os.environ["RLT_PD_ROOT"])/"admitted-lease.json").read_text()):
        raise RuntimeError("admission lease changed before restoration")
    # Scope ends before returning to the scheduler, including error unwinding.
    with (root/"operators.jsonl").open("a") as f:
        print(json.dumps(dict(op=step.op.name,depth=spans[0].depth,outputs=observations,states=touched,changed=changed)),file=f)
    log("probe_restored",rid=rid,op=step.op.name)
    return result
