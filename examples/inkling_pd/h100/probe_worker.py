"""Isolated synchronous D-worker perturbation and physical page witnesses."""
import hashlib
import json
import inspect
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
                                    storage=str(backing.data_ptr()),offset=begin,bytes=n,sha=digest(data))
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
    model=runner.get_model().model
    op=step.op.name
    depth=spans[0].depth
    if any(s.depth!=depth for s in spans):
        raise ValueError("mixed pass in isolated probe")
    # On this frozen layout only Core has distinct per-pass owners.
    pass_id=depth if op=="CORE" else 0
    layer_ids={"PRELUDE":range(6),"CORE":range(6,18),"CODA":range(18,24)}[op]
    consumers=[]
    def save(name,z):
        value=digest(z)
        folder=root/"operator-bits"
        folder.mkdir(exist_ok=True)
        target=folder/(value+".bin")
        if not target.exists(): target.write_bytes(raw_bytes(z).tobytes())
        observations.append((name+f"/{list(z.shape)}/{z.dtype}",value))

    def prologue(fn):
        def hook(*a,**kw):
            params=inspect.signature(fn).bind(*a,**kw).arguments
            result=fn(*a,**kw)
            matches=[i for i in layer_ids if model.layers[i].attn.k_sconv.conv_weight.data_ptr()==params["k_weight"].data_ptr()
                     and model.layers[i].attn.v_sconv.conv_weight.data_ptr()==params["v_weight"].data_ptr()]
            index,=matches
            owner=model.layers[index].conv_states[pass_id]
            if owner.kv_cache is not params["cache"]:
                raise ValueError("attention prologue consumed wrong pass owner")
            slot,=params["kv_slot_mapping"].tolist()
            if slot < 0: raise ValueError("no K/V write at handoff")
            for stream,cache in enumerate(("key_cache","value_cache")):
                t=params[cache]
                page,col=divmod(slot,t.shape[1])
                save(f"{index}/{cache}",t[page,col])
                consumers.append([index,owner.prefix,stream])
            return result
        return hook

    def mix(fn,module,index,stream):
        def hook(*a,**kw):
            bound=inspect.signature(fn).bind(*a,**kw).arguments
            owner=bound.get("owner") or module.owner
            if owner is not model.layers[index].conv_states[pass_id] or module.stream!=stream:
                raise ValueError("mix consumed wrong pass owner/stream")
            # The pinned conv_mix fallback can substitute profile buffers.
            if fn.__globals__["conv_metadata"](owner) is None:
                raise ValueError("mix has no real conv metadata")
            value=fn(*a,**kw)
            tensors=[z for z in (value if isinstance(value,(list,tuple)) else (value,)) if torch.is_tensor(z)]
            if not tensors: raise ValueError("missing mix output")
            for j,z in enumerate(tensors): save(f"{index}/{stream}/{fn.__name__}/{j}",z)
            consumers.append([index,owner.prefix,stream])
            return value
        return hook
    touched=[]
    changed=0
    with ExitStack() as stack:
        import sys
        for modname,module in list(sys.modules.items()):
            if modname.startswith(("vllm.models.inkling2.","vllm_rlt.models.inkling2.")):
                fn=vars(module).get("attention_prologue")
                if callable(fn) and getattr(fn,"__module__","").endswith("ops.sconv"):
                    stack.enter_context(patch.object(module,"attention_prologue",prologue(fn)))
        for index in layer_ids:
            layer=model.layers[index]
            for stream,attr in ((2,"attn_sconv"),(3,"mlp_sconv")):
                module=getattr(layer,attr)
                for method in ("forward","conv_mix","all_reduce_mix"):
                    if hasattr(module,method):
                        fn=getattr(module,method)
                        stack.enter_context(patch.object(module,method,mix(fn,module,index,stream)))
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
        print(json.dumps(dict(op=step.op.name,depth=spans[0].depth,outputs=observations,states=touched,consumers=consumers,changed=changed)),file=f)
    log("probe_restored",rid=rid,op=step.op.name)
    return result
