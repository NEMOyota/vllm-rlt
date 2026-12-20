"""Untimed, opt-in validation. Attach only to a local development service."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.config.compilation import CUDAGraphMode as M
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context


def digest(t):
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def write(file, rec):
    with file.open("a") as f:
        print(json.dumps(rec, separators=(",", ":")), file=f)


def graph_info(r):
    m = r._loop_cudagraph_manager
    graph_list = []
    for key, entry in m.entries.items() if m else []:
        mode, variant, width = key[:3]
        handles = []
        wrap = entry.forward
        if mode is M.FULL:
            handles = [
                (repr(k), id(o.cudagraph))
                for k, o in wrap.concrete_cudagraph_entries.items()
                if o.cudagraph is not None
            ]
        else:
            handles = [
                (repr(k), id(o.capture), len(o.capture.segments))
                for k, o in wrap.entries.items()
                if o.capture is not None
            ]
        graph_list.append((mode.name, width, repr(variant), handles))
    return graph_list


def protected(r):
    # One storage may contain several block-major segments with different
    # offsets. The allocation-wide byte count / n is NOT a layer's page.
    n = r.kv_cache_config.num_blocks
    allocations = {}
    regions = {}
    for lyr in r.get_model().model.layers:
        for depth, conv in enumerate(lyr.conv_states):
            for name, kv in (lyr.attn._pass_cache(depth), (conv.prefix, conv.kv_cache)):
                storage = kv.untyped_storage()
                owner = allocations.setdefault(storage.data_ptr(), len(allocations))
                offset = kv.storage_offset() * kv.element_size()
                stride = kv.stride(0) * kv.element_size()
                assert kv.size(0) == n and stride > 0 and offset + n * stride <= storage.nbytes()
                extent = kv.element_size() + sum(
                    (size - 1) * step * kv.element_size()
                    for size, step in zip(kv.shape[1:], kv.stride()[1:])
                )
                assert extent <= stride
                key = (owner, offset, stride)
                if key not in regions:
                    raw = torch.empty(0, device=kv.device, dtype=torch.uint8).set_(
                        storage, offset, (n, stride), (stride, 1)
                    )
                    assert (
                        raw.data_ptr() == kv.data_ptr() and raw[-1].data_ptr() == kv[-1].data_ptr()
                    )
                    # Block zero is the null block and may occur in SWA block
                    # tables. High IDs must never be assigned during this check.
                    regions[key] = dict(
                        allocation=owner,
                        allocation_bytes=storage.nbytes(),
                        offset=offset,
                        shape=list(raw.shape),
                        views={},
                        names=[],
                        pages={i: digest(raw[i]) for i in [0, *range(n - 8, n)]},
                        first_eight=digest(raw[:8]),
                    )
                entry = regions[key]
                entry["names"].append(name)
                entry["views"][name] = dict(
                    shape=list(kv.shape),
                    offset=offset,
                    stride=stride,
                    dtype=str(kv.dtype),
                )
    return [regions[k] for k in sorted(regions)]


class Worker:
    def init_worker_extension(self):
        self._qualification_captures = []
        r = self.model_runner
        original = r.capture_model
        if os.environ["RLT_CASE"] in ("partial", "veto") and get_tp_group().rank_in_group == 1:
            # Mask only a test participant's advertisement AFTER real captures.
            # No change to capture order or the actual handles.
            if os.environ["RLT_CASE"] == "veto":
                self._veto = True
            else:
                m = r._loop_cudagraph_manager
                inventory = m.capture_inventory

                def subset(layout):
                    return {
                        k: v
                        for k, v in inventory(layout).items()
                        if k not in [(M.FULL, 8), (M.PIECEWISE, 64)]
                    }

                m.capture_inventory = subset

        def measured(*args, **kwargs):
            if getattr(self, "_veto", False):
                r.model_state.supports_tp_graph_padding = lambda _: False
            start = time.monotonic()
            result = original(*args, **kwargs)
            self._qualification_captures.append(
                dict(
                    profile_only=kwargs.get("profile_only", False),
                    seconds=time.monotonic() - start,
                    bytes=int(result),
                )
            )
            return result

        r.capture_model = measured

    def qualify_info(self):
        import triton
        import vllm

        import vllm_rlt
        from vllm_rlt.core.loop_types import LoopLayout

        r = self.model_runner
        group = get_tp_group()
        kv = r.kv_cache_config
        m = r._loop_cudagraph_manager
        cfg = r.vllm_config
        info = graph_info(r)
        import pickle

        inventory_bytes = (
            len(pickle.dumps(m.capture_inventory(LoopLayout.from_model_config(r.model_config))))
            if hasattr(m, "capture_inventory")
            else None
        )
        groups = [
            dict(
                names=list(g.kv_cache_specs),
                block=g.block_size,
                page=g.page_size_bytes,
                policy=g.manager_cls.__name__,
            )
            for g in kv.kv_cache_groups
        ]
        layout = LoopLayout.from_model_config(r.model_config)
        return dict(
            rank=group.rank_in_group,
            tp=group.world_size,
            pid=os.getpid(),
            joined=getattr(r._loop_input_builder, "tp_graph_padding", False),
            source=vllm_rlt.__file__,
            graph_count=len(info),
            inventory_bytes=inventory_bytes,
            graphs=info,
            blocks=kv.num_blocks,
            groups=groups,
            full=list(getattr(m, "full_decode_sizes", ())),
            piece=list(getattr(m, "piecewise_sizes", ())),
            layers=len(r.get_model().model.layers),
            npasses=layout.num_loops,
            varloop=layout.variable_depth,
            share=cfg.model_config.hf_text_config.loop_share_cache,
            model_bytes=r.model_memory_usage,
            startup=self._qualification_captures,
            async_sched=cfg.scheduler_config.async_scheduling,
            mode=str(getattr(m, "mode", cfg.compilation_config.cudagraph_mode)),
            versions=dict(
                torch=str(torch.__version__),
                triton=triton.__version__,
                vllm=vllm.__version__,
                cuda=torch.version.cuda,
            ),
            device=torch.cuda.get_device_name(),
            backend=str(torch.distributed.get_backend(group.device_group)),
        )

    def qualify_width(self, enable):
        from eager_width import observe

        return observe(self, enable)

    def qualify_canary(self):
        return protected(self.model_runner)

    def qualify_watch(self, label, detail=False, first_n=0):
        rank = get_tp_group().rank_in_group
        root = Path(os.environ["QUAL_DATA"])
        if label == "OFF":
            for m in reversed(self._qpatches):
                m.stop()
            self._qpatches = []
            return dict(rank=rank, counts=self._qcount)
        r = self.model_runner
        m = r._loop_cudagraph_manager
        assert m and not getattr(self, "_qpatches", [])
        original = m.run
        file = root / f"{label}-r{rank}.jsonl"
        assert not file.exists()
        self._qcount = Counter()
        raw_enabled = os.environ["RLT_CASE"] == "shape" and label == "shape"
        serial = 0

        def observed(variant, step, fn, *xs, **kw):
            nonlocal serial
            serial += 1
            # Diagnostic-only controls. Same physical inputs on every rank.
            # Either exercise all forwards, or only overlapping preludes.
            fixed_control = (
                os.environ["RLT_CASE"] == "tailcontrol"
                and step.op.value == "prelude"
                and step.explicit_positions
            ) or os.environ["RLT_CASE"] == "paritycontrol"
            if fixed_control:
                from vllm.config.compilation import CUDAGraphMode

                context = get_forward_context()
                old = context.cudagraph_runtime_mode
                try:
                    context.cudagraph_runtime_mode = CUDAGraphMode.NONE
                    out, used = fn(*xs), False
                finally:
                    context.cudagraph_runtime_mode = old
            else:
                out, used = original(variant, step, fn, *xs, **kw)
            spans = step.ordered_spans
            live = sum(s.token_count for s in spans)
            phys = step.num_tokens_after_padding or live
            chosen = step.cudagraph_mode_override
            rec = dict(
                control=fixed_control,
                op=step.op.value,
                explicit=step.explicit_positions,
                compact=step.compact_core,
                merged=step.merged_core,
                flags=[s.explicit_position for s in spans],
                auto=getattr(step,"uniform_prefill",None),
                pass_id=variant[3],
                layers=[variant[1], variant[2]],
                live=live,
                physical=phys,
                mode=kw["mode"].name,
                chosen=None if chosen is None else chosen.name,
                used=used,
                variant=repr(variant),
                spans=[
                    [
                        s.request_id,
                        s.token_start,
                        s.token_count,
                        s.depth,
                        s.prefill,
                        s.last_core,
                        s.chunk_id,
                    ]
                    for s in spans
                ],
            )
            self._qcount["replay" if used else "eager"] += 1
            pb = step.prepared_batch
            if pb is not None:
                batch = pb.input_batch
                rec["actual"] = [
                    batch.num_tokens,
                    batch.num_tokens_after_padding,
                    batch.num_reqs,
                    batch.num_reqs_after_padding,
                ]
                rec["order"] = list(batch.req_ids)
                if detail:
                    rec["slots"] = batch.idx_mapping[: batch.num_reqs].tolist()
                    rec["positions"] = batch.positions[:live].tolist()
                    if phys > live and pb.attn_inputs is not None:
                        slots = pb.attn_inputs[1]
                        if isinstance(slots, torch.Tensor):
                            rec["tail_slots"] = slots[:, live:phys].tolist()
            if detail:
                ctx = get_forward_context()
                if isinstance(ctx.is_padding, torch.Tensor):
                    rec["mask"] = ctx.is_padding[:phys].tolist()
                limit = (
                    first_n[int(not any(s.prefill for s in spans))]
                    if isinstance(first_n, list)
                    else first_n
                )
                take = min(live, limit or live)
                rec["take"] = take
                snapshots = {}
                raw = {}

                def store(name, t):
                    if isinstance(t, torch.Tensor) and t.numel():
                        snapshots[name] = [list(t.shape), str(t.dtype), digest(t)]
                        if raw_enabled:
                            raw[name] = (
                                t.detach().contiguous().view(torch.uint8).cpu().numpy().copy()
                            )

                stack = step.graph_stack if step.graph_stack is not None else xs[0]
                store("stack", stack[: kw["stack_output_blocks"], :take])
                if isinstance(out, torch.Tensor):
                    store("hidden", out[:take] if out.ndim == 2 else out[:, :take])
                for j, name in [(1, "residual"), (2, "bank")]:
                    t = xs[j]
                    if isinstance(t, torch.Tensor) and t.ndim == 3:
                        store(name, t[:, :take])
                md = ctx.attn_metadata
                rec["layer_slots"] = {}
                rec["layer_pad_slots"] = {}
                for idx in range(variant[1], variant[2]):
                    lyr = r.get_model().model.layers[idx]
                    depth = variant[3]
                    key, kv = lyr.attn._pass_cache(depth)
                    conv = lyr.conv_states[depth]
                    for kind, group, cache in [
                        ("kv", key, kv),
                        ("conv", conv.prefix, conv.kv_cache),
                    ]:
                        slots = md[group].slot_mapping[:take].long()
                        rec["layer_slots"][group] = slots.tolist()
                        if phys > live:
                            rec["layer_pad_slots"][group] = (
                                md[group].slot_mapping[live:phys].tolist()
                            )
                        ok = slots[slots >= 0]
                        if ok.numel():
                            t = cache[ok // cache.shape[2], :, ok % cache.shape[2]]
                            if kind == "kv":
                                store(f"{idx}:kv", t[..., : 2 * lyr.attn.head_dim])
                            else:
                                for j, (start, width) in enumerate(conv.stream_ranges):
                                    store(f"{idx}:conv{j}", t[..., start : start + width])
                rec["snapshots"] = snapshots
                if raw_enabled:
                    import numpy as np

                    np.savez(root / f"shape-r{rank}-stage{serial}.npz", **raw)
            write(file, rec)
            return out, used

        self._qpatches = [patch.object(m, "run", observed)]
        if detail:
            sampler = r.sampler
            cls = type(sampler)
            old = cls.__call__

            def capture(obj, logits, batch, *args, **kwargs):
                if obj is not sampler:
                    return old(obj, logits, batch, *args, **kwargs)
                positions = batch.positions[batch.logits_indices].tolist()
                slots = batch.expanded_idx_mapping.long()
                seeds = obj.sampling_states.seeds.gpu[slots].tolist()
                full = [digest(row) for row in logits]
                if raw_enabled:
                    import numpy as np

                    np.save(
                        root / f"shape-r{rank}-logits.npy",
                        logits[:9].detach().float().cpu().numpy().copy(),
                    )
                out = old(obj, logits, batch, *args, **kwargs)
                ids = out.sampled_token_ids[:, 0].tolist()
                write(
                    root / f"{label}-sample-r{rank}.jsonl",
                    dict(
                        req=list(batch.req_ids),
                        positions=positions,
                        logits=full,
                        tokens=ids,
                        seeds=seeds,
                        shape=list(logits.shape),
                    ),
                )
                return out

            self._qpatches.append(patch.object(cls, "__call__", capture))
        for obj in self._qpatches:
            obj.start()
        return rank

    def qualify_arm_fault(self, mode, live):
        from fault import arm

        return arm(self, mode, live)

    def qualify_hold(self, enable):
        from cancel import hold

        return hold(self, enable)

    def count_physical(self, label):
        """Untimed only. Count both normal MR forwards and direct Core replays."""
        from vllm_rlt.worker.loop_execution import loop_execution
        rank = get_tp_group().rank_in_group
        r = self.model_runner
        if label=="OFF":
            for hook in self._count_hooks:
                hook.stop()
            self._count_hooks=[]
            events=self._count_events
            self._count_events=[]
            path=Path(os.environ['QUAL_DATA']) / f'physical-{self._count_tag}-r{rank}.json'
            with path.open('x') as f:
                json.dump(events,f,separators=(',',':'))
            return dict(rank=rank, count=len(events), direct=sum(e[-1] for e in events))
        assert not getattr(self,'_count_hooks',None)
        self._count_events=[]
        self._count_tag=label
        submit=r._submit_forward
        replay=r._replay_core
        def capture(step,direct):
            if step is None:return
            spans=step.ordered_spans
            live=sum(x.token_count for x in spans)
            self._count_events.append([step.op.value, len(spans), live, step.num_tokens_after_padding or live,
                sum(1 for x in spans if not x.prefill), int(direct)])
        def regular(*args, **kwargs):
            step=loop_execution.get()
            v=submit(*args, **kwargs)
            if not kwargs.get('dummy_run'):capture(step,False)
            return v
        def direct(step):
            v=replay(step)
            capture(step,True)
            return v
        self._count_hooks=[patch.object(r,'_submit_forward',regular),patch.object(r,'_replay_core',direct)]
        for hook in self._count_hooks:hook.start()
        return rank
