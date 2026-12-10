import os, time, re, json, traceback, hashlib
from pathlib import Path
import torch
from plugin_probe import Plugin

traced = os.getenv("TRACE_LAYER") == "1"
if traced:
    import ops_trace


def dg(t):
    a = t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(a)).hexdigest()


class Worker(Plugin):
    def arm_boundary(self):
        from vllm.distributed import get_tp_group
        from vllm.forward_context import get_forward_context

        d = Path("/data")
        rank = get_tp_group().rank_in_group
        n = int(os.environ["TP_N"])
        start, end = (36, 38) if n == 2 else (127, 174)
        start = int(os.getenv("FOCUS_START") or start)
        end = int(os.getenv("FOCUS_END") or end)
        large = os.getenv("EXACT_LARGE") == "1"
        offsets = []
        timeline = []
        mgr = self.model_runner._loop_cudagraph_manager
        orig = mgr.run
        model = self.model_runner.get_model().model

        def run(variant, step, fn, *xs, **kw):
            spans = step.ordered_spans
            if not spans or not all("qualC8s" in s.request_id for s in spans):
                return orig(variant, step, fn, *xs, **kw)
            rows = [
                [s.request_id, s.token_start, s.token_count, s.depth, s.prefill]
                for s in spans
            ]
            w = step.num_tokens_after_padding or sum(s.token_count for s in spans)
            st = len(timeline)
            op = step.op.value
            timeline.append([op, rows, w])
            if st > end and os.getenv("FOLLOW_VICTIM") in ("1", "2"):
                victims = [j for j, row in enumerate(rows) if "qualC8s7-" in row[0]]
                if op == "prelude" and victims and rows[victims[0]][-1]:
                    (d / f"readmit-{rank}.json").write_text(
                        json.dumps(dict(stage=st, rows=rows))
                    )
                if (
                    op == "prelude"
                    and victims
                    and not rows[victims[0]][-1]
                    and (d / f"readmit-{rank}.json").exists()
                ):
                    try:
                        from recovered import snapshot

                        member = victims[0]
                        pos = rows[member][1]
                        series = os.getenv("FOLLOW_VICTIM") == "2"
                        snapshot(
                            model,
                            get_forward_context().attn_metadata,
                            rank,
                            rows,
                            member,
                            d,
                            stem=f"victim-pos{pos}" if series else "victim-recovered",
                        )
                        if series and pos < 8:
                            out = orig(variant, step, fn, *xs, **kw)
                            with (d / f"victim-decode-{rank}.jsonl").open("a") as f:
                                print(
                                    json.dumps(
                                        dict(
                                            stage=st,
                                            op=op,
                                            rows=rows,
                                            width=w,
                                            required=getattr(
                                                step, "requires_tp_replay", False
                                            ),
                                        )
                                    ),
                                    file=f,
                                )
                            return out
                    except Exception:
                        (d / f"error-{rank}.txt").write_text(traceback.format_exc())
                    (d / f"end-{rank}").touch()
                    time.sleep(100)
                    raise RuntimeError("bounded victim endpoint")
                if (
                    os.getenv("FOLLOW_VICTIM") == "2"
                    and victims
                    and not rows[victims[0]][-1]
                    and (d / f"readmit-{rank}.json").exists()
                ):
                    out = orig(variant, step, fn, *xs, **kw)
                    with (d / f"victim-decode-{rank}.jsonl").open("a") as f:
                        print(
                            json.dumps(
                                dict(
                                    stage=st,
                                    op=op,
                                    rows=rows,
                                    width=w,
                                    required=getattr(step, "requires_tp_replay", False),
                                )
                            ),
                            file=f,
                        )
                    return out
                if (
                    n == 4
                    and victims
                    and rows[victims[0]][-1]
                    and (d / f"readmit-{rank}.json").exists()
                ):
                    j = victims[0]
                    start_row = sum(row[2] for row in rows[:j])
                    end_row = start_row + rows[j][2]
                    live = sum(row[2] for row in rows)

                    def selected(v, lo, hi):
                        if not torch.is_tensor(v):
                            return None
                        return (
                            v[:, lo:hi].detach().cpu()
                            if v.ndim >= 3
                            else v[lo:hi].detach().cpu()
                        )

                    pre = xs[0][: kw["stack_input_blocks"], :live].detach().cpu()
                    flags = []

                    def eager_victim(*args, **kwargs):
                        flags.append(True)
                        return fn(*args, **kwargs)

                    out = orig(variant, step, eager_victim, *xs, **kw)
                    stack = (
                        step.graph_stack
                        if getattr(step, "graph_stack", None) is not None
                        else xs[0]
                    )
                    post = stack[: kw["stack_output_blocks"], :live].detach().cpu()
                    torch.save(
                        dict(
                            stage=st,
                            op=op,
                            rows=rows,
                            width=w,
                            mode=str(kw["mode"]),
                            fallback=bool(flags),
                            victim_row=j,
                            span=[start_row, end_row],
                            input_stack=pre,
                            output_stack=post,
                            output=selected(out, 0, live),
                        ),
                        d / f"recompute-s{st}-r{rank}.pt",
                    )
                    return out
                return orig(variant, step, fn, *xs, **kw)
            if large:
                if not offsets and op == "prelude" and not any(r[-1] for r in rows):
                    offsets.append(st)
                st = start + st - offsets[0] if offsets else -1
            if st < start:
                return orig(variant, step, fn, *xs, **kw)
            try:
                fc = get_forward_context()
                md = fc.attn_metadata
                active = (
                    list(range(6))
                    if op == "prelude"
                    else list(range(6, 18))
                    if op == "core"
                    else list(range(18, 24))
                )
                # The actual layer range is derived from the model rather than the historical names.
                cs, ce = model.loop_core.start, model.loop_core.stop
                active = (
                    list(range(cs))
                    if op == "prelude"
                    else list(range(cs, ce))
                    if op == "core"
                    else list(range(ce, len(model.layers)))
                )
                stage = dict(
                    stage=st,
                    op=op,
                    rows=rows,
                    width=w,
                    required=getattr(step, "requires_tp_replay", False),
                    mode=str(kw["mode"]),
                    layers=active,
                )
                if st == start:
                    if large:
                        from import_state import install

                        failure = None
                        try:
                            stage["import"] = install(rank, rows, model, md, xs)
                        except Exception:
                            failure = traceback.format_exc()
                        votes = [None] * n
                        torch.distributed.all_gather_object(
                            votes, failure, group=get_tp_group().cpu_group
                        )
                        if any(votes):
                            raise ValueError(votes)
                    owners = {}
                    stor = {}
                    metadata = {}
                    for l in model.layers:
                        for pas, owner in enumerate(l.conv_states):
                            name, kv = l.attn._pass_cache(pas)
                            for k, t in ((name, kv), (owner.prefix, owner.kv_cache)):
                                if k in owners:
                                    continue
                                s = t.untyped_storage()
                                ptr = s.data_ptr()
                                if ptr not in stor:
                                    stor[ptr] = (
                                        len(stor),
                                        torch.empty(
                                            0, dtype=torch.uint8, device=t.device
                                        )
                                        .set_(s, 0, (s.nbytes(),), (1,))
                                        .cpu(),
                                    )
                                owners[k] = [
                                    stor[ptr][0],
                                    str(t.dtype),
                                    list(t.shape),
                                    list(t.stride()),
                                    t.storage_offset(),
                                ]
                                metadata[k] = {
                                    a: b.cpu() if torch.is_tensor(b) else b
                                    for a, b in vars(md[k]).items()
                                    if torch.is_tensor(b)
                                    or isinstance(b, (int, bool, float))
                                }
                    torch.save(
                        dict(
                            stage=stage,
                            owners=owners,
                            caches=dict(stor.values()),
                            meta=metadata,
                            inputs=[x.cpu() if torch.is_tensor(x) else x for x in xs],
                            rng=torch.cuda.get_rng_state(),
                            stack_in=kw["stack_input_blocks"],
                        ),
                        d / f"entry-{rank}.pt",
                    )
                fallback = []

                def eager(*a, **k):
                    fallback.append(True)
                    return fn(*a, **k)

                entryvals = (
                    {
                        str(j): v[: kw["stack_input_blocks"], :live].cpu()
                        if j == 0
                        else v[:, :live].cpu()
                        if j in (1, 2) and v.ndim >= 3
                        else v[:live].cpu()
                        for j, v in enumerate(xs)
                        if torch.is_tensor(v)
                    }
                    if (live := sum(r[2] for r in rows))
                    and (n == 2 or st in (start, end))
                    else {}
                )
                if traced and ops_trace.epoch is not None:
                    ops_trace.epoch.fill_(st + 1)
                out = orig(variant, step, eager, *xs, **kw)
                stage["fallback"] = bool(fallback)
                stage["stack_blocks"] = kw["stack_output_blocks"]
                live = sum(r[2] for r in rows)
                effective_stack = (
                    step.graph_stack
                    if getattr(step, "graph_stack", None) is not None
                    else xs[0]
                )
                stack = (
                    effective_stack[: kw["stack_output_blocks"], :live]
                    .detach()
                    .cpu()
                    .contiguous()
                )
                stage["stack_hash"] = dg(stack)
                stage["output_hash"] = (
                    dg(out[:, :live] if out.ndim >= 3 else out[:live])
                    if torch.is_tensor(out)
                    else None
                )
                taps = {}
                if traced and (
                    n == 2 or st in (start, end) or (d / f"capture-{st}").exists()
                ):
                    taps = {
                        f"{i}/{key}": v.cpu()
                        for k, v in ops_trace.buffers.items()
                        for i, key, width, _, _ in [k]
                        if width == w
                        and i in active
                        and ops_trace.markers[k].item() == st + 1
                    }
                if traced and st == start and n == 4:
                    layer = model.layers[0]
                    torch.save(
                        {
                            k: v.detach().cpu()
                            for k, v in layer.attn.named_parameters()
                            if "qkvr.weight" in k or "wo_ud.weight" in k
                        },
                        d / f"attn-weights-{rank}.pt",
                    )
                if traced and st == 38 and n == 2:
                    l = model.layers[6]
                    torch.save(
                        dict(
                            down=l.controller_down.detach().cpu(),
                            up=l.controller_gain_forget.detach().cpu(),
                            norm=l.mlp_norm.weight.detach().cpu(),
                        ),
                        d / f"controller-{rank}.pt",
                    )
                if taps or st in (start, end):
                    torch.save(
                        dict(
                            taps=taps,
                            stack=stack,
                            entry=entryvals,
                            out=out.cpu() if torch.is_tensor(out) else None,
                        ),
                        d / f"s{st}-r{rank}.pt",
                    )
                if st == start:
                    # Compare whole backing storage outside the bytes of allowed writes by live rows.
                    changes = {}
                    slots = {}
                    for i in active:
                        l = model.layers[i]
                        o = l.conv_states[0]
                        name, t = l.attn._pass_cache(0)
                        for k, x, ranges in [
                            (name, t, [(0, 2 * l.attn.head_dim)]),
                            (o.prefix, o.kv_cache, o.stream_ranges),
                        ]:
                            ptr = x.untyped_storage().data_ptr()
                            s = x.untyped_storage()
                            if ptr not in changes:
                                changes[ptr] = (
                                    torch.empty(0, device=x.device, dtype=torch.uint8)
                                    .set_(s, 0, (s.nbytes(),), (1,))
                                    .cpu()
                                )
                            prev = (
                                stor[ptr][1]
                                .view(x.dtype)
                                .as_strided(x.shape, x.stride(), x.storage_offset())
                            )
                            now = (
                                changes[ptr]
                                .view(x.dtype)
                                .as_strided(x.shape, x.stride(), x.storage_offset())
                            )
                            ss = md[k].slot_mapping.tolist()
                            slots[k] = ss
                            for slot in ss[:live]:
                                assert slot >= 0
                                a, b = divmod(slot, x.shape[2])
                                for off, count in ranges:
                                    now[a, :, b, off : off + count] = prev[
                                        a, :, b, off : off + count
                                    ]
                    # Include unused groups when checking for stray writes.
                    for l in model.layers:
                        for pas, o in enumerate(l.conv_states):
                            for x in (l.attn._pass_cache(pas)[1], o.kv_cache):
                                backing = x.untyped_storage()
                                ptr = backing.data_ptr()
                                if ptr not in changes:
                                    changes[ptr] = (
                                        torch.empty(
                                            0, device=x.device, dtype=torch.uint8
                                        )
                                        .set_(backing, 0, (backing.nbytes(),), (1,))
                                        .cpu()
                                    )
                    assert set(changes) == set(stor)
                    stage["canary_backings"] = len(changes)
                    stage["outside_writes"] = [
                        int((v != stor[k][1]).sum()) for k, v in changes.items()
                    ]
                    stage["slots"] = slots
                with (d / f"stages-{rank}.jsonl").open("a") as f:
                    print(json.dumps(stage), file=f)
                if st != (start if large and n == 4 else end):
                    return out
            except Exception:
                (d / f"error-{rank}.txt").write_text(traceback.format_exc())
            (d / f"timeline-{rank}.json").write_text(json.dumps(timeline))
            if (
                os.getenv("FOLLOW_VICTIM") in ("1", "2")
                and not (d / f"error-{rank}.txt").exists()
            ):
                return out
            (d / f"end-{rank}").touch()
            time.sleep(100)
            raise RuntimeError("bounded stop")

        mgr.run = run
        return dict(rank=rank)
