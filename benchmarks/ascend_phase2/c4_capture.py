"""Read-only observers for the original four-request c4_h1 target cohort."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from benchmarks.ascend_phase2.hit_controls import observe_target
from benchmarks.ascend_phase2.w4_capture import descriptor, ranges

TARGET = "target-3"


def audit_pages(cache, batch, sl):
    """Check the actual packed descriptor against live allocations on every loop."""
    rs = ranges(batch)
    i = next(i for i, r in enumerate(rs) if r["request"] == TARGET)
    r = rs[i]
    a = dict(batch.allocations)[TARGET]
    d = r["depth"]
    pages = list(a.block_tables[cache._plane(d)])
    private = [p for table in a.block_tables for p in table]
    others = {
        p
        for rid, owner in cache._allocations.items()
        if rid != TARGET
        for table in owner.block_tables
        for p in table
    }
    pos = list(range(r["start"], r["end"]))
    n = (r["end"] + cache.block_size - 1) // cache.block_size
    bounds = batch.cu_seqlens_q.tolist()
    checks = dict(
        private_pages=len(private) == len(set(private)) and not others.intersection(private),
        live=cache._allocations[TARGET] is a and a.reused_prefix_tokens == 0,
        in_pool=all(0 <= p < cache.num_blocks for p in private),
        packed=bounds[i : i + 2] == [sl.start, sl.stop] and bounds[-1] == len(batch.rows),
        positions=batch.position_ids[sl].tolist() == pos == list(range(144)),
        owners=all(
            owner is a and depth == d and p == expected
            for (owner, depth, p), expected in zip(batch.rows[sl], pos, strict=True)
        ),
        read_table=batch.block_tables[i, :n].tolist() == pages[:n],
        writes=batch.write_blocks[sl].tolist() == [pages[p // cache.block_size] for p in pos]
        and batch.write_offsets[sl].tolist() == [p % cache.block_size for p in pos],
        contexts=batch.context_lengths.tolist() == [t["end"] for t in rs],
    )
    return dict(
        checks=checks,
        ranges=rs,
        pages=pages[:n],
        bounds=bounds,
        positions=batch.position_ids[sl].tolist(),
    )


def host(x):
    return x.detach().cpu().contiguous().clone()


def save_call(path, kind, tensors, **meta):
    torch.save(
        dict(
            kind=kind,
            layout={k: descriptor(v) for k, v in tensors.items()},
            **meta,
            **{k: host(v) for k, v in tensors.items()},
        ),
        path,
    )


@contextmanager
def capture(e, folder, arm, start, stop, selected=None):
    """[start, stop) indexes depth-major layer visits. No decode activations are retained."""
    from vllm_rlt.kernels import ascend_attention
    from vllm_rlt.models import ouro

    folder.mkdir()
    model, cache = e.model_runner.model, e.cache_manager
    layers = model.model.layers
    stages, pages, flags, events = {}, {}, [], []
    evidence = dict(pages=pages, attention=events)
    phase, sl, visit, step_row, finished = None, None, -1, None, False
    current_kv = None
    expected_total, expected_lo = (576, 432) if arm == "C" else (448, 304)

    def record(name, x, *, module=None, inputs=None):
        if phase != "prefill" or not start <= visit < stop:
            return
        key = f"{visit}/{name}"
        if selected is not None and selected != key:
            return
        if key in stages or len(x) != expected_total:
            raise ValueError(f"ambiguous packed stage {key}: {tuple(x.shape)}")
        stages[key] = host(x[sl])
        if key == selected and isinstance(module, torch.nn.Linear):
            args = dict(x=inputs[0], weight=module.weight, output=x)
            if module.bias is not None:
                args["bias"] = module.bias
            save_call(folder / "call.pt", "linear", args, lo=sl.start, hi=sl.stop, stage=key)

    def register(stack, module, callback, pre=False):
        method = module.register_forward_pre_hook if pre else module.register_forward_hook
        stack.callback(method(callback).remove)

    def scheduled(batch):
        nonlocal phase, sl, step_row
        phase, step_row = None, None
        offset = 0
        for i, item in enumerate(batch.requests):
            if (
                item.request.request_id == TARGET
                and not finished
                and not item.request.generated_token_ids
            ):
                phase = batch.phase.value
                step_row = i
                if phase == "prefill":
                    sl = slice(offset, offset + item.token_count)
                    evidence["prompt"] = list(item.request.prompt_token_ids)
                    if sl != slice(expected_lo, expected_total):
                        raise ValueError(f"unexpected packed target range {sl}")
            offset += item.token_count
        try:
            return submit(batch)
        finally:
            phase = None

    def embedding(module, args, out):
        nonlocal visit
        if phase == "prefill":
            visit = 0
            evidence["embedded_ids"] = args[0][sl].tolist()
            record("embedding", out)

    def enter(layer, args):
        nonlocal visit
        if phase == "prefill":
            batch = args[2]
            _, depth, _ = batch.rows[sl.start]
            index = layer.self_attn.layer_idx
            visit = depth * len(layers) + index
            if index == 0:
                pages[str(depth)] = audit_pages(cache, batch, sl)
            record("layer_input", args[0])

    def rotary(module, args, out):
        nonlocal visit
        if phase == "prefill":
            visit = len(pages) * len(layers)
            record("cos", out[0])
            record("sin", out[1])

    def rotated(*args):
        q, k = rotate(*args)
        record("rope_q", q)
        record("rope_k", k)
        return q, k

    def written(layer, batch, k, v):
        nonlocal current_kv
        result = write(layer, batch, k, v)
        if phase == "prefill":
            current_kv = k[sl], v[sl]
        return result

    def attention(layer, batch, q, **kwargs):
        if phase != "prefill":
            return attend(layer, batch, q, **kwargs)
        original_sdpa = ascend_attention._attend
        calls = 0
        checked = []
        row_output = None

        def sdpa(qs, ks, vs, mask=None, *, is_causal=False):
            nonlocal calls, row_output
            invocation = calls
            calls += 1
            out = original_sdpa(qs, ks, vs, mask, is_causal=is_causal)
            if invocation != (0 if arm == "C" else 3):
                return out
            row = 3 if arm == "C" else 0
            if qs.shape[0] != (4 if arm == "C" else 1):
                raise ValueError("unexpected SDPA batch")
            visible = torch.ones(144, 144, dtype=torch.bool).tril()
            if mask is None:
                mask_ok = is_causal and qs.shape[-2] == ks.shape[-2] == 144
            else:
                visible_mask = (
                    mask.detach().cpu().broadcast_to((qs.shape[0], qs.shape[1], 144, 144))[row]
                )
                mask_ok = (
                    not is_causal
                    and mask.dtype == torch.bool
                    and bool((visible_mask == visible).all())
                )
            if not mask_ok:
                raise ValueError(f"unexpected target SDPA visibility at visit {visit}")
            for x, ref in zip((qs, ks, vs), (q[sl], *current_kv), strict=True):
                actual = x[row].transpose(0, 1)
                if actual.shape != ref.shape or actual.dtype != ref.dtype:
                    raise ValueError("SDPA target shape/dtype mismatch")
                checked.append((actual.view(torch.int16) == ref.view(torch.int16)).all())
            row_output = out[row].transpose(0, 1)
            key = f"{visit}/sdpa"
            if start <= visit < stop and selected in (None, key):
                stages[key] = host(row_output)
            if key == selected:
                args = dict(q=qs, k=ks, v=vs, output=out)
                if mask is not None:
                    args["mask"] = mask
                save_call(
                    folder / "call.pt",
                    "sdpa",
                    args,
                    row=row,
                    causal=is_causal,
                    scale=qs.shape[-1] ** -0.5,
                    stage=key,
                )
            if layer == 0 or key == selected:
                events.append(
                    dict(
                        visit=visit,
                        row=row,
                        q=descriptor(qs),
                        k=descriptor(ks),
                        v=descriptor(vs),
                        causal=is_causal,
                        mask=None if mask is None else descriptor(mask),
                        scale=qs.shape[-1] ** -0.5,
                    )
                )
            return out

        with patch.object(ascend_attention, "_attend", sdpa):
            result = attend(layer, batch, q, **kwargs)
        if calls != (1 if arm == "C" else 4) or row_output is None:
            raise ValueError(f"unexpected call order at visit {visit}")
        checked.append((result[sl].view(torch.int16) == row_output.view(torch.int16)).all())
        flags.append((visit, torch.stack(checked)))
        record("attention_scatter", result)
        return result

    def logits(module, args, out):
        nonlocal finished
        if phase == "coda" and step_row is not None and not finished:
            vector = host(out[step_row])
            torch.save(dict(logits=vector, hidden=host(args[0][step_row])), folder / "head.pt")
            top, ids = vector.float().topk(10)
            evidence["logits"] = dict(
                argmax=int(vector.argmax()),
                top10=list(zip(ids.tolist(), top.tolist())),
                margin=float(top[0] - top[1]),
                logit30=float(vector[30]),
                logit532=float(vector[532]),
                gap30_532=float(vector[30]) - float(vector[532]),
            )
            finished = True

    # observe_target wraps submit and counts the same real SDPA calls for historical comparison.
    with observe_target(e) as original, ExitStack() as stack:
        submit, attend, write = e.executor.submit, cache._attend_prepared, cache._write_prepared
        rotate = ouro.apply_rotary_pos_emb

        for obj, name, callback in (
            (e.executor, "submit", scheduled),
            (cache, "_write_prepared", written),
            (cache, "_attend_prepared", attention),
            (ouro, "apply_rotary_pos_emb", rotated),
        ):
            stack.enter_context(patch.object(obj, name, callback))
        register(stack, model.model.embed_tokens, embedding)
        register(stack, model.model.rotary_emb, rotary)
        register(stack, model.lm_head, logits)
        register(
            stack, model.model.norm, lambda m, a, o: record("loop_norm", o, module=m, inputs=a)
        )
        for layer in layers:
            register(stack, layer, enter, pre=True)
            for name, mod in layer.named_modules():
                if isinstance(mod, torch.nn.Linear) or name in (
                    "input_layernorm",
                    "input_layernorm_2",
                    "post_attention_layernorm",
                    "post_attention_layernorm_2",
                ):
                    register(stack, mod, lambda m, a, o, n=name: record(n, o, module=m, inputs=a))
            register(
                stack,
                layer.post_attention_layernorm,
                lambda m, a: record("residual_attention", a[0]),
                pre=True,
            )
            register(
                stack, layer.mlp.down_proj, lambda m, a: record("mlp_activation", a[0]), pre=True
            )
            register(stack, layer, lambda m, a, o: record("residual_mlp", o))
        yield dict(original, trace=evidence)
    if not finished or not flags or not stages:
        raise ValueError("missing first CODA, prefill, or selected stages")
    evidence["visits"] = [i for i, _ in flags]
    # Only four booleans leave the device per layer/depth, outside the capture window.
    evidence["operand_errors"] = [
        dict(visit=i, check=label)
        for (i, _), row in zip(flags, torch.stack([v for _, v in flags]).tolist(), strict=True)
        for label, ok in zip(("target_q", "private_k", "private_v", "scatter"), row, strict=True)
        if not ok
    ]
    torch.save(stages, folder / "rows.pt")
