"""Optional first-loop/first-layer trace for one generated token on the B0 path."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from torch.nn import functional as F

from benchmarks import c4_op_replay as linear
from benchmarks import w4_fia_replay as ops
from benchmarks.ascend_phase2.c4_capture import host
from benchmarks.ascend_phase2.w4_capture import descriptor
from benchmarks.incremental_prefix_hash import save
from vllm_rlt.kernels import ascend_attention
from vllm_rlt.models import ouro


def pack(**tensors):
    return dict(
        layout={k: descriptor(t) for k, t in tensors.items()},
        **{k: host(t) for k, t in tensors.items()},
    )


def replay_attention(samples, device, fia=None):
    """Compare the same causal row. Preserve each original call's full shapes and mask."""
    results = {}
    visible_inputs = []
    outputs = []
    for label, f in samples.items():

        def placed(k):
            return linear.placed(f[k], f["layout"][k], device)

        q, k, v = [placed(s).contiguous() for s in ("q", "k", "v")]
        m, n = q.shape[2], k.shape[2]
        visible = torch.arange(n)[None, :] <= torch.arange(n - m, n)[:, None]
        if "mask" in f:
            mask = f["mask"]
            if (
                f["causal"]
                or mask.dtype != torch.bool
                or not torch.equal(mask.reshape(m, n), visible)
            ):
                raise ValueError("unexpected explicit visibility at sampled SDPA")
        elif not ((f["causal"] and m == n) or (not f["causal"] and m == 1)):
            raise ValueError("incorrect implicit SDPA visibility")
        actual = F.scaled_dot_product_attention(
            q, k, v, attn_mask=placed("mask") if "mask" in f else None, is_causal=f["causal"]
        )
        seq = {key: f[key][0].transpose(0, 1) for key in ("q", "k", "v")}
        ref = ops.reference(seq)
        row = f["index"]
        stop = n - m + row + 1
        if stop != f["position"] + 1:
            raise ValueError("visible history misaligned")
        visible_inputs.append(
            [ops.sha(seq["q"][row]), ops.sha(seq["k"][:stop]), ops.sha(seq["v"][:stop])]
        )
        output = actual[0, :, row].cpu()
        outputs.append(output)
        results[label] = dict(
            lengths=[m, n],
            row=row,
            visible=stop,
            full_capture_match=linear.identical(actual, f["out"]),
            sdpa_fp64=ops.metric(output, ref[row]),
        )
        if label == "prefill" and fia is not None:
            # Alternate compact mapping, identical logical BF16 operands and right-aligned mask.
            pages = (n + 15) // 16
            spec = dict(
                params=dict(
                    input_layout="TND",
                    num_heads=16,
                    num_key_value_heads=16,
                    scale=128**-0.5,
                    sparse_mode=3,
                    block_size=16,
                )
            )
            pools = [torch.empty((pages, 16, 2048), device=device, dtype=q.dtype) for _ in range(2)]
            mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1).to(device)
            (fused,) = ops.operator(fia, [dict(seq, table=list(range(pages)))], pools, spec, mask)
            results[label]["alternate_fia_fp64"] = ops.metric(fused[row], ref[row])
    same = visible_inputs[0] == visible_inputs[1]
    return dict(
        kind="sdpa",
        arms=results,
        same_visible_inputs=same,
        visible_operand_equal=dict(
            zip(
                ("q", "k", "v"), [a == b for a, b in zip(*visible_inputs, strict=True)], strict=True
            )
        ),
        delta=ops.metric(*outputs),
        reproduced=same
        and all(x["full_capture_match"] for x in results.values())
        and not linear.identical(*outputs),
    )


@contextmanager
def aligned_trace(e, folder, position, result):
    """Observe the selected token in real first-turn decode and second-turn re-prefill."""
    model = e.model
    layer = model.model.layers[0]
    src = {}
    calls = {}
    stages = []
    role = None
    index = None
    active = False
    first = None
    token_ids = {}
    submit = e.executor.submit
    rotate = ouro.apply_rotary_pos_emb
    raw_sdpa = ascend_attention._attend
    result.update(position=position, depth=0, layer=0, stages=stages)

    def scheduled(batch):
        nonlocal role, index, active
        (item,) = batch.requests
        rid = item.request.request_id
        phase = batch.phase.value
        role = None
        active = False
        if (
            rid == "first-0"
            and phase in ("prelude", "recurrent")
            and item.request.position == position
        ):
            role, index = "decode", 0
        elif (
            rid == "second-0"
            and phase == "prefill"
            and item.token_start <= position < item.token_start + item.token_count
        ):
            role, index = "prefill", position - item.token_start
        try:
            return submit(batch)
        finally:
            role = None
            active = False

    def record(name, x, *, module=None, inputs=None, attention=None):
        nonlocal first
        if role is None or first is not None:
            return
        y = host(x[index])
        if role == "decode":
            if name in src:
                raise ValueError(f"duplicate decode observation {name}")
            src[name] = y
            if module is not None:
                calls[name] = pack(x=inputs[0], output=x)
                calls[name].update(lo=index, hi=index + 1)
            if attention is not None:
                calls[name] = attention
            return
        if name != list(src)[len(stages)]:
            raise ValueError("unaligned stage order")
        equal = linear.identical(src[name], y)
        stages.append(dict(stage=name, equal=equal))
        if equal:
            return
        first = name
        result.update(first_observed=name, error=ops.metric(y, src[name]))
        if module is not None:
            dec = calls[name]
            pre = pack(x=inputs[0], output=x)
            pre.update(lo=index, hi=index + 1)
            weight = pack(
                weight=module.weight, **({"bias": module.bias} if module.bias is not None else {})
            )
            for label, f in (("decode", dec), ("prefill", pre)):
                f.update(kind="linear", stage=name)
                f["layout"].update(weight["layout"])
                f.update({k: v for k, v in weight.items() if k != "layout"})
                torch.save(f, folder / (label + ".pt"))
            # The c4 utility expects the larger matrix first for its row-count controls.
            result["replay"] = linear.replay(pre, dec, module.weight.device)
            result["replay_labels"] = {"C0": "prefill", "D0": "decode"}
        elif attention is not None:
            samples = {"decode": calls[name], "prefill": attention}
            torch.save(samples, folder / "attention.pt")
            device = x.device
            if device.type == "npu":
                import torch_npu

                fia = torch_npu.npu_fused_infer_attention_score
            else:
                fia = None
            result["replay"] = replay_attention(samples, device, fia)

    def embed(m, args, out):
        if role:
            token_ids[role] = int(args[0][index])
            record("embedding", out)

    def enter(m, args):
        nonlocal active
        active = False
        if role:
            batch = args[2]
            a, d, p = batch.rows[index]
            if (
                p != position
                or a is not dict(batch.allocations)["first-0" if role == "decode" else "second-0"]
            ):
                raise ValueError("logical target alignment changed")
            active = d == 0
            if active:
                record("layer_input", args[0])
                for name, x in zip(("cos", "sin"), args[1], strict=True):
                    record(name, x)

    def leave(m, args, out):
        nonlocal active
        active = False

    def rotated(*args):
        q, k = rotate(*args)
        if active:
            record("rope_q", q)
            record("rope_k", k)
        return q, k

    def measured(q, k, v, mask=None, *, is_causal=False):
        out = raw_sdpa(q, k, v, mask, is_causal=is_causal)
        if active and first is None:
            args = pack(q=q, k=k, v=v, out=out, **({"mask": mask} if mask is not None else {}))
            args.update(index=index, position=position, causal=is_causal)
            record("attention", out[0].transpose(0, 1), attention=args)
        return out

    with ExitStack() as stack:
        stack.enter_context(patch.object(e.executor, "submit", scheduled))
        stack.enter_context(patch.object(ouro, "apply_rotary_pos_emb", rotated))
        stack.enter_context(patch.object(ascend_attention, "_attend", measured))
        stack.callback(model.model.embed_tokens.register_forward_hook(embed).remove)
        stack.callback(layer.register_forward_pre_hook(enter).remove)
        stack.callback(layer.register_forward_hook(leave).remove)
        for name, module in [
            ("rmsnorm", layer.input_layernorm),
            *((s, getattr(layer.self_attn, s)) for s in ("q_proj", "k_proj", "v_proj", "o_proj")),
        ]:

            def observed(m, args, out, n=name):
                if active:
                    record(
                        n, out, module=m if isinstance(m, torch.nn.Linear) else None, inputs=args
                    )

            stack.callback(module.register_forward_hook(observed).remove)
        yield
    result["token_ids"] = token_ids
    if set(token_ids) != {"decode", "prefill"} or len(set(token_ids.values())) != 1 or not stages:
        raise ValueError("logical token or diagnostic window missing")
    if first is None and len(stages) != len(src):
        raise ValueError("incomplete decode/prefill stage pairing")
    result.setdefault("first_observed", None)
    save(folder / "trace.json", result)
