"""Replay one captured target-3 operator without importing RLT or loading Ouro."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

if __package__:
    from .w4_fia_replay import ATOL, RTOL, metric, reference, sha
else:
    from w4_fia_replay import ATOL, RTOL, metric, reference, sha


def identical(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and sha(a) == sha(b)


def load_tensor(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def placed(x, layout, device):
    shape, stride, offset = layout["shape"], layout["stride"], layout["offset"]
    if x.is_contiguous() and tuple(stride) == x.stride() and not offset:
        return x.to(device)
    n = 1 + offset + sum((s - 1) * step for s, step in zip(shape, stride, strict=True))
    view = torch.empty(n, dtype=x.dtype, device=device).as_strided(shape, stride, offset)
    return view.copy_(x)


def linear_controls(c, d, device):
    """Controlled BF16 matrices, identical target block, zero-valued companions unless varied."""
    lo, hi = c["lo"], c["hi"]
    target = c["x"][lo:hi]
    common = d["lo"]
    w = placed(c["weight"], c["layout"]["weight"], device)
    b = c.get("bias")
    b = None if b is None else b.to(device)

    def evaluate(n, offset, partners=False):
        x = torch.zeros((n, target.shape[1]), dtype=target.dtype)
        if partners:
            x.copy_(c["x"][:n])
        x[offset : offset + len(target)] = target
        return F.linear(x.to(device), w, b)[offset : offset + len(target)].cpu()

    base = evaluate(len(c["x"]), common)
    return dict(
        baseline=dict(rows=len(c["x"]), target_start=common),
        total_rows_only=metric(evaluate(len(d["x"]), common), base),
        position_only=metric(evaluate(len(c["x"]), lo), base),
        companions_only=metric(evaluate(len(c["x"]), common, True), base),
    )


def target(f, name):
    if f["kind"] == "sdpa":
        return f[name][f["row"]].transpose(0, 1)
    return f[name][f["lo"] : f["hi"]]


def execute(f, device):
    def take(k):
        return placed(f[k], f["layout"][k], device)

    if f["kind"] == "linear":
        out = F.linear(take("x"), take("weight"), take("bias") if "bias" in f else None)
        ref = F.linear(
            target(f, "x").double(),
            f["weight"].double(),
            f["bias"].double() if "bias" in f else None,
        )
        return out.cpu(), ref
    q, k, v = [take(n).contiguous() for n in ("q", "k", "v")]
    if q.shape[1] != k.shape[1] or q.shape[2] != k.shape[2]:
        raise ValueError("unexpected c4_h1 SDPA geometry")
    mask = take("mask") if "mask" in f else None
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=f["causal"])
    ref = reference({n: target(f, n) for n in ("q", "k", "v")})
    return out.cpu(), ref


@torch.inference_mode()
def replay(c, d, device):
    if c["kind"] != d["kind"] or c["stage"] != d["stage"]:
        raise ValueError("capture identity mismatch")
    linear = c["kind"] == "linear"
    keys = ["x"] if linear else ["q", "k", "v"]
    inputs = {k: identical(target(c, k), target(d, k)) for k in keys}
    if linear:
        inputs["weight"] = identical(c["weight"], d["weight"])
        inputs["bias"] = ("bias" not in c and "bias" not in d) or (
            "bias" in c and "bias" in d and identical(c["bias"], d["bias"])
        )
    elif c["scale"] != d["scale"]:
        raise ValueError("different scale")
    arms, outputs = {}, []
    for label, f in (("C0", c), ("D0", d)):
        actual, ref = execute(f, device)
        repeated, _ = execute(f, device)
        t = target(dict(f, output=actual), "output")
        outputs.append(t)
        arms[label] = dict(
            full_capture_match=identical(actual, f["output"]),
            repeat_match=identical(actual, repeated),
            vs_fp64=metric(t, ref),
            vs_rounded_fp64=metric(t, ref.to(t.dtype)),
            layout=f["layout"],
        )
    diff = metric(*outputs)
    reproduced = (
        all(inputs.values())
        and not diff["bitwise_equal"]
        and all(a["full_capture_match"] and a["repeat_match"] for a in arms.values())
    )
    result = dict(
        kind=c["kind"],
        stage=c["stage"],
        same_math_inputs=inputs,
        replay_delta=diff,
        captured_delta=metric(target(c, "output"), target(d, "output")),
        repeatable_isolated_difference=reproduced,
        arms=arms,
        diagnostic_tolerance=dict(
            atol=ATOL, rtol=RTOL, source="existing attention probe; descriptive for Linear"
        ),
    )
    if linear:
        result["controls"] = linear_controls(c, d, device)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("c0", type=Path)
    p.add_argument("d0", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    data = replay(load_tensor(args.c0), load_tensor(args.d0), "npu:0")
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
