"""Small, weight-free Core pairing check. Measures dispatch counts, not serving speed."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from types import SimpleNamespace as NS

import torch

from vllm_rlt.models.glm_loop.config import GlmLoopTopkPlan
from vllm_rlt.models.glm_loop.core_pair import CoreRows, run_core_pair


def example(device="cpu", sizes=(3, 5), width=64, layers=28):
    """Use row-dependent nonlinear experts and different attention banks."""
    if min(*sizes, width, layers) < 1:
        raise ValueError("All toy dimensions must be positive")
    owners = tuple(range(0, layers, 4))
    slots = tuple(i - i % 4 for i in range(layers))
    buffers = {i: torch.full((max(sizes), 1), -1, device=device, dtype=torch.int32) for i in owners}
    inputs = []
    for depth, rows in enumerate(sizes):
        positions = torch.arange(rows, device=device) + 3 + depth * 7
        hidden = torch.sin(torch.arange(width, device=device).float()[None, :] + positions[:, None])
        inputs.append(CoreRows(hidden, positions, lambda: nullcontext()))
    old = {i: (inputs[1].positions[:, None] + i + 20).int() for i in owners}
    launches: list[int] = []

    def norm(h, residual=None):
        merged = h if residual is None else h + residual
        scaled = merged / (1 + merged.square().mean(dim=-1, keepdim=True)).sqrt()
        return scaled if residual is None else (scaled, merged)

    def expert(h):
        launches.append(len(h))
        return torch.where(h[:, :1] > 0, h.tanh(), h.sigmoid())

    def attention(i, second):
        def apply(positions, hidden, _):
            buf = buffers[slots[i]][: len(hidden)]
            if not second and i == slots[i]:
                buf.copy_((positions[:, None] + i).int())
            return hidden * (0.2 if second else 0.1) + buf.float() / 100

        return apply

    model = NS(
        vllm_config=NS(scheduler_config=NS(max_num_batched_tokens=sum(sizes))),
        hidden_size=width,
        _rlt=NS(
            buffers=buffers,
            stages=NS(cycles=2, loop_layers=layers, first_cycle_start=0, first_loop_end=layers),
            topk=GlmLoopTopkPlan(None, owners, None, slots),
            moe_offsets=tuple(range(layers)),
        ),
        rope_frequency=None,
        attention_impls=[NS(position_rope=None) for _ in range(2 * layers)],
        layers=[
            NS(
                input_layernorm=norm,
                post_attention_layernorm=norm,
                self_attn=attention(i, depth),
                mlp=expert,
                use_sequence_parallel_moe=False,
                use_mha=False,
            )
            for depth in range(2)
            for i in range(layers)
        ],
        damp_gates=[lambda h, y: torch.lerp(h, y, 0.4), lambda h, y: torch.lerp(h, y, 0.7)],
        _finish_region=lambda h, res, count: h + res,
    )
    return model, inputs, old, launches


def _separate(model, inputs, old):
    outputs = []
    for depth, rows in enumerate(inputs):
        if depth:
            for anchor, snapshot in old.items():
                model._rlt.buffers[anchor][: len(snapshot)].copy_(snapshot)
        h, res = rows.hidden, None
        layers = model._rlt.stages.loop_layers
        for layer in model.layers[depth * layers : (depth + 1) * layers]:
            if res is None:
                h, res = layer.input_layernorm(h), h
            else:
                h, res = layer.input_layernorm(h, res)
            x = layer.self_attn(rows.positions, h, None)
            h, res = layer.post_attention_layernorm(x, res)
            h = layer.mlp(h)
        outputs.append(model.damp_gates[depth](rows.hidden, h + res))
    return outputs


@torch.inference_mode()
def check(device="cpu", sizes=(3, 5)):
    model, rows, old, launches = example(device, sizes)
    expected = _separate(model, rows, old)
    baseline = len(launches)
    launches.clear()
    for buf in model._rlt.buffers.values():
        buf.fill_(999999)
    offsets = []

    def experts(cursor, count):
        offsets.append((cursor, count))
        return nullcontext()

    result = run_core_pair(model, *rows, old, experts=experts)
    for actual, wanted in zip((result.first, result.second), expected, strict=True):
        torch.testing.assert_close(actual, wanted)
    for anchor, snapshot in result.first_topk.items():
        torch.testing.assert_close(snapshot, (rows[0].positions[:, None] + anchor).int())
    n = model._rlt.stages.loop_layers
    if offsets != [(i, sum(sizes)) for i in range(n)] or launches != [sum(sizes)] * n:
        raise AssertionError("Unpaired MLP calls")
    return {
        "scope": "synthetic",
        "separate_calls": baseline,
        "paired_calls": len(launches),
        "checked_anchors": len(result.first_topk),
        "rows": sizes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, nargs=2, default=[3, 5])
    args = parser.parse_args()
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
    print(json.dumps(check(args.device, tuple(args.rows))))


if __name__ == "__main__":
    main()
