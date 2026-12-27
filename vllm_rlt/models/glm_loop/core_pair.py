"""Eager, same-rank Core pairing for GLM's shared Ascend MLPs.

The caller owns two independent native attention contexts and a combined MoE
context, including the TP/EP token counts. No context or pending work is inferred
from queue order. This primitive never waits for a partner.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

import torch

Context = Callable[[], AbstractContextManager[Any]]


@dataclass(frozen=True, slots=True)
class CoreRows:
    """One unpadded cohort, its physical SFA bank and precomputed rotary inputs."""

    hidden: torch.Tensor
    positions: torch.Tensor
    attention: Context
    rope: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass(frozen=True, slots=True)
class PairedCores:
    first: torch.Tensor
    second: torch.Tensor
    # The next invocation can reuse these independent Core 0 rows.
    first_topk: dict[int, torch.Tensor]


def _check_pair(
    model: Any,
    first: CoreRows,
    second: CoreRows,
    second_topk: Mapping[int, torch.Tensor],
) -> None:
    runtime = model._rlt
    layout, plan = runtime.stages, runtime.topk
    if layout.cycles != 2 or plan.prelude_to_core0_anchor is not None:
        raise ValueError("Core pairing requires two cycles with a fresh first anchor")
    if first.attention is second.attention:
        raise ValueError("Core pairing needs independent attention contexts")
    for rows in (first, second):
        h = rows.hidden
        if (
            h.ndim != 2
            or not h.shape[0]
            or h.shape[1] != model.hidden_size
            or h.dtype not in (torch.bfloat16, torch.float32)
            or h.device != first.hidden.device
            or h.dtype != first.hidden.dtype
            or rows.positions.ndim != 1
            or rows.positions.shape[0] != h.shape[0]
            or rows.positions.device != h.device
        ):
            raise ValueError("Expected unpadded, compatible BF16/FP32 Core inputs")
        if model.rope_frequency is not None and rows.rope is None:
            raise ValueError("Each SFA bank needs its own MRoPE tensors")
    sizes = len(first.hidden), len(second.hidden)
    if sum(sizes) > model.vllm_config.scheduler_config.max_num_batched_tokens:
        raise ValueError("Combined expert rows exceed the runtime capacity")
    scratch = {buf.untyped_storage().data_ptr() for buf in runtime.buffers.values()}
    for owner in plan.cycle0_anchors:
        old = second_topk.get(owner)
        buf = runtime.buffers[owner]
        if (
            old is None
            or old.shape != (sizes[1], buf.shape[1])
            or old.dtype != buf.dtype
            or old.device != buf.device
            or max(sizes) > len(buf)
            or old.untyped_storage().data_ptr() in scratch
        ):
            raise ValueError(f"Missing or borrowed Core 1 Top-K rows at anchor {owner}")
    for i in range(layout.first_cycle_start, layout.first_loop_end):
        left, right = model.layers[i], model.layers[i + layout.loop_layers]
        if (
            left.mlp is not right.mlp
            or left.self_attn is right.self_attn
            or left.use_sequence_parallel_moe
            or right.use_sequence_parallel_moe
            or left.use_mha
            or right.use_mha
        ):
            raise ValueError(f"Unsupported shared-expert or attention layout at slot {i}")


def _before_mlp(
    layer: Any, rows: CoreRows, hidden: torch.Tensor, residual: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    # Native decoder's non-SP, non-FP16 path. Keep both residual streams separate.
    with rows.attention():
        if residual is None:
            residual = hidden
            hidden = layer.input_layernorm(hidden)
        else:
            hidden, residual = layer.input_layernorm(hidden, residual)
        attended = layer.self_attn(rows.positions, hidden, None)
        return layer.post_attention_layernorm(attended, residual)


@torch.inference_mode()
def run_core_pair(
    model: Any,
    first: CoreRows,
    second: CoreRows,
    second_topk: Mapping[int, torch.Tensor],
    *,
    experts: Callable[[int, int], AbstractContextManager[Any]],
) -> PairedCores:
    """Execute two already-ready depths with one MLP invocation per layer.

    `experts(moe_layer_index, combined_rows)` installs the matching native
    forward context. All ranks must receive the same layer and cohort order.
    The second cohort's optional Coda anchor remains in its original snapshot.
    """
    _check_pair(model, first, second, second_topk)
    rt = model._rlt
    sizes = len(first.hidden), len(second.hidden)
    a, b = first.hidden.clone(), second.hidden.clone()
    res_a = res_b = None
    saved: dict[int, torch.Tensor] = {}
    for i, owner in enumerate(rt.topk.cycle0_slot_anchors, rt.stages.first_cycle_start):
        j = i + rt.stages.loop_layers
        left, right = model.layers[i], model.layers[j]
        src, window = model.attention_impls[i], model.attention_impls[j]
        old_ropes = getattr(src, "position_rope", None), getattr(window, "position_rope", None)
        buf = rt.buffers[owner]
        try:
            src.position_rope = first.rope
            x, res_a = _before_mlp(left, first, a, res_a)
            if i == owner:
                saved[i] = buf[: sizes[0]].clone()
            # The window delegates to the physical source and reads that
            # source's scratch. Restore the current writer even on failure.
            src.position_rope = window.position_rope = second.rope
            buf[: sizes[1]].copy_(second_topk[owner])
            try:
                y, res_b = _before_mlp(right, second, b, res_b)
            finally:
                buf[: sizes[0]].copy_(saved[owner])
        finally:
            src.position_rope, window.position_rope = old_ropes
        with experts(rt.moe_offsets[i], sum(sizes)):
            joint = left.mlp(torch.cat((x, y), dim=0))
        if joint.shape != (sum(sizes), model.hidden_size):
            raise RuntimeError("Shared MLP returned a sharded or padded result")
        a, b = joint.split(sizes)
    a = model._finish_region(a, res_a, sizes[0])
    b = model._finish_region(b, res_b, sizes[1])
    return PairedCores(
        model.damp_gates[0](first.hidden, a), model.damp_gates[1](second.hidden, b), saved
    )
