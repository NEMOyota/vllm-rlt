"""Temporary hooks for a fixed-depth experiment on a warmed native Eager worker."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from functools import partial
from typing import Any
from unittest.mock import patch

from .native_smoke import CheckFailed
from .worker_probe import RANKS


def drain(engine, initial_usage: float) -> int:
    """Flush finished-request notifications and any lookahead before changing hooks."""
    core = engine.engine_core.engine_core
    scheduler = core.scheduler
    # At most the queued batches and one final finished-request notification.
    limit = core.batch_queue_size + 1
    for steps in range(limit + 1):
        if (
            engine.has_unfinished_requests()
            or scheduler.has_unfinished_requests()
            or core.deferred_step is not None
        ):
            raise CheckFailed("diagnostic_request_still_live")
        if not core.batch_queue and not scheduler.has_requests():
            if scheduler.get_kv_cache_usage() != initial_usage:
                raise CheckFailed("diagnostic_kv_not_released")
            return steps
        if steps == limit:
            break
        if engine.step():
            raise CheckFailed("diagnostic_unexpected_output_while_draining")
    raise CheckFailed("diagnostic_queue_not_drained")


def route(passes: int) -> tuple[str, ...]:
    if type(passes) is not int or passes not in (1, 2):
        raise CheckFailed("unsupported_core_depth")
    middle = ("core1", "gate1") if passes == 2 else ()
    return ("prelude", "core0", "gate0", *middle, "coda", "norm")


def coda_offset(model: Any) -> int:
    """Find the native dispatcher entry after *both* uses of the shared experts."""
    from vllm.model_executor.models.utils import extract_layer_index

    layout = model.loop_layout
    layers = model.compilation_config.static_all_moe_layers
    indices = [extract_layer_index(name) for name in layers]
    prelude = [i for i in indices if i < layout.start]
    core = [i for i in indices if layout.start <= i < layout.first_loop_end]
    coda = [i for i in indices if layout.coda_start <= i < model.end_layer]
    # Repeated layers reuse their physical prefixes; Coda owns expanded prefixes.
    first = sorted(set(core))
    if indices != sorted(set(prelude)) + first * layout.cycles + sorted(set(coda)):
        raise CheckFailed("unexpected_native_expert_order")
    return len(indices) - len(coda)


class DepthProbe:
    """Own the gate selection and hooks for exactly one offline engine job."""

    def __init__(self, outer: Any, passes: int):
        self.expected = route(passes)
        lm = getattr(outer, "language_model", outer)
        model = lm.model
        layout = model.loop_layout
        if (
            hasattr(model, "validate_rlt_runtime")
            or not model.vllm_config.model_config.enforce_eager
            or len(model.damp_gates) != 2
            or layout.cycles != 2
            or layout.first_loop_end != layout.start + layout.loop_layers
            or layout.coda_start != layout.first_loop_end + layout.loop_layers
            or not 0 < layout.start < layout.first_loop_end < layout.coda_start < model.end_layer
            or model.end_layer != layout.effective_layers
        ):
            raise CheckFailed("expected_unmodified_two_pass_native")
        self.model = model
        self.passes = passes
        self.ranges = {
            (0, layout.start): "prelude",
            (layout.start, layout.first_loop_end): "core0",
            (layout.first_loop_end, layout.coda_start): "core1",
            (layout.coda_start, model.end_layer): "coda",
        }
        self.offset = coda_offset(model)
        self.head = lm.lm_head
        self.gates = model.damp_gates
        self.calls: Counter[str] = Counter()
        self.logit_rows = 0
        self.next_event = 0
        self.gated: Any = None
        with ExitStack() as stack:
            # Use native forward, including residuals, MRoPE and final norm. Leave
            # the expanded layout and all registered layers and weights intact.
            if passes == 1:
                stack.callback(setattr, model, "damp_gates", self.gates)
                model.damp_gates = self.gates[:1]
            stack.enter_context(
                patch.object(model, "_run_layers", partial(self.run_layers, model._run_layers))
            )
            for depth, gate in enumerate(self.gates):
                stack.callback(gate.register_forward_hook(partial(self.gate, depth)).remove)
            stack.callback(model.norm.register_forward_hook(self.norm).remove)
            stack.callback(lm.logits_processor.register_forward_hook(self.logits).remove)
            self.hooks = stack.pop_all()

    def event(self, name: str) -> None:
        if self.expected[self.next_event] != name:
            raise CheckFailed(f"unexpected_depth_event_{name}")
        self.calls[name] += 1
        self.next_event = (self.next_event + 1) % len(self.expected)

    def gate(self, depth, gate, inputs, output):
        self.event(f"gate{depth}")
        if depth == 1 and inputs[0] is not self.gated:
            raise CheckFailed("second_gate_input_changed")
        self.gated = output

    def run_layers(self, native, pos, hidden, residual, start, end):
        name = self.ranges.get((start, end), "unknown")
        self.event(name)
        if name == "coda":
            # The native forward passes the final gate tensor itself to Coda.
            if self.gated is None or hidden is not self.gated or residual is not None:
                raise CheckFailed("coda_did_not_receive_gated_hidden")
            self.gated = None
            if self.passes == 1:
                from vllm.forward_context import get_forward_context

                ctx = get_forward_context()
                if ctx.all_moe_layers is not None:
                    if ctx.all_moe_layers != self.model.compilation_config.static_all_moe_layers:
                        raise CheckFailed("native_expert_order_changed")
                    ctx.moe_layer_index = self.offset
        return native(pos, hidden, residual, start, end)

    def norm(self, module, inputs, output):
        self.event("norm")

    def logits(self, module, inputs, output):
        # MRv2 selects sample rows after the model call. Unsampled prefill
        # fragments need not have a corresponding LM-head invocation.
        if self.next_event or not self.calls["norm"] or inputs[0] is not self.head:
            raise CheckFailed("unexpected_native_lm_head")
        if output is not None:
            if output.ndim != 2 or output.shape[-1] != self.model.vocab_size:
                raise CheckFailed("unexpected_native_logit_shape")
            self.logit_rows += output.shape[0]
        self.calls["lm_head"] += 1

    def close(self) -> dict:
        self.hooks.close()
        self.gated = None
        if self.model.damp_gates is not self.gates:
            raise CheckFailed("native_gates_not_restored")
        if self.next_event or not self.calls["lm_head"]:
            raise CheckFailed("incomplete_depth_trace")
        if any(impl.position_rope is not None for impl in self.model.attention_impls):
            raise CheckFailed("native_rope_not_cleared")
        return dict(calls=dict(self.calls), coda_moe_offset=self.offset, logit_rows=self.logit_rows)


def check_ranks(ranks: list[Any]) -> None:
    if any(type(rank) is not int for rank in ranks) or sorted(ranks) != RANKS:
        raise CheckFailed("depth_probe_missing_ranks")


def execution(rows: list[dict], passes: int, *, sampled_tokens: int) -> dict:
    """Require complete, identical traces on every TP rank before reducing them."""
    check_ranks([row.get("rank") for row in rows])
    expected = route(passes)
    leader = next(row for row in rows if row["rank"] == 0)
    for row in rows:
        calls = row.get("calls", {})
        offset = row.get("coda_moe_offset")
        if (
            set(calls) != {*expected, "lm_head"}
            or any(type(v) is not int or v <= 0 for v in calls.values())
            or len({calls[event] for event in expected}) != 1
            or calls != leader["calls"]
            or type(offset) is not int
            or offset < 0
            or offset != leader["coda_moe_offset"]
            or type(row.get("logit_rows")) is not int
            or row["logit_rows"] < 0
            or (row["rank"] == 0 and row["logit_rows"] < sampled_tokens)
            # Serial greedy requests, no speculation. Extra prefill steps or
            # asynchronous lookahead may produce more calls than emitted tokens.
            or calls["norm"] < sampled_tokens
            or calls["lm_head"] < sampled_tokens
        ):
            raise CheckFailed(f"invalid_depth_trace_rank_{row['rank']}")
    return dict(
        passes=passes,
        ranks=RANKS,
        route=[*expected, "lm_head"],
        calls_per_rank=leader["calls"],
        coda_moe_offset=leader["coda_moe_offset"],
        rank0_logit_rows=leader["logit_rows"],
        restored=True,
    )
