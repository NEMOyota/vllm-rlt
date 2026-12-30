"""Observations for native Ascend MoE. No router hooks in timed waves."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

from .p12_worker import TraceWindow, WindowTraceWorker

OPTIONAL = (AttributeError, ImportError, KeyError, TypeError, ValueError, IndexError)


def route_counts(manager):
    """Pair the captured communication decision with the exact stage replay counter."""
    counts = Counter()
    for kind, rows in (
        ("decode", manager.stage_replay_stats()),
        ("full", manager.stage_replay_stats(prefill=True)),
        ("piecewise", manager.piecewise_replay_stats()),
    ):
        for row in rows:
            stage = row["op"] if row["op"] != "core" else f"core{row['depth']}"
            path = row.get("moe_comm_type", "unknown")
            if path == "FUSED_MC2":
                path = {True: "mega", False: "dispatch"}.get(
                    row.get("use_mega_moe"), "fused_unknown"
                )
            counts[f"moe/{kind}/{row['size']}/{path}/{stage}"] += row["replays"]
    return counts


def resolved(runner):
    from vllm_ascend.ascend_config import get_ascend_config

    from vllm_rlt.core.loop_types import LoopLayout

    config = get_ascend_config()
    fields = (
        "enable_fused_mc2",
        "_megamoe_supported",
        "multistream_overlap_shared_expert",
        "enable_shared_expert_dp",
        "megamoe_shared_expert_fusion",
    )
    info = {k: getattr(config, k, None) for k in fields}
    # Count physical shared expert modules once, including non-Module runners.
    shared = {}
    for module in runner.get_model().modules():
        for owner in (module, getattr(module, "runner", None)):
            block = getattr(owner, "ascend_shared_experts", None)
            if block is not None:
                shared[id(block)] = getattr(block, "multistream_overlap", None)
    info.update(
        shared_modules=len(shared),
        multistream_modules=sum(x is True for x in shared.values()),
        policy=str(runner.vllm_config.scheduler_config.policy),
        prefer_running_core=LoopLayout.from_model_config(runner.model_config).prefer_running_core,
    )
    return info


class LoadProbe:
    """Collect routing IDs from one eager prefill. No in-model collective or CPU sync."""

    def __init__(self):
        self.stack = ExitStack()
        self.stage = None
        self.rows = []
        self.gaps = []

    def install(self, runner):
        execute = runner._execute_loop_group

        def observe(step, *args, **kwargs):
            self.stage = step.op.value
            if self.stage == "core":
                self.stage += str(step.spans[0].depth)
            try:
                return execute(step, *args, **kwargs)
            finally:
                self.stage = None

        self.stack.enter_context(patch.object(runner, "_execute_loop_group", observe))
        # W4A8 owner routing bypasses _select_experts. Both paths pass global
        # IDs to the same quantized expert method after communication prepare.
        seen = set()
        for module in runner.get_model().modules():
            if getattr(module, "ascend_expert_map", None) is None:
                continue
            method = getattr(module, "quant_method", None)
            apply = getattr(method, "apply", None)
            if callable(apply) and id(method) not in seen:
                seen.add(id(method))
                self.stack.enter_context(patch.object(method, "apply", self.capture(apply)))

    def capture(self, apply):
        def wrapped(*args, **kwargs):
            if self.stage is not None:
                try:
                    mapping = kwargs["layer"].ascend_expert_map
                    ids = kwargs["topk_ids"].detach().clone()
                    self.rows.append((self.stage, mapping, ids))
                except OPTIONAL as exc:
                    self.gaps.append(type(exc).__name__)
            return apply(*args, **kwargs)

        return wrapped

    def finish(self):
        """Restore first, then materialize only histograms and ownership on CPU."""
        self.stack.close()
        layers = []
        for stage, mapping, ids in self.rows:
            owner = mapping.detach().cpu().flatten()
            choices = ids.cpu().long()
            if (
                choices.ndim != 2
                or not choices.numel()
                or choices.min() < 0
                or choices.max() >= len(owner)
            ):
                self.gaps.append("unexpected_expert_ids")
                break
            bins = choices.flatten().bincount(minlength=len(owner)).tolist()
            layers.append(
                dict(
                    stage=stage,
                    shape=list(ids.shape),
                    bins=bins,
                    owned=(owner >= 0).nonzero().flatten().tolist(),
                )
            )
        return dict(layers=layers, gaps=sorted(set(self.gaps)))


class MoEWindow(TraceWindow):
    def matches(self, step):
        if self.signature[0]:
            # Take the first pure decode cohort. Never label a mixed step as decode.
            return (
                step.is_uniform_decode
                and len(step.spans) >= self.signature[0]
                and not any(s.prefill for s in step.spans)
            )
        return super().matches(step)


class MoEWorker(WindowTraceWorker):
    window_cls = MoEWindow

    def w_observe(self, topic, control):
        row = super().w_observe(topic, control)
        try:
            runner = self.model_runner
            row["counts"].update(route_counts(runner._loop_cudagraph_manager))
            if not hasattr(self, "_p13_config"):
                self._p13_config = resolved(runner)
            row["moe"] = self._p13_config
        except OPTIONAL as exc:
            row["moe"] = dict(gap=type(exc).__name__)
        return row

    def w_load_start(self):
        probe = self._p13_probe = LoadProbe()
        try:
            probe.install(self.model_runner)
        except OPTIONAL as exc:
            probe.stack.close()
            probe.gaps.append(type(exc).__name__)
        return self.rank

    def w_load_end(self):
        probe = self._p13_probe
        del self._p13_probe
        try:
            result = probe.finish()
            config = self.model_runner.vllm_config.compilation_config
            order = getattr(config, "static_all_moe_layers", None)
            return dict(rank=self.rank, expected_calls=len(order) if order else None, **result)
        except OPTIONAL as exc:
            return dict(rank=self.rank, layers=[], gaps=[type(exc).__name__])
