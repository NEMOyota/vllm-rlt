"""Bounded off-clock traces and a separate eager router observation.

No collectives are introduced by these observers. All ranks key on physical
calls, including dummy joins, not on a particular replica seeing a live request.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from unittest.mock import patch

from .engine import CHUNK, DP, STAGES, TP
from .node import save
from .workload import digest


class Trace:
    def __init__(self, rank, kind, gaps):
        self.rank = rank
        self.kind = kind
        self.gaps = gaps
        self.first, self.limit = {"decode": (8, 4), "overlap": (12, 20)}[kind]
        self.session = self.marker = None
        self.serials = []

    def before(self, i, step):
        if i == self.first:
            try:
                import torch
                import torch_npu.profiler as npu

                folder = Path.cwd() / "traces" / f"{self.kind}_r{self.rank}"
                folder.mkdir(parents=True, exist_ok=False)
                torch.npu.synchronize()
                self.session = npu.profile(
                    activities=[npu.ProfilerActivity.CPU, npu.ProfilerActivity.NPU],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                    on_trace_ready=npu.tensorboard_trace_handler(
                        str(folder), worker_name=f"r{self.rank}", analyse_flag=False
                    ),
                    experimental_config=npu._ExperimentalConfig(
                        profiler_level=npu.ProfilerLevel.Level1,
                        aic_metrics=npu.AiCMetrics.PipeUtilization,
                        export_type=npu.ExportType.Text,
                        data_simplification=False,
                    ),
                )
                self.session.start()
            except Exception as exc:
                self.gaps.append("start_" + type(exc).__name__)
                self.stop()
        if self.session is not None:
            self.serials.append(i)
            try:
                from torch.profiler import record_function

                self.marker = record_function(f"p18/{i}/{step.op.value}")
                self.marker.__enter__()
            except Exception as exc:
                self.marker = None
                self.gaps.append("marker_" + type(exc).__name__)

    def after(self, i):
        if self.marker is not None:
            try:
                self.marker.__exit__(None, None, None)
            except Exception as exc:
                self.gaps.append("marker_" + type(exc).__name__)
            self.marker = None
        if i + 1 == self.first + self.limit:
            self.stop()

    def stop(self):
        active, self.session = self.session, None
        if active is not None:
            try:
                import torch

                try:
                    torch.npu.synchronize()
                finally:
                    active.stop()
            except Exception as exc:
                self.gaps.append("stop_" + type(exc).__name__)

    def finish(self):
        self.stop()
        if not self.serials:
            self.gaps.append("empty_window")
        return self.serials


class ExpertSample:
    """Collect small global-ID histograms during an extra prefill only.

    Identical vectors on all ranks and a complete disjoint expert partition are
    required before turning ID counts into projected owner loads.
    """

    def __init__(self, runner, stack, rank):
        self.rank = rank
        self.rows = []
        self.active = None
        self.seen = set()
        self.missing = set()
        for name, module in runner.get_model().named_modules():
            if getattr(module, "ascend_expert_map", None) is None:
                continue
            method = getattr(module, "quant_method", None)
            apply = getattr(method, "apply", None)
            if callable(apply) and id(method) not in self.seen:
                self.seen.add(id(method))
                stack.enter_context(patch.object(method, "apply", self.wrap(apply, name)))

    def begin(self, step, serial):
        self.active = (serial, step.op.value) if any(s.prefill for s in step.spans) else None

    def wrap(self, apply, name):
        def observed(*args, **kwargs):
            if self.active is not None:
                try:
                    mapping = kwargs["layer"].ascend_expert_map
                    ids = kwargs["topk_ids"].detach().clone()
                    try:
                        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

                        route = _EXTRA_CTX.moe_comm_type.name
                    except Exception:
                        route = None
                    self.rows.append((*self.active, name, route, mapping, ids))
                except (AttributeError, TypeError, KeyError) as exc:
                    self.missing.add(type(exc).__name__)
            return apply(*args, **kwargs)

        return observed

    def report(self):
        layers = []
        methods = Counter()
        owner_sets = {}
        for serial, op, name, route, mapping, tensor in self.rows:
            owner = mapping.detach().cpu().flatten()
            ids = tensor.cpu().long().flatten()
            if not ids.numel() or ids.min() < 0 or ids.max() >= len(owner):
                self.missing.add("ids")
                continue
            bins = ids.bincount(minlength=len(owner)).tolist()
            owned = (owner >= 0).nonzero().flatten().tolist()
            owner_sets[digest(owned)] = owned
            methods[route or "unknown"] += 1
            layers.append(
                dict(
                    call=serial,
                    op=op,
                    module=name,
                    bins=bins,
                    route=route,
                    assigned=sum(bins[i] for i in owned),
                )
            )
        save(f"experts-r{self.rank}.json", dict(layers=layers, owner_sets=owner_sets))
        return dict(
            count=len(layers),
            rejected=sorted(self.missing),
            routes=dict(methods),
            owners=next(iter(owner_sets.values())) if len(owner_sets) == 1 else [],
            choices=digest([(r["call"], r["module"], r["bins"]) for r in layers]),
            experts=len(layers[0]["bins"]) if layers else 0,
            assigned=sum(r["assigned"] for r in layers),
        )


def summarize_window(kind, rows):
    gaps = {str(r["rank"]): r["gaps"] for r in rows if r["gaps"]}
    result = dict(gaps=gaps, ranks=len(rows))
    complete = not gaps and len(rows) == TP * DP
    if kind == "experts":
        samples = [r.get("experts", {}) for r in rows]
        if all(s.get("count") for s in samples):
            owner_ids = sorted(i for s in samples for i in s["owners"])
            complete = (
                complete
                and owner_ids == list(range(samples[0]["experts"]))
                and len({s["choices"] for s in samples}) == 1
                and not any(s["rejected"] for s in samples)
            )
            result.update(
                layers_per_rank=[s["count"] for s in samples],
                paths=samples[0]["routes"],
                owner_load=[s["assigned"] for s in samples] if complete else None,
            )
        else:
            complete = False
    else:
        calls = [[r["calls"][i] for i in r.get("trace", [])] for r in rows]
        steps = [[s["op"] for s in c] for c in calls]
        aligned = bool(steps and steps[0] and all(s == steps[0] for s in steps))
        complete = complete and aligned
        if kind == "decode":
            target = all(
                len(c) == len(STAGES)
                and all(
                    not step["idle"]
                    and step["mode"] == "FULL"
                    and not any(p for _, _, p in step["spans"])
                    for step in c
                )
                for c in calls
            )
        else:
            target = bool(
                aligned
                and len(rows) == TP * DP
                and any(
                    all(any(p and n == CHUNK for _, n, p in c[i]["spans"]) for c in calls[TP:])
                    and all(any(not p for _, _, p in c[i]["spans"]) for c in calls[:TP])
                    for i in range(len(steps[0]))
                )
            )
        result.update(aligned=aligned, target_observed=target, groups=[len(c) for c in calls])
        complete = complete and target
    result["status"] = "CAPTURED" if complete else "REVIEW"
    return result
