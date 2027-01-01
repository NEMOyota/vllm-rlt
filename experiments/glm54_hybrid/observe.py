"""Off-path evidence from actual workers. No product imports on the native path."""

from __future__ import annotations

import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from .engine import DP, SIZES, STAGES, TP
from .node import ROOT, save


def groups():
    from vllm.distributed import get_dp_group, get_ep_group, get_tp_group

    return get_tp_group(), get_dp_group(), get_ep_group()


def counts(manager):
    values = {s: [0, 0, 0, 0] for s in STAGES}
    for (op, depth, size), entry in manager.stage_graphs.items():
        name = f"core{depth}" if op.value == "core" else op.value
        row = values[name]
        row[0] += entry.replays
        row[1] += entry.dummy_replays
        row[2] += entry.live_rows
        row[3] += size * entry.replays - entry.live_rows
    return values


class Worker:
    """Worker extension shared by both implementations, installed through EngineArgs."""

    def p18_inventory(self):
        import torch
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        runner = self.model_runner
        cfg = self.vllm_config
        tp, dp, ep = groups()
        sched = cfg.scheduler_config
        cache = runner.kv_cache_config
        tokens, _ = get_kv_cache_capacity(cfg, cache)
        outer = runner.get_model()
        model = getattr(outer, "language_model", outer).model
        manager = getattr(runner, "_loop_cudagraph_manager", None)
        source = Path(sys.modules[type(model).__module__].__file__).resolve()
        if manager is not None:
            sizes = sorted(manager.full_decode_sizes)
            mode = manager.mode.name
        else:
            captured = getattr(
                getattr(runner, "cudagraph_manager", None), "captured_token_counts", None
            )
            sizes = sorted(captured()) if callable(captured) else None
            mode = cfg.compilation_config.cudagraph_mode.name

        return dict(
            rank=ep.rank_in_group,
            dp=dp.rank_in_group,
            tp=tp.rank_in_group,
            topology=[tp.world_size, dp.world_size, ep.world_size],
            node=int(os.environ["PR3_NODE"]),
            worker=type(self).__name__,
            runner=type(runner).__name__,
            backbone=type(model).__name__,
            state=type(runner.model_state).__name__,
            loop_source=source.is_relative_to(ROOT / "vllm_rlt"),
            proxy=type(runner.cudagraph_manager).__name__,
            mode=mode,
            sizes=sizes,
            graphs=len(manager.stage_graphs) if manager is not None else None,
            prefill_graphs=(
                len(manager.prefill_graphs) + len(manager.piecewise_graphs)
                if manager is not None
                else None
            ),
            async_scheduling=sched.async_scheduling,
            max_len=cfg.model_config.max_model_len,
            max_seqs=sched.max_num_seqs,
            chunk=sched.max_num_batched_tokens,
            kv_blocks=cache.num_blocks,
            kv_tokens=tokens,
            kv_dtype=cfg.cache_config.cache_dtype,
            utilization=cfg.cache_config.gpu_memory_utilization,
            automatic=cfg.cache_config.num_gpu_blocks_override is None
            and getattr(cfg.cache_config, "kv_cache_memory_bytes", None) is None,
            peak_mib=int(torch.npu.max_memory_allocated() // 2**20),
            reserved_mib=int(torch.npu.max_memory_reserved() // 2**20),
            states=len(runner._loop_states) if manager is not None else None,
            counts=counts(manager) if manager is not None else None,
        )

    def p18_arm(self, kind):
        rank = groups()[-1].rank_in_group
        if getattr(self, "_p18_window", None) is not None:
            raise RuntimeError("overlapping probes")
        window = Window(rank, kind)
        try:
            window.install(self.model_runner)
        except Exception as exc:
            window.patches.close()
            window.gaps.append("install_" + type(exc).__name__)
        self._p18_window = window
        return rank

    def p18_finish(self):
        window, self._p18_window = self._p18_window, None
        return window.finish()


class Window:
    """Observe completed physical calls, including graph and idle DP calls.

    A model pre-hook alone misses direct forward invocations. The runner exposes
    the final synchronized graph mode even when the model does not enter Python.
    """

    def __init__(self, rank, kind):
        self.rank, self.kind = rank, kind
        self.patches = ExitStack()
        self.calls = []
        self.gaps = []
        self.profile = None
        self.experts = None

    def install(self, runner):
        from vllm_rlt.worker.loop_execution import loop_execution

        execute = runner._execute_loop_group
        dummy = runner.execute_dp_dummy_batch

        def real(step, *args, **kwargs):
            return self.invoke(step, execute, step, *args, **kwargs)

        def idle(op, *, run_dummy):
            def run():
                return self.invoke(loop_execution.get(), run_dummy)

            return dummy(op, run_dummy=run)

        self.patches.enter_context(patch.object(runner, "_execute_loop_group", real))
        self.patches.enter_context(patch.object(runner, "execute_dp_dummy_batch", idle))
        if self.kind == "experts":
            from .traces import ExpertSample

            self.experts = ExpertSample(runner, self.patches, self.rank)
        elif self.kind != "tail":
            from .traces import Trace

            self.profile = Trace(self.rank, self.kind, self.gaps)

    def invoke(self, step, execute, *args, **kwargs):
        serial = len(self.calls)
        if self.profile:
            self.profile.before(serial, step)
        if self.experts:
            self.experts.begin(step, serial)
        result = execute(*args, **kwargs)
        if self.profile:
            self.profile.after(serial)
        if self.experts:
            self.experts.active = None
        spans = step.ordered_spans or step.spans
        # No request IDs or tensor values in the trace.
        self.calls.append(
            dict(
                op=step.op.value,
                depth=spans[0].depth if spans else None,
                idle=step.is_dp_dummy,
                mode=getattr(step.cudagraph_mode_override, "name", None),
                width=step.num_tokens_after_padding,
                spans=[[s.token_start, s.token_count, s.prefill] for s in spans],
            )
        )
        return result

    def finish(self):
        self.patches.close()
        result = dict(rank=self.rank, gaps=self.gaps, calls=self.calls)
        if self.profile:
            result["trace"] = self.profile.finish()
        if self.experts:
            try:
                result["experts"] = self.experts.report()
            except Exception as exc:
                self.gaps.append("experts_" + type(exc).__name__)
        return result


def check_tail(rows, chunk):
    """Match Prelude by ordinal, including dummies. A different split is not a graph error."""
    lanes = {}
    issues = []
    seen = []
    tails = []
    aligned = []
    for row in sorted(rows, key=lambda r: r["rank"]):
        rank = row["rank"]
        dp = rank // TP
        steps = [[c["mode"], c["idle"], c["spans"]] for c in row["calls"] if c["op"] == "prelude"]
        if steps != lanes.setdefault(dp, steps) or row["gaps"]:
            issues.append(f"trace_gap_{rank}")
        if any(s for _, _, s in steps):
            seen.append(rank)
        if dp != 1:
            continue
        end = 0
        for i, (mode, _, spans) in enumerate(steps):
            for start, n, prefill in spans:
                if not prefill:
                    continue
                if start != end:
                    issues.append(f"discontinuous_{rank}")
                end = start + n
                if [start, n] == [chunk, 1]:
                    tails.append(rank)
                    peer = lanes.get(0, [])
                    if mode == "NONE" and i < len(peer) and peer[i][0] == "NONE":
                        aligned.append(rank)
        if end != chunk + 1:
            issues.append(f"missing_prefill_{rank}")
    expected = list(range(TP, TP * DP))
    if seen != list(range(TP * DP)):
        issues.append("observer_missing")
    if tails != expected:
        issues.append("tail_shape_unverified")
    elif aligned != expected or len(lanes.get(0, [])) != len(lanes[1]):
        issues.append("peer_eager_unverified")
    if any("discontinuous_" in issue for issue in issues):
        issues.append("invalid_prefill_coverage")
    return dict(
        observer_ranks=seen, tail_ranks=tails, aligned=aligned, preludes=lanes, issues=issues
    )


def validate(rows, arm, node, config):
    replicas = config["data_parallel_size"]
    size = TP * replicas
    if sorted(r["rank"] for r in rows) != list(range(size)):
        raise RuntimeError("incomplete worker set")
    expected = dict(
        topology=[TP, replicas, size],
        async_scheduling=True,
        automatic=True,
        max_len=config["max_model_len"],
        max_seqs=config["max_num_seqs"],
        chunk=config["max_num_batched_tokens"],
        kv_dtype="int8",
        utilization=0.96,
        loop_source=arm != "N",
    )
    if arm != "N":
        expected.update(
            backbone="LoopGlmModel",
            worker="LoopNPUWorker",
            runner="LoopNPUModelRunner",
            state="LoopGlmAscendModelState",
            graphs=len(SIZES) * len(STAGES),
            prefill_graphs=0,
        )
    else:
        expected.update(backbone="Glm54Model", runner="NPUModelRunner")
    issues = set()
    for r in rows:
        if (r["dp"], r["tp"]) != divmod(r["rank"], TP) or r["node"] != (
            node if arm == "B" else r["dp"]
        ):
            raise RuntimeError("unexpected worker placement")
        if r["kv_blocks"] <= 0 or r["kv_tokens"] <= 0:
            raise RuntimeError("empty KV pool")
        bad = [k for k, v in expected.items() if r[k] != v]
        if bad:
            raise RuntimeError(f"rank {r['rank']} unexpected settings {bad}")
        if arm == "C" and r["proxy"] != "LoopDPCudaGraphProxy":
            raise RuntimeError("missing DP proxy")
        if r["mode"] != "FULL_DECODE_ONLY" or r["sizes"] != list(SIZES):
            issues.add("graph_configuration")
    return sorted(issues)


def replay(before, after):
    """One lane per DP, cross-checked across TP. Counts never multiply by TP."""
    lanes = {}
    issues = []
    for a, b in zip(before, after, strict=True):
        if (a["rank"], a["tp"], a["dp"]) != (b["rank"], b["tp"], b["dp"]):
            raise RuntimeError("rank mapping changed")
        if a["counts"] is None:
            continue
        delta = [
            [v - u for u, v in zip(a["counts"][s], b["counts"][s], strict=True)] for s in STAGES
        ]
        if delta != lanes.setdefault(b["dp"], delta) or any(n < 0 for row in delta for n in row):
            issues.append(f"counter_mismatch_{b['rank']}")
    # Core depth can differ, but physical collective calls must line up.
    if len({(p[0], c0[0] + c1[0], z[0]) for p, c0, c1, z in lanes.values()}) > 1:
        issues.append("ep_graph_disagreement")
    return list(lanes.values()), issues


async def rpc(engine, method, *args):
    replies = await engine.engine_core.call_utility_all_async(
        "collective_rpc", method, 240, args, {}
    )
    return sorted(
        (r for part in replies for r in part), key=lambda r: r["rank"] if isinstance(r, dict) else r
    )


async def observe(engine, label, task):
    ranks = await rpc(engine, "p18_arm", label)
    if ranks != list(range(TP * DP)):
        raise RuntimeError("missing observation ranks")
    try:
        await task()
    finally:
        rows = await rpc(engine, "p18_finish")
        save(f"{label}-workers.json", rows)
    return rows
