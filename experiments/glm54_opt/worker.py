"""Private between-point RPCs. Keep individual rank inventories on the host."""

from __future__ import annotations

from collections import Counter


def _span_hook(hist, chunks):
    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.worker.loop_execution import loop_execution

    def count(model, args):
        step = loop_execution.get()
        if step is None:
            return
        if chunks and step.op is LoopOp.PRELUDE:
            hist.update(str(s.token_count) for s in step.ordered_spans if s.prefill)
        if not chunks and step.op is LoopOp.CODA:
            hist.update(str(s.depth) for s in step.ordered_spans)

    return count


class OptWorker:
    def opt_snapshot(self, topic):
        import torch
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        runner = self.model_runner
        outer = runner.get_model()
        model = getattr(outer, "language_model", outer).model
        config = self.vllm_config
        cache = runner.kv_cache_config
        tokens, _ = get_kv_cache_capacity(config, cache)
        mgr = runner._loop_cudagraph_manager
        report = dict(
            rank=self.rank,
            topology=[g().world_size for g in (get_tp_group, get_ep_group, get_dp_group)],
            runner=type(runner).__name__,
            backbone=type(model).__name__,
            async_scheduling=config.scheduler_config.async_scheduling,
            mode=config.compilation_config.cudagraph_mode.name,
            sizes=list(mgr.full_decode_sizes),
            kv_blocks=cache.num_blocks,
            kv_tokens=tokens,
            kv_dtype=config.cache_config.cache_dtype,
            utilization=config.cache_config.gpu_memory_utilization,
            prefix=config.cache_config.enable_prefix_caching,
            peak_mib=int(torch.npu.max_memory_allocated() // 2**20),
        )
        if hasattr(mgr, "stage_replay_stats"):
            report["decode"] = mgr.stage_replay_stats()
        if topic == "prepared":
            b = runner._loop_input_builder
            report["prepared"] = {
                k: getattr(b, "prepared_" + k) for k in ("hits", "promotions", "builds")
            }
        if topic in ("prefill", "continuation"):
            report["prefill"] = mgr.stage_replay_stats(prefill=True)
        if topic == "continuation":
            report["continuation"] = mgr.stage_replay_stats(prefill=True, start=2048)
        if topic == "decode":
            report["plan"] = mgr.decode_bucket_report()
        if topic == "moe":
            report["overlap"] = model.moe_overlap_report()
        if topic == "kv":
            report["kv_budget"] = self.kv_budget_report()
        if topic in ("chunk", "draft", "depth"):
            chunks = topic == "chunk"
            if not hasattr(self, "_opt_spans"):
                self._opt_spans = Counter()
                model.register_forward_pre_hook(_span_hook(self._opt_spans, chunks))
            report["chunk_histogram" if chunks else "coda_depths"] = dict(self._opt_spans)
        return report
