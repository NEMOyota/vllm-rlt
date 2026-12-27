"""Small read-only RPC for inventory and between-wave counters."""

from __future__ import annotations

import sys
from pathlib import Path


class PerformanceWorker:
    def w_snapshot(self):
        import torch
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        runner = self.model_runner
        outer = runner.get_model()
        model = getattr(outer, "language_model", outer).model
        config = self.vllm_config
        sched = config.scheduler_config
        cache = runner.kv_cache_config
        tokens, _ = get_kv_cache_capacity(config, cache)
        manager = getattr(runner, "_loop_cudagraph_manager", None)
        mode = config.compilation_config.cudagraph_mode.name
        proof = None
        if manager is not None:
            product = Path(__file__).resolve().parents[3] / "repo" / "vllm_rlt"
            for key in (
                "vllm_rlt",
                "vllm_rlt.worker.npu_worker",
                "vllm_rlt.worker.npu_graph",
                "vllm_rlt.worker.npu_model_runner",
                "vllm_rlt.models.glm_loop.npu_model",
                "vllm_rlt.models.glm_loop.npu_model_state",
                "vllm_rlt.models.glm_loop.state",
            ):
                mod = sys.modules.get(key)
                if mod is None or not Path(mod.__file__).resolve().is_relative_to(product):
                    raise RuntimeError(f"rank{self.rank}_wrong_source_{key}")

            def graph_mode(owner):
                comp = getattr(owner, "compilation_config", None)
                return getattr(getattr(comp, "cudagraph_mode", None), "name", None)

            dispatch = [graph_mode(c) for c in (self, config, runner, runner.vllm_config)]
            mode = manager.mode.name
            proof = dict(
                source=str(product),
                worker=type(self).__name__,
                state=type(runner.model_state).__name__,
                dispatch=dispatch,
                graph_config=graph_mode(manager.config),
                model_mode=graph_mode(getattr(model, "vllm_config", None)),
                graphs=len(manager.stage_graphs),
            )
            sizes = list(manager.full_decode_sizes)
            counts = {}
            for (op, depth, _), entry in manager.stage_graphs.items():
                key = f"core{depth}" if op.value == "core" else op.value
                replays = getattr(entry, "replays", None)
                if type(replays) is not int or replays < 0:
                    counts = None
                    break
                counts[key] = counts.get(key, 0) + replays
        else:
            sizes = runner.cudagraph_manager.captured_token_counts()
            counts = None
        return dict(
            rank=self.rank,
            topology=[g().world_size for g in (get_tp_group, get_ep_group, get_dp_group)],
            runner=type(runner).__name__,
            backbone=type(model).__module__ + "." + type(model).__name__,
            rlt="vllm_rlt" in sys.modules,
            mode=mode,
            backend_evidence=proof,
            sizes=sorted(sizes),
            replays=counts,
            async_scheduling=sched.async_scheduling,
            async_depth=sched.async_scheduling_depth,
            max_len=config.model_config.max_model_len,
            max_seqs=sched.max_num_seqs,
            budget=sched.max_num_batched_tokens,
            chunked=sched.enable_chunked_prefill,
            prefix=config.cache_config.enable_prefix_caching,
            kv_blocks=cache.num_blocks,
            kv_tokens=tokens,
            kv_dtype=config.cache_config.cache_dtype,
            utilization=config.cache_config.gpu_memory_utilization,
            override=config.cache_config.num_gpu_blocks_override,
            fixed_bytes=getattr(config.cache_config, "kv_cache_memory_bytes", None),
            quantization=config.model_config.quantization,
            dtype=str(config.model_config.dtype),
            attention=sorted({g.backend.__name__ for groups in runner.attn_groups for g in groups}),
            peak_mib=int(torch.npu.max_memory_allocated() // 2**20),
        )
