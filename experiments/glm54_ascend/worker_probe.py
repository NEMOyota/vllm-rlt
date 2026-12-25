"""Read native worker metadata at teardown. No forward hook or extra collective."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ANCHORS = (26, 30, 34, 38, 42, 46, 50)


def kind(obj: Any) -> str:
    return f"{type(obj).__module__}.{type(obj).__name__}"


def cache_layout(groups: list[Any]) -> list[dict]:
    """Reduce MRv2's per-layer specs without exporting names or block addresses."""
    layout = []
    for group in groups:
        specs = group.kv_cache_specs.values()
        windows = [s for s in specs if type(s).__name__ == "Glm54WindowCacheSpec"]
        layout.append(
            {
                "specs": dict(Counter(type(s).__name__ for s in specs)),
                "block_sizes": sorted({s.block_size for s in specs}),
                "window_sizes": sorted({s.sliding_window for s in windows}),
                "window_sources": sorted(
                    {s.source_layer_index for s in windows if s.source_layer_index is not None}
                ),
            }
        )
    return layout


def describe(worker: Any, result: dict[str, Any]) -> None:
    runner = worker.model_runner
    outer = runner.get_model()
    lm = getattr(outer, "language_model", outer)
    model = lm.model
    config = worker.vllm_config
    cache = runner.kv_cache_config
    compilation = config.compilation_config
    result.update(
        worker=kind(worker),
        runner=kind(runner),
        model_state=kind(runner.model_state),
        outer=kind(outer),
        lm=kind(lm),
        backbone=kind(model),
        rlt_imported="vllm_rlt" in sys.modules,
        eager=config.model_config.enforce_eager,
        quantization=config.model_config.quantization,
        dtype=str(config.model_config.dtype),
        expert_parallel=config.parallel_config.enable_expert_parallel,
        async_scheduling=config.scheduler_config.async_scheduling,
        chunked_prefill=config.scheduler_config.enable_chunked_prefill,
        prefix_caching=config.cache_config.enable_prefix_caching,
        kv_dtype=config.cache_config.cache_dtype,
        kv_blocks=cache.num_blocks,
        kv_groups=len(cache.kv_cache_groups),
        kv_layout=cache_layout(cache.kv_cache_groups),
        utilization=config.cache_config.gpu_memory_utilization,
        batch_budget=config.scheduler_config.max_num_batched_tokens,
        async_depth=config.scheduler_config.async_scheduling_depth,
        disable_hma=config.scheduler_config.disable_hybrid_kv_cache_manager,
        fast_moe_cold_start=getattr(compilation, "fast_moe_cold_start", None),
        moe_entries=len(compilation.static_all_moe_layers),
    )
    layout = model.loop_layout
    result.update(
        boundaries=[
            layout.start,
            layout.first_loop_end,
            layout.coda_start,
            layout.effective_layers,
        ],
        gates=[kind(g) for g in model.damp_gates],
        indexers=model.config.index_topk_pattern,
    )
    impls = model.attention_impls
    result.update(
        first=kind(impls[26]),
        later=kind(impls[54]),
        rope_cleared=all(i.position_rope is None for i in impls),
        later_skip=all(i.skip_topk and not i.has_indexer for i in impls[54:82]),
        paired_sources=all(
            later._cache_ref()._source_ref().impl is first
            for first, later in zip(impls[26:54], impls[54:82], strict=True)
        ),
    )
    # Compare storage and exact views locally. Never persist addresses or tensor data.
    buffers = [i.topk_indices_buffer for i in impls]
    seen: set[int] = set()
    bad = []
    for anchor in ANCHORS:
        tensor = buffers[anchor]
        storage = tensor.untyped_storage().data_ptr()
        if storage in seen:
            bad.append(anchor)
        seen.add(storage)
        for offset in (0, 28):
            for slot in range(anchor + offset, anchor + offset + 4):
                other = buffers[slot]
                if (
                    other.data_ptr() != tensor.data_ptr()
                    or other.stride() != tensor.stride()
                    or other.dtype != tensor.dtype
                    or other.shape != tensor.shape
                    or other.device != tensor.device
                ):
                    bad.append(slot)
    result.update(
        anchor_writers=[
            a
            for a in ANCHORS
            if impls[a].has_indexer and not impls[a].skip_topk and impls[a].use_index_cache
        ],
        distinct_storage=len(seen),
        bad_alias_slots=sorted(set(bad)),
        anchor_tensors=sorted(
            {
                f"{tuple(buffers[a].shape)} {buffers[a].dtype} {buffers[a].device.type}"
                for a in ANCHORS
            }
        ),
    )


class NativeSnapshot:
    """vLLM calls this optional extension just before native worker.shutdown()."""

    def destroy_worker_extension(self: Any) -> None:
        # vLLM passes the worker, not an instance constructed by this script.
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group

        result: dict[str, Any] = {"rank": self.rank}
        try:
            result["tp_ep_dp"] = [
                g().world_size for g in (get_tp_group, get_ep_group, get_dp_group)
            ]
            describe(self, result)
        except Exception as exc:
            result["probe_error"] = type(exc).__name__
            if exc.__traceback__:
                import traceback

                result["probe_line"] = traceback.extract_tb(exc.__traceback__)[-1].lineno
        path = Path(os.environ["GLM54_ROUND0_RUN"]) / f"rank-{self.rank}.json"
        path.write_text(json.dumps(result))


def summarize_workers(run: Path) -> dict[str, Any]:
    groups: dict[str, list[int]] = {}
    missing = []
    for rank in range(8):
        try:
            record = json.loads((run / f"rank-{rank}.json").read_bytes())
            if record.pop("rank") != rank:
                raise ValueError("rank mismatch")
            key = json.dumps(record, sort_keys=True)
            groups.setdefault(key, []).append(rank)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            missing.append(rank)
    return {
        "missing": missing,
        "groups": [{"ranks": ranks, **json.loads(k)} for k, ranks in groups.items()],
    }
