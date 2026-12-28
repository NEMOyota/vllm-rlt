"""TP-stable selection and native MRv2 metadata for Ascend prefill graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_rlt.config import AscendPrefillBucket, LoopRuntimeConfig

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch

    from vllm_rlt.core.loop_types import LoopSpan


def capture_plan(
    config: Any, runner: Any
) -> tuple[tuple[AscendPrefillBucket, ...], tuple[int, ...]]:
    """Validate the opt-in layouts before the TP plan vote."""
    options = LoopRuntimeConfig.from_additional_config(getattr(config, "additional_config", None))
    buckets: tuple[AscendPrefillBucket, ...]
    if options.ascend_prefill_tokens is not None:
        buckets = (AscendPrefillBucket(options.ascend_prefill_tokens),)
    else:
        layouts = list(options.ascend_prefill_layouts)
        layouts.extend(AscendPrefillBucket(n) for n in options.ascend_prefill_buckets)
        buckets = tuple(sorted(layouts))
    for bucket in buckets:
        scheduler = config.scheduler_config
        if (
            bucket.max_query_len > runner.model_config.max_model_len
            or bucket.tokens > scheduler.max_num_batched_tokens
            or bucket.requests > scheduler.max_num_seqs
        ):
            raise ValueError(f"Ascend prefill {bucket} exceeds the model or batch limit")
        if bucket.decodes and not scheduler.enable_chunked_prefill:
            raise ValueError("Mixed Ascend buckets require chunked prefill")
    pages: tuple[int, ...] = ()
    if buckets and options.ascend_prefill_tokens is None:
        pages = tuple(sorted(set(runner.block_tables.block_sizes)))
        if not pages or pages[0] < 1:
            raise ValueError("Expected positive KV page sizes")
    return buckets, pages


def select_bucket(
    spans: tuple[LoopSpan, ...],
    buckets: tuple[AscendPrefillBucket, ...],
    pages: tuple[int, ...],
) -> AscendPrefillBucket | None:
    """Select from the common inventory using only the scheduler's spans.

    MRv2 sorts single-token decodes first, then fresh queries by ascending
    length. Only the longest query can absorb a causal padding suffix.
    """
    if not buckets or len({s.request_id for s in spans}) != len(spans):
        return None
    decodes = tokens = longest = 0
    for span in spans:
        tokens += span.token_count
        if span.prefill:
            if span.token_start or span.token_count < 2:
                return None
            longest = max(longest, span.token_count)
        elif span.token_count == 1 and span.token_start:
            decodes += 1
        else:
            return None
    if not longest:
        return None
    for bucket in buckets:
        if bucket.requests != len(spans) or bucket.decodes != decodes or bucket.tokens < tokens:
            continue
        padding = bucket.tokens - tokens
        # Follow the capacity policy in #293 for batched prompts. Keep the
        # established single-query behavior for short prompts (e.g. 25 -> 64).
        if bucket.requests > 1 and padding > tokens:
            break
        if not padding or (
            pages and all((longest - 1) // p == (longest + padding - 1) // p for p in pages)
        ):
            return bucket
        # A larger compatible bucket would cross the same page.
        break
    return None


def prepare_capture_layout(batch: AscendInputBatch, bucket: AscendPrefillBucket) -> None:
    """Turn Ascend's uniform decode dummy into a valid ragged TND batch."""
    from vllm_ascend.attention.attention_v1 import AscendAttentionState
    from vllm_ascend.ops.rotary_embedding import update_cos_sin

    d = bucket.decodes
    prompts = bucket.requests - d
    length, remainder = divmod(bucket.tokens - d, prompts)
    counts = batch.num_scheduled_tokens
    counts[:d] = 1
    counts[d:] = length
    if remainder:
        counts[-remainder:] += 1

    # Give each dummy decode a non-empty context. All writes use dummy slots.
    batch.num_computed_tokens_np[:d] = 1
    batch.prefill_len_np[:] = counts
    batch.num_computed_prefill_tokens_np[:d] = 1
    batch.is_prefilling_np[:] = True
    batch.is_prefilling_np[:d] = False
    batch.has_prefill = True
    batch.decode_graph_eligible = False
    batch.attn_state = (
        AscendAttentionState.ChunkedPrefill if d else AscendAttentionState.PrefillNoCache
    )
    offsets = batch.query_start_loc_np
    np.cumsum(counts, out=offsets[1:])
    batch.query_start_loc.copy_(torch.from_numpy(offsets))
    lens = batch.seq_lens_cpu_upper_bound
    lens.copy_(torch.from_numpy(counts))
    if d:
        lens[:d] += 1
    batch.seq_lens_np[: bucket.requests] = lens.numpy()
    batch.seq_lens.copy_(lens)
    positions = np.arange(bucket.tokens, dtype=np.int64) - np.repeat(offsets[:-1], counts)
    positions[:d] = 1
    batch.positions.copy_(torch.from_numpy(positions))
    update_cos_sin(batch.positions)


@dataclass(frozen=True, slots=True)
class PrefillBinding:
    """A captured group's scalar split and borrowed SFA/indexer buffers."""

    layer: str
    decodes: int
    buffers: tuple[tuple[str, torch.Tensor], ...]

    def check(self, metadata: dict[str, Any], tokens: int) -> None:
        item = metadata[self.layer]
        if item.num_actual_tokens != tokens or item.num_decode_tokens != self.decodes:
            raise RuntimeError(f"Ascend prefill split changed for {self.layer}")
        for name, captured in self.buffers:
            current = getattr(item, name, None)
            if (
                current is None
                or current.data_ptr() != captured.data_ptr()
                or current.shape != captured.shape
                or current.stride() != captured.stride()
                or current.dtype != captured.dtype
            ):
                raise RuntimeError(f"Incompatible prefill graph metadata for {self.layer}.{name}")


def capture_bindings(
    metadata: dict[str, Any], bucket: AscendPrefillBucket
) -> tuple[PrefillBinding, ...]:
    """Pin one binding per distinct builder, never one per decoder layer."""
    groups: set[int] = set()
    bindings = []
    for layer, item in metadata.items():
        if id(item) in groups:
            continue
        groups.add(id(item))
        # On a single TP group the int8 indexer can leave its optional decode
        # counter at zero. SFA always splits the live query offsets.
        allowed = (
            (bucket.decodes, 0) if hasattr(item, "actual_seq_lengths_query") else (bucket.decodes,)
        )
        if item.num_actual_tokens != bucket.tokens or item.num_decode_tokens not in allowed:
            raise ValueError(f"Unexpected Ascend prefill split for {layer}")
        names = (
            "block_table",
            "slot_mapping",
            "cache_scatter_indices",
            "query_start_loc",
            "cum_query_lens",
            "seq_lens",
            "positions",
        )
        buffers = tuple(
            (name, tensor) for name in names if (tensor := getattr(item, name, None)) is not None
        )
        bindings.append(PrefillBinding(layer, item.num_decode_tokens, buffers))
    return tuple(bindings)
