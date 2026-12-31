"""Compile representative specializations of Inkling's BF16 Triton attention path.

Only the vLLM JIT registry uses these providers. The native launchers, graph
inventory and all model inputs are unchanged.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from types import FunctionType
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
    triton_warmup_inputs,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    triton_scalar_specialization_rep as _rep,
)
from vllm.models.inkling.nvidia.ops.sconv import _seq_metadata_kernel, sconv_seq_metadata
from vllm.models.inkling2.nvidia.ops import attention, attention_sm90
from vllm.models.inkling2.nvidia.ops.attention import (
    _FA4_BLOCK_N,
    _VERIFY_BLOCK_M,
    _gate_sink_kernel,
    _rel_decode_combine_kernel,
    plan_decode_attention,
)
from vllm.models.inkling2.nvidia.ops.attention_sm90 import (
    _block_m,
    _rel_attention_kernel,
)
from vllm.triton_utils import triton

from vllm_rlt.models.inkling2.kv_cache_view import get_pass_cache_owners
from vllm_rlt.worker.cuda_graph import GRAPH_COPY_TILE, copy_graph_inputs
from vllm_rlt.worker.graph_utils import get_padded_size

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer, Inkling2LoopModel

    from vllm_rlt.worker.model_runner import LoopModelRunner


@dataclass(frozen=True, order=True)
class _Layout:
    local: bool
    heads: int
    kv_heads: int
    dim: int
    extent: int
    page: int
    kv_strides: tuple[int, int, int]
    table_stride: int
    projection_stride: int

    @property
    def group(self) -> int:
        return self.heads // self.kv_heads

    def splits(self, requests: int, query: int) -> int:
        # Use the same device-dependent planner as Inkling2Attention._plan_decode.
        return plan_decode_attention(
            self.local, requests, query, self.heads, self.kv_heads, self.extent
        )


def max_decode_query(group: int) -> int:
    return _VERIFY_BLOCK_M // group


def _bucket(sizes: tuple[int, ...], live: int) -> int:
    return get_padded_size(sizes, live) or live


def _query_tiles(group: int) -> Iterator[tuple[int, int]]:
    """Use the native launcher's first query length for each decode tile."""
    previous = None
    for length in range(2, max_decode_query(group) + 1):
        tile = _block_m(length, group)
        if tile != previous:
            yield length, tile
            previous = tile


class _Launch:
    """Collect one native launch as registry inputs, without running its kernel."""

    def __init__(self, kernel: Any):
        self.kernel = kernel
        self.inputs: dict[str, Any] = {}

    def __getitem__(self, grid: tuple[int, ...]):
        def record(*args, **kwargs):
            inputs = triton_warmup_inputs(self.kernel, *args, grid=grid, **kwargs)
            self.inputs = {
                k: TritonWarmupTensor(v.dtype) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }

        return record


def _with_launches(launcher: Any, **bindings: Any) -> FunctionType:
    """Give the pinned Python launcher private kernel bindings for a meta-only call.

    These vLLM launchers inline the grid and compile options. Reuse that code
    without replacing any kernel in the model, Triton, or the vLLM module.
    """
    if bindings.keys() - launcher.__code__.co_names:
        raise ValueError(f"Unexpected vLLM launch bindings for {launcher.__name__}")
    fn = FunctionType(
        launcher.__code__,
        launcher.__globals__ | bindings,
        launcher.__name__,
        launcher.__defaults__,
        launcher.__closure__,
    )
    fn.__kwdefaults__ = launcher.__kwdefaults__
    return fn


def _meta(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.empty(shape, device="meta", dtype=dtype)


def _decode_launches(
    layout: _Layout, requests: int, query: int, live: int, rows: int, splits: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Let the installed attention and merge launchers choose their tiles and warps."""
    rel = _Launch(_rel_attention_kernel)
    merge = _Launch(_rel_decode_combine_kernel)
    launch = _with_launches(
        attention._decode_attention,
        rel_attention=_with_launches(attention_sm90.rel_attention, _rel_attention_kernel=rel),
        _rel_decode_combine_kernel=merge,
    )
    h, d = layout.heads, layout.dim
    kv = torch.empty_strided(
        (2, layout.page, layout.kv_heads, d),
        (*layout.kv_strides, 1),
        dtype=torch.bfloat16,
        device="meta",
    )
    projection = _meta(rows, layout.projection_stride)
    launch(
        _meta(rows, h, d),
        kv,
        kv,
        _meta(rows, h * d),
        (
            _meta(rows + _FA4_BLOCK_N, h, layout.extent + 2 * _FA4_BLOCK_N),
            projection[:, : h * d],
            projection[:, :h],
        ),
        _meta(requests, layout.table_stride, dtype=torch.int32),
        _meta(requests, dtype=torch.int32),
        _meta(requests + 1, dtype=torch.int32),
        query,
        live,
        d**-0.5,
        layout.extent if layout.local else 0,
        splits,
    )
    return rel.inputs, merge.inputs


def _attention_cases(
    *,
    layout: _Layout,
    max_reqs: int,
    max_tokens: int,
    prefill_sizes: tuple[int, ...],
    captures: tuple[tuple[int, int], ...],
) -> Iterator[dict[str, Any]]:
    # Probe short multi-token queries at native tile and split boundaries.
    # Exact one-token decode remains the graph manager's responsibility.
    group = layout.group
    # num_tokens has do_not_specialize_on_alignment. A captured short
    # prefill covers the same tile/split class across physical widths.
    seen = set()
    for n, rows in captures:
        query = triton.cdiv(rows, n)
        splits = layout.splits(n, query)
        if splits and rows > 1:
            seen.add((_block_m(query, group), _rep(splits)))
    for length, tile in _query_tiles(group):
        for requests in range(1, min(max_reqs, max_tokens - length + 1) + 1):
            splits = layout.splits(requests, length)
            if splits == 0:
                break
            signature = (tile, _rep(splits))
            if signature in seen:
                if splits == 1:
                    break
                continue
            seen.add(signature)
            live = requests + length - 1
            rows = _bucket(prefill_sizes, live)
            yield _decode_launches(layout, requests, length, live, rows, splits)[0]
            if splits == 1:
                break


# The native merge switches to one complete head per CTA at 512 token-head pairs.
_WHOLE_HEAD = 512
# Triton specializes live and physical token counts independently at 16.
_ALIGNMENT = 16
_BF16_ROW_ALIGNMENT = _ALIGNMENT // torch.bfloat16.itemsize


def _aligned_tail(sizes: tuple[int, ...], max_tokens: int) -> int | None:
    # A small PIECEWISE decode fallback can absorb all the short probes.
    # Keep one unaligned live count for the next aligned prefill width.
    if not sizes or sizes[0] >= _ALIGNMENT:
        return None
    live = min(_ALIGNMENT - 1, max_tokens)
    return live if _bucket(sizes, live) % _ALIGNMENT == 0 else None


def _merge_shapes(
    layout: _Layout, max_reqs: int, max_tokens: int, prefill_sizes: tuple[int, ...]
) -> Iterator[tuple[int, int, int, int, int]]:
    """Yield (requests, max query, splits, live tokens, physical tokens) at planner transitions.

    A long mixed batch runs the leading decode subset without padding.
    Short queries can run the entire batch. Probe the next bucket and
    the first whole-head tile without crossing every request and bucket.
    """
    limit = max_decode_query(layout.group)
    whole = triton.cdiv(_WHOLE_HEAD, layout.heads)
    wide = next((size for size in prefill_sizes if size >= whole), 0)
    tail = _aligned_tail(prefill_sizes, max_tokens)
    previous = None
    for n in range(1, min(max_reqs, max_tokens) + 1):
        splits = layout.splits(n, 1)
        if splits <= 1:
            break
        if n > 1:
            yield n, 1, splits, n, n
        if n >= max_tokens:
            continue
        if n == 1 and prefill_sizes:
            yield n, 1, splits, n, _bucket(prefill_sizes, n)
        # The local planner distinguishes a two-token tail from a longer
        # query. Use the actual maximum query, not the batch mean.
        short, longer = layout.splits(n, 2), layout.splits(n, 3)
        if previous == (short, longer):
            continue
        previous = (short, longer)
        live = n + 1
        yield n, 2, short, live, _bucket(prefill_sizes, live)
        if tail is not None and live < tail <= n * limit:
            query = min(tail - n + 1, limit)
            yield n, query, layout.splits(n, query), tail, _bucket(prefill_sizes, tail)
        # A two-token query can land exactly on the alignment boundary.
        # Probe the other side even when the planner keeps the same split.
        if live < max_tokens and (longer != short or live % _ALIGNMENT == 0):
            yield n, 3, longer, live + 1, _bucket(prefill_sizes, live + 1)
        # A coarser fallback bucket may switch BLOCK_D without changing
        # any logical rows. These are compile representatives only.
        if live < wide:
            yield (n, 2, short, live, wide) if live % _ALIGNMENT else (n, 3, longer, live + 1, wide)

        # Spend an aligned probe on a split plateau or an aligned request
        # boundary. An isolated split already has an exact and a short tail.
        aligned = triton.cdiv(live, _ALIGNMENT) * _ALIGNMENT
        if aligned > min(n * limit, max_tokens):
            continue
        if n % _ALIGNMENT and (n == max_reqs or layout.splits(n + 1, 1) != splits):
            continue
        query = min(aligned - n + 1, limit)
        aligned_splits = layout.splits(n, query)
        yield n, query, aligned_splits, aligned, _bucket(prefill_sizes, aligned)
        if aligned <= wide and n + limit - 1 < whole:
            yield n, query, aligned_splits, aligned, wide


def _merge_key(layout: _Layout, splits: int, live: int, rows: int) -> tuple[int, ...]:
    return (
        layout.heads,
        layout.dim,
        _rep(layout.projection_stride),
        splits,
        rows * layout.heads >= _WHOLE_HEAD,
        _rep(live),
        _rep(rows),
    )


def _combine_cases(
    *,
    layouts: tuple[_Layout, ...],
    max_reqs: int,
    max_tokens: int,
    prefill_sizes: tuple[int, ...],
    captures: tuple[tuple[int, int], ...],
) -> Iterator[dict[str, Any]]:
    # The merge is shared across local and full layers. Seed all layouts
    # before visiting any mixed shapes, regardless of layer ordering.
    seen = {
        _merge_key(layout, layout.splits(n, triton.cdiv(rows, n)), rows, rows)
        for layout in layouts
        for n, rows in captures
    }
    for layout in layouts:
        for requests, query, splits, live, rows in _merge_shapes(
            layout, max_reqs, max_tokens, prefill_sizes
        ):
            if splits <= 1:
                continue
            signature = _merge_key(layout, splits, live, rows)
            if signature in seen:
                continue
            seen.add(signature)
            yield _decode_launches(layout, requests, query, live, rows, splits)[1]


def _metadata_cases(
    *, max_reqs: int, max_tokens: int, prefill_sizes: tuple[int, ...]
) -> Iterator[dict[str, Any]]:
    # Short Conv uses a separate search-depth argument. At n=2 its
    # value is exactly one, which produces a distinct Triton signature.
    record = _Launch(_seq_metadata_kernel)
    launch = _with_launches(sconv_seq_metadata, _seq_metadata_kernel=record)
    seen = set()
    tail = _aligned_tail(prefill_sizes, max_tokens)
    for requests in (1, 2, 3, _ALIGNMENT):
        if requests > max_reqs:
            continue
        # Cover padded single-token batches, aligned mixed tails and
        # the unpadded tail after one or an aligned number of requests.
        counts: tuple[int, ...] = (
            (requests, requests + 1) if requests in (1, _ALIGNMENT) else (requests, _ALIGNMENT)
        )
        if tail is not None and requests < tail:
            counts = (*counts, tail)
        for live in counts:
            if live > max_tokens:
                continue
            padded = _bucket(prefill_sizes, live)
            for rows in (live, padded) if live == requests + 1 else (padded,):
                if rows == live == requests:
                    continue
                depth = (requests - 1).bit_length()
                signature = (_rep(requests), _rep(live), _rep(rows), _rep(depth))
                if signature in seen:
                    continue
                seen.add(signature)
                idx = _meta(rows, dtype=torch.int32)
                launch(_meta(requests + 1, dtype=torch.int32), requests, live, idx, idx, rows)
                yield record.inputs


def _gate_cases(*, layouts: tuple[_Layout, ...], max_tokens: int) -> Iterator[dict[str, Any]]:
    # After the leading decode subset, the remaining prefill rows need
    # not be aligned. gate_sink reads a transposed fp32 LSE buffer.
    seen = set()
    for layout in layouts:
        rows = max_decode_query(layout.group) + 1
        signature = (layout.heads, layout.dim, _rep(rows), _rep(layout.projection_stride))
        if signature in seen or rows > max_tokens:
            continue
        seen.add(signature)
        record = _Launch(_gate_sink_kernel)
        launch = _with_launches(attention.gate_sink, _gate_sink_kernel=record)
        h, d = layout.heads, layout.dim
        projection = _meta(rows, layout.projection_stride)
        launch(
            _meta(rows, h, d, dtype=torch.float32),
            projection[:, : h * d],
            _meta(h, rows, dtype=torch.float32).T,
            projection[:, :h],
            _meta(rows, h * d),
        )
        yield record.inputs


def _copy_cases(*, hidden: int) -> Iterator[dict[str, Any]]:
    # The two-copy fast path repeats the first pair with zero length.
    fp = TritonWarmupTensor(torch.float32)
    bf = TritonWarmupTensor(torch.bfloat16)
    tile = GRAPH_COPY_TILE
    yield triton_warmup_inputs(
        copy_graph_inputs,
        fp,
        fp,
        bf,
        bf,
        fp,
        fp,
        hidden,
        hidden,
        0,
        tile,
        grid=(2 * triton.cdiv(hidden, tile),),
    )


_metadata = triton_kernel_dispatcher_with_warmup(warmup_inputs=_metadata_cases)(
    _seq_metadata_kernel
)
_gate = triton_kernel_dispatcher_with_warmup(warmup_inputs=_gate_cases)(_gate_sink_kernel)
_copy = triton_kernel_dispatcher_with_warmup(warmup_inputs=_copy_cases)(copy_graph_inputs)
_attention = triton_kernel_dispatcher_with_warmup(warmup_inputs=_attention_cases)(
    _rel_attention_kernel
)
_combine = triton_kernel_dispatcher_with_warmup(warmup_inputs=_combine_cases)(
    _rel_decode_combine_kernel
)


def _bound_layouts(runner: "LoopModelRunner") -> set[_Layout]:
    """Validate every bound owner before mutating the registry."""
    groups = runner.kv_cache_config.kv_cache_groups
    tables = runner.block_tables.input_block_tables
    if len(groups) != len(tables):
        return set()
    by_name = {
        name: table
        for group, table in zip(groups, tables, strict=True)
        for name in group.kv_cache_specs
    }
    layouts: set[_Layout] = set()
    model = cast("Inkling2LoopModel", runner.model.model)
    for index, layer in enumerate(model.layers):
        decoder = cast("Inkling2LoopDecoderLayer", layer)
        attn = decoder.attn
        passes = (
            runner.model_config.hf_text_config.num_loop_passes if index in model.loop_core else 1
        )
        heads, kv_heads, dim = attn.num_heads, attn.num_kv_heads, attn.head_dim
        extent = attn.rel_extent
        stride = sum(attn.split_sizes)
        query_stride = sum(attn.q_side_splits)
        # The launcher uses Q-only and fused projections. Their strides must
        # specialize alike. BF16 row alignment is in bytes, not elements.
        if (
            heads <= 0
            or kv_heads <= 0
            or heads % kv_heads
            or heads // kv_heads > 16
            or dim not in (64, 128)
            or extent <= 0
            or extent % _FA4_BLOCK_N
            or stride % _BF16_ROW_ALIGNMENT
            or query_stride % _BF16_ROW_ALIGNMENT
            or _rep(stride) != _rep(query_stride)
            or attn.split_sizes[:4] != attn.q_side_splits[:4]
            or any(sum(attn.split_sizes[:i]) % _BF16_ROW_ALIGNMENT for i in (2, 3))
            or attn.fp8_kv
            or len(attn.conv_states) != passes
            or 1 + len(attn.pass_caches) != passes
        ):
            return set()
        for depth in range(passes):
            name, cache, _ = get_pass_cache_owners(decoder, depth)
            table = by_name.get(name)
            if (
                table is None
                or table.dtype != torch.int32
                or table.ndim != 2
                or not table.numel()
                or table.stride(1) != 1
                or table.stride(0) <= 0
                or table.data_ptr() % _ALIGNMENT
                or cache.dtype != torch.bfloat16
                or cache.data_ptr() % _ALIGNMENT
                or cache.ndim != 4
                or not cache.numel()
                or cache.stride(-1) != 1
                or min(cache.stride()) <= 0
                or cache.shape[1] != kv_heads
                or cache.shape[3] != 2 * dim
                or cache.device != table.device
            ):
                return set()
            key, _ = attn._split_kv_cache(cache)
            layouts.add(
                _Layout(
                    attn.is_local,
                    heads,
                    kv_heads,
                    dim,
                    extent,
                    key.shape[1],
                    (key.stride(0), key.stride(1), key.stride(2)),
                    table.stride(0),
                    stride if attn.is_local else query_stride,
                )
            )
    return layouts


def register_attention_warmup(runner: "LoopModelRunner") -> None:
    """Use the graph manager's configured sizes; capture has not run yet."""
    layouts = _bound_layouts(runner)
    if not layouts:
        logger.debug("Skipping Inkling JIT warmup for unsupported attention or KV layout")
        return
    graphs = runner._loop_cudagraph_manager
    max_tokens = runner.max_num_tokens
    sizes = (
        tuple(n for n in graphs.prefill_sizes if 0 < n <= max_tokens) if graphs is not None else ()
    )
    # Mirror LoopCudaGraphManager.warmup dummy batches. The registry runs
    # before capture, so only use its configured, bounded shapes. If a
    # capture is skipped the native launcher can still compile on demand.
    captures: tuple[tuple[int, int], ...] = ()
    if graphs is not None:
        captures = tuple(
            (n, n) for n in graphs.decode_sizes if 0 < n <= min(runner.max_num_reqs, max_tokens)
        ) + tuple((triton.cdiv(rows, runner.model_config.max_model_len), rows) for rows in sizes)
    with runner.jit_warmup_registry.activate():
        _metadata.register_warmup(
            max_reqs=runner.max_num_reqs, max_tokens=max_tokens, prefill_sizes=sizes
        )
        if graphs is not None and graphs.sizes:
            hidden = runner.model_config.get_hidden_size()
            _copy.register_warmup(hidden=hidden)
        ordered = tuple(sorted(layouts))
        _gate.register_warmup(layouts=ordered, max_tokens=max_tokens)
        _combine.register_warmup(
            layouts=ordered,
            max_reqs=runner.max_num_reqs,
            max_tokens=max_tokens,
            prefill_sizes=sizes,
            captures=captures,
        )
        for layout in ordered:
            _attention.register_warmup(
                layout=layout,
                max_reqs=runner.max_num_reqs,
                max_tokens=max_tokens,
                prefill_sizes=sizes,
                captures=captures,
            )
