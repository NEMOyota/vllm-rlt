"""Opt-in offline checks. Store tensors only inside this run's private directory."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from .worker_probe import ANCHORS, describe

POISON = 999999
REGIONS = {(0, 26): "prelude", (26, 54): "core0", (54, 82): "core1", (82, 106): "coda"}


def copy_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    if tensor.ndim != 2 or tensor.shape[0] < rows or rows < 1:
        raise ValueError("invalid stage tensor")
    return tensor[:rows].detach().to("cpu", copy=True)


class StageProbe:
    """Single-request trace. Hooks live for exactly one generate call on a disposable engine."""

    def __init__(self, outer: Any, poison: bool, length: int):
        self.outer = outer
        self.model = getattr(outer, "language_model", outer).model
        self.poison = poison
        self.hooks = ExitStack()
        self.chunks: list[dict] = []
        self.length = length
        self.logits: dict[int, torch.Tensor] = {}
        self.region = ""
        self.buffers = {a: self.model.attention_impls[a].topk_indices_buffer for a in ANCHORS}

    def install(self):
        with ExitStack() as hooks:
            for obj, name, fn in (
                (self.model, "_run_layers", self.run_layers),
                (self.model, "_finish_region", self.finish_region),
                (self.outer, "compute_logits", self.compute_logits),
            ):
                hooks.enter_context(patch.object(obj, name, partial(fn, getattr(obj, name))))
            for i, gate in enumerate(self.model.damp_gates):
                hooks.callback(gate.register_forward_hook(partial(self.gate, i)).remove)
            if self.poison:
                # DeepseekV2Model's vLLM decorator calls self.forward directly
                # in Eager, bypassing nn.Module's forward hooks.
                hooks.enter_context(
                    patch.object(
                        self.model, "forward", partial(self.poison_forward, self.model.forward)
                    )
                )
            # LoopAttentionImpl enters the paired window via cache.attend directly.
            for slot in range(54, 82):
                cache = self.model.attention_impls[slot]._cache_ref()
                hooks.enter_context(
                    patch.object(cache, "attend", partial(self.consume, slot, cache, cache.attend))
                )
            self.hooks = hooks.pop_all()

    @property
    def chunk(self):
        return self.chunks[-1]

    def run_layers(self, native, pos, hidden, residual, start, end):
        from vllm.forward_context import get_forward_context

        self.region = REGIONS[start, end]
        first = self.model.attention_impls[26]
        metadata: Any = get_forward_context().attn_metadata[first.layer_name]
        n = int(metadata.num_actual_tokens)
        if not 0 < n <= pos.shape[0]:
            raise ValueError("invalid live rows")
        if self.region == "prelude":
            self.chunks.append(dict(rows=n, positions=pos[:n].cpu().clone(), order=[], reads=[]))
        if n != self.chunk["rows"] or not torch.equal(pos[:n].cpu(), self.chunk["positions"]):
            raise ValueError("stage row layout changed")
        self.chunk["order"].append(self.region)
        if self.region == "core1":
            if self.poison and not self.chunk.get("poisoned"):
                raise ValueError("missing poison injection")
            for a, buf in self.buffers.items():
                self.check_restored(a, buf)
        return native(pos, hidden, residual, start, end)

    def finish_region(self, native, hidden, residual, rows):
        result = native(hidden, residual, rows)
        key = self.region + ("_candidate" if self.region.startswith("core") else "")
        self.chunk[key] = copy_rows(result, self.chunk["rows"])
        return result

    def gate(self, depth, gate, inputs, output):
        n = self.chunk["rows"]
        self.chunk[f"core{depth}"] = copy_rows(output, n)
        if depth == 0:
            self.chunk["topk"] = {a: copy_rows(buf, n) for a, buf in self.buffers.items()}

    def poison_forward(self, native, *args, **kwargs):
        output = native(*args, **kwargs)
        if self.region != "core0":
            return output
        from vllm_rlt.models.glm_loop.state import GlmLoopSpanState
        from vllm_rlt.worker.loop_execution import loop_execution

        step = loop_execution.get()
        if step is None or len(step.ordered_spans) != 1:
            raise ValueError("expected a single live RLT span")
        (span,) = step.ordered_spans
        n = self.chunk["rows"]
        if span.token_count != n or span.token_start != int(self.chunk["positions"][0]):
            raise ValueError("span position mismatch")

        saved = step.states_by_request[span.request_id][span.token_start]
        if not isinstance(saved, GlmLoopSpanState) or not saved.topk:
            raise ValueError("no saved Top-K before poison")
        for a, buf in self.buffers.items():
            buf[:n].fill_(POISON)
            if not torch.all(buf[:n] == POISON).item():
                raise RuntimeError(f"poison write failed at anchor {a}")
            self.check_restored(a, saved.topk[a])
        self.chunk["poisoned"] = True
        return output

    def check_restored(self, anchor, tensor):
        ref = self.chunk["topk"][anchor]
        live = tensor[: ref.shape[0]].cpu()
        if (ref == POISON).any() or not torch.equal(ref, live):
            raise RuntimeError(f"unsafe Top-K rows at anchor {anchor}")

    def consume(self, slot, cache, native, *args, **kwargs):
        anchor = ANCHORS[(slot - 54) // 4]
        self.check_restored(anchor, cache._source_ref().impl.topk_indices_buffer)
        self.chunk["reads"].append(slot)
        return native(*args, **kwargs)

    def compute_logits(self, native, *args, **kwargs):
        logits = native(*args, **kwargs)
        if logits is not None and logits.shape[0]:
            if logits.shape[-1] != self.model.vocab_size:
                raise ValueError("expected full vocabulary logits")
            # Ignore unsampled prefill fragments. Only the last prompt row and
            # first decode row produce tokens. The LM head can pad later rows.
            pos = int(self.chunk["positions"][-1])
            if self.region != "coda" or pos in self.logits:
                raise ValueError("unexpected LM-head call")
            if pos >= self.length - 1:
                self.logits[pos] = copy_rows(logits, 1)
        return logits

    def finish(self, path: Path):
        self.hooks.close()
        if not self.chunks or not self.logits:
            raise ValueError("empty trace")
        for chunk in self.chunks:
            if chunk["order"] != list(REGIONS.values()) or chunk["reads"] != list(range(54, 82)):
                raise ValueError("incomplete stage or window trace")
            if self.poison and chunk.get("poisoned") is not True:
                raise ValueError("missing poison evidence")
        torch.save({"chunks": self.chunks, "logits": self.logits}, path)


class WorkerProbe:
    """vLLM worker extension activated only by the offline comparison."""

    def glm54_inventory(self: Any):
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group

        result = dict(
            rank=self.rank,
            tp_ep_dp=[g().world_size for g in (get_tp_group, get_ep_group, get_dp_group)],
        )
        if get_dp_group().world_size > 1:
            result.update(
                rank=get_ep_group().rank_in_group,
                dp_tp=[get_dp_group().rank_in_group, get_tp_group().rank_in_group],
            )
        describe(self, result)
        return result

    def glm54_depth_begin(self: Any, passes: int):
        from .one_pass_trace import DepthProbe

        if hasattr(self, "_glm54_depth"):
            raise RuntimeError("depth probe already active")
        self._glm54_depth = DepthProbe(self.model_runner.get_model(), passes)
        return self.rank

    def glm54_w_status(self: Any):
        """Read capture and allocator evidence between waves, never in the hot path."""
        from vllm.distributed import get_ep_group
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        runner = self.model_runner
        config = self.vllm_config
        # Main and sliding-window groups share the pool. Use the engine's
        # group-aware capacity estimate instead of multiplying by block size.
        tokens, concurrency = get_kv_cache_capacity(config, runner.kv_cache_config)
        manager = getattr(runner, "_loop_cudagraph_manager", None)
        if manager is None:
            sizes = runner.cudagraph_manager.captured_token_counts()
            replays = None
        else:
            sizes = list(manager.full_decode_sizes)
            replays = sum(entry.replays for entry in manager.stage_graphs.values())
        return dict(
            rank=get_ep_group().rank_in_group,
            kv_tokens=tokens,
            kv_max_concurrency=round(concurrency, 3),
            mode=config.compilation_config.cudagraph_mode.name,
            sizes=sorted(sizes),
            stage_replays=replays,
            max_seqs=config.scheduler_config.max_num_seqs,
            max_len=config.model_config.max_model_len,
            attention=sorted({g.backend.__name__ for groups in runner.attn_groups for g in groups}),
            peak_allocated_mib=int(getattr(torch, "npu").max_memory_allocated() // 2**20),
        )

    def glm54_depth_end(self: Any):
        probe = self._glm54_depth
        del self._glm54_depth
        return dict(rank=self.rank, **probe.close())

    def glm54_pending(self: Any):
        runner = self.model_runner
        prepared = runner._loop_input_builder.prepared_batch
        states = [s for spans in runner._loop_states.values() for s in spans.values()]
        return {
            "rank": self.rank,
            "anchors": sorted(len(s.topk or {}) for s in states),
            "packed": prepared is not None and prepared.packed_state is not None,
            "live": len(runner.req_states.req_id_to_index),
        }

    def glm54_graph_snapshot(
        self: Any, *, switch_to_eager: bool = False, disable_prefill: bool = False
    ):
        """Only on a drained, disposable TP engine. Keep the same weights and KV pool."""
        runner = self.model_runner
        manager = runner._loop_cudagraph_manager
        builder = runner._loop_input_builder
        if switch_to_eager or disable_prefill:
            builder.clear_prepared_batch()
        if switch_to_eager:
            builder.tp_graph_padding = False
        if disable_prefill:
            manager.exact_prefill_sizes = ()

        def counts(entries):
            result: dict[int, dict[str, int]] = {}
            for (op, depth, size), entry in entries.items():
                name = f"core{depth}" if op.value == "core" else op.value
                result.setdefault(size, {})[name] = entry.replays
            return result

        result = dict(
            rank=self.rank,
            mode=manager.mode.name,
            enabled=builder.tp_graph_padding,
            sizes=list(manager.full_decode_sizes),
            counts=counts(manager.stage_graphs),
            prefill_sizes=list(manager.exact_prefill_sizes),
            prefill_counts=counts(manager.prefill_graphs),
        )
        if getattr(builder, "dp_graph_padding", False):
            from vllm.distributed import get_dp_group, get_ep_group

            result.update(
                rank=get_ep_group().rank_in_group,
                dp=get_dp_group().rank_in_group,
                enabled=True,
                dummy=sum(e.dummy_replays for e in manager.stage_graphs.values()),
                peak_allocated_mib=int(getattr(torch, "npu").max_memory_allocated() // 2**20),
            )
        return result

    def glm54_start(self: Any, poison: bool, length: int):
        self._glm54_probe = StageProbe(self.model_runner.get_model(), poison, length)
        self._glm54_probe.install()

    def glm54_finish(self: Any, directory: str):
        probe = self._glm54_probe
        del self._glm54_probe
        probe.finish(Path(directory) / f"{self.rank}.pt")
        return self.rank
