"""Isolated, loopback-only qualification worker extension. Disabled for timing runs."""

import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from vllm.distributed import get_tensor_model_parallel_rank

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.pd import CacheHandoff
from vllm_rlt.worker.pd import exchange


def untouched_bytes(runner, groups):
    """Hash every byte outside the destination pages of one isolated native READ."""
    cache = runner.kv_caches_by_layer
    backing = next(iter(cache.values())).untyped_storage()
    raw = torch.empty(0, dtype=torch.uint8, device=runner.device).set_(backing)
    ranges = set()
    for group, ids in zip(runner.kv_cache_config.transfer_groups, groups, strict=True):
        for name, spec in group.kv_cache_specs.items():
            view = cache[name]
            for block in ids:
                if block > 0:
                    start = (view.storage_offset() + block * view.stride(0)) * view.element_size()
                    ranges.add((start, start + spec.page_size_bytes))
    digest = hashlib.sha256()
    cursor = count = 0
    for begin, end in sorted(ranges) + [(raw.numel(), raw.numel())]:
        if begin > cursor:
            for chunk in raw[cursor:begin].split(8 << 20):
                digest.update(chunk.cpu().numpy())
            count += begin - cursor
        cursor = max(cursor, end)
    return {"sha256": digest.hexdigest(), "bytes": count}


class Observer:
    def registered_regions(self):
        runner = self.model_runner
        worker = runner._inkling_transfer.kv_connector.connector_worker
        return dict(
            views=len(runner.kv_caches_by_layer),
            region_count=worker.num_regions,
            group_regions=worker._group_region_indices,
            group_layers=[g.layer_names for g in runner.kv_cache_config.transfer_groups],
            host_staging=worker.use_host_buffer,
        )

    def observe(self, label, length=0, history=None):
        if label == "off":
            self._witness_hooks.close()
            return
        if label not in {"ref", "src", "dst"}:
            raise ValueError("unknown witness")
        runner = self.model_runner
        root = Path(os.environ["RLT_PD_ROOT"])
        rank = get_tensor_model_parallel_rank()
        hooks = self._witness_hooks = ExitStack()
        group = runner._execute_loop_group

        receipt = {}
        canary = label == "dst" and length == 32 and os.environ.get("RLT_QUAL_CANARY") == "1"
        if canary:
            connector = runner._inkling_transfer
            native_step = connector.no_forward

            def before_read(plan):
                for rid, meta in plan.kv_connector_metadata.reqs_to_recv.items():
                    if receipt or meta.remote is None:
                        raise AssertionError("expected one isolated READ")
                    receipt.update(
                        request=rid, local=meta.local_block_ids, remote=meta.remote.block_ids
                    )
                    receipt["before"] = untouched_bytes(runner, receipt["local"])
                return native_step(plan)

            hooks.enter_context(patch.object(connector, "no_forward", before_read))

        def capture(step, output, args, kwargs):
            if label == "dst" and step.op == LoopOp.PRELUDE:
                for req in output.scheduled_new_reqs:
                    if req.num_computed_tokens != length:
                        raise AssertionError("decode began at an incorrect frontier")
                    if canary:
                        receipt["after"] = untouched_bytes(runner, receipt["local"])
                        changed = [
                            (p, d)
                            for src, dst in zip(receipt["remote"], receipt["local"], strict=True)
                            for p, d in zip(reversed(src), reversed(dst))
                            if p > 0 and d > 0 and p != d
                        ]
                        receipt["remapped_page_pairs"] = changed
                        (Path(os.environ["RLT_QUAL_OUTPUT"]) / f"canary-{rank}.json").write_text(
                            json.dumps(receipt)
                        )
                        if not changed or receipt["before"] != receipt["after"]:
                            raise AssertionError(
                                "missing physical remap or non-target bytes changed"
                            )
                    exchange(runner, CacheHandoff(label, "pages", length, req.block_ids, True))
            result = group(step, output, args, kwargs)
            if label != "dst" and step.op == LoopOp.CODA:
                for span in step.spans:
                    if span.prefill and span.token_end == length:
                        slot = runner.req_states.req_id_to_index[span.request_id]
                        blocks = tuple(
                            t.gpu[slot, :].tolist() for t in runner.block_tables.block_tables
                        )
                        exchange(runner, CacheHandoff(label, "pages", length, blocks, True))
            return result

        hooks.enter_context(patch.object(runner, "_execute_loop_group", capture))
        sampler = runner.sampler
        cls = type(sampler)
        original = cls.__call__

        def sample(obj, logits, batch, *args, **kwargs):
            result = original(obj, logits, batch, *args, **kwargs)
            if obj is sampler:
                for i, pos in enumerate(batch.positions[batch.logits_indices].tolist()):
                    t = pos - length + 1
                    if t >= 0:
                        np.save(
                            root / label / f"logits-{rank}-{pos}.npy",
                            logits[i].detach().float().cpu().numpy(),
                        )
                        if history is not None:
                            result.sampled_token_ids[i, 0] = history[t]
            return result

        hooks.enter_context(patch.object(cls, "__call__", sample))

    def gate_ack(self, label):
        """Withhold rank zero's *real* completed READ acknowledgement in this lab only."""
        from copy import copy

        from vllm.v1.outputs import KVConnectorOutput

        root = Path(os.environ["RLT_PD_ROOT"])
        rank = get_tensor_model_parallel_rank()
        if label == "off":
            if rank == 0:
                self._ack_hooks.close()
                if self._held_acks:
                    raise RuntimeError("held NIXL acknowledgements remain")
            return
        if label not in {"cancel", "timeout"}:
            raise ValueError("invalid gate")
        if rank != 0:
            return
        connector = self.model_runner._inkling_transfer
        original = connector.no_forward
        self._held_acks = set()

        def controlled(plan):
            out = original(plan)
            reply = out.kv_connector_output
            if (root / f"{label}.release").exists():
                if self._held_acks:
                    out = copy(out)
                    reply = copy(reply) if reply is not None else KVConnectorOutput()
                    reply.finished_recving = (reply.finished_recving or set()) | self._held_acks
                    out.kv_connector_output = reply
                    self._held_acks.clear()
                return out
            if reply and reply.finished_recving:
                self._held_acks.update(reply.finished_recving)
                reply.finished_recving = None
                (root / f"{label}.held").touch()
            return out

        hooks = self._ack_hooks = ExitStack()
        hooks.enter_context(patch.object(connector, "no_forward", controlled))
        model_forward = self.model_runner._execute_loop_group

        def observe_admission(*args, **kwargs):
            if not (root / f"{label}.release").exists():
                (root / f"{label}.early").touch()
            return model_forward(*args, **kwargs)

        hooks.enter_context(
            patch.object(self.model_runner, "_execute_loop_group", observe_admission)
        )
