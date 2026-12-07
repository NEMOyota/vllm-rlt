"""Read-only idle-state RPC. Never wraps model execution in a timed service."""

import os
from pathlib import Path
from collections import Counter
from native_probe import Worker


class Metadata:
    def init_worker_extension(self):
        # Time only startup capture. No per-step wrapper in performance windows.
        import time

        r = self.model_runner
        original = r.capture_model
        self._qualification_captures = []

        def measured(*args, **kw):
            start = time.monotonic()
            result = original(*args, **kw)
            self._qualification_captures.append(
                dict(
                    profile_only=kw.get("profile_only", False),
                    seconds=time.monotonic() - start,
                    bytes=int(result),
                )
            )
            return result

        r.capture_model = measured

    def sparse_inventory(self):
        import json
        from vllm.distributed import get_tp_group

        if json.loads(os.environ["QUAL_JOB"]).get("role") not in ("shared", "same-kv"):
            raise ValueError("requires dedicated shared sparse experiment")
        mgr = self.model_runner._loop_cudagraph_manager
        entries = []
        for key, entry in mgr.entries.items():
            wrapper = entry.forward
            if key[0].name == "FULL":
                handles = sorted(
                    (repr(k), id(v.cudagraph))
                    for k, v in wrapper.concrete_cudagraph_entries.items()
                    if v.cudagraph is not None
                )
            else:
                handles = sorted(
                    (repr(k), id(v.capture), [id(seg) for seg in v.capture.segments])
                    for k, v in wrapper.entries.items()
                    if v.capture is not None
                )
            if not handles:
                raise ValueError("missing captured handles for " + repr(key))
            entries.append((repr(key), id(entry), id(wrapper), handles))
        entries.sort()
        return dict(
            rank=get_tp_group().rank_in_group,
            enabled=mgr.tp_decode_padding,
            widths=list(mgr.full_decode_sizes),
            keys=[e[0] for e in entries],
            objects=[e[1:] for e in entries],
        )

    def switch_qualified_sparse(self, mode):
        import json
        from observer import Observer

        self.sparse_inventory()
        if json.loads(os.environ["QUAL_JOB"])["role"] == "same-kv":
            Observer.decode_mask(self, "dense" if mode == "B" else "narrow")
        self.model_runner._loop_input_builder.clear_prepared_batch()
        return Observer.padding(self, mode == "C")

    def shadow_paths(self, on):
        from unittest.mock import patch
        from vllm.distributed import get_tp_group

        if not on:
            self._path_patch.stop()
            return dict(
                rank=get_tp_group().rank_in_group, counts=dict(self._path_counts)
            )
        r = self.model_runner
        mgr = getattr(r, "_loop_cudagraph_manager", None)
        self._path_counts = Counter()
        if mgr:
            original = mgr.run

            def wrapped(variant, step, fn, *args, **kw):
                path = "graph"

                def eager(*x, **k):
                    nonlocal path
                    path = "eager"
                    return fn(*x, **k)

                result = original(variant, step, eager, *args, **kw)
                if not any(s.prefill for s in step.ordered_spans):
                    live = len(step.ordered_spans)
                    self._path_counts[
                        f"{path}/{live}/{step.num_tokens_after_padding or live}/{step.op.value}"
                    ] += 1
                return result

            self._path_patch = patch.object(mgr, "run", wrapped)
        else:
            original = r.prepare_inputs

            def wrapped(plan, state, desc, *args, **kw):
                batch = original(plan, state, desc, *args, **kw)
                if not state.has_prefill:
                    self._path_counts[
                        f"{desc.cg_mode.name}/{batch.num_reqs}/{batch.num_tokens_after_padding}/model"
                    ] += 1
                return batch

            self._path_patch = patch.object(r, "prepare_inputs", wrapped)
        self._path_patch.start()
        return True

    def qualification_config(self):
        import torch
        from vllm.distributed import get_tp_group

        r = self.model_runner
        cfg = r.vllm_config
        kv = r.kv_cache_config
        mgr = getattr(r, "_loop_cudagraph_manager", None)
        graph = cfg.compilation_config
        groups = [
            dict(
                names=list(g.kv_cache_specs),
                block=g.block_size,
                page=g.page_size_bytes,
                policy=g.manager_cls.__name__,
                params=str(g.manager_config.params),
            )
            for g in kv.kv_cache_groups
        ]
        return dict(
            rank=get_tp_group().rank_in_group,
            vocab_size=r.vocab_size,
            pid=os.getpid(),
            tp_backend=str(torch.distributed.get_backend(get_tp_group().device_group)),
            plugin=os.environ["VLLM_PLUGINS"],
            source=getattr(__import__("sys").modules.get("vllm_rlt"), "__file__", None),
            capture_samples=self._qualification_captures,
            model_bytes=r.model_memory_usage,
            activation_peak_bytes=getattr(self, "peak_activation_memory", None),
            kv_dtype=str(r.kv_cache_dtype),
            blocks=kv.num_blocks,
            extensible=cfg.cache_config.enable_extensible_kv_cache,
            groups=groups,
            inventory=list(getattr(mgr, "full_decode_sizes", ())),
            graph_count=len(mgr.entries)
            if mgr
            else len(getattr(r.cudagraph_manager, "graphs", {})),
            per_op=dict(Counter(str(k[1]) for k in mgr.entries)) if mgr else None,
            enabled=bool(getattr(mgr, "tp_decode_padding", False)),
            native_inventory={
                str(k): [str(desc) for desc in descs]
                for k, descs in getattr(
                    r.cudagraph_manager, "_capture_descs", {}
                ).items()
            }
            if not mgr
            else None,
            capture=str(graph),
            config=str(cfg),
            async_scheduling=cfg.scheduler_config.async_scheduling,
            chunked=cfg.scheduler_config.enable_chunked_prefill,
            prefix=cfg.cache_config.enable_prefix_caching,
            spec=str(cfg.speculative_config),
            tp=cfg.parallel_config.tensor_parallel_size,
        )


class Native(Metadata, Worker):
    def native_states(self, on):
        """Snapshot all pass owners at the post-forward boundary, including native graph replay."""
        import json
        import numpy as np
        from unittest.mock import patch
        from vllm.distributed import get_tp_group

        r = self.model_runner
        rank = get_tp_group().rank_in_group
        dest = Path(os.environ["QUAL_DATA"])
        if not on:
            self._native_states.stop()
            np.savez_compressed(dest / f"native-states-r{rank}.npz", **self._values_kv)
            (dest / f"native-path-r{rank}.json").write_text(json.dumps(self._paths))
            return True
        self._values_kv = {}
        self._paths = []
        orig = r.execute_model

        def call(*a, **kw):
            ret = orig(*a, **kw)
            state = r.execute_model_state
            if state is None:
                return ret
            batch = state.input_batch
            for i, req in enumerate(batch.req_ids):
                import re

                match = re.search(r"witness(\d+)s(\d+)(?:-|$)", req)
                if (
                    not match
                    or int(match[2]) >= int(match[1])
                    or int(batch.num_scheduled_tokens[i]) != 1
                ):
                    continue
                pos = int(batch.num_computed_tokens_np[i])
                row = int(batch.query_start_loc[i])
                self._paths.append(
                    [req, pos, batch.num_tokens, batch.num_tokens_after_padding]
                )
                for layer, lyr in enumerate(r.get_model().model.layers):
                    op = "prelude" if layer < 6 else "core" if layer < 18 else "coda"
                    for p, owner in enumerate(lyr.conv_states):
                        depth = p if op == "core" else 2 if op == "coda" else 0
                        group, t = lyr.attn._pass_cache(p)
                        key = (
                            f"{match[1]}-{pos}-{op}-{depth}"
                            + (f"-row{match[2]}" if int(match[2]) else "")
                            + f":layer{layer}."
                        )
                        for name, tensor, spec, ranges in (
                            ("kv", t, group, [(0, 2 * lyr.attn.head_dim)]),
                            ("conv", owner.kv_cache, owner.prefix, owner.stream_ranges),
                        ):
                            slot = int(state.attn_metadata[spec].slot_mapping[row])
                            if slot < 0:
                                raise ValueError((req, pos, spec, slot))
                            page, col = divmod(slot, tensor.shape[2])
                            for j, (start, width) in enumerate(ranges):
                                self._values_kv[
                                    key + name + (str(j) if name == "conv" else "")
                                ] = (
                                    tensor[page, :, col, start : start + width]
                                    .detach()
                                    .float()
                                    .cpu()
                                    .numpy()
                                    .copy()
                                )
            return ret

        self._native_states = patch.object(r, "execute_model", call)
        self._native_states.start()
        return True
