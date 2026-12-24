"""Only stock inventory RPCs before measurement. All hooks are outside timed intervals."""


class PDAudit:
    def pd_inventory(self):
        import torch
        from vllm.distributed import get_tp_group

        r = self.model_runner
        v = r.vllm_config
        s, k = v.scheduler_config, r.kv_cache_config
        g = getattr(r, "_loop_cudagraph_manager", None)
        n = getattr(r, "cudagraph_manager", None)
        native_pw = getattr(n, "breakable_cg_runner", None)
        live_pw = (
            sorted(
                e.batch_descriptor.num_tokens
                for e in native_pw.entries.values()
                if e.capture is not None
            )
            if g is None and native_pw is not None
            else []
        )
        return dict(
            native_pw=live_pw,
            rank=get_tp_group().rank_in_group,
            degree=v.parallel_config.tensor_parallel_size,
            runner=type(r).__module__,
            scheduler=s.get_scheduler_cls().__name__,
            model=type(r.get_model()).__name__,
            native_transport=type(
                getattr(getattr(r, "_transfer", r.kv_connector), "kv_connector", None)
            ).__name__,
            core_layers=list(r.get_model().model.loop_core),
            passes=v.model_config.hf_text_config.num_loop_passes,
            shared=v.model_config.hf_text_config.loop_share_cache,
            dtype=str(v.model_config.dtype),
            prefix=v.cache_config.enable_prefix_caching,
            extensible=v.cache_config.enable_extensible_kv_cache,
            kv_connector=v.kv_transfer_config.kv_connector if v.kv_transfer_config else None,
            budget=v.cache_config.kv_cache_memory_bytes,
            blocks=k.num_blocks,
            groups=[
                [q.block_size, q.page_size_bytes, len(q.kv_cache_specs)] for q in k.kv_cache_groups
            ],
            async_schedule=s.async_scheduling,
            chunked=s.enable_chunked_prefill,
            seqs=s.max_num_seqs,
            tokens=s.max_num_batched_tokens,
            eager=v.model_config.enforce_eager,
            isolated=bool(g and getattr(g, "isolated_transfer", False)),
            padding=v.kv_transfer_config.get_from_extra_config("rlt_graph_padding", False)
            if v.kv_transfer_config
            else False,
            cache_layout=getattr(k, "kv_cache_layout", None),
            reach=[q.sliding_window_reach for q in k.kv_cache_groups],
            driver_gpu=str(torch.cuda.get_device_name()),
            reserved_bytes=torch.cuda.memory_reserved(),
            cache_views=len(r.kv_caches_by_layer),
            registration_regions=len({v.data_ptr() for v in r.kv_caches_by_layer.values()}),
            role=v.kv_transfer_config.kv_role if v.kv_transfer_config else "local",
            worker_connector=type(r.kv_connector).__name__,
            graph_mode=str(getattr(g, "mode", None)),
            piecewise=list(getattr(g, "piecewise_sizes", ())),
            widths=sorted(g.full_decode_sizes if g else (n.captured_token_counts() if n else ())),
            graphs=len(g.entries) if g else (len(n.graphs) if n else 0),
            device=list(torch.cuda.get_device_capability()),
            gpu_bytes=torch.cuda.memory_allocated(),
        )

    def pd_observe(self, active, detailed=False, transfer=False, force=None, rows=False):
        from collections import Counter
        from contextlib import ExitStack
        from unittest.mock import patch

        from vllm.distributed import get_tp_group

        if not active:
            self._pd_hooks.close()
            output = self._pd_telemetry
            del self._pd_hooks, self._pd_telemetry
            return output
        r = self.model_runner
        hooks = self._pd_hooks = ExitStack()
        counts = Counter()
        evidence = self._pd_telemetry = dict(
            rank=get_tp_group().rank_in_group,
            counts=counts,
            steps=[],
            samples=[],
            transfers=[],
        )
        g = getattr(r, "_loop_cudagraph_manager", None)
        n = getattr(r, "cudagraph_manager", None)
        if g is not None:
            run = g.run

            def graph(variant, step, *a, **kw):
                value = run(variant, step, *a, **kw)
                counts[f"run/{step.op.value}/{len(step.ordered_spans)}/{int(value[1])}"] += 1
                live = sum(s.token_count for s in step.ordered_spans)
                phys = step.num_tokens_after_padding or live
                counts[f"replay/{step.op.value}/{live}/{phys}/{int(value[1])}"] += 1
                return value

            hooks.enter_context(patch.object(g, "run", graph))
            fallback = getattr(g, "_fallback", None)
            if fallback:

                def eager(*a, **kw):
                    counts["fallback"] += 1
                    return fallback(*a, **kw)

                hooks.enter_context(patch.object(g, "_fallback", eager))
        if n is not None:
            # Native MRv2 keeps breakable prefill entries outside n.graphs.
            # Count actual replays while observing, never during formal windows.
            pw = getattr(n, "breakable_cg_runner", None)
            if g is None and pw is not None:
                evidence["native_pw_sizes"] = sorted(
                    e.batch_descriptor.num_tokens
                    for e in pw.entries.values()
                    if e.capture is not None
                )
                pw_replay = pw._replay

                def count_piecewise(entry, *args, **kwargs):
                    value = pw_replay(entry, *args, **kwargs)
                    counts[f"native_pw/{entry.batch_descriptor.num_tokens}"] += 1
                    return value

                hooks.enter_context(patch.object(pw, "_replay", count_piecewise))
            run_full = n.run_fullgraph

            def full(desc, *a, **kw):
                value = run_full(desc, *a, **kw)
                counts[f"native/{desc.num_tokens}"] += 1
                return value

            hooks.enter_context(patch.object(n, "run_fullgraph", full))
        active_connector = getattr(r, "_transfer", r.kv_connector)
        native = getattr(active_connector, "kv_connector", None)
        get_stats = getattr(native, "get_kv_connector_stats", None)

        def report():
            data = get_stats()
            if data is not None and not data.is_empty():
                from copy import deepcopy

                evidence.setdefault("nixl_stats", []).append(deepcopy(data.data))
            return data

        if get_stats:
            hooks.enter_context(patch.object(native, "get_kv_connector_stats", report))
        execute = r.execute_model

        nixl_probe = None

        def observed(*a, **kw):
            plan = a[0] if a else kw.get("scheduler_output")
            if nixl_probe is not None:
                nixl_probe.before(plan)
            import time

            begin = time.time_ns()
            out = execute(*a, **kw)
            end = time.time_ns()
            if plan is not None:
                op_id = getattr(getattr(plan, "op", None), "value", None)
                spans_now = getattr(plan, "spans", ())
                evidence.setdefault("clocks", []).append(
                    [
                        begin,
                        end,
                        op_id,
                        getattr(plan, "total_num_scheduled_tokens", 0),
                        bool(getattr(plan, "kv_connector_metadata", None)),
                        [s.depth for s in spans_now],
                    ]
                )
            if nixl_probe is not None:
                nixl_probe.after(plan)
                if nixl_probe.diagnosis:
                    evidence["blocked"] = nixl_probe.diagnosis
            if plan is None:
                return out
            spans = getattr(plan, "spans", ())
            op = getattr(plan, "op", None)
            fixed = getattr(plan, "fixed_passes", 0)
            width = len(spans)
            if op is not None:
                counts[f"step/{op.value}/{fixed}/{width}"] += 1
                counts[f"tokens/{op.value}/{sum(s.token_count for s in spans)}"] += 1
            elif getattr(plan, "kv_connector_metadata", None) is not None:
                counts["transfer_control"] += 1
            else:
                counts["no_model"] += 1
            if detailed and op is not None:
                evidence["steps"].append(
                    [
                        op.value,
                        getattr(plan, "transfer_replay", "") or "",
                        [[s.depth, s.token_start, s.token_count, bool(s.prefill)] for s in spans],
                    ]
                )
            return out

        hooks.enter_context(patch.object(r, "execute_model", observed))
        if not detailed:
            return True
        import hashlib

        import torch

        def fingerprint(t):
            v = t.detach().contiguous().cpu()
            return (
                str(v.dtype),
                list(v.shape),
                hashlib.sha256(v.view(torch.uint8).numpy()).hexdigest(),
            )

        if rows:
            from vllm.v1.attention.backends.utils import PAD_SLOT_ID

            from vllm_rlt.worker.loop_execution import loop_execution

            def post(mod, args, result):
                step = loop_execution.get()
                if step is None:
                    return
                n = sum(span.token_count for span in step.spans)
                width = step.num_tokens_after_padding or n
                frame = step.prepared_batch
                if not frame:
                    return
                b = frame.input_batch
                checks = dict(
                    input_count=b.num_tokens == n,
                    physical=b.num_tokens_after_padding == width,
                    requests=b.num_reqs == len(step.spans),
                    logit_rows=b.logits_indices.numel() == b.num_reqs,
                )
                if width > n:
                    checks.update(
                        mask=bool(b.is_padding[n:width].all() and not b.is_padding[:n].any()),
                        zero_tokens=bool(b.input_ids[n:width].eq(0).all()),
                        zero_pos=bool(b.positions[n:width].eq(0).all()),
                    )
                    if frame.attn_inputs:
                        z = frame.attn_inputs[1][:, n:width]
                        checks["slots"] = z.shape[-1] == width - n and bool(z.eq(PAD_SLOT_ID).all())
                evidence.setdefault("row_guard", []).append(
                    dict(
                        n=n,
                        width=width,
                        op=step.op.value,
                        depth=step.spans[0].depth,
                        checks=checks,
                        spans=[
                            [x.request_id, x.token_start, x.token_count, x.depth]
                            for x in step.ordered_spans
                        ],
                        live=fingerprint(result[:n]) if torch.is_tensor(result) else None,
                    )
                )

            handle = r.model.register_forward_hook(post)
            hooks.callback(handle.remove)
        if transfer:
            from nixl_match import Capture

            nixl_probe = Capture(r, evidence["transfers"], fingerprint)

        sample = getattr(r.model_state, "compute_sample_logits", None)
        if sample is None:
            return True

        def logits(*a, **kw):
            value = sample(*a, **kw)
            if value is not None:
                evidence["samples"].append(fingerprint(value))
                if value.numel():
                    top, ix = value.float().topk(2, dim=-1)
                    evidence.setdefault("top2", []).append([ix.tolist(), top.tolist()])
                if force is not None:
                    # The pre-sampling digest above is unchanged. Only the NEXT
                    # input history is controlled, never a production response.
                    value = torch.full_like(value, float("-inf"))
                    value[:, int(force)] = 0.0
            return value

        hooks.enter_context(patch.object(r.model_state, "compute_sample_logits", logits))
        return True

    def pd_lifetime(self, active):
        from pd_life import TimingWrapper

        r = self.model_runner
        n = r._transfer.kv_connector.connector_worker
        if active:
            assert not hasattr(self, "_old_xfer")
            self._old_xfer = n.nixl_wrapper
            n.nixl_wrapper = TimingWrapper(self._old_xfer, n)
        else:
            n.nixl_wrapper = self._old_xfer
            del self._old_xfer
        return dict(outstanding=len(n._recving_transfers))
