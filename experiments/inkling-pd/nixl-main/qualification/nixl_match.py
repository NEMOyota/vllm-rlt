"""Untimed one-request check using the actual native SchedulerOutput page tables.

P is sampled after the final prompt Coda, at the end of a worker forward.
D is sampled when the first newly admitted request arrives at the worker,
before that worker advances the decode frontier. No per-layer synthesis.
"""


class Capture:
    def __init__(self, runner, log, fingerprint):
        self.runner = runner
        self.log = log
        self.fingerprint = fingerprint
        self.store = runner.vllm_config.kv_transfer_config.kv_role == "kv_producer"
        self.canary = None
        self.dest_pages = []
        self.ident = None
        self.blocks = []
        self.length = 0
        self.diagnosis = None
        self.streams = {
            owner.prefix: owner.stream_ranges
            for layer in runner.model.model.layers
            for owner in layer.conv_states
        }
        self.whole = {}
        self.snap = {}

    def before(self, plan):
        if plan is None or self.log or self.diagnosis:
            return
        try:
            metadata = plan.kv_connector_metadata
            if not self.store and metadata is not None and metadata.reqs_to_recv:
                pending = [v for v in metadata.reqs_to_recv.values() if v.awaiting_kvs]
                if pending:
                    assert self.canary is None and len(pending) == 1
                    self.dest_pages = [list(g) for g in pending[0].local_block_ids]
                    self.canary = self.guards()
            # One isolated request, no other clients during the audit.
            for block in plan.scheduled_new_reqs:
                assert self.ident is None
                self.ident = block.req_id
                self.blocks = [list(v) for v in block.block_ids]
                self.length = len(block.prompt_token_ids) - (0 if self.store else 1)
                if not self.store:
                    assert block.num_computed_tokens == self.length
                    self.capture()
                    return
            cached = plan.scheduled_cached_reqs
            if self.ident is not None and self.ident in cached.req_ids:
                new = cached.new_block_ids[cached.req_ids.index(self.ident)]
                if new:
                    for seq, extra in zip(self.blocks, new, strict=True):
                        seq.extend(extra)
        except (
            AssertionError,
            AttributeError,
            IndexError,
            TypeError,
            ValueError,
            KeyError,
        ) as exc:
            self.diagnosis = (
                f"Unsupported native block table ({type(exc).__name__}): {exc}"
            )

    def after(self, plan):
        if not self.store or self.log or self.ident is None or self.diagnosis:
            return
        if getattr(getattr(plan, "op", None), "value", None) != "coda":
            return
        if any(
            s.request_id == self.ident and s.sample and s.token_end == self.length
            for s in plan.spans
        ):
            try:
                self.capture()
            except (
                AssertionError,
                AttributeError,
                IndexError,
                TypeError,
                ValueError,
                KeyError,
            ) as exc:
                self.diagnosis = (
                    f"Unsupported stored block table ({type(exc).__name__}): {exc}"
                )

    def guards(self):
        import torch

        in_use = {v for group in self.dest_pages for v in group}
        n = self.runner.kv_cache_config.num_blocks
        ids = [v for v in range(0, n) if v not in in_use]
        assert not any(v <= 0 or v >= n for v in in_use)
        self.n_other = len(ids)
        indices = torch.tensor(
            [ids[0], ids[len(ids) // 2], ids[-1]], device=self.runner.device
        )
        result = {}
        seen = set()
        for name, t in self.runner.kv_caches_by_layer.items():
            if t.data_ptr() in seen:
                continue
            seen.add(t.data_ptr())
            # A complete physical region page, including in-page padding.
            spec = self.runner.kv_cache_config.transfer_groups[
                self.runner.kv_cache_config.transfer_group_index_by_layer[name]
            ].kv_cache_specs[name]
            page = spec.page_size_bytes // t.element_size()
            raw = t.as_strided((n, page), (t.stride(0), 1))
            if n <= 2048:
                other = torch.tensor(ids, device=t.device)
                now = raw.index_select(0, other)
                if self.canary is None:
                    self.snap[name] = now
                    result[name] = True
                else:
                    result[name] = torch.equal(
                        self.snap.pop(name).view(torch.uint8), now.view(torch.uint8)
                    )
            else:
                result[name] = self.fingerprint(raw.index_select(0, indices))
        return result

    def capture(self):
        import torch

        rows = {}
        active = {}
        zones = {}
        sent_pages = {}
        width_guard = {}
        for g, table in zip(
            self.runner.kv_cache_config.kv_cache_groups, self.blocks, strict=True
        ):
            reach = g.sliding_window_reach
            begin = max(0, self.length - reach) if reach else 0
            positions = torch.arange(begin, self.length, dtype=torch.long, device="cpu")
            assert positions.numel() > 0 and len(table) * g.block_size >= self.length
            blocks = torch.tensor(table, dtype=torch.long, device="cpu")[
                positions // g.block_size
            ]
            assert int(blocks.min()) > 0
            last = int(blocks.max())
            pages = blocks.to(self.runner.device)
            cols = (positions % g.block_size).to(self.runner.device)
            for name in g.layer_names:
                t = self.runner.kv_caches_by_layer[name]
                assert (
                    name not in rows
                    and t.ndim == 4
                    and t.shape[2] == g.block_size
                    and last < t.shape[0]
                )
                x = t.transpose(1, 2)[pages, cols]
                rows[name] = self.fingerprint(x)
                if name in self.streams:
                    used = sum(count for left, count in self.streams[name])
                    active[name] = [
                        self.fingerprint(x[..., left : left + count])
                        for left, count in self.streams[name]
                    ]
                    assert len(active[name]) == 4 and used <= x.shape[-1]
                    width_guard[name] = [used, x.shape[-1]]
                else:
                    active[name] = [rows[name]]
                zones[name] = [begin, self.length]
                ids = blocks.unique_consecutive()
                sent_pages[name] = self.fingerprint(t.index_select(0, ids.to(t.device)))

        assert rows.keys() == self.runner.kv_caches_by_layer.keys()
        post = None if self.store else self.guards()
        self.log.append(
            dict(
                store=self.store,
                length=self.length,
                blocks=self.blocks,
                fields=rows,
                active=active,
                conv=width_guard,
                zones=zones,
                sent_pages=sent_pages,
                canary_pages=0
                if self.store
                else self.n_other
                if self.runner.kv_cache_config.num_blocks <= 2048
                else 3,
                exhaustive=bool(
                    not self.store and self.runner.kv_cache_config.num_blocks <= 2048
                ),
                targets=self.dest_pages,
                guard_before=self.canary,
                guard_after=post,
            )
        )
