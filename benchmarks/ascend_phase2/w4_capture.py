"""Instrumentation for synchronous W4 target calls; installed only in a diagnostic worker."""

import json
from contextlib import ExitStack, contextmanager
from itertools import accumulate
from unittest.mock import patch

import torch

from benchmarks.incremental_prefix_hash import save
from benchmarks.w4_fia_replay import sha
from vllm_rlt.kernels import ascend_attention

TARGET = "target-6"


def descriptor(x):
    return dict(
        shape=list(x.shape), stride=list(x.stride()), dtype=str(x.dtype), offset=x.storage_offset()
    )


def ranges(batch):
    names = {id(a): rid for rid, a in batch.allocations}
    return [
        dict(request=names[id(s.allocation)], depth=s.depth, start=s.start, end=s.end)
        for s in batch.packed_ranges
    ]


def audit_interface(cache, batch, layer, q, k, v, kw, mask_checked, *, target=TARGET):
    rs = ranges(batch)
    lengths = [r["end"] - r["start"] for r in rs]
    ends = list(accumulate(lengths))
    expected_pos = [p for r in rs for p in range(r["start"], r["end"])]
    tables = batch.block_tables.cpu()
    layers = cache.key_cache.size(1)
    mapped = kw["block_table"].cpu()
    params = {
        k: v
        for k, v in kw.items()
        if k not in {"actual_seq_lengths", "actual_seq_lengths_kv", "block_table", "atten_mask"}
    }

    def check(ok, name):
        if not ok:
            raise ValueError(f"FIA interface mismatch: {name}")

    check(cache.layout == "last_exited" and cache.block_size == 16, "KV layout")
    check(
        params
        == dict(
            input_layout="TND",
            num_heads=16,
            num_key_value_heads=16,
            scale=128**-0.5,
            sparse_mode=3,
            inner_precise=0,
            block_size=16,
        ),
        "operator parameters",
    )
    check(
        kw["actual_seq_lengths"] == ends
        and batch.cu_seqlens_q.tolist() == [0, *ends]
        and len(q) == ends[-1],
        "packed Q boundaries",
    )
    check(
        kw["actual_seq_lengths_kv"] == [r["end"] for r in rs] == batch.context_lengths.tolist(),
        "KV lengths",
    )
    check(batch.position_ids.tolist() == expected_pos, "absolute RoPE positions")
    check(q.shape[1:] == (16, 128) and q.dtype == torch.bfloat16 and q.is_contiguous(), "Q layout")
    check(
        tables.dtype == mapped.dtype == torch.int32 and tables.shape == mapped.shape,
        "table geometry",
    )
    check(
        torch.equal(mapped, torch.where(tables < 0, tables[:, :1], tables) * layers + layer),
        "layer page mapping",
    )
    check(bool(((mapped >= 0) & (mapped < len(k))).all()), "page outside pool")
    owners = set()
    for i, (r, seq) in enumerate(zip(rs, batch.packed_ranges, strict=True)):
        n = (r["end"] + 15) // 16
        real = list(seq.allocation.block_tables[seq.depth][:n])
        check(cache._allocations[r["request"]] is seq.allocation, "allocation identity")
        check(
            tables[i, :n].tolist() == real and all(0 <= j < cache.num_blocks for j in real),
            "live pages",
        )
        for j in real:
            check(j not in owners, "unexpected alias in audited live logical pages")
            owners.add(j)
    for pool, view in ((cache.key_cache, k), (cache.value_cache, v)):
        check(
            view.data_ptr() == pool.data_ptr()
            and view.is_contiguous()
            and pool.is_contiguous()
            and tuple(pool.shape[2:]) == (16, 16, 128)
            and pool.dtype == view.dtype == q.dtype
            and tuple(view.shape) == (pool.size(0) * layers, 16, 2048),
            "pool storage view",
        )
    mask = kw["atten_mask"]
    if mask_checked is not mask:
        check(
            mask.dtype == torch.bool
            and mask.shape == (2048, 2048)
            and torch.equal(mask.cpu(), torch.ones(2048, 2048, dtype=torch.bool).triu(1)),
            "compressed right-aligned mask",
        )
    return dict(
        ranges=rs,
        target_index=next(i for i, r in enumerate(rs) if r["request"] == target),
        q=descriptor(q),
        view=descriptor(k),
        value_view=descriptor(v),
        pool=descriptor(cache.key_cache),
        params=params,
        actual_seq_lengths=ends,
        actual_seq_lengths_kv=kw["actual_seq_lengths_kv"],
        block_table=tables.tolist(),
        mapped_table=mapped.tolist(),
        layer=layer,
        mask=descriptor(mask),
    )


def selected_fixture(cache, batch, spec, q, k, v, kw, shadow, original):
    """Check real legacy SDPA operands against allocation-owned K/V and FIA addressing."""
    seqs = []
    offset = 0
    for i, r in enumerate(spec["ranges"]):
        n = r["end"]
        m = n - r["start"]
        physical = kw["block_table"][i, : (n + 15) // 16].long()
        flat = [x.index_select(0, physical).view(-1, 16, 128)[:n].cpu() for x in (k, v)]
        logical = cache.read(spec["layer"], r["request"], r["depth"], n)
        if not all(
            x.shape == y.shape and sha(x) == sha(y) for x, y in zip(flat, logical, strict=True)
        ):
            raise ValueError("FIA read differs from allocation-owned logical KV")
        seqs.append(
            dict(
                q=q[offset : offset + m].cpu(), k=flat[0], v=flat[1], table=spec["mapped_table"][i]
            )
        )
        offset += m
    idx = 0
    attend = ascend_attention._attend

    def verify(qs, ks, vs, mask=None, *, is_causal=False):
        nonlocal idx
        s = seqs[idx]
        m, n = len(s["q"]), len(s["k"])
        for operand, name in ((qs, "q"), (ks, "k"), (vs, "v")):
            expected = s[name].transpose(0, 1).unsqueeze(0)
            if operand.shape != expected.shape or sha(operand) != sha(expected):
                raise ValueError(f"legacy SDPA {name} differs in sequence {idx}")
        visible = torch.arange(n)[None, :] <= (n - m + torch.arange(m))[:, None]
        if not (
            (is_causal and m == n and mask is None)
            or (not is_causal and mask is not None and torch.equal(mask.cpu(), visible))
        ):
            raise ValueError("legacy SDPA visibility differs")
        idx += 1
        return attend(qs, ks, vs, mask, is_causal=is_causal)

    with patch.object(ascend_attention, "_attend", verify):
        alternate = shadow()
    if idx != len(seqs):
        raise ValueError("not all legacy operands were verified")
    return dict(spec=spec, seqs=seqs, fia=original.cpu(), sdpa=alternate.cpu())


class Capture:
    def __init__(self, out, mode, selected=None, identity=None):
        self.identity = identity
        self.out, self.mode, self.selected = out, mode, selected
        self.step = 0
        self.active = False
        self.position = None
        self.mask = None
        self.records = []
        self.schedule = []
        self.replacements = 0
        self.audited = 0
        self.logits = None
        self.first = None
        self.shadow = ascend_attention.AscendAttention()

    def slice(self, batch):
        if not self.active:
            return None
        a = dict(batch.allocations).get(TARGET)
        if a is None:
            return None
        indices = [i for i, (owner, _, _) in enumerate(batch.rows) if owner is a]
        if not indices:
            return None
        lo, hi = indices[0], indices[-1] + 1
        if hi - lo != len(indices):
            raise ValueError("noncontiguous target rows")
        _, depth, start = batch.rows[lo]
        return slice(lo, hi), depth, start

    @contextmanager
    def install(self, e):
        cache = e.cache_manager
        submit = e.executor.submit

        def scheduled(batch):
            self.step += 1
            rs = batch.requests
            self.schedule.append(
                [
                    batch.phase.value,
                    batch.loop_count,
                    [[i.request.request_id, i.token_start, i.token_count, i.depth] for i in rs],
                ]
            )
            self.active = False
            for row, i in enumerate(rs):
                if i.request.request_id == TARGET:
                    history = i.request.generated_token_ids
                    self.active = len(history) < 9
                    self.position = (row, list(history))
            return submit(batch)

        strategy = cache.attention.packed_pool_prefill
        attend = cache._attend_prepared
        write = cache._write_prepared

        def store(layer, batch, k, v):
            where = self.slice(batch)
            if where:
                sl, depth, start = where
                self.current = dict(
                    step=self.step,
                    layer=layer,
                    depth=depth,
                    start=start,
                    rows=sl.stop - sl.start,
                    key=sha(k[sl]),
                    value=sha(v[sl]),
                )
                self.records.append(self.current)
            return write(layer, batch, k, v)

        def attention(layer, batch, q, **kwargs):
            where = self.slice(batch)
            if where:
                sl, _, _ = where
                self.current["query"] = sha(q[sl])
                self.call = (layer, batch, sl, q)
            out = attend(layer, batch, q, **kwargs)
            if where:
                self.current["attention"] = sha(out[sl])
            return out

        def hidden(module, args, out):
            where = self.slice(args[2])
            if where:
                self.current.update(hidden_in=sha(args[0][where[0]]), hidden_out=sha(out[where[0]]))

        def logits(module, args, out):
            if self.active and self.schedule[-1][0] == "coda" and len(self.position[1]) == 8:
                if self.logits is not None or len(out) != len(self.schedule[-1][2]):
                    raise ValueError("ambiguous target logits row")
                row, history = self.position
                value = out[row].detach().cpu()
                torch.save(
                    dict(logits=value, hidden=args[0][row].cpu(), history=history, step=self.step),
                    self.out / "logits.pt",
                )
                top, ids = value.float().topk(10)
                self.logits = dict(
                    step=self.step,
                    history=history,
                    top10_ids=ids.tolist(),
                    top10_scores=top.tolist(),
                    argmax=int(value.argmax()),
                    s198=float(value[198]),
                    s447=float(value[447]),
                    margin=float(top[0] - top[1]),
                    gap447_198=float(value[447]) - float(value[198]),
                )

        def fused(q, k, v, **kw):
            if not self.active or not self.in_target_batch:
                return original(q, k, v, **kw)
            layer, batch, sl, rawq = self.call
            try:
                spec = audit_interface(cache, batch, layer, q, k, v, kw, self.mask)
            except ValueError as exc:
                save(
                    self.out / "interface_error.json",
                    dict(step=self.step, layer=layer, error=str(exc), ranges=ranges(batch)),
                )
                raise
            self.mask = kw["atten_mask"]
            self.audited += 1
            loc = dict(
                step=self.step,
                layer=layer,
                depth=self.current["depth"],
                start=self.current["start"],
            )
            spec["raw_query"] = descriptor(rawq)
            spec["location"] = loc
            spec["capture_environment"] = self.identity
            # Persist exact maps once per batch/depth; layer offset is verified every call.
            if layer == 0:
                meta.write(json.dumps(spec) + "\n")
            self.current["fia"] = True
            actual, aux = original(q, k, v, **kw)

            def alternate():
                return self.shadow.attend_metadata(
                    rawq, cache.key_cache[:, layer], cache.value_cache[:, layer], batch
                )

            if self.mode == "B1" and self.first is None:
                other = alternate()
                equal = sha(actual[sl]) == sha(other[sl])
                if not equal or self.audited == 1:
                    try:
                        fixture = selected_fixture(
                            cache, batch, spec, q, k, v, kw, alternate, actual
                        )
                    except ValueError as exc:
                        save(self.out / "interface_error.json", dict(spec=spec, error=str(exc)))
                        raise
                    if not equal:
                        self.first = loc
                    save(self.out / "call.json", spec)
                    torch.save(fixture, self.out / "call.pt")
            if self.mode == "all" or (self.mode == "one" and loc == self.selected):
                actual = actual.clone()
                actual[sl] = alternate()[sl]
                self.replacements += 1
            return actual, aux

        # The prepared descriptor passed to a fused operator belongs to this synchronous call.
        self.in_target_batch = False
        with ExitStack() as stack:
            meta = stack.enter_context((self.out / "fia_metadata.jsonl").open("w"))
            stack.enter_context(patch.object(e.executor, "submit", scheduled))
            stack.enter_context(patch.object(cache, "_write_prepared", store))

            def dispatch(layer, batch, q, **kw):
                self.in_target_batch = self.active and TARGET in dict(batch.allocations)
                return attention(layer, batch, q, **kw)

            stack.enter_context(patch.object(cache, "_attend_prepared", dispatch))
            for block in e.model_runner.model.model.layers:
                stack.callback(block.register_forward_hook(hidden).remove)
            stack.callback(e.model_runner.model.lm_head.register_forward_hook(logits).remove)
            if strategy is not None:
                original = strategy.fused_attention
                stack.enter_context(patch.object(strategy, "fused_attention", fused))
            yield
        save(
            self.out / "trace.json",
            dict(
                records=self.records,
                schedule=self.schedule,
                first_same_input_difference=self.first,
                audited_calls=self.audited,
                replacements=self.replacements,
                logits=self.logits,
            ),
        )
