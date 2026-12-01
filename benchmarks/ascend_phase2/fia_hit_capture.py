"""Two single-request HIT diagnostics. Observe the existing engine and sample one real op."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from benchmarks.ascend_phase2.fixtures import FULL
from benchmarks.ascend_phase2.hit_controls import expected
from benchmarks.ascend_phase2.w4_capture import audit_interface, selected_fixture
from benchmarks.incremental_prefix_hash import save
from benchmarks.w4_fia_replay import sha
from vllm_rlt.kernels import ascend_attention

TARGET = "target-0"


def snapshot(cache, rid, hit):
    """Hash exactly the borrowed full blocks, all layers, in logical page order before release."""
    a = cache._allocations[rid]
    n = hit // cache.block_size
    if hit % cache.block_size or len(a.block_tables) != 4 or n < 1:
        raise ValueError("unexpected borrowed prefix geometry")
    all_pages = [p for table in a.block_tables for p in table]
    if len(set(all_pages)) != len(all_pages):
        raise ValueError("shared/private KV alias within the request or between loop depths")
    depths = []
    for depth, table in enumerate(a.block_tables):
        pages = list(table[:n])
        if len(set(pages)) != n or any(not 0 <= p < cache.num_blocks for p in pages):
            raise ValueError("missing, duplicate or invalid borrowed page")
        for layer in range(cache.num_layers):
            cache._require_prefix(a, layer, depth, hit)
        idx = torch.tensor(pages, device=cache.device)
        depths.append(
            dict(
                pages=pages,
                **{
                    name: sha(pool.index_select(0, idx))
                    for name, pool in (("k", cache.key_cache), ("v", cache.value_cache))
                },
            )
        )
    return dict(layers=cache.num_layers, hit=hit, depths=depths)


class Probe:
    def __init__(self, case, fia, out):
        self.case, self.fia, self.out = case, fia, out
        self.hit = expected(case, "D")[0][0]
        self.end = FULL[case.case].prefix + FULL[case.case].suffix
        self.proof = {}
        self.out.mkdir()

    @contextmanager
    def donor(self, e):
        cache = e.cache_manager
        free = cache.free

        def release(rid):
            if rid == "donor-0":
                if "donor" in self.proof or cache._allocations[rid].reused_prefix_tokens:
                    raise ValueError("donor not uniquely cold")
                self.proof["donor"] = snapshot(cache, rid, self.hit)
            return free(rid)

        with patch.object(cache, "free", release):
            yield

    @contextmanager
    def target(self, e):
        c = e.cache_manager
        allocate, free, attend, submit = c.allocate, c.free, c._attend_prepared, e.executor.submit
        kernel = c.attention.packed_pool_prefill
        if bool(kernel is not None) != self.fia:
            raise ValueError("wrong runtime attention path")
        audits = {}
        head = {}
        selected = {}
        history = None
        prefill = False
        current = None
        mask_checked = None
        n_fia = 0
        write = c._write_prepared
        self.proof.update(geometry=audits, logits=head, sample=selected)

        def admission(rid, *args, **kw):
            ok = allocate(rid, *args, **kw)
            if ok and rid == TARGET:
                a = c._allocations[rid]
                if a.reused_prefix_tokens != self.hit:
                    raise ValueError("unexpected admission hit")
                self.proof["borrowed"] = snapshot(c, rid, self.hit)
            return ok

        def release(rid):
            if rid == TARGET:
                self.proof["at_release"] = snapshot(c, rid, self.hit)
            return free(rid)

        def scheduled(batch):
            nonlocal history, prefill
            prefill = batch.phase.value == "prefill"
            history = None
            if batch.phase.value == "coda" and len(batch.requests) == 1:
                req = batch.requests[0].request
                if (
                    req.request_id == TARGET
                    and len(req.generated_token_ids) == self.case.position - 1
                ):
                    history = list(req.generated_token_ids)
            try:
                return submit(batch)
            finally:
                history = None
                prefill = False

        def logits(module, args, out):
            if history is None:
                return
            if head or len(out) != 1:
                raise ValueError("ambiguous target CODA")
            x = out[0].detach().cpu().clone()
            if not bool(torch.isfinite(x).all()):
                raise ValueError("nonfinite target logits")
            scores, ids = x.float().topk(2)
            a, b = self.case.cold, self.case.hit
            head.update(
                position=self.case.position,
                history=history,
                argmax=int(x.argmax()),
                top2=ids.tolist(),
                top2_scores=scores.tolist(),
                margin=float(scores[0] - scores[1]),
                scores={str(i): float(x[i]) for i in (a, b)},
                gap_hit_minus_cold=float(x[b]) - float(x[a]),
            )
            torch.save(dict(history=history, logits=x), self.out / "logits.pt")

        def store(layer, batch, k, v):
            result = write(layer, batch, k, v)
            if prefill and layer == 0 and batch.packed_ranges and batch.packed_ranges[0].depth == 0:
                stored = c.read(layer, TARGET, 0, self.end)
                if any(
                    sha(src) != sha(dst[self.hit :])
                    for src, dst in zip((k, v), stored, strict=True)
                ):
                    raise ValueError("sampled suffix KV write differs from the producer")
            return result

        def dispatch(layer, batch, q, **kw):
            nonlocal current
            if not prefill or not batch.packed_ranges or TARGET not in dict(batch.allocations):
                return attend(layer, batch, q, **kw)
            (seq,) = batch.packed_ranges
            depth = seq.depth
            if (seq.start, seq.end) != (self.hit, self.end):
                raise ValueError("unexpected prefill bounds")
            if layer == 0:
                if str(depth) in audits:
                    raise ValueError("duplicate HIT window")
                pos = list(range(self.hit, self.end))
                table = seq.allocation.block_tables[depth]
                n = (self.end + 15) // 16
                if not (
                    seq.allocation is c._allocations[TARGET]
                    and c.block_size == 16
                    and list(table[: self.hit // 16])
                    == self.proof["donor"]["depths"][depth]["pages"]
                    and len(set(table[:n])) == n
                    and batch.block_tables[0, :n].tolist() == list(table[:n])
                    and batch.position_ids.tolist() == pos
                    and batch.context_lengths.tolist() == [self.end]
                    and batch.cu_seqlens_q.tolist() == [0, len(pos)]
                    and batch.write_blocks.tolist() == [table[i // 16] for i in pos]
                    and batch.write_offsets.tolist() == [i % 16 for i in pos]
                ):
                    raise ValueError(
                        f"page table, suffix write or position mismatch at depth {depth}"
                    )
                audits[str(depth)] = dict(
                    pages=list(table[:n]), start=self.hit, end=self.end, q_rows=len(q)
                )
            current = layer, depth, batch, q
            try:
                if not self.fia and (depth, layer) == (0, 0):
                    with patch.object(ascend_attention, "_attend", sdpa):
                        return attend(layer, batch, q, **kw)
                return attend(layer, batch, q, **kw)
            finally:
                current = None

        raw_sdpa = ascend_attention._attend

        def sdpa(q, k, v, mask=None, *, is_causal=False):
            layer, depth, batch, rawq = current
            logical = c.read(layer, TARGET, depth, self.end)
            seq = {name: t[0].transpose(0, 1) for name, t in (("q", q), ("k", k), ("v", v))}
            if any(t.shape[0] != 1 for t in (q, k, v)) or selected:
                raise ValueError("ambiguous D0 sample")
            digests = {name: sha(x) for name, x in seq.items()}
            if digests != dict(q=sha(rawq), k=sha(logical[0]), v=sha(logical[1])):
                raise ValueError("D0 SDPA inputs differ from logical HIT Q/K/V")
            visible = torch.arange(self.end)[None, :] <= torch.arange(self.hit, self.end)[:, None]
            if (
                is_causal
                or mask is None
                or mask.dtype != torch.bool
                or not torch.equal(mask.cpu(), visible)
            ):
                raise ValueError("incorrect D0 HIT visibility")
            out = raw_sdpa(q, k, v, mask, is_causal=is_causal)
            selected.update(
                layer=layer, depth=depth, qkv_sha=digests, sdpa_sha=sha(out[0].transpose(0, 1))
            )
            return out

        def fused(q, k, v, **kw):
            nonlocal mask_checked, n_fia
            if current is None:
                return op(q, k, v, **kw)
            layer, depth, batch, rawq = current
            if n_fia != depth * c.num_layers + layer:
                raise ValueError("unexpected HIT layer order")
            n_fia += 1
            spec = audit_interface(c, batch, layer, q, k, v, kw, mask_checked, target=TARGET)
            mask_checked = kw["atten_mask"]
            if layer == 0:
                audits[str(depth)]["fia_mapped_table"] = spec["mapped_table"][0]
            actual, aux = op(q, k, v, **kw)
            if (depth, layer) == (0, 0):
                if selected or sha(q) != sha(rawq):
                    raise ValueError("ambiguous or altered HIT query")

                def shadow():
                    return ascend_attention.AscendAttention().attend_metadata(
                        rawq, c.key_cache[:, layer], c.value_cache[:, layer], batch
                    )

                frozen = selected_fixture(c, batch, spec, q, k, v, kw, shadow, actual)
                torch.save(frozen, self.out / "call.pt")
                save(self.out / "call.json", spec)
                selected.update(
                    layer=layer,
                    depth=depth,
                    qkv_sha={k: sha(frozen["seqs"][0][k]) for k in ("q", "k", "v")},
                    sdpa_sha=sha(frozen["sdpa"]),
                )
            return actual, aux

        with ExitStack() as stack:
            for obj, name, method in (
                (c, "allocate", admission),
                (c, "free", release),
                (c, "_write_prepared", store),
                (c, "_attend_prepared", dispatch),
                (e.executor, "submit", scheduled),
            ):
                stack.enter_context(patch.object(obj, name, method))
            if self.fia:
                op = kernel.fused_attention
                stack.enter_context(patch.object(kernel, "fused_attention", fused))
            stack.callback(e.model_runner.model.lm_head.register_forward_hook(logits).remove)
            yield dict(proof=self.proof)
        self.proof["target_fia_calls"] = n_fia
        if not selected or not head or set(audits) != {"0", "1", "2", "3"}:
            raise ValueError("missing HIT sample, CODA logits or loop coverage")
        if not self.proof["donor"] == self.proof["borrowed"] == self.proof["at_release"]:
            save(self.out / "kv_mismatch.json", self.proof)
            raise ValueError("borrowed prefix page IDs or bits changed")
