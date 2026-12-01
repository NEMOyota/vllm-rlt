"""Phase2.4 bounded two-turn observers, local to the diagnostic process."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from benchmarks import ascend_generated_kv as turn
from benchmarks.ascend_phase2.w4_capture import audit_interface, selected_fixture
from benchmarks.fia_hit_replay import replay
from benchmarks.incremental_prefix_hash import save
from benchmarks.w4_fia_replay import metric, sha
from vllm_rlt.kernels import ascend_attention
from vllm_rlt.kernels.ascend_attention import AscendAttention

FIRST, SECOND = "first-0", "second-0"


class Life:
    def __init__(self, case):
        self.case = case
        self.end = (case.prompt + case.generated - 1) // 16 * 16
        self.states = {}
        self.history = []

    def take(self, cache, phase, allocation):
        if phase in self.states:
            raise ValueError(f"duplicate lifecycle point {phase}")
        start = self.case.prompt // 16
        groups = list(zip(*allocation.block_tables, strict=True))
        # Inspect the index directly. Performing another lookup would mutate LRU order.
        indexed = list(
            turn.snapshot(
                cache, self.history[: self.end] if phase == "before_release" else self.history
            )
        )
        publication = phase != "before_publish"
        owner = phase != "cache_only"
        want = self.end // 16 if publication else start
        if indexed != groups[:want] or len(set(b for g in groups for b in g)) != 4 * len(groups):
            raise ValueError(f"{phase}: published extent, physical page identity or alias")
        state = dict(
            groups=groups[start : self.end // 16],
            indexed_tokens=16 * len(indexed),
            logical_interval=[self.case.prompt, self.end],
            depths=[],
        )
        self.states[phase] = state
        for depth in range(4):
            ids = [g[depth] for g in state["groups"]]
            refs = [cache._refs[b] for b in ids]
            frontiers = [w.prefix for w in allocation.written[depth]]
            state["depths"].append(dict(refs=refs, frontiers=frontiers))
            if refs != [int(publication) + int(owner)] * len(ids) or any(
                b in cache._free_blocks for b in ids
            ):
                raise ValueError(f"{phase}: reference count or premature release at depth {depth}")
            if phase in ("before_publish", "cache_only"):
                if any(f != len(self.history) - 1 for f in frontiers) or any(
                    len(self.history) - 1 in w for w in allocation.written[depth]
                ):
                    raise ValueError("unforwarded generation token or incomplete donor write")
            elif min(frontiers) < self.end:
                raise ValueError("borrowed extent not initialized")
            # Bound transfer memory to a single page. Each hash covers all layer/token/head bytes.
            values = {
                k: [sha(pool[b]) for b in ids]
                for k, pool in (("k", cache.key_cache), ("v", cache.value_cache))
            }
            state["depths"][-1].update(values)

    @contextmanager
    def observe(self, c):
        publish, free, allocate = c.publish_generated_prefix, c.free, c.allocate

        def publication(rid, prompt, generated):
            if rid == FIRST:
                self.history = list(prompt) + list(generated)
                self.take(c, "before_publish", c._allocations[rid])
            return publish(rid, prompt, generated)

        def release(rid):
            if rid == SECOND:
                self.take(c, "before_release", c._allocations[rid])
            a = c._allocations.get(rid)
            result = free(rid)
            if rid == FIRST:
                if rid in c._allocations:
                    raise ValueError("donor still owns its allocation after release")
                self.take(c, "cache_only", a)
            return result

        def admission(rid, *args, **kw):
            ok = allocate(rid, *args, **kw)
            if ok and rid == SECOND:
                a = c._allocations[rid]
                if a.reused_prefix_tokens != self.end:
                    raise ValueError("borrowed frontier changed")
                self.take(c, "borrowed", a)
            return ok

        with (
            patch.object(c, "free", release),
            patch.object(c, "allocate", admission),
            patch.object(c, "publish_generated_prefix", publication),
        ):
            yield
        if list(self.states) != ["before_publish", "cache_only", "borrowed", "before_release"]:
            raise ValueError("incomplete generated-KV lifecycle")


def unchanged(states):
    before = states["before_publish"]
    return all(
        s["groups"] == before["groups"]
        and all(
            (d["k"], d["v"]) == (b["k"], b["v"])
            for d, b in zip(s["depths"], before["depths"], strict=True)
        )
        for s in states.values()
    )


@contextmanager
def sample_fia(engine, folder, evidence):
    """One real second-turn HIT sample. Never substitute the model's attention result."""
    c = engine.cache_manager
    strategy = c.attention.packed_pool_prefill
    op, attend = strategy.fused_attention, c._attend_prepared
    current = None

    def dispatch(layer, batch, q, **kw):
        nonlocal current
        if (
            not evidence
            and layer == 0
            and batch.packed_ranges
            and SECOND in dict(batch.allocations)
        ):
            current = (layer, batch, q)
        try:
            return attend(layer, batch, q, **kw)
        finally:
            current = None

    def fused(q, k, v, **kw):
        actual, aux = op(q, k, v, **kw)
        if current is not None:
            layer, batch, raw = current
            spec = audit_interface(c, batch, layer, q, k, v, kw, None, target=SECOND)
            if spec["ranges"][0]["depth"] != 0 or sha(q) != sha(raw):
                raise ValueError("unexpected selected HIT call")

            def shadow():
                return AscendAttention().attend_metadata(
                    raw, c.key_cache[:, layer], c.value_cache[:, layer], batch
                )

            frozen = selected_fixture(c, batch, spec, q, k, v, kw, shadow, actual)
            torch.save(frozen, folder / "fia.pt")
            evidence.update(spec=spec)
        return actual, aux

    with (
        patch.object(c, "_attend_prepared", dispatch),
        patch.object(strategy, "fused_attention", fused),
    ):
        yield
    if not evidence:
        raise ValueError("missing real second-turn FIA sample")


@contextmanager
def sample_sdpa(engine, evidence):
    """Actual disabled-path operands, compared to the enabled replay at the same location."""
    cache = engine.cache_manager
    attend = cache._attend_prepared
    raw = ascend_attention._attend

    def dispatch(layer, batch, q, **kw):
        if (
            evidence
            or layer != 0
            or not batch.packed_ranges
            or SECOND not in dict(batch.allocations)
        ):
            return attend(layer, batch, q, **kw)
        (seq,) = batch.packed_ranges

        def record(qs, ks, vs, mask=None, *, is_causal=False):
            visible = torch.arange(seq.end)[None, :] <= torch.arange(seq.start, seq.end)[:, None]
            if seq.depth != 0 or is_causal or mask is None or not torch.equal(mask.cpu(), visible):
                raise ValueError("unexpected real B0/C0 suffix SDPA mask")
            result = raw(qs, ks, vs, mask, is_causal=is_causal)
            tensors = {key: t[0].transpose(0, 1) for key, t in (("q", qs), ("k", ks), ("v", vs))}
            evidence.update(
                qkv_sha={key: sha(t) for key, t in tensors.items()},
                sdpa_sha=sha(result[0].transpose(0, 1)),
            )
            return result

        with patch.object(ascend_attention, "_attend", record):
            return attend(layer, batch, q, **kw)

    with patch.object(cache, "_attend_prepared", dispatch):
        yield
    if not evidence:
        raise ValueError("missing disabled-path SDPA sample")


@contextmanager
def focus_logits(engine, position, competitors, folder, data):
    submit = engine.executor.submit
    history = None

    def scheduled(batch):
        nonlocal history
        if len(batch.requests) == 1 and batch.phase.value == "coda":
            r = batch.requests[0].request
            if r.request_id == SECOND and len(r.generated_token_ids) == position - 1:
                history = list(r.generated_token_ids)
        try:
            return submit(batch)
        finally:
            history = None

    def hook(module, args, out):
        if history is None:
            return
        if data or len(out) != 1:
            raise ValueError("ambiguous CODA row")
        x = out[0].detach().cpu()
        hidden = args[0][0].detach().cpu()
        if not (torch.isfinite(x).all() and torch.isfinite(hidden).all()):
            raise ValueError("nonfinite CODA evidence")
        vals, ids = x.float().topk(10)
        a, b = competitors
        data.update(
            history=history,
            position=position,
            argmax=int(x.argmax()),
            top10=list(zip(ids.tolist(), vals.tolist())),
            margin=float(vals[0] - vals[1]),
            scores={str(t): float(x[t]) for t in competitors},
            gap_b_minus_a=float(x[b]) - float(x[a]),
        )
        torch.save(dict(logits=x, hidden=hidden, history=history), folder / "head.pt")

    with (
        patch.object(engine.executor, "submit", scheduled),
        engine.model.lm_head.register_forward_hook(hook),
    ):
        yield
    if not data:
        raise ValueError("missing CODA evidence")


@contextmanager
def scan_generated_rows(cache, case, report):
    """Find the first unequal logical K/V row in depth 0, layer 0. At most two small slices."""
    end = (case.prompt + case.generated - 1) // 16 * 16
    free = cache.free
    first = None

    def release(rid):
        nonlocal first
        if rid in (FIRST, SECOND):
            x = tuple(t[case.prompt :].cpu().clone() for t in cache.read(0, rid, 0, end))
            if rid == FIRST:
                first = x
            else:
                mismatch = torch.stack(
                    [
                        (a.view(torch.int16) != b.view(torch.int16)).flatten(1).any(1)
                        for a, b in zip(first, x, strict=True)
                    ]
                ).any(0)
                ix = mismatch.nonzero().flatten()
                report.update(
                    depth=0,
                    layer=0,
                    interval=[case.prompt, end],
                    first_position=case.prompt + int(ix[0]) if len(ix) else None,
                    unequal_rows=len(ix),
                    decode_sha=[sha(t) for t in first],
                    second_sha=[sha(t) for t in x],
                    metrics={k: metric(a, b) for k, a, b in zip(("k", "v"), first, x, strict=True)},
                )
        return free(rid)

    with patch.object(cache, "free", release):
        yield


def control(model, j, folder):
    folder.mkdir()
    case = turn.CASES[j["case"]]
    arm, paged = j["policy"], j["paged"]
    engine = turn.build_engine(model, arm, paged=paged)
    strategy = engine.cache_manager.attention.packed_pool_prefill
    device = engine.cache_manager.device
    life = Life(case)
    head, op, scan, detail = {}, {}, {}, {}
    try:
        with ExitStack() as stack:
            stack.enter_context(focus_logits(engine, j["position"], j["competitors"], folder, head))
            if arm == "C":
                stack.enter_context(life.observe(engine.cache_manager))
            if arm in "BC" and paged:
                stack.enter_context(sample_fia(engine, folder, op))
            if arm in "BC" and not paged and j.get("trace_position") is None:
                stack.enter_context(sample_sdpa(engine, op))
            if j.get("trace_position") is not None:
                from benchmarks.ascend_phase2.turn_trace import aligned_trace

                stack.enter_context(aligned_trace(engine, folder, j["trace_position"], detail))
            elif arm in "BC" and not paged:
                stack.enter_context(scan_generated_rows(engine.cache_manager, case, scan))
            row = turn.exercise(engine, arm, case, j["seed"], paged=paged)
        if (
            row["issues"]
            or head["history"] != row["second"]["tokens"][0][: j["position"] - 1]
            or head["argmax"] != row["second"]["tokens"][0][j["position"] - 1]
        ):
            raise ValueError(f"unaligned CODA or execution checks: {row['issues']}")
        if life.states and life.history != row["prompt"] + row["first"]["tokens"][0]:
            raise ValueError("publication token history differs from completed donor")
        if life.states and not unchanged(life.states):
            raise ValueError("generated KV bits or pages changed across lifecycle")
    finally:
        engine.close()
        if life.states:
            save(folder / "lifecycle.json", life.states)
    if op and paged:
        frozen = torch.load(folder / "fia.pt", weights_only=True, map_location="cpu")
        op = replay(frozen, strategy.fused_attention, device)
        save(folder / "fia.json", op)
    return dict(
        row=row, head=head, life_verified=bool(life.states), operator=op, scan=scan, detail=detail
    )
