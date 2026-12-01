"""Exercise the engine's KV manager with a real paged NPU op or a CPU contract double."""

import math

import pytest
import torch
from torch.nn import functional as F

from vllm_rlt.attention.backend import AttentionBackend, BackendCapabilities
from vllm_rlt.core.kv_cache_manager import KVCacheManager
from vllm_rlt.device import resolve_device
from vllm_rlt.kernels.ascend_attention import AscendAttention, AscendPagedPrefill

# Absolute starting position and query length, in packed request order.
SCENARIOS = [
    ("c4_h1", [(128, 16), (0, 144), (0, 144), (0, 144)], True),
    ("all_suffix", [(96, 32)] * 4, True),
    ("cold_ragged", [(0, 15), (0, 16), (0, 17)], True),
    ("mixed_q_and_kv", [(128, 16), (0, 96), (160, 32)], True),
    ("one_token_suffix", [(16, 1), (32, 17), (0, 31)], True),
    ("long_suffix", [(2048, 16), (64, 16)], True),
    ("cold_uniform", [(0, 32)] * 3, False),
    ("single_cold_later_chunk", [(16, 7)], False),
    ("single_cold_initial", [(0, 32)], False),
    ("decode", [(16, 1), (32, 1)], False),
]


def dense(q, k, v, start):
    # Full original request in FP32, independent of the paged operator metadata.
    causal = torch.arange(len(k))[None, :] <= (start + torch.arange(len(q)))[:, None]
    return F.scaled_dot_product_attention(
        q.float().transpose(0, 1),
        k.float().transpose(0, 1),
        v.float().transpose(0, 1),
        attn_mask=causal,
    ).transpose(0, 1)


def cpu_paged(q, keys, values, **args):
    assert args["input_layout"] == "TND" and args["block_size"] == 16
    assert args["num_heads"] == args["num_key_value_heads"] == 16
    assert args["sparse_mode"] == 3 and args["inner_precise"] == 0
    assert args["scale"] == 128**-0.5
    mask = args["atten_mask"]
    assert mask.shape == (2048, 2048) and mask.dtype == torch.bool
    assert mask[0, 1] and not mask[1, 0] and not mask[2, 2]
    outputs = []
    begin = 0
    for end, kv, table in zip(
        args["actual_seq_lengths"], args["actual_seq_lengths_kv"], args["block_table"], strict=True
    ):
        pages = table[: math.ceil(kv / 16)].long()
        k = keys[pages].view(-1, 16, 128)[:kv]
        v = values[pages].view(-1, 16, 128)[:kv]
        outputs.append(dense(q[begin:end], k, v, kv - (end - begin)))
        begin = end
    assert begin == len(q)
    return torch.cat(outputs).to(q.dtype), None


@pytest.mark.parametrize("device_name", ["cpu", pytest.param("npu:0", marks=pytest.mark.npu)])
@pytest.mark.parametrize("case,spans,fuses", SCENARIOS, ids=[s[0] for s in SCENARIOS])
@torch.inference_mode()
def test_varlen_pool_attention(device_name, case, spans, fuses):
    device = resolve_device(device_name)
    if device_name == "cpu":
        operator = cpu_paged
    else:
        import torch_npu

        torch.npu.set_device(device)
        operator = torch_npu.npu_fused_infer_attention_score

    def checked_operator(q, k, v, **kwargs):
        # Full pool aliases, including the second layer; no layer repack or gather.
        assert k.data_ptr() == cache.key_cache.data_ptr()
        assert v.data_ptr() == cache.value_cache.data_ptr()
        assert kwargs["block_table"].dtype == torch.int32
        return operator(q, k, v, **kwargs)

    strategy = AscendPagedPrefill(checked_operator)
    backend = AttentionBackend(
        AscendAttention(),
        BackendCapabilities(packed_prefill=True),
        {"selected_backend": "ascend_eager"},
        strategy,
    )
    layers, loops = 2, 4
    blocks = loops * sum(math.ceil((s + n) / 16) for s, n in spans)
    cache = KVCacheManager(
        layers, 16, 128, blocks, 16, loops, device=device, dtype=torch.bfloat16, attention=backend
    )
    generator = torch.Generator().manual_seed(421559278)

    def tensor(rows):
        return torch.randn(rows, 16, 128, generator=generator).to(torch.bfloat16)

    query = tensor(sum(n for _, n in spans))
    ids, depths, positions = [], [], []
    # Use separate logical sequences and recurrence planes across the batch.
    for i, (start, n) in enumerate(spans):
        rid = str(i)
        assert cache.allocate(rid, start + n)
        ids.extend([rid] * n)
        depths.extend([i % loops] * n)
        positions.extend(range(start, start + n))
    batch = cache._prepare_batch(ids, depths, positions, for_write=False, packed_prefill=True)
    with pytest.raises(RuntimeError, match="uninitialized KV history"):
        cache._attend_prepared(0, batch, query.to(device))
    assert strategy.calls == 0
    for layer in range(layers):
        references = []
        begin = 0
        for i, (start, n) in enumerate(spans):
            kv = start + n
            k, v = tensor(kv), tensor(kv)
            cache.write(
                layer, [str(i)] * kv, [i % loops] * kv, list(range(kv)), k.to(device), v.to(device)
            )
            references.append(dense(query[begin : begin + n], k, v, start))
            begin += n
        out = cache._attend_prepared(layer, batch, query.to(device))
        torch.testing.assert_close(out.cpu().float(), torch.cat(references), atol=0.016, rtol=0.02)
    assert strategy.calls == (layers if fuses else 0)
    assert strategy.plans == int(fuses)
    cache.free("0")
    with pytest.raises(RuntimeError, match="stale"):
        cache._attend_prepared(0, batch, query.to(device))
    assert strategy.calls == (layers if fuses else 0)


@pytest.mark.parametrize("device_name", ["cpu", pytest.param("npu:0", marks=pytest.mark.npu)])
@pytest.mark.parametrize(
    "prefix_len,chunks,layers,loops",
    [
        (96, (32, 8, 1), 2, 4),
        *((96, (n,), 1, 1) for n in (1, 15, 17, 31, 33)),
        (3072, (256, 256, 256, 256), 1, 1),
    ],
    ids=["four_depths", "q1", "q15", "q17", "q31", "q33", "w3_chunks"],
)
@torch.inference_mode()
def test_single_hit_across_chunks_and_decode(device_name, prefix_len, chunks, layers, loops):
    device = resolve_device(device_name)
    operator = cpu_paged
    if device.type == "npu":
        import torch_npu

        torch.npu.set_device(device)
        operator = torch_npu.npu_fused_infer_attention_score

    strategy = AscendPagedPrefill(operator)
    backend = AttentionBackend(
        AscendAttention(),
        BackendCapabilities(packed_prefill=True),
        {"selected_backend": "ascend_eager"},
        strategy,
    )
    total = prefix_len + sum(chunks)
    cache = KVCacheManager(
        layers,
        16,
        128,
        loops * math.ceil(total / 16),
        16,
        loops,
        device=device,
        dtype=torch.bfloat16,
        attention=backend,
        enable_prefix_caching=True,
    )
    gen = torch.Generator().manual_seed(797543261)
    k, v = [torch.randn(layers, loops, total, 16, 128, generator=gen).bfloat16() for _ in range(2)]
    q = torch.randn(total, 16, 128, generator=gen).bfloat16()
    assert cache.allocate("donor", prefix_len)
    for layer in range(layers):
        for depth in range(loops):
            cache.write(
                layer,
                ["donor"] * prefix_len,
                [depth] * prefix_len,
                list(range(prefix_len)),
                k[layer, depth, :prefix_len].to(device),
                v[layer, depth, :prefix_len].to(device),
            )
    cache.publish_prefix("donor", list(range(prefix_len)), prefix_len)
    cache.free("donor")
    prefix = cache.lookup_prefix(list(range(total)))
    assert len(prefix) == prefix_len // 16 and cache.allocate("target", total, prefix=prefix)

    start = prefix_len
    for n in chunks:
        end = start + n
        for depth in range(loops):
            ids, depths, pos = ["target"] * n, [depth] * n, list(range(start, end))
            batch = cache._prepare_batch(ids, depths, pos, for_write=False, packed_prefill=True)
            before = strategy.calls
            before_sdpa = cache.attention.kernel.sdpa_calls
            query = q[start:end].to(device)
            for layer in range(layers):
                with pytest.raises(RuntimeError, match="uninitialized KV history"):
                    cache._attend_prepared(layer, batch, query)
                cache.write(
                    layer,
                    ids,
                    depths,
                    pos,
                    k[layer, depth, start:end].to(device),
                    v[layer, depth, start:end].to(device),
                )
                actual = cache._attend_prepared(layer, batch, query)
                ref = dense(q[start:end], k[layer, depth, :end], v[layer, depth, :end], start)
                torch.testing.assert_close(actual.cpu().float(), ref, atol=0.016, rtol=0.02)
            assert strategy.calls - before == (layers if n > 1 else 0)
            assert cache.attention.kernel.sdpa_calls - before_sdpa == (layers if n == 1 else 0)
        start = end

    def private_pages():
        return {
            page for d in range(loops) for page in cache.get_block_table("target", d)[len(prefix) :]
        }

    original_pages = private_pages()
    cache.free("target")
    with pytest.raises(RuntimeError, match="stale"):
        cache._attend_prepared(0, batch, query)
    assert cache.num_used_blocks == 0
    if chunks != (33,):
        return
    # The same request ID claims exactly the same physical suffix pages again.
    assert cache.allocate("target", total, prefix=prefix)
    assert original_pages and private_pages() == original_pages
    before = strategy.calls
    with pytest.raises(RuntimeError, match="stale"):
        cache._attend_prepared(0, batch, query)
    assert strategy.calls == before
    n = chunks[0]
    ids, depths, pos = ["target"] * n, [0] * n, list(range(prefix_len, prefix_len + n))
    fresh = cache._prepare_batch(ids, depths, pos, for_write=False, packed_prefill=True)
    query = q[prefix_len : prefix_len + n].to(device)
    with pytest.raises(RuntimeError, match="uninitialized KV history"):
        cache._attend_prepared(0, fresh, query)
    # Different contents in the recycled pages make a stale mapping observable.
    changed_v = v[0, 0, : prefix_len + n].clone()
    changed_v[prefix_len:] += 8
    cache.write(
        0,
        ids,
        depths,
        pos,
        k[0, 0, prefix_len : prefix_len + n].to(device),
        changed_v[prefix_len:].to(device),
    )
    result = cache._attend_prepared(0, fresh, query)
    ref = dense(query.cpu(), k[0, 0, : prefix_len + n], changed_v, prefix_len)
    torch.testing.assert_close(result.cpu().float(), ref, atol=0.016, rtol=0.02)
    assert strategy.calls == before + 1
    cache.free("target")
    assert cache.num_used_blocks == 0


@pytest.fixture
def cpu_ouro_engine(monkeypatch):
    # Keep the real scheduler, prompt publication, four loops, model layers and decode.
    # Only emulate the device selection and the BF16 FIA operator.
    from dataclasses import replace

    from vllm_rlt.engine import stage_engine
    from vllm_rlt.models.ouro import OuroConfig, OuroForCausalLM

    model = (
        OuroForCausalLM(
            OuroConfig(hidden_size=32, intermediate_size=32, num_hidden_layers=1, vocab_size=128)
        )
        .to(torch.bfloat16)
        .eval()
    )

    def build(model, *, execution_config, **kwargs):
        strategy = AscendPagedPrefill(cpu_paged) if execution_config.ascend_paged_prefill else None
        backend = AttentionBackend(
            AscendAttention(),
            BackendCapabilities(packed_prefill=True),
            {"selected_backend": "ascend_eager"},
            strategy,
        )
        monkeypatch.setattr(stage_engine, "create_backend", lambda *args, **kw: backend)
        monkeypatch.setattr(stage_engine, "packed_prefill_eligible", lambda *args, **kw: True)
        return stage_engine.StageEngine(
            model, execution_config=replace(execution_config, ascend_paged_prefill=False), **kwargs
        )

    return model, build


@pytest.mark.parametrize(
    "case",
    ["c4_h1", "mixed", "one_token_suffix", "cold_uniform", "single", "w2_shape", "long_suffix"],
)
@torch.inference_mode()
def test_ouro_scheduler_to_paged_prefill_on_cpu(case, monkeypatch, cpu_ouro_engine):
    from benchmarks import ascend_varlen_prefill as bench

    model, build = cpu_ouro_engine
    monkeypatch.setattr(bench, "StageEngine", build)
    params = bench.SamplingParams(
        temperature=0, min_loops=4, max_loops=4, max_tokens=2, exit_threshold=1.0, ignore_eos=True
    )
    old = bench.run_arm(model, case, 797543261, "legacy", params)
    new = bench.run_arm(model, case, 797543261, "paged", params)
    assert old["issues"] == new["issues"] == []
    assert bench.compare(old, new)["same_inputs"]
    assert old["prefill_sdpa_calls"] > 0
    if new["fia_calls"]:
        assert new["prefill_sdpa_calls"] == 0
        assert len(new["prefill_batches"]) == 1
    if case == "c4_h1":
        off = bench.run_arm(model, case, 797543261, "off", params)
        assert off["issues"] == [] and off["hits"] == [0] * 4
        assert off["input_sha256"] == new["input_sha256"]
        assert old["prefill_sdpa_calls"] == 4 * new["fia_calls"]
    assert old["output_tok_s"] > 0 and new["ttft_p50_ms"] > 0


@pytest.mark.parametrize("changes", [{"page": 128}, {"packed": False}, {"streams": True}])
def test_invalid_paged_prefill_configuration(changes):
    from tests.test_device import npu_model_stub
    from vllm_rlt import CacheConfig, ExecutionConfig
    from vllm_rlt.engine.stage_engine import StageEngine

    model = npu_model_stub(num_attention_heads=16, num_key_value_heads=16, head_dim=128)
    with pytest.raises(ValueError, match="Ascend paged prefill"):
        StageEngine(
            model,
            attention_backend="ascend_eager",
            cache_config=CacheConfig(block_size=changes.get("page", 16), num_blocks=8),
            execution_config=ExecutionConfig(
                ascend_paged_prefill=True,
                multi_stream=changes.get("streams", False),
                packed_prefill=changes.get("packed", True),
            ),
        )


@pytest.mark.parametrize("hot", [0, 2, 4])
@torch.inference_mode()
def test_prefix_benefit_same_backend_queued_and_chunked(hot, monkeypatch, cpu_ouro_engine):
    from benchmarks import ascend_prefix_benefit as bench

    model, build = cpu_ouro_engine
    monkeypatch.setattr(bench, "StageEngine", build)
    shape = bench.Workload(length=64, outputs=2, clients=4, residents=2, prefix=48, hot_clients=hot)
    off, on = [bench.measure_arm(model, shape, 797543261, 32, enabled) for enabled in (False, True)]
    assert off["ascend_paged_prefill"] and on["ascend_paged_prefill"]
    assert off["num_blocks"] == on["num_blocks"]
    assert off["prefill_rows"] == 256 and on["prefill_rows"] == 256 - hot * 48
    assert off["hit_tokens"] == 0 and on["hit_tokens"] == hot * 48
    assert off["output_tokens"] == on["output_tokens"] == 8
    pair = bench.paired(off, on)
    both = bench.summary([dict(off=off, on=on, pair=pair)])
    assert both["on_hit_fraction"] == hot * 48 / 256
    assert pair["on_with_primer_vs_off_pct"] < pair["output_tok_s_change_pct"]


@torch.inference_mode()
def test_last_hot_request_after_cold_churn_retains_two_donor_pages(monkeypatch, cpu_ouro_engine):
    from benchmarks import ascend_prefix_benefit as bench

    model, build = cpu_ouro_engine
    monkeypatch.setattr(bench, "StageEngine", build)
    work = bench.Workload(64, 2, 4, 2, 48, 1)
    batch_run = bench.batch_run
    hits = []

    def observe(engine, prompts, params, *, tag):
        if tag == "target":
            cache = engine.cache_manager
            keys = list(cache._prefix_keys(prompts[-1][:48]))
            assert all(k in cache._prefixes for k in keys)
            lookup = cache.lookup_prefix

            def audit_lookup(tokens):
                pages = lookup(tokens)
                if list(tokens) == prompts[-1]:
                    hits.append((keys[0] in cache._prefixes, len(pages)))
                return pages

            monkeypatch.setattr(cache, "lookup_prefix", audit_lookup)
        return batch_run(engine, prompts, params, tag=tag)

    monkeypatch.setattr(bench, "batch_run", observe)
    with pytest.raises(
        RuntimeError, match=r"observed hits \[0, 0, 0, 32\], expected \[0, 0, 0, 48\]"
    ):
        bench.measure_arm(model, work, 797543261, 32, True)
    assert hits and hits[-1] == (True, 2)


@torch.inference_mode()
def test_tail_publication_ab_runs_the_real_scheduler(monkeypatch, cpu_ouro_engine):
    from benchmarks import ascend_full_tail as bench
    from benchmarks.ascend_prefix_benefit import Workload

    model, build = cpu_ouro_engine
    monkeypatch.setattr(bench, "WORK", Workload(64, 4, 1, 1, 32, 1))
    monkeypatch.setattr(bench, "CHUNK", 32)
    cache_config = bench.CacheConfig(block_size=16, num_blocks=40, enable_prefix_caching=True)
    runs = []
    for arm, hits, chunks in [("A", 16, 2), ("B", 32, 1)]:
        engine = build(
            model,
            cache_config=cache_config,
            scheduler_config=bench.SchedulerConfig(
                max_num_seqs=1, prefill_chunk_size=32, max_num_batched_tokens=32
            ),
            execution_config=bench.ExecutionConfig(
                packed_prefill=True, ascend_paged_prefill=True, multi_stream=False, use_uva=False
            ),
        )
        try:
            row = bench.exercise(engine, arm, bench.SEED, cache_config)
        finally:
            engine.close()
        assert row["issues"] == []
        assert row["published_tokens"] == row["hit_tokens"] == hits
        assert row["target_chunks"] == chunks
        assert len(row["scores"]) == 4
        runs.append(dict(row, physical_card="0"))
    assert bench.compare(*runs)["same_fixture"]
    # Exercise the diagnostic report independently of this fixture's greedy margin.
    from copy import deepcopy

    changed = deepcopy(runs[1])
    changed["target"]["tokens"][0][0] = runs[0]["target"]["tokens"][0][0] + 1
    pair = bench.compare(runs[0], changed)
    assert pair["status"] == "DIAGNOSTIC" and pair["first_token_difference"]["position"] == 1
    assert pair["logits_at_difference"]["B"] == changed["scores"][0]


@torch.inference_mode()
def test_primer_cost_same_target_and_different_publication_counts(monkeypatch, cpu_ouro_engine):
    from copy import deepcopy

    from benchmarks import ascend_full_tail as bench
    from benchmarks.ascend_prefix_benefit import Workload

    model, build = cpu_ouro_engine
    work = Workload(256, 4, 1, 1, 192, 1)
    monkeypatch.setattr(bench, "WORK", work)
    monkeypatch.setattr(bench, "CHUNK", 16)
    cache_config = bench.CacheConfig(block_size=16, num_blocks=136, enable_prefix_caching=True)
    runs = []
    for arm, primer_rows in (("A", 256), ("B", 192)):
        engine = build(
            model,
            cache_config=cache_config,
            scheduler_config=bench.SchedulerConfig(
                max_num_seqs=1, prefill_chunk_size=16, max_num_batched_tokens=16
            ),
            execution_config=bench.ExecutionConfig(
                packed_prefill=True, ascend_paged_prefill=True, multi_stream=False, use_uva=False
            ),
        )
        try:
            row = bench.exercise(engine, arm, bench.SEED, cache_config, primer_cost=True)
        finally:
            engine.close()
        assert row["issues"] == []
        assert row["stages"]["primer"]["hits"] == [0]
        assert row["primer_prefill_rows"] == row["published_tokens"] == primer_rows
        assert row["primer_chunks"] == row["published_pages"] == primer_rows // 16
        assert (row["hit_tokens"], row["target_prefill_rows"], row["target_chunks"]) == (192, 64, 4)
        assert row["target"]["fia_calls"] == 16  # one model layer, four loop depths
        assert row["target"]["prefill_sdpa_calls"] == 0 and row["checks"]["drained"]
        m = row["metrics"]
        assert m["primer_plus_ttft_ms"] == m["primer_ms"] + m["ttft_ms"]
        assert m["primer_plus_e2e_ms"] == m["primer_ms"] + m["e2e_ms"]
        runs.append(dict(row, physical_card="0"))

    a, b = runs
    pair = bench.compare(a, b, primer_cost=True)
    assert pair["same_fixture"] and pair["observations"]["B"]["target_fia_calls"] == 16
    # Different primers can generate different tokens without invalidating a matching target.
    changed = deepcopy(b)
    changed["target"]["tokens"] = a["target"]["tokens"]
    changed["stages"]["primer"]["tokens"] = [[a["stages"]["primer"]["tokens"][0][0] + 1]]
    pair = bench.compare(a, changed, primer_cost=True)
    assert pair["primer_difference"] and pair["status"] == "PASS"
    changed["target"]["tokens"] = [[t + 1 for t in a["target"]["tokens"][0]]]
    assert bench.compare(a, changed, primer_cost=True)["status"] == "DIAGNOSTIC"
    changed["inputs"]["donor_sha256"] = "different donor"
    assert bench.compare(a, changed, primer_cost=True)["status"] == "FAIL"


@pytest.mark.parametrize("state", ["HIT", "OFF", "MISS"])
@torch.inference_mode()
def test_single_fia_ab_full_generation(state, monkeypatch, cpu_ouro_engine):
    from benchmarks import ascend_single_fia_ab as bench
    from benchmarks.ascend_prefix_benefit import Workload
    from benchmarks.ascend_w1_eight_cards import measured_stages

    model, build = cpu_ouro_engine
    # Exercise multiple nonzero chunks even in the cold controls.
    monkeypatch.setattr(bench, "CHUNK", 16)
    monkeypatch.setattr(bench, "StageEngine", build)
    work = Workload(64, 4, 1, 1, 32, 1)
    a = bench.run_arm(model, work, 797543261, "A", state)
    phases = {}
    b = bench.run_arm(
        model, work, 797543261, "B", state, run_batch=measured_stages(bench.batch_run, phases, {})
    )
    assert list(phases) == ["warm-donor", "warm", "primer", "target"]
    assert all(p["wall_s"] > 0 and p["end_ns"] > p["start_ns"] for p in phases.values())
    assert phases["target"]["ttft_p50_ms"] == b["ttft_p50_ms"]
    assert a["issues"] == b["issues"] == []
    assert a["target_sha256"] == b["target_sha256"] and a["donor_sha256"] == b["donor_sha256"]
    assert a["pool_blocks"] == b["pool_blocks"]
    assert a["hits"] == b["hits"] == ([32] if state == "HIT" else [0])
    for row in (a, b):
        assert row["completions"]["target-0"] == dict(
            output_length=4, exit_depths=[4] * 4, finish_reason="length"
        )
        assert row["decode_sdpa_calls"] == row["expected_decode_sdpa_calls"] == 12
        assert row["live_blocks_after"] == 0
    assert a["fia_calls"] == 0
    assert len(a["tokens"][0]) == len(b["tokens"][0]) == 4
    if state == "HIT":
        assert a["prefill_sdpa_calls"] == b["fia_calls"] == 8
    else:
        assert b["fia_calls"] == 0 and a["tokens"] == b["tokens"]


@torch.inference_mode()
def test_generated_dialogue_experiment(monkeypatch, cpu_ouro_engine):
    from copy import deepcopy

    from benchmarks import ascend_generated_kv as bench

    model, build = cpu_ouro_engine
    monkeypatch.setattr(bench, "CHUNK", 32)
    monkeypatch.setattr(bench, "POOL", 96)
    monkeypatch.setattr(bench, "StageEngine", build)
    case = bench.Dialogue(32, 33, 8, 4)
    rows, diagnostics = {}, {}
    for arm, hit in zip("ABC", (0, 32, 64), strict=True):
        engine = bench.build_engine(model, arm)
        engine._publish_generated_kv = arm == "C"
        try:
            diagnostics[arm] = {}
            row = bench.exercise(engine, arm, case, bench.PERF_SEED, diagnostics[arm])
            assert not row["issues"], row
            assert row["first_computed_tokens"] == 64 and row["second"]["hit_tokens"] == hit
            assert row["extra_physical_blocks"] == (8 if arm == "C" else 0)
            rows[arm] = row
        finally:
            engine.close()
    assert bench.compare(rows["B"], rows["C"])["same_second_input"]
    evidence = bench.numeric_report(diagnostics["A"], diagnostics["C"], same=True)
    assert evidence["finite"] and len(evidence["kv"]) == 4
    different = deepcopy(rows["C"])
    different["first"]["tokens"][0][0] += 1
    pair = bench.compare(rows["B"], different)
    assert pair["status"] == "DIAGNOSTIC" and not pair["metrics"]
    different = deepcopy(rows["C"])
    different["second"]["tokens"][0][0] = rows["B"]["second"]["tokens"][0][0] + 1
    pair = bench.compare(rows["B"], different)
    assert pair["status"] == "DIAGNOSTIC" and pair["second_difference"]["position"] == 1


@torch.inference_mode()
def test_generated_leaf_under_pressure_uses_existing_paged_dispatch(cpu_ouro_engine):
    from benchmarks import ascend_leaf_eviction as bench

    model, build = cpu_ouro_engine
    engine = build(
        model,
        cache_config=bench.CacheConfig(block_size=16, num_blocks=40, enable_prefix_caching=True),
        scheduler_config=bench.SchedulerConfig(
            max_num_seqs=1, prefill_chunk_size=256, max_num_batched_tokens=256
        ),
        execution_config=bench.ExecutionConfig(
            packed_prefill=True, ascend_paged_prefill=True, multi_stream=False, use_uva=False
        ),
    )
    try:
        engine._publish_generated_kv = True
        row = bench.exercise(engine, "leaf", "medium")
        assert not row["issues"]
        assert row["revisit"]["fia_calls"] == 4  # one layer, four loop depths
        assert row["pressure_claims"][0]["index_after_claim"]["entries"] == 4
        assert row["revisit"]["hits"] == 64 and row["physically_reclaimed"] == 8
    finally:
        engine.close()
