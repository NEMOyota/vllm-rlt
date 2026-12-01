"""Exercise the measurement path without an Ascend device."""

import os
from unittest.mock import patch

import pytest
import torch

from benchmarks import ascend_prefix_benefit as benefit
from benchmarks.p109_prefill_dense import run_stage
from benchmarks.p109_publication import drain_audit, observe_publication
from tests.test_ascend_varlen_prefill import cpu_ouro_engine  # noqa: F401
from vllm_rlt.core.kv_cache_manager import KVCacheManager


@pytest.mark.parametrize("mode", ["time", "counts"])
@torch.inference_mode()
def test_stage_runs_real_engine_and_fixed_pool(cpu_ouro_engine, mode):  # noqa: F811
    model, build = cpu_ouro_engine
    original = benefit.batch_run
    stages = {}

    def observe(engine, prompts, params, *, tag):
        row, stages[tag] = run_stage(
            original, engine, prompts, params, tag, mode, sorted(os.sched_getaffinity(0))
        )
        return row

    workload = benefit.Workload(64, 4, 4, 2, 32, 4)
    with patch.object(benefit, "StageEngine", build), patch.object(benefit, "batch_run", observe):
        c = benefit.measure_arm(
            model, workload, 797543261, 16, True, full_warmup=True, physical_blocks=132
        )
    d = stages["target"]
    assert c["num_blocks"] == d["drain"]["pool_blocks"] == 132 and not d["drain"]["issues"]
    assert d["raw"]["hits"] == [32] * 4 and d["request_chunks"] == 8
    assert d["logical_input_tokens"] == 256 and d["actual_prefill_tokens"] == 128
    assert all(e >= t for e, t in zip(d["raw"]["e2e_ms"], d["raw"]["ttft_ms"], strict=True))
    assert d["perf"]["request_s"] * d["perf"]["wall_s"] == pytest.approx(4)
    if mode == "counts":
        assert d["publication"]["total_hashes"] == 16
        assert d["publication"]["entries"]["publish_generated_prefix"]["hashes"] == 0
        assert d["publication"]["lookup_hashes"] > 0 and "publication_ms" not in d["perf"]
    else:
        assert d["perf"]["publication_ms"] > 0 and "total_hashes" not in d["publication"]


def test_epoch_rehash_counts_include_only_repeated_digests():
    c = KVCacheManager(1, 1, 1, 8, 16, 1, enable_prefix_caching=True)
    ids = list(range(64))
    assert c.allocate("live", 64)
    c.mark_imported_prefix("live", 64)
    with observe_publication(c, "counts") as stats:
        c.publish_prefix("live", ids, 32)
        assert c.allocate("cold", 64)
        c.mark_imported_prefix("cold", 64)
        c.publish_prefix("cold", [-1] * 64, 64)
        c.free("cold")
        assert c.allocate("pressure", 32)
        c.free("pressure")
        c.publish_prefix("live", ids, 64)
    assert stats["evictions"] == 4 and stats["epoch_invalidations"] == 1
    assert stats["epoch_rehashes"] == stats["repeated_publication_hashes"] == 2
    assert stats["total_hashes"] == 10
    c.free("live")
    assert not drain_audit(c)["issues"]


def test_w4_target_counting_with_real_fixed_pool():
    stats = replay_w4_publications()
    assert stats["total_hashes"] == 8192 + stats["epoch_rehashes"]
    assert stats["entries"]["publish_generated_prefix"]["hashes"] == 0


def replay_w4_publications():
    """CPU accounting fixture with fixed four-request waves and one event per chunk."""
    cache = KVCacheManager(24, 1, 1, 5280, 16, 4, enable_prefix_caching=True)
    w = benefit.WORKLOADS["W4"]
    donor, targets, _ = benefit.workload_inputs(w, 797543261, 32000)
    assert cache.allocate("primer", 4096)
    cache.mark_imported_prefix("primer", 4096)
    cache.publish_prefix("primer", donor, 4096)
    cache.free("primer")

    class Done:
        def query(self):
            return True

    with observe_publication(cache, "counts") as audit:
        for i in range(0, 32, 4):
            wave = [(f"target-{j}", targets[j]) for j in range(i, i + 4)]
            for rid, ids in wave:
                hit = cache.lookup_prefix(ids)
                assert len(hit) * 16 == 3072 and cache.allocate(rid, 4099, prefix=hit)
            for end in range(3328, 4097, 256):
                for rid, ids in wave:
                    cache.mark_imported_prefix(rid, end, start=end - 256)
                    cache.publish_prefix(rid, ids, end, Done())
                cache.poll_prefixes()
            for rid, ids in wave:
                cache.publish_generated_prefix(rid, ids, [1, 2, 3, 4])
                cache.free(rid)
    assert not drain_audit(cache)["issues"]
    return audit


def test_report_keeps_diagnostic_outputs_and_pairs_within_round(tmp_path):
    import json

    from benchmarks.p109_prefill_dense import PLAN
    from benchmarks.p109_prefill_report import summarize

    def write(filename, payload):
        (tmp_path / filename).write_text(json.dumps(payload))

    write(
        "manifest.json",
        dict(plan=PLAN, revisions={"A": "old", "B": "new"}, physical_card="0", affinity=[7]),
    )
    for label, mode, order in PLAN:
        for arm in order:
            schedule = [
                [[f"target-{i}", pos, 256] for i in range(32)] for pos in range(3072, 4096, 256)
            ]
            raw = dict(
                prefill_batches=schedule,
                tokens=[[1, 2, 3, 4] for _ in range(32)],
                hits=[3072] * 32,
                hit_tokens=98304,
                fia_calls=3072,
                prefill_sdpa_calls=0,
                live_blocks_after=0,
                issues=[],
            )
            perf = dict(
                request_s=1 if arm == "A" else 1.1,
                ttft_p50_ms=1,
                ttft_p95_ms=1,
                e2e_p95_ms=2,
                publication_ms=2 if arm == "A" else 1,
            )
            pub = dict(
                total_hashes=29696 if arm == "A" else 8192,
                lookup_hashes=6176,
                epoch_invalidations=0,
                epoch_rehashes=0,
                entries={"publish_generated_prefix": {"hashes": 0}},
            )
            rec = dict(
                mode=mode,
                identity=dict(visible="0"),
                revision="old" if arm == "A" else "new",
                cohort=dict(
                    num_blocks=5280,
                    block_size=16,
                    warmup_output_length=4,
                    input_sha256="input",
                    output_tokens=128,
                ),
                stages={
                    "target": dict(
                        raw=raw,
                        actual_prefill_tokens=32768,
                        logical_input_tokens=131072,
                        request_chunks=128,
                        drain=dict(pool_blocks=5280, issues=[]),
                        host=dict(affinity=[7]),
                        perf=perf,
                        publication=pub,
                    )
                },
            )
            write(f"{label}-{arm}.json", rec)
    report = summarize(tmp_path)
    assert report["status"] == "PASS" and report["formal_pairs"] == 2
    assert report["directions"]["request_s"]["improving_pairs"] == 2
    rec = json.loads((tmp_path / "audit-B.json").read_text())
    rec["stages"]["target"]["raw"]["tokens"][0][-1] = 99
    write("audit-B.json", rec)
    report = summarize(tmp_path)
    assert report["status"] == "DIAGNOSTIC" and report["formal_pairs"] == 0
    assert report["output_differences"][0]["position"] == 4
