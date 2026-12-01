"""The Phase2.3 runner reuses only historical FIA-on evidence and runs six FIA-off controls."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from benchmarks.ascend_phase2 import hit_controls as hc
from benchmarks.ascend_phase2 import scenarios, workload
from tests.test_ascend_varlen_prefill import cpu_ouro_engine  # noqa: F401


@pytest.mark.parametrize("p", hc.PROBES, ids=lambda p: p.case)
@torch.inference_mode()
def test_six_cache_on_fia_off_controls(cpu_ouro_engine, monkeypatch, p, tmp_path):  # noqa: F811
    model, build = cpu_ouro_engine
    monkeypatch.setattr(workload, "StageEngine", build)
    primers = []
    refs = write_history(tmp_path, p)
    for job in hc.jobs(p, refs):
        arm = job["arm"]
        row = scenarios.numerical_case(
            model, p.seed, arm, hc.FULL[p.case], paged_prefill=False, observe=hc.observe_target
        )
        assert hc.check_row(row, p, arm)
        assert (
            row["fia"] == 0 and row["config"]["prefix_cache"] and not row["config"]["paged_prefill"]
        )
        assert row["primer_hits"] == [0]
        primers.append(row["primer_input_sha"])
        assert row["chunks"] == len(row["hits"]) and len(row["prefill"]) == 1
        batch = row["prefill"][0]
        ranges = batch["requests"]
        assert [r["request_id"] for r in ranges] == [f"target-{i}" for i in range(len(ranges))]
        assert [r["absolute_start"] for r in ranges] == row["hits"]
        assert ranges[-1]["packed_end"] == row["rows"]
        assert (
            0 < sum(s["count"] for s in batch["sdpa_shapes"]) == batch["sdpa_calls"] <= row["sdpa"]
        )
        if p.case == "c4_h1":
            assert ranges[3]["packed_start"] == (304 if arm == "D" else 432)
            assert ranges[3]["q"] == ranges[3]["kv"] == 144
        assert row["drain"]["live_blocks"] == 0
        ref = refs[arm + "1"]
        for k in ("input_sha", "fixture_sha"):
            ref["data"][k] = row[k]
        hc.save(
            tmp_path / (job["name"] + ".json"),
            dict(job=job, status="PASS", data=row, identity=ref["identity"]),
        )
    assert not hc.compare_case(tmp_path, p, refs)["issues"]
    assert primers[0] != primers[1]


def write_history(root, p):
    for arm in ("C", "D"):
        hits, rows = hc.expected(p, arm)
        outputs = [dict(ids=[9] * 16, depths=[4] * 16, finish="length") for _ in hits]
        outputs[p.request]["ids"][p.position - 1] = p.cold if arm == "C" else p.hit
        data = dict(
            hits=hits,
            expected_hits=hits,
            rows=rows,
            outputs=outputs,
            fia=0 if arm == "C" else 96,
            input_sha="same-target",
            fixture_sha="same-fixture",
        )
        ident = dict(
            sha=hc.FINAL,
            chip="Ascend910B3",
            card=p.card,
            hf32=False,
            affinity=[27],
            local=0,
            cann="test",
            torch="test",
            torch_npu="test",
        )
        job = dict(kind="matrix", arm=arm, seed=p.seed, card=p.card, affinity=ident["affinity"])
        hc.save(
            root / f"seed-{p.seed}-{arm}.json",
            dict(status="PASS", identity=ident, job=job, data={p.case: data}),
        )
    return hc.historical(root, p)


def write_controls(root, p, refs):
    for job in hc.jobs(p, refs):
        arm = job["arm"]
        ref = refs[arm + "1"]
        case = hc.FULL[p.case]
        capacity = case.prefix + case.suffix + hc.OUTPUTS - 1
        row = deepcopy(ref["data"])
        row.update(
            fia=0,
            config=dict(
                prefix_cache=True,
                paged_prefill=False,
                packed_prefill=True,
                block=16,
                pool=p.pool_blocks,
                scheduler=dict(
                    max_num_seqs=case.count,
                    prefill_chunk_size=capacity,
                    max_num_batched_tokens=capacity * case.count,
                ),
            ),
            primer_hits=[0],
            chunks=len(row["hits"]),
            sdpa=32,
            prefill=[dict(sdpa_calls=2, requests=[dict(q=row["rows"])])],
        )
        hc.save(
            root / (job["name"] + ".json"),
            dict(job=job, status="PASS", identity=ref["identity"], data=row),
        )


def test_offline_report_and_causal_classification(tmp_path):
    refs = {}
    for p in hc.PROBES:
        refs[p.case] = write_history(tmp_path, p)
        write_controls(tmp_path, p, refs[p.case])
    hc.save(tmp_path / "references.json", refs)
    assert hc.report(tmp_path)
    cases = hc.read(tmp_path / "summary.json")["cases"]
    assert len(cases) == 3 and all(
        r["finding"] == "same_hit_divergence_with_paged_fia_disabled" for r in cases.values()
    )
    p = hc.PROBES[0]
    path = tmp_path / f"{p.case}-D0.json"
    run = hc.read(path)
    r = refs[p.case]
    run["data"]["outputs"] = deepcopy(r["C1"]["data"]["outputs"])
    hc.save(path, run)
    result = hc.compare_case(tmp_path, p, r)
    assert result["finding"] == "hit_divergence_only_with_paged_fia_enabled"
    assert result["comparisons"]["D0/D1"]["differing_positions"] == {"target-3": [1]}
    # The historical focus token alone does not establish full output equality.
    run["data"]["outputs"][1]["ids"][-1] = 123
    hc.save(path, run)
    assert (
        hc.compare_case(tmp_path, p, r)["finding"] == "hit_divergence_persists_but_changes_with_fia"
    )
    run["identity"]["card"] = "1"
    hc.save(path, run)
    assert not hc.report(tmp_path)
    assert hc.read(tmp_path / "summary.json")["cases"][p.case]["status"] == "INCOMPLETE"


def test_launcher_uses_isolated_workers_in_order(tmp_path):
    all_jobs = []
    for p in hc.PROBES:
        refs = write_history(tmp_path, p)
        jobs = hc.jobs(p, refs)
        with patch.object(hc.subprocess, "run") as run:
            hc.run_lane(tmp_path, tmp_path, tmp_path, jobs)
        assert [j["arm"] for j in jobs] == ["C", "D"]
        assert [c.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"] for c in run.call_args_list] == [
            p.card
        ] * 2
        assert all(c.args[0][:3] == ["taskset", "-c", "27"] for c in run.call_args_list)
        all_jobs.extend(jobs)
    assert [j["card"] for j in all_jobs] == ["3", "3", "2", "2", "0", "0"]
