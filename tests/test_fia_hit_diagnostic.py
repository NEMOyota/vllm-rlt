from copy import deepcopy

import pytest
import torch

from benchmarks.ascend_phase2 import scenarios, workload
from benchmarks.ascend_phase2.fia_hit import CASES, compare
from benchmarks.ascend_phase2.fia_hit_capture import Probe
from benchmarks.fia_hit_replay import replay
from tests.test_ascend_varlen_prefill import cpu_ouro_engine, cpu_paged  # noqa: F401
from vllm_rlt.models.ouro import OuroConfig, OuroForCausalLM


@pytest.mark.parametrize("case", CASES, ids=lambda p: p.case)
@torch.inference_mode()
def test_single_hit_frozen_inputs_and_guards(case, tmp_path, monkeypatch, cpu_ouro_engine):  # noqa: F811
    _, build = cpu_ouro_engine
    monkeypatch.setattr(workload, "StageEngine", build)
    torch.manual_seed(518)
    model = (
        OuroForCausalLM(
            OuroConfig(hidden_size=32, intermediate_size=32, num_hidden_layers=1, vocab_size=512)
        )
        .to(torch.bfloat16)
        .eval()
    )
    arms = {}
    for label in ("D0", "D1"):
        cap = Probe(case, label == "D1", tmp_path / label)
        row = scenarios.numerical_case(
            model,
            case.seed,
            "D",
            scenarios.FULL[case.case],
            paged_prefill=cap.fia,
            observe=cap.target,
            observe_donor=cap.donor,
        )
        arms[label] = row
        proof = row["proof"]
        assert proof["donor"] == proof["borrowed"] == proof["at_release"]
        assert len(proof["geometry"]) == 4 and proof["target_fia_calls"] == row["fia"] == (
            4 if cap.fia else 0
        )
        assert row["hits"] == row["expected_hits"] == [cap.hit]
        head = proof["logits"]
        ids = row["outputs"][0]["ids"]
        assert (
            head["history"] == ids[: case.position - 1] and head["argmax"] == ids[case.position - 1]
        )
        logits = torch.load(cap.out / "logits.pt", weights_only=True)["logits"]
        assert head["scores"] == {str(i): float(logits[i]) for i in (case.cold, case.hit)}
    assert arms["D0"]["proof"]["sample"] == arms["D1"]["proof"]["sample"]
    assert not (tmp_path / "D0" / "call.pt").exists()
    frozen = torch.load(tmp_path / "D1" / "call.pt", weights_only=True)
    rep = replay(frozen, cpu_paged, "cpu")
    assert rep["reproduced"] == {"fia": True, "sdpa": True}
    assert rep["fia_fp64"]["bad"] == rep["sdpa_fp64"]["bad"] == rep["fia_sdpa"]["bad"] == 0
    assert rep["qkv_sha"] == arms["D0"]["proof"]["sample"]["qkv_sha"]

    # Exercise the server report gate with a synthetic historical flip and server layer count.
    d0 = arms["D0"]
    prefix_ids = d0["outputs"][0]["ids"][:]
    arms["D1"]["replay"] = rep
    for label, row in arms.items():
        proof = row["proof"]
        for phase in ("donor", "borrowed", "at_release"):
            proof[phase]["layers"] = 24
        row["fia"] = proof["target_fia_calls"] = 96 if label == "D1" else 0
        ids = prefix_ids[:]
        ids[case.position - 1] = case.cold if label == "D0" else case.hit
        row["outputs"][0]["ids"] = ids
        proof["logits"].update(history=ids[: case.position - 1], argmax=ids[case.position - 1])
    refs = deepcopy(arms)
    summary = compare(case, arms, refs)
    assert (
        summary["finding"] == "fia_sdpa_consistency_limit_on_tested_hit" and not summary["issues"]
    )
    rep["fia_fp64"]["bad"] = 1
    assert compare(case, arms, refs)["finding"] == "attention_error_exceeds_probe_tolerance"
    rep["fia_fp64"]["bad"] = 0
    arms["D1"]["proof"]["at_release"]["depths"][0]["v"] = "corrupted"
    assert (
        "D1: donor/borrowed prefix KV mismatch or missing coverage"
        in compare(case, arms, refs)["issues"]
    )
    arms["D1"]["proof"]["logits"]["history"] = []
    assert "D0/D1 first divergence or common history changed" in compare(case, arms, refs)["issues"]
