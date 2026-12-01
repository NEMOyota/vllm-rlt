"""W4 diagnostic control flow with real tiny Ouro and a CPU substitute for CANN FIA."""

import json

import pytest
import torch

from benchmarks import w4_fia_replay as replay
from benchmarks.ascend_phase2 import workload
from benchmarks.ascend_phase2.w4_capture import Capture
from benchmarks.ascend_phase2.w4_diagnose import compare
from benchmarks.incremental_prefix_hash import save
from tests.test_ascend_varlen_prefill import cpu_ouro_engine, cpu_paged  # noqa: F401
from vllm_rlt.models.ouro import OuroConfig, OuroForCausalLM


@torch.inference_mode()
def test_real_engine_capture_and_replay(tmp_path, monkeypatch, cpu_ouro_engine):  # noqa: F811
    _, build = cpu_ouro_engine
    monkeypatch.setattr(workload, "StageEngine", build)
    torch.manual_seed(31)
    model = (
        OuroForCausalLM(
            OuroConfig(hidden_size=32, intermediate_size=32, num_hidden_layers=1, vocab_size=512)
        )
        .to(torch.bfloat16)
        .eval()
    )
    prompts = [[17 + i] * 32 for i in range(8)]
    selected = None
    for mode in ("B0", "B1", "one", "all"):
        if mode == "one" and selected is None:
            continue
        folder = tmp_path / mode
        folder.mkdir()
        cap = Capture(folder, mode, selected)
        e = workload.engine(model, "B", 128, 8, 64, chunk=16, paged_prefill=mode != "B0")
        try:
            with cap.install(e):
                row = workload.cohort(e, prompts, 10, "target", True)
        finally:
            e.close()
        save(tmp_path / f"{mode}.json", dict(data=row))
        assert cap.logits["history"] == row["outputs"][6]["ids"][:8]
        assert cap.logits["argmax"] == row["outputs"][6]["ids"][8]
        if mode == "B1":
            assert cap.audited and (folder / "call.pt").exists()
            selected = cap.first
        if mode != "B0":
            r = compare(tmp_path, mode)
            assert r["same_schedule"] and r["aligned_layer_records"]
            if mode in ("one", "all"):
                assert r["replaced_target_slices"] == (1 if mode == "one" else cap.audited)
    spec = json.loads((tmp_path / "B1/call.json").read_text())
    seqs, captured = replay.fixture(spec, tmp_path / "B1/call.pt")

    def mock(q, k, v, **kw):
        if "block_table" not in kw:
            raise NotImplementedError("test mock only implements paging")
        return cpu_paged(q, k, v, **kw)

    rows = replay.replay(spec, seqs, captured, mock, "cpu")
    assert (
        rows["original"]["reproduces_recorded_fia"] and rows["original"]["reproduces_recorded_sdpa"]
    )
    assert rows["original"]["fia_ref"]["bad"] == 0
    report = dict(results=rows, source="frozen")
    assert replay.classify(report) == ("within_probe_tolerance", [])
    rows["original"]["reproduces_recorded_fia"] = False
    assert replay.classify(report)[0] == "captured_outputs_not_reproduced"
    rows["original"]["reproduces_recorded_fia"] = True
    rows["page_permutation"]["fia_vs_original"]["bad"] = 1
    assert replay.classify(report) == (
        "standalone_discrepancy_for_review",
        ["page_permutation.fia_vs_original"],
    )
    for name in (
        "single",
        "rotate",
        "duplicate",
        "other_lengths",
        "other_values",
        "page_permutation",
    ):
        assert rows[name]["fia_vs_original"]["bitwise_equal"]
    assert rows["right_alignment"]["first_row_future_perturbation"]["bitwise_equal"]


def test_metric_nonfinite_and_index():
    a = torch.zeros(2, 3, 4)
    b = a.clone()
    b[1, 2, 3] = 1
    assert replay.metric(a, b)["max_error_index"] == [1, 2, 3]
    b[0, 0, 0] = float("nan")
    result = replay.metric(a, b)
    assert result["bad"] == 2 and result["nan"] == [0, 1]


def test_wrong_frozen_spec_is_rejected(tmp_path):
    path = tmp_path / "call.pt"
    torch.save(dict(spec=dict(layer=1)), path)
    with pytest.raises(ValueError, match="does not match"):
        replay.fixture(dict(layer=0), path)


def test_audit_rejects_bad_layer_mapping_and_wrong_q_boundaries():
    from types import SimpleNamespace

    from benchmarks.ascend_phase2.w4_capture import audit_interface

    pool = torch.empty(4, 2, 16, 16, 128, dtype=torch.bfloat16)
    cache = SimpleNamespace(
        key_cache=pool,
        value_cache=torch.empty_like(pool),
        layout="last_exited",
        block_size=16,
        num_blocks=4,
    )
    owner = SimpleNamespace(block_tables=[[2, 0]])
    cache._allocations = {"target-6": owner}
    batch = SimpleNamespace(
        allocations=list(cache._allocations.items()),
        packed_ranges=[SimpleNamespace(allocation=owner, depth=0, start=16, end=32)],
        cu_seqlens_q=torch.tensor([0, 16]),
        context_lengths=torch.tensor([32]),
        position_ids=torch.arange(16, 32),
        block_tables=torch.tensor([[2, 0]], dtype=torch.int32),
    )
    kw = dict(
        input_layout="TND",
        num_heads=16,
        num_key_value_heads=16,
        scale=128**-0.5,
        sparse_mode=3,
        inner_precise=0,
        block_size=16,
        atten_mask=torch.ones(2048, 2048, dtype=torch.bool).triu(1),
        block_table=batch.block_tables * 2 + 1,
        actual_seq_lengths=[16],
        actual_seq_lengths_kv=[32],
    )
    args = (
        cache,
        batch,
        1,
        torch.empty(16, 16, 128, dtype=torch.bfloat16),
        pool.view(-1, 16, 2048),
        cache.value_cache.view(-1, 16, 2048),
    )
    spec = audit_interface(*args, kw, None)
    assert spec["mapped_table"] == [[5, 1]]
    with pytest.raises(ValueError, match="layer page mapping"):
        audit_interface(*args, dict(kw, block_table=kw["block_table"] - 1), None)
    with pytest.raises(ValueError, match="packed Q boundaries"):
        audit_interface(*args, dict(kw, actual_seq_lengths=[15]), None)
