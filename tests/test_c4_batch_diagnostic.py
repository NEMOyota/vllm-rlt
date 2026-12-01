from functools import partial

import torch

from benchmarks.ascend_phase2 import scenarios, workload
from benchmarks.ascend_phase2.c4_batch import compare_stages
from benchmarks.ascend_phase2.c4_capture import capture
from benchmarks.c4_op_replay import load_tensor, replay
from tests.test_ascend_varlen_prefill import cpu_ouro_engine  # noqa: F401
from vllm_rlt.models.ouro import OuroConfig, OuroForCausalLM


@torch.inference_mode()
def test_c4_original_four_request_geometry_and_replay(monkeypatch, cpu_ouro_engine, tmp_path):  # noqa: F811
    _, build = cpu_ouro_engine
    model = (
        OuroForCausalLM(
            OuroConfig(
                hidden_size=32,
                intermediate_size=48,
                vocab_size=640,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
            )
        )
        .to(torch.bfloat16)
        .eval()
    )
    monkeypatch.setattr(workload, "StageEngine", build)
    for stage in (None, "self_attn.q_proj", "sdpa"):
        calls, screens = [], []
        for arm in ("C", "D"):
            path = tmp_path / f"{stage}-{arm}"
            row = scenarios.numerical_case(
                model,
                421559278,
                arm,
                scenarios.FULL["c4_h1"],
                paged_prefill=False,
                observe=partial(
                    capture,
                    folder=path,
                    arm=arm,
                    start=0,
                    stop=1,
                    selected="0/" + stage if stage else None,
                ),
            )
            t = row["trace"]
            assert t["visits"] == list(range(4)) and not t["operand_errors"]
            assert all(all(a["checks"].values()) for a in t["pages"].values())
            assert row["hits"] == ([0] * 4 if arm == "C" else [128, 0, 0, 0])
            assert row["rows"] == (576 if arm == "C" else 448)
            assert len(row["outputs"]) == 4 and t["logits"]["argmax"] == row["outputs"][3]["ids"][0]
            assert t["embedded_ids"] == t["prompt"] and len(t["prompt"]) == 144
            if stage:
                calls.append(load_tensor(path / "call.pt"))
            screens.append(load_tensor(path / "rows.pt"))
        if not stage:
            stages, _ = compare_stages(*screens)
            assert stages[0] == dict(stage="0/embedding", equal=True)
            assert list(screens[0]) == list(screens[1]) and len(screens[0]) >= 20
            continue
        result = replay(*calls, "cpu")
        assert all(
            arm["full_capture_match"] and arm["repeat_match"] for arm in result["arms"].values()
        )
        assert result["kind"] == ("sdpa" if stage == "sdpa" else "linear")


def test_compare_stages_stops_at_first_observation():
    a = {"0/x": torch.zeros(5), "0/y": torch.ones(5)}
    b = {"0/x": torch.zeros(5), "0/y": torch.zeros(5)}
    checked, first = compare_stages(a, b)
    assert checked[0]["equal"] and not checked[1]["equal"]
    assert first["stage"] == "0/y" and first["metrics"]["bad"] == 5
