"""CPU tests for the eight-process launcher, diagnostic comparisons and host probes."""

import argparse
import csv
import json
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import ascend_w1_eight_cards as bench
from benchmarks import ascend_w1_eight_report as report
from benchmarks import ascend_w1_host as host


def test_placement_and_telemetry(tmp_path):
    allowed = [i for i in range(16)]
    for i in allowed:
        topo = tmp_path / f"cpu{i}/topology"
        topo.mkdir(parents=True)
        (topo / "thread_siblings_list").write_text(f"{i % 8},{i % 8 + 8}")
    mode, groups = host.cpu_partitions(allowed, tmp_path)
    assert mode == "physical_core_groups" and groups == [[i, i + 8] for i in range(8)]
    assert host.cpu_partitions([0, 1], tmp_path)[0] == "shared_cpu_sets"
    raw = "NPU ID Chip ID Chip Logic ID Chip Name\n 4    1    7    Ascend910B"
    assert host.smi_devices(raw) == {7: (4, 1)}
    assert host.smi_devices("other mapping\n1 0 7 card") == {}
    assert host.sensor_values("AICore Current Frequency(MHz) : 1650\nNPU ID: 0", "freq") == {
        "AICore Current Frequency(MHz)": 1650
    }
    assert host.sensor_values("Power: 120.5 W", "power") == {"Power W": 120.5}
    assert host.sensor_values("NPU Temperature : N/A", "temp") == {}
    (tmp_path / "cpu.stat").write_text("nr_throttled 2\nthrottled_time 20000\n")
    assert host.cpu_stats({str(tmp_path): {}})[str(tmp_path)]["throttled_usec"] == 20


def test_monitor_uses_common_sensors_and_keeps_raw_output(tmp_path, monkeypatch):
    class OnePass:
        done = False

        def is_set(self):
            return self.done

        def wait(self, delay):
            self.done = True

    mapping = dict(code=0, output="NPU ID Chip ID Chip Logic ID Chip Name\n0 0 7 Ascend910")
    monkeypatch.setattr(host.shutil, "which", lambda cmd: cmd)

    def smi(*args):
        return dict(
            code=0, args=args, output="Aicore curFreq(MHZ): 1700\nTemperature(C): 48\nPower(W): 90"
        )

    monkeypatch.setattr(host, "smi", smi)
    path = tmp_path / "smi.jsonl"
    host.monitor(path, OnePass(), mapping, [dict(smi_board=0, smi_chip=0, runtime_id=7)])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["kind"] for row in rows] == ["mapping", "inventory", "common"]
    assert rows[-1]["args"] == ["-t", "common", "-i", "0"]
    assert rows[-1]["readings"] == {
        "Aicore curFreq(MHZ)": 1700,
        "Temperature(C)": 48,
        "Power(W)": 90,
    }


# Only the test runner substitutes this lightweight child module for the NPU worker.
def fixture_worker():
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("--card", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    card, root = args.card, args.out
    folder = root / f"card-{card}"
    manifest = json.loads((root / "manifest.json").read_text())
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(manifest["devices"][card]["runtime_id"])
    assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "1"
    if str(card) == os.getenv("P003_TEST_FAILED_CARD"):
        sys.exit(2)
    (folder / "ready").touch()
    while not (root / "start").exists():
        time.sleep(0.02)
    group = report.GROUPS[card]
    arm, state = group.split("_")
    hits = 96 if state == "HIT" else 0
    fia = 96 if group == "B_HIT" else 0
    metrics = dict(ttft_p50_ms=210 if fia else 270, tpot_p50_ms=200, output_tok_s=4.0, wall_s=32.0)
    result = dict(
        tokens=[[8] * 128],
        live_blocks_after=0,
        issues=[],
        arm=arm,
        state=state,
        pool_blocks=128,
        config=dict(seed=manifest["seed"], cache=dict(enable_prefix_caching=state != "OFF")),
        hits=[hits],
        hit_tokens=hits,
        prefill_rows=128 - hits,
        prefill_sdpa_calls=96 - fia,
        fia_calls=fia,
        decode_sdpa_calls=12192,
        target_sha256="target",
        donor_sha256="miss" if state == "MISS" else "shared",
        completions={
            "target-0": dict(output_length=128, exit_depths=[4] * 128, finish_reason="length")
        },
        **metrics,
    )
    stage = dict(
        start_ns=0, end_ns=32000000000, issues=[], hit_tokens=0, live_blocks_after=0, **metrics
    )
    identity = dict(
        **manifest["devices"][card],
        card=card,
        group=group,
        pid=os.getpid(),
        cpu_affinity=manifest["cpu_sets"][card],
        run_id=manifest["run_id"],
        host=socket.gethostname(),
        machine=manifest["machine"],
        logical_device=0,
        hf32=False,
    )
    report.save(folder / "result.json", dict(identity=identity, target=result))
    report.save(
        folder / "stages.json", {k: stage for k in ("warm-donor", "warm", "primer", "target")}
    )


@pytest.mark.parametrize("failed", [False, True])
def test_eight_workers_and_offline_report(tmp_path, monkeypatch, failed):
    root = tmp_path / "out"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"fingerprint test")
    mapping = "NPU ID  Chip ID  Chip Logic ID  Chip Name\n" + "\n".join(
        f"{i} 0 {7 - i} Ascend910" for i in range(8)
    )
    monkeypatch.setattr(bench, "smi", lambda *_: dict(code=0, output=mapping))
    monkeypatch.setattr(bench, "MODULE", "tests.test_ascend_w1_eight_cards")
    monkeypatch.setattr(
        bench, "monitor", lambda path, stop, mapping, cards: path.write_text("unavailable")
    )
    monkeypatch.setenv("P003_TEST_FAILED_CARD", "4" if failed else "")
    args = SimpleNamespace(machine="910B3", checkpoint=model, out=root)
    assert bench.launch(args) == int(failed)
    summary = report.summarize(root)
    if failed:
        assert summary["status"] == "INCOMPLETE" and summary["missing_cards"] == [4]
        return
    assert summary["full_output_agreement"] and summary["status"] == "PASS"
    assert summary["speed_screen"] == "NO_NEAR_2X_OBSERVED"
    with (root / "comparisons.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9 * 4
    hit = next(
        r for r in rows if r["comparison"] == "single_hit_fia" and r["metric"] == "ttft_p50_ms"
    )
    assert (hit["reference_card"], hit["candidate_card"]) == ("4", "5")
    assert float(hit["delta"]) == -60
    path = root / "card-6/result.json"
    raw = json.loads(path.read_text())
    raw["target"]["wall_s"] *= 2
    raw["target"]["output_tok_s"] /= 2
    stages_path = root / "card-6/stages.json"
    stages = json.loads(stages_path.read_text())
    stages["target"].update({m: raw["target"][m] for m in report.METRICS})
    report.save(path, raw)
    report.save(stages_path, stages)
    assert report.summarize(root)["speed_screen"] == "REVIEW_SPREAD"
    raw["target"]["tokens"][0][8] = 99
    report.save(path, raw)
    summary = report.summarize(root)
    assert summary["status"] == "DIAGNOSTIC"
    assert summary["first_token_differences"][0]["position"] == 9


if __name__ == "__main__":
    fixture_worker()
